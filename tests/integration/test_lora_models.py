"""在 CPU 上使用真实的 Diffusers 和 PEFT 验证独立 LoRA 分支。"""

import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from safetensors.torch import save_file

from models import pack_k2t
from models.k2t_fp8 import enable_fp8_gemm
from models.k2t_local import load_k2t_pipeline
from models.k2t_scaled import BF16, FP8, ScaledLinear
from tests.engine import (
    CompiledLoraScales,
    LoraError,
    LoraSpec,
    load_loras,
    set_lora_weights,
)
from tests.tiny_models import tiny_k2t


def _pair(
    target: str, inputs: int = 16, outputs: int = 16, rank: int = 2
) -> dict[str, torch.Tensor]:
    return {
        f"{target}.lora_A.weight": torch.randn(rank, inputs, dtype=BF16) * 0.25,
        f"{target}.lora_B.weight": torch.randn(outputs, rank, dtype=BF16) * 0.25,
    }


class LoraModelTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(42)

    def adapter(self, folder: str, tensors: dict[str, torch.Tensor], weight: float) -> LoraSpec:
        path = self.root / folder / "adapter.safetensors"
        path.parent.mkdir()
        save_file(tensors, path)
        return LoraSpec(path=str(path), weight=weight)

    def test_compiled_scale_groups(self) -> None:
        from peft import LoraConfig, inject_adapter_in_model

        # 同一适配器的不同目标层可以有不同的归一化系数。
        layers = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(3)))
        config = LoraConfig(
            target_modules=["0", "1", "2"],
            r=4,
            lora_alpha=1,
            alpha_pattern={"1": 2},
            use_rslora=True,
        )
        dit: Any = inject_adapter_in_model(config, layers, adapter_name="lora_0")
        scales = CompiledLoraScales(dit, (LoraSpec("a", weight=-0.5),), device="cpu")
        a, b, c = (layer.scaling["lora_0"] for layer in dit)
        self.assertIs(a, c)
        self.assertIsNot(a, b)
        self.assertEqual((float(a), float(b)), (-0.25, -0.5))
        scales.update([0.75])
        self.assertEqual((float(a), float(b)), (0.375, 0.75))

    def check_compiled_weights(
        self, pipe: Any, layer: Any, x: torch.Tensor, a: LoraSpec, b: LoraSpec
    ) -> None:
        from torch._dynamo.testing import CompileCounter

        # 先由原始 PEFT 路径给出参考值。两支都从零开始，随后独立调节并恢复。
        weights = [(0.0, 0.0), (0.75, 0.0), (0.75, -0.25), (0.0, 0.3), (0.0, 0.0)]
        cases = [(replace(a, weight=u), replace(b, weight=v)) for u, v in weights]
        expected = []
        for specs in cases:
            set_lora_weights(pipe, specs)
            expected.append(layer(x))
        self.assertFalse(torch.equal(expected[0], expected[1]))
        self.assertFalse(torch.equal(expected[1], expected[2]))
        scales = CompiledLoraScales(pipe.transformer, cases[0], device="cpu")
        initial = dict(layer.scaling)
        self.assertIsNot(initial["lora_0"], initial["lora_1"])
        counter = CompileCounter()
        layer.compile(backend=counter, fullgraph=True, dynamic=True)
        with torch._dynamo.config.patch(specialize_float=True):
            for specs, ref in zip(cases, expected, strict=True):
                set_lora_weights(pipe, specs, scales)
                for name, value in initial.items():
                    self.assertIs(layer.scaling[name], value)
                    self.assertEqual(value.ndim, 0)
                self.assertTrue(torch.equal(layer(x), ref))
                self.assertEqual(counter.frame_count, 1)

    @torch.no_grad()
    def test_zit_same_filename(self) -> None:
        dit = ZImageTransformer2DModel(
            dim=16,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=2,
            n_kv_heads=2,
            cap_feat_dim=16,
            axes_dims=[2, 2, 4],
        )
        dit.bfloat16().eval()
        make_pipe: Callable[..., ZImagePipeline] = ZImagePipeline
        pipe = make_pipe(None, None, None, None, transformer=dit)
        diff = self.adapter(
            "k2t", {"diffusion_model.txtfusion.projector.diff": torch.ones(1, 12)}, 1.0
        )
        with self.assertRaisesRegex(LoraError, "仅 K2T"):
            load_loras(pipe, (diff,))
        layer = "layers.0.attention.to_q"
        a, b = (_pair("transformer." + layer, rank=r) for r in (2, 4))
        # 第二支交给 ZImage 的内置转换器处理 alpha/rank，强度只应用一次。
        down, up = b.values()
        other = {
            f"diffusion_model.{layer}.lora_down.weight": down,
            f"diffusion_model.{layer}.lora_up.weight": up,
            f"diffusion_model.{layer}.alpha": torch.tensor(2.0),
        }
        specs = self.adapter("a", a, 0.5), self.adapter("b", other, -0.25)
        x = torch.randn(3, 16, dtype=BF16)
        base = dit.get_submodule(layer)(x)
        load_loras(pipe, specs)
        expected = base
        for spec, tensors, factor in zip(specs, (a, b), (1.0, 0.5), strict=True):
            down, up = tensors.values()
            expected = expected + (x @ down.T @ up.T) * (spec.weight * factor)
        self.assertTrue(torch.equal(dit.get_submodule(layer)(x), expected))
        # 模拟在相同 inode 上原地覆盖 LoRA 数据区，当前任务不应受到影响。
        with Path(specs[0].path).open("r+b") as file:
            file.seek(-sum(t.nbytes for t in a.values()), 2)
            file.write(bytes(sum(t.nbytes for t in a.values())))
        self.assertTrue(torch.equal(dit.get_submodule(layer)(x), expected))
        set_lora_weights(pipe, tuple(replace(s, weight=0.0) for s in specs))
        self.assertTrue(torch.equal(dit.get_submodule(layer)(x), base))
        self.check_compiled_weights(pipe, dit.get_submodule(layer), x, *specs)

    @torch.no_grad()
    def test_k2t_projector_diff(self) -> None:
        root, out = self.root / "base", self.root / "scaled"
        tiny_k2t(root)
        pack_k2t.pack(root, out, None, write=True, stats=False)
        target = "diffusion_model.txtfusion.projector"
        delta = torch.arange(-6, 6, dtype=torch.float32).reshape(1, 12) / 8
        a = self.adapter("a", _pair(target, 12, 1, rank=64), 0.0)
        b = self.adapter("b", {f"{target}.diff": delta}, -0.5)
        # 用单位阵逐项检查 12 个系数。普通 LoRA 和直接增量可在不同文件中命中同一层。
        x = torch.eye(12, dtype=BF16)
        for folder in (root, out):
            with self.subTest(folder=folder):
                pipe = load_k2t_pipeline(folder)
                dit = pipe.transformer
                base = dit.text_fusion.projector
                original = base.weight.clone()
                expected = (base(x) + b.weight * delta.T).to(BF16)
                # 先验证有效清单与紧凑编号，再单独测试固定双分支的底层调权。
                active = load_loras(pipe, (a, b))
                self.assertEqual([s.path for s in active], [b.path])
                self.assertEqual(pipe.get_list_adapters(), {"transformer": ["lora_0"]})
                self.assertTrue(torch.equal(dit.text_fusion.projector(x), expected))
                self.assertTrue(torch.equal(base.weight, original))
                pipe = load_k2t_pipeline(folder)
                base = pipe.transformer.text_fusion.projector
                load_loras(pipe, (replace(a, weight=1.0), b))
                set_lora_weights(pipe, (a, b))
                layer = pipe.transformer.text_fusion.projector
                self.assertTrue(torch.equal(layer(x), expected))
                self.check_compiled_weights(pipe, layer, x, a, b)
                self.assertTrue(torch.equal(base.weight, original))

    def test_k2t_projector_validation(self) -> None:
        root = self.root / "base"
        tiny_k2t(root)
        pipe = load_k2t_pipeline(root)
        target = "diffusion_model.txtfusion.projector"
        key = f"{target}.diff"
        delta = torch.ones(1, 12)
        cases = (
            ({key: delta.T}, None),
            ({key: delta.long()}, None),
            ({key: delta * float("nan")}, None),
            ({key: delta, "diffusion_model.txtmlp.1.diff": delta.clone()}, None),
            ({key: delta, **_pair(target, 12, 1)}, None),
            ({key: delta, **_pair("transformer.text_fusion.projector", 12, 1)}, None),
            ({key: delta}, {"lora_adapter_metadata": '{"transformer.lora_alpha": 8}'}),
        )
        path = self.root / "invalid.safetensors"
        for i, (tensors, metadata) in enumerate(cases):
            save_file(tensors, path, metadata=metadata)
            with self.subTest(i=i), self.assertRaises(LoraError):
                load_loras(pipe, (LoraSpec(str(path)),))
        self.assertFalse(hasattr(pipe.transformer, "peft_config"))
        # 同一文件中其他层的普通 LoRA 仍按 Diffusers 的键名和 rank 规则加载。
        spec = self.adapter("mixed", {key: delta, **_pair("diffusion_model.txtmlp.1")}, 0.25)
        load_loras(pipe, (spec,))
        dit = pipe.transformer
        self.assertEqual(dit.text_fusion.projector.scaling["lora_0"], 0.25)
        self.assertEqual(dit.txt_in.linear_1.scaling["lora_0"], 0.25)

    @torch.no_grad()
    def test_k2t_native_and_scaled(self) -> None:
        root, out = self.root / "base", self.root / "scaled"
        tiny_k2t(root, kv_heads=2)
        pack_k2t.pack(root, out, None, write=True, stats=False)
        target = "diffusion_model.blocks.0.attn.wq"
        a = self.adapter("a", _pair(target), 0.75)
        b = self.adapter(
            "b",
            {
                **_pair(target, rank=4),
                **_pair("diffusion_model.txtfusion.layerwise_blocks.0.attn.wq"),
                **_pair("diffusion_model.txtfusion.refiner_blocks.0.mlp.up", outputs=32),
                **_pair("diffusion_model.txtfusion.projector", 12, 1, rank=64),
                **_pair("diffusion_model.txtmlp.1"),
                **_pair("diffusion_model.txtmlp.3"),
            },
            0.5,
        )
        args = (
            torch.randn(1, 4, 64, dtype=BF16),
            torch.randn(1, 6, 12, 16, dtype=BF16),
            torch.tensor([0.5]),
            torch.zeros(10, 3),
        )
        cases = [(root, False), (out, False)]
        if hasattr(torch.nn.functional, "scaled_mm"):
            cases.append((out, True))
        for folder, fp8 in cases:
            with self.subTest(folder=folder, fp8=fp8):
                pipe = load_k2t_pipeline(folder)
                dit = pipe.transformer
                if fp8:
                    self.assertEqual(enable_fp8_gemm(dit), 8)
                dit.set_attention_backend("native")
                base = dit(*args, return_dict=False)[0]
                q = dit.transformer_blocks[0].attn.to_q
                original = q.weight.view(torch.uint8).clone()
                scale = q.weight_scale.clone() if isinstance(q, ScaledLinear) else None
                load_loras(pipe, (a, b))
                branch = {k: p.dtype for k, p in dit.named_parameters() if ".lora_" in k}
                self.assertEqual(len(branch), 14)
                for key, dtype in branch.items():
                    self.assertEqual(dtype, BF16, key)
                both = dit(*args, return_dict=False)[0]
                self.assertTrue(torch.isfinite(both).all())
                set_lora_weights(pipe, (a, replace(b, weight=0.0)))
                first = dit(*args, return_dict=False)[0]
                self.assertFalse(torch.equal(first, both))
                self.assertFalse(torch.equal(first, base))
                set_lora_weights(pipe, (replace(a, weight=0.0), replace(b, weight=0.0)))
                self.assertTrue(torch.equal(dit(*args, return_dict=False)[0], base))
                self.check_compiled_weights(
                    pipe, dit.transformer_blocks[0].attn.to_q, torch.randn(3, 16, dtype=BF16), a, b
                )
                self.assertTrue(torch.equal(q.weight.view(torch.uint8), original))
                if folder == out:
                    assert isinstance(q, ScaledLinear) and scale is not None
                    self.assertEqual(q.weight.dtype, FP8)
                    self.assertTrue(torch.equal(q.weight_scale, scale))
