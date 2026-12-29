"""scaled-v2 BF16 下投影的配置、物理行距和真实微型采样。"""

import os
import tomllib
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from models import pack_k2t
from models.k2t_bf16 import _A32Down
from models.k2t_scaled import BF16, FP8, ScaledLinear
from tests.engine import (
    CompileMode,
    FP8GemmError,
    K2TPipeline,
    LoraSpec,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
)
from tests.tiny_models import tiny_k2t


class A32Tests(unittest.TestCase):
    def test_config_and_archive(self) -> None:
        options = {"gemm": "bf16", "bf16": {"down_layout": "a32"}}
        model = {"model_type": "k2t", "k2t": options}
        cfg = PipelineConfig.from_toml_dict({"model": model})
        self.assertFalse(cfg.fp8_gemm)
        self.assertEqual((cfg.k2t.attention, cfg.k2t.down_layout), ("native", "a32"))
        cfg.k2t.validate(False, False, OffloadStrategy.SEQ)
        with self.assertRaisesRegex(FP8GemmError, "a32"):
            cfg.k2t.validate(True, False)
        cfg.outdir = Path(self.enterContext(TemporaryDirectory()))
        path = cfg.dump_toml()
        assert path is not None
        saved = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["model"]["k2t"]["bf16"], options["bf16"])
        self.assertNotIn("fp8", saved["model"]["k2t"])
        self.assertEqual(PipelineConfig.from_toml_dict(saved), cfg)

        for invalid in (
            {**options, "gemm": "fp8"},
            {**options, "fp8": {}},
            {"bf16": {"down_layout": "aw64"}},
            {"gemm": "fp8", "fp8": {"down_layout": "a32"}},
            {"bf16": {"down": "a32"}},
            {"bf16": "a32"},
            {"down_layout": "a32"},
        ):
            with self.subTest(options=invalid), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": {**model, "k2t": invalid}})
        with self.assertRaises(ValueError):
            PipelineConfig.from_toml_dict({"model": {"model_type": "k2t", **options}})

    @torch.no_grad()
    def test_operands_and_compile(self) -> None:
        base = torch.nn.Linear(32, 16, bias=False).requires_grad_(False).to(FP8)
        native = ScaledLinear(base, torch.tensor(0.125))
        down = _A32Down(native, native.weight_scale)
        self.assertIs(down.weight, native.weight)
        self.assertIs(down.weight_scale, native.weight_scale)
        compiled = torch.compile(down, dynamic=True, fullgraph=True, backend="eager")
        for batch, rows in ((1, 7), (1, 19), (2, 11)):
            x = torch.randn(batch, 32, rows, dtype=BF16).transpose(1, 2)
            expected = native(x)
            with patch.object(F, "linear", wraps=F.linear) as mm:
                result = down(x)
                a, w = mm.call_args.args
                self.assertEqual((a.shape, w.shape), ((batch * rows, 32), (16, 32)))
                self.assertEqual((a.stride(), w.stride()), ((48, 1), (32, 1)))
                self.assertEqual((a.dtype, w.dtype), (BF16, BF16))
                self.assertTrue(torch.equal(a.view_as(x), x))
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(compiled(x), expected))

    @unittest.skipUnless(os.getenv("T2I_TEST_INDUCTOR") == "1", "需显式启用 CPU Inductor")
    @torch.no_grad()
    def test_static_residual_stride(self) -> None:
        from torch._inductor import config
        from torch._inductor.select_algorithm import extern_kernels

        # 保留真实 K，缩小行数和输出维度。直接返回 Down 会漏掉残差图中的自动填充。
        k = 16384
        layer = torch.nn.Linear(k, 128, bias=False).requires_grad_(False).to(FP8)
        down = _A32Down(layer, torch.tensor(0.125))

        def block(gate: torch.Tensor, up: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
            return residual + down(F.silu(gate) * up)

        gate = torch.randn(1, 64, k, dtype=BF16)
        args = (gate, torch.randn_like(gate), torch.randn(1, 64, 128, dtype=BF16))
        with config.patch(disable_padding_cpu=False, comprehensive_padding=True):
            run = torch.compile(block, backend="inductor", dynamic=False, fullgraph=True)
            run(*args)
            # 仅在预热后观察编译图实际传给 GEMM 的二维视图。
            with patch.object(extern_kernels, "mm", wraps=extern_kernels.mm) as mm:
                run(*args)
                mm.assert_called_once()
                a, wt = mm.call_args.args[:2]
                self.assertEqual((a.shape, a.stride()), ((64, k), (16400, 1)))
                self.assertEqual((wt.shape, wt.stride()), ((k, 128), (1, k)))

    @torch.no_grad()
    def test_sampling_with_lora(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(42)
        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_k2t(root / "base", kv_heads=2)
        pack_k2t.pack(root / "base", root / "scaled", None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram", return_value=None))
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.enterContext(patch("k2t._resident", return_value=nullcontext()))
        self.enterContext(patch("models.k2t_attention.sdpa_kernel", return_value=nullcontext()))
        self.enterContext(patch("models.k2t_fp8.check_fp8_gemm", side_effect=AssertionError))
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        cfg = PipelineConfig(model_type=ModelType.K2T, width=64, height=64, steps=2, seeds=[42])
        args = (OffloadStrategy.ASYM, CompileMode.NONE)
        kernels = replace(cfg.k2t, down_layout="a32")
        with self.assertRaisesRegex(FP8GemmError, "a32.*scaled-v2"):
            engine.init_pipeline(str(root / "base"), *args, k2t=kernels)
        with self.assertRaisesRegex(FP8GemmError, "ff.down"):
            engine.init_pipeline(str(root / "scaled"), *args, k2t=kernels)

        # 只有微型模型替换尺寸约束。注入真实 PEFT，检查两种布局的最终 latent。
        self.enterContext(patch("models.k2t_bf16._DOWN_SHAPE", (16, 32)))
        adapter = root / "down.safetensors"
        save_file(
            {
                "diffusion_model.blocks.0.mlp.down.lora_A.weight": torch.randn(2, 32, dtype=BF16),
                "diffusion_model.blocks.0.mlp.down.lora_B.weight": torch.randn(16, 2, dtype=BF16),
            },
            adapter,
        )
        loras = (LoraSpec(str(adapter), weight=0.5),)
        mask = torch.tensor([[True, True, False, False, True, True]])
        embeds = torch.randn(1, 6, 12, 16, dtype=BF16)

        def sample(attention: str, layout: str) -> torch.Tensor:
            opts = replace(cfg.k2t, attention=attention, down_layout=layout)
            precompute = attention == "compact-gqa"
            engine.init_pipeline(
                str(root / "scaled"), *args, loras, precompute_text=precompute, k2t=opts
            )
            dit = engine.pipe.transformer
            names = [n for n, m in dit.named_modules() if isinstance(m, _A32Down)]
            target = "transformer_blocks.0.ff.down.base_layer"
            self.assertEqual(names, [target] if layout == "a32" else [])
            run = replace(cfg, k2t=opts, precompute_text=precompute, loras=loras)
            prompts = [("a", (embeds, mask))]
            with engine._prepare_sampling(run, prompts):
                return engine._run_sampling(run, prompts, True)[0][2]

        for attention in ("native", "compact-gqa"):
            with self.subTest(attention=attention):
                ref = sample(attention, "native")
                actual = sample(attention, "a32")
                self.assertTrue(torch.equal(ref.view(torch.uint8), actual.view(torch.uint8)))
