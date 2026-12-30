"""用微型 scaled-v2、真实 FP8 GEMM 和强制复制验证 Down 的布局与生命周期。"""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from models import pack_k2t
from models.k2t_fp8 import FP8Linear, _AW64Down, check_fp8_gemm
from models.k2t_scaled import BF16, FP8, ScaledLinear
from tests.engine import (
    BasePipeline,
    CompileMode,
    FP8GemmError,
    K2TPipeline,
    LoraSpec,
    OffloadStrategy,
    PipelineConfig,
    PipelineSession,
    VaeDecodeOptions,
    load_loras,
    pipeline,
    set_lora_weights,
    vram,
)
from tests.tiny_models import tiny_k2t


class AW64Tests(unittest.TestCase):
    def test_config_and_session(self) -> None:
        cfg = PipelineConfig.from_toml_dict({
            "model": {
                "model_type": "k2t",
                "k2t": {
                    "gemm": "fp8", "attention": "compact-gqa", "precompute_text": True,
                    "fp8": {"down_layout": "aw64"},
                },
            }
        })
        self.assertTrue(cfg.fp8_gemm)
        self.assertEqual((cfg.k2t.attention, cfg.k2t.down_layout), ("compact-gqa", "aw64"))
        self.assertEqual(PipelineConfig.from_toml_dict(cfg.to_toml_dict()), cfg)
        options = {"gemm": "fp8", "fp8": {"down_layout": "aw64"}}
        for invalid in (
            {**options, "gemm": "bf16"},
            {**options, "fp8": {"down_layout": "w64"}},
            {**options, "fp8": {"down": "aw64"}},
            {**options, "fp8": 64},
        ):
            with self.subTest(options=invalid), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": {"model_type": "k2t", "k2t": invalid}})
        cfg = PipelineConfig.from_toml_dict({"model": {"model_type": "k2t", "k2t": options}})
        self.assertEqual(cfg.k2t.attention, "native")
        with self.assertRaisesRegex(FP8GemmError, "seq"):
            K2TPipeline().init_pipeline(
                "unused", OffloadStrategy.SEQ, CompileMode.NONE, fp8_gemm=True, k2t=cfg.k2t
            )
        first, second = MagicMock(), MagicMock()
        session = PipelineSession()
        self.addCleanup(session.close)
        args = (OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
        with patch.object(BasePipeline, "create", side_effect=[first, second]):
            session.run(replace(cfg, k2t=replace(cfg.k2t, down_layout="native")), *args)
            session.run(cfg, *args)
            session.run(replace(cfg, width=768), *args)
        first.close.assert_called_once()
        self.assertEqual(second.init_pipeline.call_args.kwargs["k2t"], cfg.k2t)
        self.assertEqual(second.dispatch_pipeline.call_count, 2)

    @unittest.skipUnless(hasattr(F, "scaled_mm"), "需要 F.scaled_mm")
    @torch.no_grad()
    def test_operands_and_compile(self) -> None:
        check_fp8_gemm("cpu", aw64=True)
        base = torch.nn.Linear(32, 16, bias=False).requires_grad_(False).to(FP8)
        layer = ScaledLinear(base, torch.tensor(0.125))
        native = FP8Linear(layer, layer.weight_scale)
        down = _AW64Down(layer)
        self.assertIs(down.weight_scale, layer.weight_scale)
        self.assertEqual(vram._weight_bytes(down) - vram._weight_bytes(native), 16 * 64)
        self.assertEqual(down.state_dict()["weight"].shape, (16, 32))
        down.load_state_dict(native.state_dict(), strict=True)
        compiled = torch.compile(down, dynamic=True, fullgraph=True, backend="eager")
        for rows in (7, 19):
            x = torch.randn(1, 32, rows, dtype=BF16).transpose(1, 2)
            expected = native(x)
            with patch.object(F, "scaled_mm", wraps=F.scaled_mm) as mm:
                result = down(x)
                a, wt = mm.call_args.args[:2]
                self.assertEqual((a.shape, wt.shape), ((rows, 32), (32, 16)))
                self.assertEqual((a.stride(), wt.stride()), ((96, 1), (1, 96)))
                self.assertEqual(wt.data_ptr(), down.weight.data_ptr())
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(compiled(x), expected))

    @unittest.skipUnless(os.environ.get("T2I_TEST_AW64") == "1", "可选的 GPU 实卡往返")
    @torch.no_grad()
    def test_device_roundtrips(self) -> None:
        check_fp8_gemm("cuda", aw64=True)
        source = torch.nn.Linear(16384, 6144, bias=False, device="meta")
        w = torch.randint(-4, 4, (6144, 16384), dtype=torch.int8).to(FP8)
        source.weight = torch.nn.Parameter(w, requires_grad=False)
        down = _AW64Down(ScaledLinear(source, torch.tensor(0.125)))

        def storage() -> torch.Tensor:
            self.assertEqual(down.weight.stride(), (16448, 1))
            return down.weight.as_strided((6144, 16448), (16448, 1)).view(torch.uint8)

        storage()[:, 16384:].fill_(37)
        reference = storage().clone()
        run = torch.compile(down, dynamic=True, fullgraph=True)
        for rows in (4126, 3102, 4126, 3102, 4126):
            with pipeline._resident(down, collect=False):
                self.assertTrue(down.weight.is_cuda)
                self.assertTrue(torch.equal(storage().cpu(), reference))
                x = torch.randn(1, rows, 16384, dtype=BF16, device="cuda")
                y = run(x)
                self.assertEqual(y.shape, (1, rows, 6144))
                self.assertEqual(y.dtype, BF16)
                self.assertTrue(torch.isfinite(y).all())
                del x, y
            self.assertEqual(down.weight.device.type, "cpu")
            self.assertTrue(torch.equal(storage(), reference))

    @torch.no_grad()
    def test_asym_reuses_packed_storage(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        tiny_k2t(root / "base", kv_heads=2)
        out = root / "scaled"
        pack_k2t.pack(root / "base", out, None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram", return_value=None))
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.enterContext(patch("models.k2t_fp8.check_fp8_gemm"))
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        kernels = replace(PipelineConfig().k2t, down_layout="aw64")

        def load() -> None:
            engine.init_pipeline(
                str(out), OffloadStrategy.ASYM, CompileMode.NONE, fp8_gemm=True, k2t=kernels
            )

        with self.assertRaisesRegex(FP8GemmError, "ff.down"):
            load()
        # 生产代码只接受 [6144, 16384]。仅在本用例让微型模型通过形状校验。
        with patch("models.k2t_fp8._DOWN_SHAPE", (16, 32)):
            load()
        dit = engine.pipe.transformer
        names = [n for n, m in dit.named_modules() if isinstance(m, _AW64Down)]
        self.assertEqual(names, ["transformer_blocks.0.ff.down"])
        down = dit.get_submodule(names[0])
        assert isinstance(down, _AW64Down)
        raw = down.weight.view(torch.uint8).clone()
        # 留下非零行尾。若只复制逻辑权重后重新补零，下面的完整字节比较会失败。
        full = down.weight.as_strided((16, 96), (96, 1)).view(torch.uint8)
        full[:, 32:].fill_(37)
        reference = full.clone()
        del full
        adapter = root / "down.safetensors"
        save_file(
            {
                "diffusion_model.blocks.0.mlp.down.lora_A.weight": torch.randn(2, 32, dtype=BF16),
                "diffusion_model.blocks.0.mlp.down.lora_B.weight": torch.randn(16, 2, dtype=BF16),
            },
            adapter,
        )
        spec = LoraSpec(str(adapter), weight=0.5)
        load_loras(engine.pipe, (spec,))
        self.assertIs(dit.get_submodule(names[0] + ".base_layer"), down)
        copies = []

        def transfer(device: str) -> None:
            # CPU 上的 .to("cpu") 通常不复制。强制分配新存储，模拟两个方向的搬运。
            def copy(t: torch.Tensor) -> torch.Tensor:
                if t.data_ptr() == down.weight.data_ptr():
                    copies.append((device, t.shape, t.stride()))
                return t.to("cpu", copy=True)

            dit._apply(copy)

        def check() -> None:
            self.assertEqual(down.weight.shape, (16, 32))
            self.assertEqual(down.weight.stride(), (96, 1))
            self.assertTrue(torch.equal(down.weight.view(torch.uint8), raw))
            storage = down.weight.as_strided((16, 96), (96, 1)).view(torch.uint8)
            self.assertTrue(torch.equal(storage, reference))

        with (
            patch.object(dit, "to", side_effect=transfer),
            patch.object(F, "pad", side_effect=AssertionError("重复装配")),
        ):
            for i in range(3):
                set_lora_weights(engine.pipe, (replace(spec, weight=i * 0.25),))
                try:
                    with pipeline._resident(dit, collect=False):
                        check()
                        if i == 1:
                            raise KeyboardInterrupt
                except KeyboardInterrupt:
                    self.assertEqual(i, 1)
                check()
        self.assertEqual(copies, [(d, (16, 96), (96, 1)) for d in ("cuda", "cpu")] * 3)
