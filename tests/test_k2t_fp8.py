"""无需 GPU 的 FP8 GEMM 回归测试。"""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

from models import pack_k2t
from models.k2t_fp8 import FP8Linear, check_fp8_gemm
from models.k2t_scaled import BF16, FP8
from tests.test_models import tiny_k2t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from config import CompileMode, FP8GemmError, OffloadStrategy
    from k2t import K2TPipeline
finally:
    sys.path.pop(0)


class FP8Tests(unittest.TestCase):
    @unittest.skipUnless(hasattr(F, "scaled_mm"), "需要 F.scaled_mm")
    @torch.no_grad()
    def test_scaled_mm(self) -> None:
        check_fp8_gemm("cpu")
        # 取可精确表示的值，验证两个非单位反量化因子、转置方向和非连续输入。
        w = (torch.arange(32 * 16).reshape(32, 16) % 7 - 3).to(FP8)
        base = torch.nn.Linear(16, 32, bias=False, device="meta")
        base.weight = torch.nn.Parameter(w, requires_grad=False)
        scale = torch.tensor(0.125)
        layer = FP8Linear(base, scale)
        self.assertIs(layer.weight, base.weight)
        self.assertIs(layer.weight_scale, scale)
        x = (torch.arange(2 * 16 * 3).reshape(2, 16, 3) % 15 - 7).to(BF16).transpose(1, 2)
        with patch.object(F, "scaled_mm", wraps=F.scaled_mm) as mm:
            for values in (x, x * 1024, x * 0):
                original = values.clone()
                expected = F.linear(values.float(), w.float() * scale).to(BF16)
                result = layer(values)
                self.assertEqual(result.dtype, BF16)
                self.assertTrue(torch.equal(result, expected))
                self.assertTrue(torch.equal(values, original))
            self.assertEqual(mm.call_count, 3)
            self.assertEqual([a.dtype for a in mm.call_args.args[:2]], [FP8, FP8])
        with self.assertRaises(TypeError):
            layer(x.float())

    def test_fp8_setup(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, out = Path(tmp.name) / "base", Path(tmp.name) / "scaled"
        tiny_k2t(root, kv_heads=2)
        pack_k2t.pack(root, out, None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram"))
        self.enterContext(patch("pipeline.vacuum_memory"))
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        args = (OffloadStrategy.ASYM, CompileMode.NONE)
        with self.assertRaisesRegex(FP8GemmError, "scaled"):
            engine.init_pipeline(str(root), *args, fp8_gemm=True)
        with (
            patch("models.k2t_fp8.check_fp8_gemm", side_effect=RuntimeError("unsupported")),
            self.assertRaisesRegex(FP8GemmError, "unsupported"),
        ):
            engine.init_pipeline(str(out), *args, fp8_gemm=True)
        with patch("models.k2t_fp8.check_fp8_gemm") as check:
            engine.init_pipeline(str(out), *args, fp8_gemm=True)
            check.assert_called_once_with("cuda")
            dit = engine.pipe.transformer
            self.assertEqual(sum(isinstance(m, FP8Linear) for m in dit.modules()), 8)
            self.assertFalse(any(isinstance(m, FP8Linear) for m in dit.text_fusion.modules()))
            engine.init_pipeline(str(out), *args)
            self.assertFalse(
                any(isinstance(m, FP8Linear) for m in engine.pipe.transformer.modules())
            )
