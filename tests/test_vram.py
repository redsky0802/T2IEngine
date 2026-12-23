"""使用 CPU 小模型和模拟空闲显存验证五种卸载策略的准入边界。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import vram
    from config import OffloadStrategy
finally:
    sys.path.pop(0)


class VramTests(unittest.TestCase):
    def setUp(self) -> None:
        # 单位均为字节。编码器 8，DiT 由 16 和 12 两层组成，VAE 10。
        self.encoder = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.dit = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(3, 1, bias=False))
        self.vae = nn.Module()
        self.vae.register_buffer("lut", torch.zeros(5, dtype=torch.bfloat16), persistent=False)

    def check(self, strategy: OffloadStrategy, free: int) -> None:
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(free, 64)),
            patch.object(vram, "vram_reserve_bytes", return_value=4),
        ):
            vram.check_vram(self.encoder, self.dit, self.vae, strategy)

    def test_missing_device(self) -> None:
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "未检测到"),
        ):
            vram.check_vram(self.encoder, self.dit, self.vae, OffloadStrategy.ASYM)

    def test_weight_limits(self) -> None:
        for strategy, limit in (
            (OffloadStrategy.NONE, 46),
            (OffloadStrategy.MODULE, 28),
            (OffloadStrategy.SEQ, 16),
            (OffloadStrategy.TEXT, 38),
            (OffloadStrategy.ASYM, 28),
        ):
            with self.subTest(strategy=strategy):
                self.check(strategy, limit)
                with self.assertRaises(MemoryError):
                    self.check(strategy, limit - 1)

    def test_seq_requires_explicit_selection(self) -> None:
        with (
            self.assertLogs("vram", "INFO") as messages,
            self.assertRaisesRegex(MemoryError, "--offload seq"),
        ):
            self.check(OffloadStrategy.ASYM, 18)
        report = "\n".join(messages.output)
        for option in OffloadStrategy:
            self.assertIn(option.name, report)
        self.assertIn("余量偏低", report)
        self.check(OffloadStrategy.SEQ, 18)
        with self.assertRaisesRegex(MemoryError, "释放显存"):
            self.check(OffloadStrategy.ASYM, 15)

    def test_shared_weights_and_buffers(self) -> None:
        # 底层仅 16 字节，同时被多个组件、参数和切片引用。
        data = torch.zeros(4)
        self.dit = nn.Sequential(nn.Linear(2, 2, bias=False))
        self.dit[0].weight = nn.Parameter(data.view(2, 2))
        self.encoder.register_buffer("shared", data[1:])
        self.vae.register_buffer("shared", data[:3])
        self.check(OffloadStrategy.NONE, 34)
        with self.assertRaises(MemoryError):
            self.check(OffloadStrategy.NONE, 33)
