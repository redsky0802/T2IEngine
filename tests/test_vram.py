"""使用 CPU 小模型和模拟空闲显存验证五种卸载策略的准入边界。"""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from tests.engine import K2TPipeline, OffloadStrategy, vram


class VramTests(unittest.TestCase):
    def setUp(self) -> None:
        # 单位均为字节。编码器 8，DiT 由 16 和 12 两层组成，VAE 10。
        self.encoder = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.dit = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(3, 1, bias=False))
        self.vae = nn.Module()
        self.vae.register_buffer("lut", torch.zeros(5, dtype=torch.bfloat16), persistent=False)

    def check(self, strategy: OffloadStrategy, free: int, *, precompute: bool = False) -> None:
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(free, 128)),
            patch.object(vram, "vram_reserve_bytes", return_value=4),
        ):
            vram.check_vram(
                self.encoder,
                self.dit,
                self.vae,
                strategy,
                precompute_modules=K2TPipeline._precompute_modules if precompute else (),
            )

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

    def test_precompute_limits(self) -> None:
        # 文本权重 16 + 8，采样 28，完整 DiT 52。TEXT 采样还要容纳 VAE。
        self.dit.add_module("text_fusion", nn.Linear(2, 2, bias=False))
        self.dit.add_module("txt_in", nn.Linear(2, 1, bias=False))
        for strategy, limit in (
            (OffloadStrategy.NONE, 70),
            (OffloadStrategy.MODULE, 52),
            (OffloadStrategy.SEQ, 16),
            (OffloadStrategy.TEXT, 38),
            (OffloadStrategy.ASYM, 28),
        ):
            with self.subTest(strategy=strategy):
                self.check(strategy, limit, precompute=True)
                with self.assertRaises(vram.VramPreflightError):
                    self.check(strategy, limit - 1, precompute=True)
        with self.assertRaisesRegex(vram.VramPreflightError, "--offload asym"):
            self.check(OffloadStrategy.TEXT, 28, precompute=True)

        # 预计算阶段也可能成为最大值，包含子模块注入的权重和非持久 buffer。
        self.dit.get_submodule("text_fusion").register_buffer(
            "extra", torch.zeros(5), persistent=False
        )
        for strategy in (OffloadStrategy.ASYM, OffloadStrategy.TEXT):
            self.check(strategy, 44, precompute=True)
            with self.assertRaises(vram.VramPreflightError):
                self.check(strategy, 43, precompute=True)

    def test_precompute_shared_storage(self) -> None:
        # 同一个子模块挂在两条路径上，采样也需要它。VAE 的切片与其部分重叠。
        data = torch.zeros(6)
        self.dit = nn.Sequential()
        shared = nn.Module()
        shared.register_buffer("weight", data[:5])
        self.dit.add_module("text_fusion", shared)
        self.dit.add_module("txt_in", nn.Module())
        self.dit.get_submodule("txt_in").register_buffer("tail", data[4:])
        self.dit.add_module("trunk", shared)
        self.dit.register_parameter("bias", nn.Parameter(torch.zeros(2)))
        self.vae.register_buffer("tail", data[4:])
        # 预计算 24，主干 20 + 8，主干与 VAE 合计 24 + 8 + 10。
        for strategy, limit in ((OffloadStrategy.ASYM, 28), (OffloadStrategy.TEXT, 42)):
            self.check(strategy, limit, precompute=True)
            with self.assertRaises(vram.VramPreflightError):
                self.check(strategy, limit - 1, precompute=True)
