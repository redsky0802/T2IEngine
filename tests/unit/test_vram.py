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

    def check(
        self, strategy: OffloadStrategy, free: int, *, precompute: bool = False
    ) -> vram.VramBudget:
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(free, 128)),
            patch.object(vram, "vram_reserve_bytes", return_value=4),
        ):
            return vram.check_vram(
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
            budget = self.check(strategy, 44, precompute=True)
            self.assertEqual(budget.peak(OffloadStrategy.TEXT, 8), 46)
            self.assertEqual(budget.peak(OffloadStrategy.ASYM, 8), 44)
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
            budget = self.check(strategy, limit, precompute=True)
            self.assertEqual(budget.decode[OffloadStrategy.TEXT], 42)
            self.assertEqual(budget.decode[OffloadStrategy.ASYM], 18)
            with self.assertRaises(vram.VramPreflightError):
                self.check(strategy, limit - 1, precompute=True)

    def test_decode_residency(self) -> None:
        # VAE 共 14 字节，最大直属层 10。D=24 只加在解码阶段。
        self.vae.add_module("conv", nn.Linear(1, 1, bias=False))
        budget = self.check(OffloadStrategy.ASYM, 60)
        for strategy, weights, peak in (
            (OffloadStrategy.NONE, 50, 74),
            (OffloadStrategy.MODULE, 14, 38),
            (OffloadStrategy.SEQ, 10, 34),
            (OffloadStrategy.TEXT, 42, 66),
            (OffloadStrategy.ASYM, 14, 38),
        ):
            with self.subTest(strategy=strategy):
                self.assertEqual(budget.decode[strategy], weights)
                self.assertEqual(budget.peak(strategy, 24), peak)
        self.assertEqual(budget.peak(OffloadStrategy.ASYM, 8), 28)
        self.assertEqual(budget.peak(OffloadStrategy.SEQ, 2), 16)

    def test_decode_advisory(self) -> None:
        strategy = OffloadStrategy.TEXT
        budget = self.check(strategy, 64)
        vae = vram.VaeEstimate(1024, 1024, 26, 10)
        # TEXT 权重 38，含整图 64，安全余量 4。即使解码估算超限也只警告。
        for available, status in ((68, "可尝试"), (67, "余量偏低"), (64, "余量偏低"), (63, "OOM")):
            with self.subTest(available=available), self.assertLogs("vram", "INFO") as logs:
                budget.report(strategy, vae, False, available)
                row = next(x for x in logs.output if "TEXT " in x and "权重下限" in x)
                self.assertIn(status, row)
                warnings = [x for x in logs.output if x.startswith("WARNING")]
                self.assertEqual(len(warnings), int(available < 64))
                if warnings:
                    self.assertIn("--vae-tiling", warnings[0])
                    self.assertIn("--offload asym", warnings[0])
        with self.assertNoLogs("vram", "WARNING"):
            budget.report(strategy, vae, True, 63)
        with self.assertLogs("vram", "WARNING") as logs:
            budget.report(strategy, vae, True, 47)
            budget.report(strategy, vae, False, 47)  # 开启分片仍超出预算。
            budget.report(strategy, vram.VaeEstimate(512, 512, 10, 10), False, 47)
        self.assertNotIn("--vae-tiling", "".join(logs.output))

    def test_reuse_resident_and_managed(self) -> None:
        budget = self.check(OffloadStrategy.NONE, 80)
        with patch.object(torch.cuda, "mem_get_info", return_value=(34, 128)) as mem:
            self.assertEqual(budget.available(OffloadStrategy.NONE), 80)
            mem.assert_not_called()
            self.assertEqual(budget.available(OffloadStrategy.NONE), 80)
            # 卸载后 meta 参数没有可统计的存储，CPU 权重也不能计入可用量。
            layer = nn.Linear(64, 64, device="meta")
            with patch.object(torch.Tensor, "data_ptr", side_effect=AssertionError):
                for strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
                    self.assertEqual(budget.available(strategy, layer, self.vae), 34)
