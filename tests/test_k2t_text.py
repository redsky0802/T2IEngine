"""对照官方逐步融合与预计算。使用真实的微型 DiT、采样器和 PEFT。"""

import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from models import pack_k2t
from models.k2t_fp8 import enable_fp8_gemm
from tests.engine import (
    CompileMode,
    K2TPipeline,
    LoraSpec,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    set_lora_weights,
)
from tests.tiny_models import tiny_k2t


class K2TTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(42)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.base = self.root / "base"
        self.scaled = self.root / "scaled"
        tiny_k2t(self.base, kv_heads=2)
        pack_k2t.pack(self.base, self.scaled, None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram", new=lambda *args: None))
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.enterContext(patch("pipeline._resident", new=lambda *args, **kwargs: nullcontext()))
        self.enterContext(patch("k2t._resident", new=lambda *args, **kwargs: nullcontext()))
        self.engine = K2TPipeline()
        self.addCleanup(self.engine.close)
        self.cfg = PipelineConfig(
            model_type=ModelType.K2T, width=64, height=64, steps=8, precompute_text=True
        )
        # 模拟中间有 PAD 且末尾仍有有效文本。两条提示词同形状、同 mask，值不同。
        mask = torch.tensor([[True, True, False, False, True, True]])
        self.prompts = [
            (key, (torch.randn(1, 6, 12, 16, dtype=torch.bfloat16), mask)) for key in ("a", "b")
        ]

    def samples(self, prepared: bool) -> list[torch.Tensor]:
        prompts = self.prompts.copy()
        cfg = replace(self.cfg, precompute_text=prepared)
        with self.engine._prepare_sampling(cfg, prompts):
            if prepared:
                for (_, (features, mask)), (_, (_, source)) in zip(
                    prompts, self.prompts, strict=True
                ):
                    self.assertIs(source, mask)
                    self.assertEqual(features.shape, (1, 6, 1, 16))
                    self.assertFalse(features.requires_grad)
                    self.assertEqual(features.device.type, "cpu")
            return [z for _, _, z in self.engine._run_sampling(cfg, prompts, True)]

    def test_repeat_and_mask(self) -> None:
        self.cfg.count, self.cfg.seeds = 2, [42, 43]
        cases = [(self.base, False), (self.scaled, False)]
        if hasattr(torch.nn.functional, "scaled_mm"):
            cases.append((self.scaled, True))
        for folder, fp8 in cases:
            with self.subTest(folder=folder, fp8=fp8):
                self.engine.init_pipeline(str(folder), OffloadStrategy.ASYM, CompileMode.NONE)
                self.engine.pipe.set_progress_bar_config(disable=True)
                dit = self.engine.pipe.transformer
                if fp8:
                    enable_fp8_gemm(dit)
                fusion, proj = dit.text_fusion, dit.txt_in
                with (
                    patch.object(fusion, "forward", wraps=fusion.forward) as f,
                    patch.object(proj, "forward", wraps=proj.forward) as p,
                ):
                    reference = self.samples(False)
                    self.assertEqual((f.call_count, p.call_count), (34, 34))
                    f.reset_mock()
                    p.reset_mock()
                    got = self.samples(True)
                    self.assertEqual((f.call_count, p.call_count), (2, 2))
                self.assertIs(dit.text_fusion, fusion)
                self.assertIs(dit.txt_in, proj)
                self.assertFalse(torch.equal(reference[0], reference[1]))
                self.assertEqual(len(got), 4)
                for a, b in zip(reference, got, strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_dispatch_resets_text(self) -> None:
        self.engine.init_pipeline(str(self.scaled), OffloadStrategy.TEXT, CompileMode.NONE)
        self.engine.pipe.set_progress_bar_config(disable=True)
        dit = self.engine.pipe.transformer
        fusion, proj = dit.text_fusion, dit.txt_in
        cfg = replace(self.cfg, outdir=self.root, prompts={"a": "a"}, seeds=[42])
        with patch.object(self.engine, "_encode_prompt", return_value=self.prompts[0][1]):
            with (
                patch.object(self.engine, "_run_sampling", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.engine.dispatch_pipeline(cfg)
            self.assertIs(dit.text_fusion, fusion)
            self.assertIs(dit.txt_in, proj)
            for mode in (True, False):
                self.engine.dispatch_pipeline(replace(cfg, precompute_text=mode, prefix=str(mode)))
            self.assertEqual(
                (self.root / "True-42-a.png").read_bytes(),
                (self.root / "False-42-a.png").read_bytes(),
            )

    def test_projector_update(self) -> None:
        from torch._dynamo.testing import CompileCounter

        path = self.root / "delta.safetensors"
        save_file({"diffusion_model.txtfusion.projector.diff": torch.randn(1, 12)}, path)
        spec = LoraSpec(str(path), 0.0)
        self.engine.init_pipeline(str(self.scaled), OffloadStrategy.TEXT, CompileMode.NONE, (spec,))
        pipe = self.engine.pipe
        pipe.set_progress_bar_config(disable=True)
        dit = pipe.transformer
        self.cfg.seeds = [42]
        a = self.samples(False)
        changed = replace(spec, weight=0.75)
        set_lora_weights(pipe, (changed,))
        b = self.samples(False)
        self.assertFalse(torch.equal(a[0], b[0]))
        counter = CompileCounter()
        dit.compile(backend=counter, fullgraph=True, dynamic=True)
        for adapter, expected in ((spec, a), (changed, b), (spec, a)):
            set_lora_weights(pipe, (adapter,))
            for ref, got in zip(expected, self.samples(True), strict=True):
                self.assertTrue(torch.equal(ref, got))
            self.assertEqual(counter.frame_count, 1)
