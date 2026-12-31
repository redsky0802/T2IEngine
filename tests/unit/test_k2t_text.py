"""对照官方逐步融合与预计算。使用真实的微型 DiT、采样器和 PEFT。"""

import gc
import os
import unittest
import weakref
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from diffusers.models.transformers.transformer_krea2 import Krea2Attention
from safetensors.torch import save_file

from models import pack_k2t
from models.k2t_attention import _CompactGQA, compact_prompt
from models.k2t_fp8 import enable_fp8_gemm
from tests.engine import (
    CompiledLoraScales,
    CompileMode,
    CompileScope,
    K2TPipeline,
    LoraSpec,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    load_config,
    set_lora_weights,
)
from tests.tiny_models import disable_progress, tiny_k2t


class CompactTests(unittest.TestCase):
    @torch.no_grad()
    def test_grouped_heads(self) -> None:
        layer = Krea2Attention(32, 4, 2).eval()
        x = torch.randn(1, 12, 32)
        mask = torch.ones(1, 1, 1, 12, dtype=torch.bool)
        expected = layer(x, mask)
        with patch.object(
            torch.nn.functional, "scaled_dot_product_attention",
            wraps=torch.nn.functional.scaled_dot_product_attention,
        ) as sdpa:
            actual = _CompactGQA()(layer, x, mask)
        sdpa.assert_called_once()
        self.assertEqual(sdpa.call_args.kwargs, {"enable_gqa": True})
        self.assertEqual([arg.shape[1] for arg in sdpa.call_args.args], [4, 2, 2])
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            _CompactGQA()(layer, x, mask.expand(1, 1, 12, 12))

    def test_compact_rows(self) -> None:
        x = torch.arange(6).view(1, 6, 1, 1)
        mask = torch.tensor([[True, True, False, False, True, True]])
        rows, valid = compact_prompt(x, mask)
        self.assertEqual(rows.flatten().tolist(), [0, 1, 4, 5])
        self.assertTrue(valid.all())
        for bad in (mask.float(), mask[:, :-1], mask.expand(2, 6), mask & False):
            with self.assertRaises(ValueError):
                compact_prompt(x, bad)


class K2TTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(42)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.base = self.root / "base"
        self.scaled = self.root / "scaled"
        tiny_k2t(self.base, kv_heads=2)
        pack_k2t.pack(self.base, self.scaled, None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram", new=lambda *args, **kwargs: None))
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.enterContext(patch("pipeline._resident", new=lambda *args, **kwargs: nullcontext()))
        self.enterContext(patch("k2t._resident", new=lambda *args, **kwargs: nullcontext()))
        self.engine = K2TPipeline()
        self.addCleanup(self.engine.close)
        self.cfg = PipelineConfig(
            model_type=ModelType.K2T, model_id=str(self.scaled), prefix="k2t",
            width=64, height=64, steps=8, precompute_text=True,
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

    @unittest.skipUnless(hasattr(torch.nn.functional, "scaled_mm"), "需要 F.scaled_mm")
    def test_compact_sampling_and_interrupt(self) -> None:
        with patch("models.k2t_fp8.check_fp8_gemm"):
            self._check_compact_sampling(fp8_gemm=True)

    def test_bf16_compact_sampling_and_interrupt(self) -> None:
        with self.assertRaisesRegex(ValueError, "compact-gqa.*scaled-v2"):
            self.engine.init_pipeline(
                str(self.base), OffloadStrategy.ASYM, CompileMode.NONE,
                precompute_text=True, k2t=replace(self.cfg.k2t, attention="compact-gqa"),
            )
        with (
            patch("models.k2t_fp8.check_fp8_gemm") as check,
            patch("models.k2t_fp8.enable_fp8_gemm") as enable,
        ):
            self._check_compact_sampling(fp8_gemm=False)
        check.assert_not_called()
        enable.assert_not_called()

    def _check_compact_sampling(self, *, fp8_gemm: bool) -> None:
        cfg = replace(
            self.cfg, fp8_gemm=fp8_gemm, k2t=replace(self.cfg.k2t, attention="compact-gqa"), steps=2
        )
        self.engine.init_pipeline(
            str(self.scaled), OffloadStrategy.ASYM, CompileMode.NONE,
            fp8_gemm=cfg.fp8_gemm, precompute_text=cfg.precompute_text, k2t=cfg.k2t,
        )
        dit = self.engine.pipe.transformer
        attn = dit.transformer_blocks[0].attn
        original = (attn.get_processor(), dit.text_fusion, dit.txt_in)
        prompts = self.prompts.copy()
        prompts[1] = "b", (prompts[1][1][0], torch.ones(1, 6, dtype=torch.bool))
        with self.assertRaises(KeyboardInterrupt), self.engine._prepare_sampling(cfg, prompts):
            self.assertIsNot(attn.get_processor(), original[0])
            self.assertEqual([p[0].shape[1] for _, p in prompts], [4, 6])
            for _, (_, mask) in prompts:
                self.assertTrue(mask.all())
            with patch.object(
                torch.nn.functional, "scaled_dot_product_attention",
                wraps=torch.nn.functional.scaled_dot_product_attention,
            ) as sdpa:
                result = self.engine._run_sampling(cfg, prompts, True)
            self.assertEqual(len(result), 2)
            self.assertEqual(sdpa.call_count, 6)
            for call in sdpa.call_args_list:
                self.assertTrue(call.kwargs["enable_gqa"])
                self.assertIsNone(call.kwargs.get("attn_mask"))
            raise KeyboardInterrupt
        self.assertEqual((attn.get_processor(), dit.text_fusion, dit.txt_in), original)
        with self.assertRaisesRegex(ValueError, "compact-gqa"):
            self.engine.dispatch_pipeline(replace(cfg, precompute_text=False))

    def test_repeat_and_mask(self) -> None:
        self.cfg.count, self.cfg.seeds = 2, [42, 43]
        cases = [(self.base, False), (self.scaled, False)]
        if hasattr(torch.nn.functional, "scaled_mm"):
            cases.append((self.scaled, True))
        for folder, fp8 in cases:
            with self.subTest(folder=folder, fp8=fp8):
                self.engine.init_pipeline(str(folder), OffloadStrategy.ASYM, CompileMode.NONE)
                disable_progress(self.engine.pipe)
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
        disable_progress(self.engine.pipe)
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
                saved, ok = load_config(str(self.root / f"{mode}.toml"))
                self.assertTrue(ok)
                self.assertEqual((saved.model_id, saved.precompute_text), (str(self.scaled), mode))
            self.assertEqual(
                (self.root / "True-42-a.png").read_bytes(),
                (self.root / "False-42-a.png").read_bytes(),
            )

    def test_compact_compiles_only_transformer_blocks(self) -> None:
        kernels = replace(self.cfg.k2t, attention="compact-gqa")
        with patch.object(torch.nn.Module, "compile", autospec=True) as compile_module:
            self.engine.init_pipeline(
                str(self.scaled), OffloadStrategy.ASYM, CompileMode.DEFAULT,
                precompute_text=True, k2t=kernels,
            )
        blocks = list(self.engine.pipe.transformer.transformer_blocks)
        self.assertTrue(blocks)
        self.assertEqual([c.args[0] for c in compile_module.call_args_list], blocks)

    @torch.no_grad()
    def test_compact_text_math(self) -> None:
        for scope in (CompileScope.FULL, CompileScope.BLOCK):
            with self.subTest(scope=scope):
                self._check_compact_text_math(scope)

    def _check_compact_text_math(self, scope: CompileScope) -> None:
        kernels = replace(self.cfg.k2t, attention="compact-gqa")
        cfg = replace(self.cfg, k2t=kernels)
        with patch.object(torch.nn.Module, "compile"):
            self.engine.init_pipeline(
                str(self.scaled), OffloadStrategy.ASYM, CompileMode.DEFAULT,
                precompute_text=True, k2t=kernels, compile_scope=scope,
            )
        dit = self.engine.pipe.transformer
        fusion, projection = dit.text_fusion, dit.txt_in
        layers = [b.attn for b in (*fusion.layerwise_blocks, *fusion.refiner_blocks)]
        original = [a.get_processor() for a in layers]
        joint = dit.transformer_blocks[0].attn
        processor = joint.get_processor()
        embeds, mask = self.prompts[0][1]
        sdpa = torch.nn.functional.scaled_dot_product_attention

        # 独立参照沿用 Diffusers 的处理器，只在 SDPA 边界转换精度。
        def reference(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                return sdpa(query.float(), key.float(), value.float(), **kwargs).to(query.dtype)

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", new=reference):
            expected = projection(fusion(embeds, attention_mask=mask[:, None, None, :]))

        prompts = self.prompts[:1]
        with (
            patch.object(torch, "compile") as compile_text,
            patch.object(torch.nn.functional, "scaled_dot_product_attention", wraps=sdpa) as ops,
            patch("models.k2t_attention.sdpa_kernel", wraps=torch.nn.attention.sdpa_kernel) as kernel,
            self.engine._prepare_sampling(cfg, prompts),
        ):
            compile_text.assert_not_called()
            self.assertIsNone(self.engine._compiled_text)
            self.assertEqual([a.get_processor() for a in layers], original)
            self.assertIsNot(joint.get_processor(), processor)
            actual, valid = prompts[0][1]
            self.assertTrue(valid.all())
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual.squeeze(2), expected[:, mask[0]]))
            self.assertEqual(ops.call_count, len(layers))
            self.assertEqual(kernel.call_count, len(layers))
            for i, op in enumerate(ops.call_args_list):
                self.assertEqual(kernel.call_args_list[i].args, (torch.nn.attention.SDPBackend.MATH,))
                self.assertEqual([x.dtype for x in op.args], [torch.float32] * 3)
                if i < len(fusion.layerwise_blocks):
                    self.assertIsNone(op.kwargs["attn_mask"])
                else:
                    self.assertTrue(torch.equal(op.kwargs["attn_mask"], mask[:, None, None, :]))
        self.assertIs(joint.get_processor(), processor)

        with (
            patch.object(projection, "forward", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
            self.engine._prepare_sampling(cfg, self.prompts.copy()),
        ):
            self.fail("投影中断后不应进入采样")
        self.assertEqual([a.get_processor() for a in layers], original)
        self.assertIs(joint.get_processor(), processor)
        self.assertIs(dit.text_fusion, fusion)
        self.assertIs(dit.txt_in, projection)

    def test_text_compile_lifetime(self) -> None:
        for mode in CompileMode:
            with (
                self.subTest(mode=mode),
                patch.object(torch.nn.Module, "compile") as trunk,
                patch.object(torch, "compile", side_effect=lambda fn, **kw: fn) as text,
            ):
                self.engine.init_pipeline(str(self.scaled), OffloadStrategy.ASYM, mode)
                off = replace(self.cfg, precompute_text=False)
                with self.engine._prepare_sampling(off, self.prompts.copy()):
                    text.assert_not_called()
                for _ in range(2):
                    with self.engine._prepare_sampling(self.cfg, self.prompts.copy()):
                        pass
                if mode == CompileMode.NONE:
                    text.assert_not_called()
                    trunk.assert_not_called()
                elif mode == CompileMode.DEFAULT:
                    trunk.assert_called_once_with(mode="default", fullgraph=False, dynamic=False)
                    text.assert_called_once()
                    self.assertEqual(
                        text.call_args.kwargs, {"mode": "default", "fullgraph": False, "dynamic": True}
                    )
                else:
                    trunk.assert_called_once_with(mode="reduce-overhead", fullgraph=False)
                    text.assert_called_once()
                    self.assertEqual(text.call_args.kwargs, trunk.call_args.kwargs)
                self.engine.close()
                self.assertIsNone(self.engine._compiled_text)

    @unittest.skipUnless(os.getenv("T2I_TEST_INDUCTOR") == "1", "需显式启用 CPU Inductor")
    def test_inductor_precompute(self) -> None:
        # CompileCounter 只验证图捕获。真实 Inductor 才能覆盖 BF16 融合后的舍入差异。
        self.engine.init_pipeline(str(self.scaled), OffloadStrategy.ASYM, CompileMode.DEFAULT)
        disable_progress(self.engine.pipe)
        refs = [weakref.ref(p) for p in self.engine.pipe.transformer.parameters()]
        self.cfg.seeds = [42]
        with torch._dynamo.config.patch(specialize_float=True):
            expected = self.samples(False)
            for enabled in (True, True, False):
                for ref, got in zip(expected, self.samples(enabled), strict=True):
                    self.assertTrue(torch.equal(ref.view(torch.uint8), got.view(torch.uint8)))
        self.engine.close()
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    @unittest.skipUnless(os.getenv("T2I_TEST_INDUCTOR") == "1", "需显式启用 CPU Inductor")
    def test_inductor_compile_scopes(self) -> None:
        prompts = self.prompts.copy()
        prompts[1] = "b", (prompts[1][1][0], torch.ones(1, 6, dtype=torch.bool))
        compact_text = None
        for attention, scope in (
            ("native", CompileScope.BLOCK),
            ("compact-gqa", CompileScope.BLOCK),
            ("compact-gqa", CompileScope.FULL),
        ):
            with self.subTest(attention=attention, scope=scope):
                cfg = replace(
                    self.cfg, k2t=replace(self.cfg.k2t, attention=attention), steps=2, seeds=[42]
                )
                self.engine.init_pipeline(
                    str(self.scaled), OffloadStrategy.ASYM, CompileMode.DEFAULT,
                    precompute_text=True, k2t=cfg.k2t, compile_scope=scope,
                )
                disable_progress(self.engine.pipe)
                results = []
                for _ in range(2):
                    batch = prompts.copy()
                    with (
                        torch._dynamo.config.patch(specialize_float=True),
                        self.engine._prepare_sampling(cfg, batch),
                    ):
                        lengths = [m.shape[1] for _, (_, m) in batch]
                        if attention == "native":
                            self.assertEqual(lengths, [6, 6])
                            self.assertIsNotNone(self.engine._compiled_text)
                        else:
                            self.assertEqual(lengths, [4, 6])
                            self.assertIsNone(self.engine._compiled_text)
                            text = batch[0][1][0]
                            if compact_text is not None:
                                self.assertTrue(torch.equal(text, compact_text))
                            compact_text = text
                        results.append([z for _, _, z in self.engine._run_sampling(cfg, batch, True)])
                self.assertEqual(len(results[0]), 2)
                for a, b in zip(*results, strict=True):
                    self.assertTrue(torch.isfinite(a).all())
                    self.assertTrue(torch.equal(a, b))

    @unittest.skipUnless(os.getenv("T2I_TEST_INDUCTOR") == "1", "需显式启用 CPU Inductor")
    def test_inductor_zero_loras(self) -> None:
        from tests.acceptance.fixtures import synthetic

        self.cfg.seeds = [42]
        self.cfg.steps = 2
        a, b, c = synthetic(self.cfg, self.root / "loras")
        q, projector = replace(b, weight=0.0), replace(c, weight=0.0)

        def sample(*extras: LoraSpec) -> list[torch.Tensor]:
            self.engine.init_pipeline(
                str(self.scaled), OffloadStrategy.TEXT, CompileMode.DEFAULT, (a, *extras)
            )
            disable_progress(self.engine.pipe)
            self.assertEqual(self.engine.pipe.get_list_adapters(), {"transformer": ["lora_0"]})
            return self.samples(True)

        with (
            patch(
                "pipeline.CompiledLoraScales",
                new=lambda dit, specs, **kw: CompiledLoraScales(dit, specs, device="cpu"),
            ),
            torch._dynamo.config.patch(specialize_float=True),
        ):
            expected = sample()
            for extras in ((q,), (projector,), (q, projector)):
                for ref, got in zip(expected, sample(*extras), strict=True):
                    self.assertTrue(torch.equal(ref.view(torch.uint8), got.view(torch.uint8)))

    def test_projector_update(self) -> None:
        from torch._dynamo.testing import CompileCounter

        path = self.root / "delta.safetensors"
        save_file({"diffusion_model.txtfusion.projector.diff": torch.randn(1, 12)}, path)
        # 底层固定图调权仍覆盖 0 → 非零 → 0，先用非零权重挂载。
        changed = LoraSpec(str(path), 0.75)
        spec = replace(changed, weight=0.0)
        self.engine.init_pipeline(str(self.scaled), OffloadStrategy.TEXT, CompileMode.NONE, (changed,))
        pipe = self.engine.pipe
        disable_progress(pipe)
        self.cfg.seeds = [42]
        set_lora_weights(pipe, (spec,))
        a = self.samples(False)
        set_lora_weights(pipe, (changed,))
        b = self.samples(False)
        self.assertFalse(torch.equal(a[0], b[0]))
        counter = CompileCounter()
        with (
            patch.object(torch, "compile", new=partial(torch.compile, backend=counter)),
            patch(
                "pipeline.CompiledLoraScales",
                new=lambda dit, specs, **kw: CompiledLoraScales(dit, specs, device="cpu"),
            ),
            torch._dynamo.config.patch(specialize_float=True),
        ):
            self.engine.init_pipeline(
                str(self.scaled), OffloadStrategy.TEXT, CompileMode.DEFAULT, (changed,)
            )
            disable_progress(self.engine.pipe)
            for adapter, expected in ((spec, a), (changed, b), (spec, a)):
                set_lora_weights(self.engine.pipe, (adapter,), self.engine._lora_scales)
                for ref, got in zip(expected, self.samples(True), strict=True):
                    self.assertTrue(torch.equal(ref, got))
                self.assertEqual(counter.frame_count, 2)  # 文本和主干各一张图
