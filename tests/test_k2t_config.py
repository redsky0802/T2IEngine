"""K2T 任务文件的内核选项、互斥条件和归档回读。"""

import tomllib
from dataclasses import replace
from itertools import product

from tests.engine import (
    CompileMode,
    FP8GemmError,
    K2TPipeline,
    OffloadStrategy,
    PipelineConfig,
    ZitPipeline,
)
from tests.pipeline_case import ConfigCase


class K2TConfigTests(ConfigCase):
    def setUp(self) -> None:
        super().setUp()
        self.model = {"model_type": "k2t", "model_id": self.cfg.model_id}

    def test_kernel_options_roundtrip(self) -> None:
        for gemm, layout in (("bf16", "a32"), ("fp8", "aw64")):
            for attention, down in product(("native", "compact-gqa"), ("native", layout)):
                with self.subTest(gemm=gemm, attention=attention, down=down):
                    compact = attention == "compact-gqa"
                    options: dict[str, object] = {
                        "gemm": gemm, "attention": attention, "precompute_text": compact
                    }
                    if down != "native":
                        options[gemm] = {"down_layout": down}
                    cfg = PipelineConfig.from_toml_dict({"model": {**self.model, "k2t": options}})
                    self.assertEqual(cfg.fp8_gemm, gemm == "fp8")
                    self.assertEqual(cfg.precompute_text, compact)
                    self.assertEqual((cfg.k2t.attention, cfg.k2t.down_layout), (attention, down))
                    cfg.outdir = self.cfg.outdir
                    path = cfg.dump_toml()
                    assert path is not None
                    saved = tomllib.loads(path.read_text(encoding="utf-8"))["model"]
                    # FP8 始终记录布局，默认 BF16 省略子表。
                    expected = dict(options)
                    if gemm == "fp8":
                        expected["fp8"] = {"down_layout": down}
                    self.assertEqual(saved, {**self.model, "k2t": expected})
                    self.assertEqual(self.read_archive(cfg), cfg)

    def test_kernel_defaults_and_validation(self) -> None:
        cfg = PipelineConfig.from_toml_dict({"model": self.model})
        self.assertFalse(cfg.fp8_gemm)
        self.assertFalse(cfg.precompute_text)
        self.assertEqual((cfg.k2t.attention, cfg.k2t.down_layout), ("native", "native"))
        self.assertNotIn("k2t", PipelineConfig().to_toml_dict()["model"])
        with self.assertRaisesRegex(TypeError, "precompute_text"):
            bad = {**self.model, "k2t": {"precompute_text": "true"}}
            PipelineConfig.from_toml_dict({"model": bad})
        invalid_options: tuple[dict[str, object], ...] = (
            {"gemm": "fp16"}, {"attention": "compact"}, {"attn": "native"},
            {"attention": "compact-gqa", "precompute_text": False},
            {"fp8": {}}, {"gemm": "fp8", "bf16": {}},
            {"bf16": {"down_layout": "aw64"}}, {"bf16": {"down": "a32"}}, {"bf16": "a32"},
            {"gemm": "fp8", "fp8": {"down_layout": "a32"}},
            {"gemm": "fp8", "fp8": {"down_layout": "w64"}},
            {"gemm": "fp8", "fp8": {"down": "aw64"}}, {"gemm": "fp8", "fp8": 64},
            {"down_layout": "a32"},
        )
        for invalid in invalid_options:
            with self.subTest(options=invalid), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": {**self.model, "k2t": invalid}})
        invalid_models: tuple[dict[str, object], ...] = (
            {**self.model, "model_type": "zit", "k2t": {}},
            {**self.model, "gemm": "bf16"},
            {**self.model, "k2t": {}, "fp8_gemm": True},
            {**self.model, "k2t": {}, "precompute_text": False},
        )
        for model in invalid_models:
            with self.subTest(model=model), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": model})

    def test_kernel_guards_before_loading(self) -> None:
        kernels = PipelineConfig().k2t
        a32 = replace(kernels, down_layout="a32")
        a32.validate(False, False, OffloadStrategy.SEQ)
        with self.assertRaisesRegex(FP8GemmError, "a32"):
            a32.validate(True, False)
        aw64 = replace(kernels, down_layout="aw64")
        args = ("unused", OffloadStrategy.ASYM, CompileMode.NONE)
        with self.assertRaisesRegex(FP8GemmError, "aw64"):
            K2TPipeline().init_pipeline(*args, k2t=aw64)
        with self.assertRaisesRegex(FP8GemmError, "seq"):
            K2TPipeline().init_pipeline(
                "unused", OffloadStrategy.SEQ, CompileMode.NONE, fp8_gemm=True, k2t=aw64
            )
        compact = replace(kernels, attention="compact-gqa")
        with self.assertRaisesRegex(ValueError, "K2T"):
            ZitPipeline().init_pipeline(*args, precompute_text=True, k2t=compact)
        for fp8 in (False, True):
            for strategy in (OffloadStrategy.SEQ, OffloadStrategy.MODULE):
                with (
                    self.subTest(fp8=fp8, strategy=strategy),
                    self.assertRaisesRegex(ValueError, "compact-gqa"),
                ):
                    K2TPipeline().init_pipeline(
                        "unused", strategy, CompileMode.NONE,
                        fp8_gemm=fp8, precompute_text=True, k2t=compact,
                    )
