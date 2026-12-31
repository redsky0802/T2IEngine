"""管线初始化时的编译范围、形状策略与失败清理。"""

from dataclasses import replace
from unittest.mock import MagicMock, call, patch

import torch

from tests.engine import (
    CompileMode,
    CompileScope,
    K2TPipeline,
    OffloadStrategy,
    ZitPipeline,
)
from tests.pipeline_case import PipelineCase


class CompileTests(PipelineCase):
    def test_compile_in_place_after_device_setup(self) -> None:
        setup = {
            OffloadStrategy.NONE: call.to("cuda"),
            OffloadStrategy.MODULE: call.enable_model_cpu_offload(),
            OffloadStrategy.SEQ: call.enable_sequential_cpu_offload(),
            OffloadStrategy.TEXT: call.to("cpu"),
            OffloadStrategy.ASYM: call.to("cpu"),
        }
        compilation = {
            CompileMode.NONE: (),
            CompileMode.DEFAULT: (
                call.transformer.compile(mode="default", fullgraph=False, dynamic=True),
            ),
            CompileMode.EXTREME: (
                call.transformer.compile(mode="reduce-overhead", fullgraph=False),
            ),
        }
        for strategy in OffloadStrategy:
            for mode in CompileMode:
                with self.subTest(strategy=strategy, mode=mode):
                    engine, pipe = ZitPipeline(), MagicMock()
                    transformer = pipe.transformer
                    with (
                        patch.object(engine, "_load_pipeline", return_value=pipe),
                        patch.object(torch, "compile") as wrap,
                    ):
                        engine.init_pipeline("local", strategy, mode)
                    wrap.assert_not_called()
                    self.assertIs(pipe.transformer, transformer)
                    self.assertEqual(pipe.method_calls, [setup[strategy], *compilation[mode]])
                    engine.close()

    def test_k2t_default_compile_shapes(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        for fp8, layout in ((False, "a32"), (True, "aw64")):
            for attention, scope, block in (
                ("native", CompileScope.AUTO, False),
                ("native", CompileScope.BLOCK, True),
                ("compact-gqa", CompileScope.AUTO, True),
                ("compact-gqa", CompileScope.FULL, False),
            ):
                kernels = replace(self.cfg.k2t, attention=attention, down_layout=layout)
                reduction = {
                    "test_configs.force_filter_reduction_configs": True,
                    "dynamic_scale_rblock": False,
                }
                with (
                    self.subTest(fp8=fp8, attention=attention, scope=scope),
                    patch("torch._inductor.list_options", return_value=list(reduction)),
                    patch.object(engine, "_load_pipeline") as load,
                ):
                    engine.init_pipeline(
                        "local", OffloadStrategy.ASYM, CompileMode.DEFAULT,
                        compile_scope=scope, fp8_gemm=fp8, precompute_text=True, k2t=kernels,
                    )
                    dit = load.return_value.transformer
                    selected = dit.compile_repeated_blocks if block else dit.compile
                    unused = dit.compile if block else dit.compile_repeated_blocks
                    unused.assert_not_called()
                    if attention == "compact-gqa":
                        selected.assert_called_once_with(
                            fullgraph=False, dynamic=True, options=reduction
                        )
                    else:
                        selected.assert_called_once_with(
                            mode="default", fullgraph=False, dynamic=False
                        )

    def test_compact_missing_reduction_option(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        with (
            patch.object(engine, "_load_pipeline") as load,
            patch("torch._inductor.list_options", return_value=["dynamic_scale_rblock"]),
            self.assertLogs("k2t", level="WARNING") as logs,
        ):
            engine.init_pipeline(
                "local", OffloadStrategy.ASYM, CompileMode.DEFAULT, precompute_text=True,
                k2t=replace(self.cfg.k2t, attention="compact-gqa"),
            )
        self.assertIn("force_filter_reduction_configs", logs.output[0])
        load.return_value.transformer.compile_repeated_blocks.assert_called_once_with(
            mode="default", fullgraph=False, dynamic=True
        )

    def test_compact_nondefault_compile_modes(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        kernels = replace(self.cfg.k2t, attention="compact-gqa")
        for mode in (CompileMode.NONE, CompileMode.EXTREME):
            with self.subTest(mode=mode), patch.object(engine, "_load_pipeline") as load:
                engine.init_pipeline(
                    "local", OffloadStrategy.ASYM, mode, precompute_text=True, k2t=kernels
                )
                dit = load.return_value.transformer
                dit.compile_repeated_blocks.assert_not_called()
                if mode == CompileMode.NONE:
                    dit.compile.assert_not_called()
                else:
                    dit.compile.assert_called_once_with(mode="reduce-overhead", fullgraph=False)

    def test_compile_failure_removes_offload_hooks(self) -> None:
        for strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
            with self.subTest(strategy=strategy):
                engine, pipe = ZitPipeline(), MagicMock()
                pipe.transformer.compile.side_effect = RuntimeError("compile failed")
                with (
                    patch.object(engine, "_load_pipeline", return_value=pipe),
                    self.assertRaisesRegex(RuntimeError, "compile failed"),
                ):
                    engine.init_pipeline("local", strategy, CompileMode.DEFAULT)
                engine.close()
                pipe.remove_all_hooks.assert_called_once_with()
                with self.assertRaises(RuntimeError):
                    _ = engine.pipe
