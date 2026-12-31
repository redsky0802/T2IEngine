"""会话缓存键、逐次派发的选项和初始化失败后的恢复。"""

from dataclasses import replace
from unittest.mock import MagicMock, patch

from tests.engine import (
    BasePipeline,
    CompileMode,
    CompileScope,
    OffloadStrategy,
    PipelineSession,
    VaeDecodeOptions,
)
from tests.pipeline_case import ConfigCase


class SessionTests(ConfigCase):
    def test_session_reuse_change_and_failure(self) -> None:
        session = PipelineSession()
        first, failed, last = MagicMock(), MagicMock(), MagicMock()
        failed.init_pipeline.side_effect = MemoryError
        args = (OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
        with patch.object(BasePipeline, "create", side_effect=[first, failed, last]) as create:
            session.run(self.cfg, *args)
            self.cfg.width = 768
            session.run(self.cfg, *args)
            self.assertEqual(first.dispatch_pipeline.call_count, 2)
            first.close.assert_not_called()
            with self.assertRaises(MemoryError):
                session.run(replace(self.cfg, model_id="other"), *args)
            first.close.assert_called_once()
            failed.close.assert_called_once()
            session.run(self.cfg, *args)
            self.assertEqual(create.call_count, 3)
            last.dispatch_pipeline.assert_called_once()
            session.close()
            session.close()
            last.close.assert_called_once()

    def test_cache_uses_effective_scope(self) -> None:
        cfg = replace(self.k2t_config(), precompute_text=True)
        cfg.k2t = replace(cfg.k2t, attention="compact-gqa")
        session = PipelineSession()
        self.addCleanup(session.close)
        with patch.object(BasePipeline, "create") as create:
            session.run(cfg)
            pipe = create.return_value
            self.assertEqual(pipe.init_pipeline.call_args.kwargs["compile_scope"], "block")
            options = VaeDecodeOptions(parallel=False, tiling=True)
            session.run(cfg, compile_scope=CompileScope.BLOCK, vae_options=options)
            create.assert_called_once()
            self.assertEqual(pipe.dispatch_pipeline.call_args.args[1], options)
            session.run(cfg, compile_scope=CompileScope.FULL)
            self.assertEqual(create.call_count, 2)
            session.run(cfg, strategy=OffloadStrategy.TEXT, compile_scope=CompileScope.FULL)
            self.assertEqual(create.call_count, 3)

    def test_k2t_kernel_switch_and_return(self) -> None:
        # 固定编译档位，每组只改一个影响管线实例的选项。
        base = replace(self.k2t_config(), precompute_text=True)
        fp8 = replace(base, fp8_gemm=True)
        for option, source, target in (
            ("gemm", base, fp8),
            ("attention", fp8, replace(fp8, k2t=replace(fp8.k2t, attention="compact-gqa"))),
            ("aw64", fp8, replace(fp8, k2t=replace(fp8.k2t, down_layout="aw64"))),
            ("a32", base, replace(base, k2t=replace(base.k2t, down_layout="a32"))),
        ):
            first, second, last = MagicMock(), MagicMock(), MagicMock()
            session = PipelineSession()
            with (
                self.subTest(option=option),
                patch.object(BasePipeline, "create", side_effect=[first, second, last]) as create,
            ):
                session.run(source, compile_mode=CompileMode.NONE)
                session.run(target, compile_mode=CompileMode.NONE)
                first.close.assert_called_once()
                session.run(replace(target, width=768), compile_mode=CompileMode.NONE)
                self.assertEqual(second.dispatch_pipeline.call_count, 2)
                session.run(source, compile_mode=CompileMode.NONE)
                second.close.assert_called_once()
                self.assertEqual(create.call_count, 3)
                for pipe, expected in ((second, target), (last, source)):
                    opts = pipe.init_pipeline.call_args.kwargs
                    self.assertEqual(opts["fp8_gemm"], expected.fp8_gemm)
                    self.assertEqual(opts["k2t"], expected.k2t)
                last.dispatch_pipeline.assert_called_once()
                session.close()
                last.close.assert_called_once()
