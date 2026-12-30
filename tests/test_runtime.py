"""配置入口、显式覆盖、管线复用与实际执行参数的归档。"""

import io
import sys
import tomllib
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import call, patch

from tests.engine import (
    BasePipeline,
    CompileMode,
    CompileScope,
    FP8GemmError,
    K2TPipeline,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    PipelineSession,
    RuntimeConfigError,
    RuntimeOptions,
    RuntimeOverrides,
    VaeDecodeOptions,
    ZitPipeline,
    load_config,
    main,
)
from tests.pipeline_case import PipelineCase

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(PipelineCase):
    def setUp(self) -> None:
        super().setUp()
        self.cfg.model_id = "local"
        self.enterContext(patch("main.setup_pipeline_logger"))
        self.enterContext(patch("main.lock_glibc_allocator"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_samples_and_legacy(self) -> None:
        for model in ModelType:
            cfg, ok = load_config(str(ROOT / f"{model}.toml"))
            self.assertTrue(ok)
            self.assertEqual(cfg.model_type, model)
            self.assertEqual(cfg.runtime, RuntimeOptions())
            data = cfg.to_toml_dict()
            del data["runtime"]
            self.assertEqual(PipelineConfig.from_toml_dict(data), cfg)
        # 直接检查合并后的样例中注释掉的可选段落。
        sample = (ROOT / "k2t.toml").read_text(encoding="utf-8")
        for gemm, layout in (("fp8", "aw64"), ("bf16", "a32")):
            text = sample.replace('\ngemm = "bf16"', f'\ngemm = "{gemm}"')
            text = text.replace('\nattention = "native"', '\nattention = "compact-gqa"')
            block = f'[model.k2t.{gemm}]\n# down_layout = "{layout}"'
            text = text.replace("# " + block, block.replace("# ", ""))
            cfg = PipelineConfig.from_toml_dict(tomllib.loads(text))
            self.assertEqual(cfg.fp8_gemm, gemm == "fp8")
            self.assertEqual(cfg.k2t.down_layout, layout)
            runtime = cfg.runtime.resolved(cfg.model_type, cfg.k2t)
            self.assertEqual(runtime.scope, CompileScope.BLOCK)

    def test_reject_missing_model_and_bad_file(self) -> None:
        path = self.cfg.outdir / "bad.toml"
        for content in (
            '[model]\nmodel_id = "model"', '[model]\nmodel_type = "zit"',
            '[model]\nmodel_type = "other"\nmodel_id = "model"', '[model',
        ):
            path.write_text(content, encoding="utf-8")
            with (
                self.subTest(content=content),
                patch.object(sys, "argv", ["main", "-c", str(path)]),
                self.assertLogs("config", "ERROR"),
                patch.object(BasePipeline, "create") as create,
                self.assertRaises(SystemExit) as exit_code,
            ):
                main()
            self.assertEqual(exit_code.exception.code, 1)
            create.assert_not_called()

    def test_runtime_schema(self) -> None:
        for value in (
            "none", {"tiling": True}, {"offload": "typo"}, {"compile": "none"},
            {"compile": {"scope": "static"}}, {"compile": {"mode": "float"}},
            {"compile": {"dynamic": True}}, {"vae": {"tiling": "false"}},
            {"vae": {"parallel": 1}}, {"vae": {"tile": False}},
        ):
            with self.subTest(value=value), self.assertRaises(RuntimeConfigError):
                RuntimeOptions.from_dict(value)

    def test_scope_guards(self) -> None:
        for model, mode, scope in (
            (ModelType.ZIT, CompileMode.DEFAULT, CompileScope.BLOCK),
            (ModelType.K2T, CompileMode.EXTREME, CompileScope.BLOCK),
            (ModelType.K2T, CompileMode.NONE, CompileScope.FULL),
            (ModelType.K2T, CompileMode.NONE, CompileScope.BLOCK),
        ):
            with (
                self.subTest(model=model, mode=mode, scope=scope),
                self.assertRaises(RuntimeConfigError),
            ):
                RuntimeOptions(mode=mode, scope=scope).resolved(model, self.cfg.k2t)
        with (
            patch("k2t.load_k2t_pipeline", side_effect=ValueError("原版")) as load,
            self.assertRaisesRegex(FP8GemmError, "block.*scaled-v2"),
        ):
            K2TPipeline().init_pipeline(
                "model", OffloadStrategy.ASYM, CompileMode.DEFAULT, compile_scope=CompileScope.BLOCK
            )
        load.assert_called_once_with("model", scaled_only=True)

    def test_cli_overrides_and_replay(self) -> None:
        self.cfg.model_type = ModelType.K2T
        self.cfg.runtime = RuntimeOptions(
            scope=CompileScope.BLOCK, vae=VaeDecodeOptions(parallel=False, tiling=True)
        )
        path = self.cfg.dump_toml()
        for args, mode, scope, vae in (
            ([], "default", "block", VaeDecodeOptions(False, True)),
            (["--compile", "none"], "none", None, VaeDecodeOptions(False, True)),
            (["--compile", "extreme"], "extreme", "full", VaeDecodeOptions(False, True)),
            (["--compile-scope", "full", "--no-vae-tiling", "--vae-parallel"],
             "default", "full", VaeDecodeOptions()),
        ):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["main", "-c", str(path), *args]),
                patch.object(PipelineSession, "run") as run,
            ):
                main()
                runtime = run.call_args.args[0].runtime
                self.assertEqual(runtime.vae, vae)
                self.assertEqual(runtime.mode, mode)
                self.assertEqual(runtime.to_dict()["compile"].get("scope"), scope)

    def test_unselected_and_reset(self) -> None:
        other = replace(self.cfg, model_type=ModelType.K2T, precompute_text=True)
        other.k2t = replace(other.k2t, attention="compact-gqa")
        other.runtime = RuntimeOptions(vae=VaeDecodeOptions(tiling=True))
        commands = [
            "r", "i", "e", "", "", "full", "", "", "a", "bad", "r", "b", "reset", "r", "q"
        ]
        with (
            patch.object(sys, "argv", ["main", "--no-vae-tiling"]),
            patch("builtins.input", side_effect=commands),
            patch("main.load_config", side_effect=[
                (self.cfg, True), (other, False), (self.cfg, True), (other, True), (other, True)
            ]) as load,
            patch.object(PipelineSession, "run") as run,
        ):
            main()
        self.assertEqual(load.call_args_list, [call(p) for p in ("a", "bad", "a", "b", "b")])
        jobs = [c.args[0] for c in run.call_args_list]
        self.assertEqual([j.model_type for j in jobs], ["zit", "zit", "k2t", "k2t"])
        self.assertEqual([j.runtime.scope for j in jobs], ["full", "full", "full", "block"])
        self.assertEqual([j.runtime.vae.tiling for j in jobs], [False, False, False, True])
        self.assertEqual(other.runtime.scope, CompileScope.AUTO)

    def test_sparse_editor(self) -> None:
        from config import prompt_runtime_env

        overrides = RuntimeOverrides(mode=CompileMode.DEFAULT, tiling=True)
        with patch("builtins.input", side_effect=["", "", "", "-", "", "n", ""]):
            changed = prompt_runtime_env(self.cfg, overrides)
        self.assertEqual(changed, RuntimeOverrides(tiling=True, parallel=False))

    def test_cache_uses_effective_scope(self) -> None:
        cfg = replace(self.cfg, model_type=ModelType.K2T, precompute_text=True)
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

    def test_early_and_interrupted_archive(self) -> None:
        engine = ZitPipeline()
        self.addCleanup(engine.close)
        path = self.cfg.outdir / "zit.toml"
        self.cfg.runtime = RuntimeOptions(vae=VaeDecodeOptions(tiling=True))
        expected = {
            "offload": "text", "compile": {"mode": "default", "scope": "full"},
            "vae": {"parallel": False, "tiling": True},
        }

        def interrupt(job: PipelineConfig, options: VaeDecodeOptions) -> None:
            self.assertEqual(options, VaeDecodeOptions(False, True))
            self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8"))["runtime"], expected)
            job.format_filename(73, "a")
            raise KeyboardInterrupt

        with (
            patch.object(engine, "_load_pipeline") as load,
            patch.object(engine, "_run", interrupt),
        ):
            engine.init_pipeline("~/model", OffloadStrategy.TEXT, CompileMode.DEFAULT)
            load.assert_called_once_with(str(Path.home() / "model"))
            with self.assertRaises(KeyboardInterrupt):
                engine.dispatch_pipeline(self.cfg)
        saved, ok = load_config(str(path))
        self.assertTrue(ok)
        self.assertEqual(saved.runtime.to_dict(), expected)
        self.assertEqual(saved.seeds, [73])
        self.assertEqual(self.cfg.runtime.offload, OffloadStrategy.ASYM)
        self.assertTrue(self.cfg.runtime.vae.parallel)
