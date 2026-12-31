"""当前任务样例、运行参数、CLI 和交互模式。"""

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
    load_config,
    lock_glibc_allocator,
    main,
    vram,
)
from tests.pipeline_case import ConfigCase

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(ConfigCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch("main.setup_pipeline_logger"))
        self.enterContext(patch("main.lock_glibc_allocator"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_sample_defaults(self) -> None:
        for model in ModelType:
            cfg, ok = load_config(str(ROOT / f"{model}.toml"))
            self.assertTrue(ok)
            self.assertEqual(cfg.model_type, model)
            self.assertEqual(cfg.runtime, RuntimeOptions())
            self.assertEqual(cfg.precompute_text, model == ModelType.K2T)
            self.assertFalse(cfg.fp8_gemm)
            self.assertEqual(cfg.k2t.attention, "native")
            self.assertEqual(cfg.runtime.resolved(model, cfg.k2t).scope, CompileScope.FULL)

    def test_sample_compact_options(self) -> None:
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

    def test_config_field_types(self) -> None:
        path = self.cfg.outdir / "bad-type.toml"
        for text in (
            'model = "zit"',
            'generation = 1\n[model]\nmodel_type = "zit"\nmodel_id = "local"',
            '[model]\nmodel_type = "zit"\nmodel_id = 123',
        ):
            with self.subTest(text=text):
                with self.assertRaises(TypeError):
                    PipelineConfig.from_toml_dict(tomllib.loads(text))
                path.write_text(text, encoding="utf-8")
                with self.assertLogs("config", "ERROR"):
                    _, ok = load_config(str(path))
                self.assertFalse(ok)

    def test_prompt_reuse_and_empty_input(self) -> None:
        with patch("builtins.input", return_value=""):
            self.assertTrue(self.cfg.prompt_generation_params())
            self.assertEqual(self.cfg.prompts, {"manual": "one"})
            self.cfg.prompts.clear()
            with self.assertLogs("config", "WARNING"):
                self.assertFalse(self.cfg.prompt_generation_params())

    def test_unavailable_glibc_allocator(self) -> None:
        with patch("utils.ctypes.CDLL", side_effect=OSError), self.assertLogs("utils", "DEBUG"):
            lock_glibc_allocator()
        with patch("utils.ctypes.CDLL", return_value=object()), self.assertLogs("utils", "DEBUG"):
            lock_glibc_allocator()

    def test_glibc_allocator_options(self) -> None:
        with patch("utils.ctypes.CDLL") as cdll, self.assertLogs("utils", "DEBUG") as logs:
            mallopt = cdll.return_value.mallopt
            mallopt.side_effect = [1, 0, 1]
            lock_glibc_allocator()
        self.assertEqual(mallopt.call_args_list, [call(-1, 131072), call(-3, 131072), call(-8, 2)])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("mallopt(-3, 131072)", logs.output[0])

    def test_runtime_schema(self) -> None:
        minimal = {"model": {"model_type": "zit", "model_id": "local"}}
        self.assertEqual(PipelineConfig.from_toml_dict(minimal).runtime, RuntimeOptions())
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
        self.cfg = self.k2t_config()
        self.cfg.runtime = RuntimeOptions(
            scope=CompileScope.BLOCK, vae=VaeDecodeOptions(parallel=False, tiling=True)
        )
        path = self.cfg.dump_toml()
        cases: tuple[tuple[list[str], str, str | None, VaeDecodeOptions], ...] = (
            ([], "default", "block", VaeDecodeOptions(False, True)),
            (["--compile", "none"], "none", None, VaeDecodeOptions(False, True)),
            (["--compile", "extreme"], "extreme", "full", VaeDecodeOptions(False, True)),
            (["--compile-scope", "full", "--no-vae-tiling", "--vae-parallel"],
             "default", "full", VaeDecodeOptions()),
        )
        for args, mode, scope, vae in cases:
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
        other = replace(self.k2t_config(), precompute_text=True)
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

    def test_editor_enum_choices(self) -> None:
        from config import prompt_runtime_env

        with patch("builtins.input", side_effect=[" TEXT ", "Default", "block", "", ""]):
            selected = prompt_runtime_env(None, RuntimeOverrides())
        # StrEnum 和同值字符串相等，需检查实际返回的枚举成员。
        self.assertIs(selected.offload, OffloadStrategy.TEXT)
        self.assertIs(selected.mode, CompileMode.DEFAULT)
        self.assertIs(selected.scope, CompileScope.BLOCK)
        with (
            patch("builtins.input", side_effect=["", "bad", "-", "", ""]),
            self.assertLogs("config", "WARNING"),
        ):
            changed = prompt_runtime_env(None, selected)
        self.assertIs(changed.offload, OffloadStrategy.TEXT)
        self.assertIs(changed.mode, CompileMode.DEFAULT)
        self.assertIsNone(changed.scope)

    def test_interactive_preflight_failure(self) -> None:
        overrides = RuntimeOverrides(mode=CompileMode.NONE)
        error = vram.VramPreflightError("显存不足")
        with (
            patch("builtins.input", side_effect=["a.toml", "b.toml", "q"]),
            patch("main.load_config", return_value=(self.cfg, True)),
            patch("main.init_config", return_value=(None, overrides)) as init,
            patch.object(PipelineSession, "run", side_effect=[error, None, error]) as run,
            self.assertLogs("main", "ERROR"),
        ):
            main()
            self.assertEqual(run.call_count, 2)
            init.return_value = ("a.toml", overrides)
            with self.assertRaises(SystemExit) as batch:
                main()
            self.assertEqual(batch.exception.code, 1)
