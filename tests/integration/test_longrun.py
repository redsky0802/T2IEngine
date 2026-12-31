"""用 CPU 小张量跑通长测入口。保留真实的会话切换、预算、尾批和归档。"""

import io
import json
import signal
import sys
from collections.abc import Callable
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from tests.acceptance.fixtures import task
from tests.acceptance.flows import recover
from tests.engine import (
    CompileMode,
    CompileScope,
    K2TPipeline,
    LatentItem,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    VaeDecodeOptions,
    ZitPipeline,
)
from tests.longrun import common, switch, vae
from tests.pipeline_case import ConfigCase, PipelineCase


class TemplateTests(ConfigCase):
    def test_sample_templates_and_overrides(self) -> None:
        root = Path(__file__).resolve().parents[2]
        parser = common.parser("test", rounds=1)
        for model in ModelType:
            with self.subTest(model=model):
                path = root / f"{model}.toml"
                default = common.template(path, model)
                self.assertEqual(default.precompute_text, model == ModelType.K2T)
                self.assertEqual(default.runtime.scope, CompileScope.FULL)
                args = parser.parse_args(["--compile-scope", "block"])
                cfg = common.template(path, model, args)
                scope = CompileScope.BLOCK if model == ModelType.K2T else CompileScope.FULL
                self.assertEqual(cfg.runtime.scope, scope)
                self.assertEqual(cfg.runtime.offload, OffloadStrategy.ASYM)
                args = parser.parse_args(["--compile", "none"])
                eager = common.template(path, model, args)
                self.assertEqual(eager.runtime.to_dict()["compile"], {"mode": "none"})

    def test_template_and_output(self) -> None:
        path = self.cfg.outdir / "custom.toml"
        path.write_text(
            """[model]
model_type = "k2t"
model_id = "test"
[model.k2t]
gemm = "fp8"
[generation]
seeds = [81]
steps = 6
prefix = "daily"
[prompts]
test = "a {red,blue} tram"
""",
            encoding="utf-8",
        )
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            common.template(path, ModelType.ZIT)
        source = common.template(path, ModelType.K2T)
        cfg = common.job(source, self.cfg.outdir / "run", 2)
        self.assertTrue(cfg.fp8_gemm)
        self.assertFalse(cfg.precompute_text)
        self.assertEqual(
            (cfg.prompts, cfg.steps, cfg.seeds), ({"sample": "a red tram"}, 6, [81, 82])
        )
        self.assertEqual(source.seeds, [81])
        self.assertEqual(path.read_bytes(), original)
        cfg.outdir.mkdir()
        cfg.dump_toml()
        with self.assertRaisesRegex(ValueError, "图片清单"):
            common.verify(cfg)
        for seed in cfg.seeds:
            Image.new("RGB", (64, 64)).save(cfg.outdir / f"k2t-{seed}-sample.png")
        with self.assertRaisesRegex(ValueError, "尺寸"):
            common.verify(cfg)
        cfg.width = cfg.height = 64
        with self.assertRaisesRegex(ValueError, "generation"):
            common.verify(cfg)


class LongRunTests(PipelineCase):
    def setUp(self) -> None:
        super().setUp()
        self.root = self.cfg.outdir
        self.enterContext(patch.object(common, "ROOT", self.root))
        for model in ("zit", "k2t"):
            (self.root / f"{model}.toml").write_text(
                f'[model]\nmodel_type = "{model}"\nmodel_id = "test"\n', encoding="utf-8"
            )
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(common, "start", return_value=self.root))
        self.enterContext(patch.object(torch.version, "hip", "7.17"))
        self.send = self.enterContext(patch.object(signal, "raise_signal", side_effect=KeyboardInterrupt))
        self.enterContext(patch.object(torch.cuda, "reset_peak_memory_stats"))
        self.enterContext(patch.object(torch.cuda, "memory_allocated", return_value=0))
        self.enterContext(patch.object(torch.cuda, "memory_reserved", return_value=0))
        stats = {
            "num_alloc_retries": 0,
            "num_ooms": 0,
            "allocated_bytes.all.peak": 0,
            "reserved_bytes.all.peak": 0,
        }
        self.enterContext(patch.object(torch.cuda, "memory_stats", return_value=stats))
        self.enterContext(
            patch.object(torch.cuda, "mem_get_info", return_value=(16 << 30, 16 << 30))
        )

    def events(self, event: str) -> list[dict[str, Any]]:
        path = self.root / "results.jsonl"
        rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
        return [row for row in rows if row["event"] == event]

    def vae_pipe(self) -> MagicMock:
        pipe = MagicMock()
        pipe.vae_scale_factor, pipe.patch_size = 8, 2
        pipe.vae.dtype = torch.bfloat16
        pipe.vae.use_slicing = False
        pipe.vae.enable_tiling.side_effect = lambda: setattr(pipe.vae, "use_tiling", True)
        pipe.vae.disable_tiling.side_effect = lambda: setattr(pipe.vae, "use_tiling", False)
        pipe.encode_prompt.return_value = (torch.ones(1), torch.ones(1))
        pipe._execution_device = "cpu"
        pipe.return_value = SimpleNamespace(images=torch.zeros(1, 1))

        def unpack(z: torch.Tensor, height: int, width: int) -> torch.Tensor:
            pipe.image_processor.postprocess.return_value = [
                Image.new("L", (width, height))
            ] * len(z)
            return z.reshape(len(z), 1, 1, 1, 1)

        def sample(**kwargs: object) -> object:
            pipe.scheduler.step()
            return pipe.return_value

        def decode(z: torch.Tensor, **kwargs: object) -> object:
            pipe.vae.decoder.mid_block(z)
            return pixels

        pipe.scheduler = SimpleNamespace(step=MagicMock())
        pipe.side_effect = sample
        pipe.vae.decoder.mid_block = torch.nn.Identity()
        pipe.vae.decode.side_effect = decode
        pipe._unpack_latents.side_effect = unpack
        pipe.vae.config.z_dim = 1
        pipe.vae.config.latents_mean = [0.0]
        pipe.vae.config.latents_std = [1.0]
        pixels = (torch.zeros(1, 1, 1, 1, 1),)
        pipe.vae.decode.return_value = pixels
        self.enterContext(patch("k2t.load_k2t_pipeline", return_value=pipe))
        return pipe

    def test_vae_matrix(self) -> None:
        self.vae_pipe()
        # V6 不走自动选批，也应记录自己的显存读数。
        readings = [16 << 30] * 5 + [10 << 30]
        with (
            patch.object(sys, "argv", ["vae", "--compile", "none"]),
            patch.object(torch.cuda, "mem_get_info", side_effect=[(n, 16 << 30) for n in readings]),
        ):
            self.assertEqual(vae.main(), 0)
        self.send.assert_not_called()
        self.assertEqual(self.events("decode")[-1]["usable_mib"], 9 * 1024)
        self.assertEqual(
            [r["batches"] for r in self.events("decode")],
            [[3, 1], [3, 3], [2, 1], [2, 2], [8], [1, 1, 1]],
        )

    def test_vae_budget_boundary(self) -> None:
        self.vae_pipe()
        # V1 的三张门槛恰为 12375 MiB。两轮间空闲量下降 1 MiB。
        readings = [((n + 1024) * common.MIB, 16 << 30) for n in (12375, 12374)]
        args = ["vae", "--cases", "V1", "--compile", "none", "--rounds", "2"]
        with (
            patch.object(sys, "argv", args),
            patch.object(torch.cuda, "mem_get_info", side_effect=readings * 2) as mem,
        ):
            self.assertEqual(vae.main(), 3)
            self.assertIs(torch.cuda.mem_get_info, mem)
            self.assertEqual(mem.call_count, 2)
        self.assertEqual(
            [(r["usable_mib"], r["batches"], r["status"]) for r in self.events("decode")],
            [(12375, [3, 1], "PASS"), (12374, [2, 2], "LIMITED")],
        )

    def test_interactive_recovery(self) -> None:
        pipe = self.vae_pipe()
        image = Image.new("RGB", (64, 64))
        image.putpixel((0, 0), (10, 50, 90))
        pipe.image_processor.postprocess.side_effect = lambda *a, **kw: [image]
        with (
            patch.object(K2TPipeline, "_prepare_sampling", return_value=nullcontext()),
            patch("main.setup_pipeline_logger"), patch("main.lock_glibc_allocator"),
        ):
            for phase in ("sample", "decode"):
                root = self.root / phase
                root.mkdir()
                cfg = task("k2t", root / "first", 64, 64, 2, "none")
                recover(root, cfg, phase, 0)
                rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
                self.assertEqual(rows[-1]["event"], "recovered")
                self.assertEqual(rows[-1]["phase"], phase)
                self.assertEqual(rows[-1]["command"], "r")
                self.assertTrue(rows[-1]["same_pixels"])
        self.assertEqual(self.send.call_count, 2)

    def test_interrupted_case(self) -> None:
        pipe = self.vae_pipe()
        (self.root / "k2t.toml").write_text(
            '[model]\nmodel_type = "k2t"\nmodel_id = "test"\n'
            '[model.k2t]\nprecompute_text = true\n',
            encoding="utf-8",
        )
        # 首次预热后中断采样。再次运行必须重新加载，且保留第一次归档。
        step = pipe.scheduler.step
        args = ["vae", "--cases", "V1", "--compile", "none", "--retry-interrupt"]
        with (
            patch.object(sys, "argv", args),
            patch.object(K2TPipeline, "_prepare_sampling", return_value=nullcontext()),
            patch("pipeline.check_vram") as check,
        ):
            self.assertEqual(vae.main(), 0)
        self.assertEqual(
            [c.kwargs["precompute_modules"] for c in check.call_args_list],
            [("text_fusion", "txt_in")] * 2,
        )
        self.assertEqual(pipe.transformer.set_attention_backend.call_count, 2)
        (event,) = self.events("interrupted")
        self.send.assert_called_once_with(signal.SIGINT)
        self.assertIs(pipe.scheduler.step, step)
        self.assertEqual(step.call_count, 7)
        self.assertEqual(self.events("inject")[0]["point"], "scheduler.step")
        self.assertEqual((event["case"], event["phase"]), ("001-V1", "sample"))
        self.assertEqual((event["samples_started"], event["attempts"]), (1, []))
        self.assertTrue(event["target_hit"])
        self.assertEqual(self.events("decode")[0]["case"], "001-V1-retry")
        self.assertTrue((self.root / "001-V1" / "k2t.toml").exists())

    def fail_decode(self, at: int, make_error: Callable[[], BaseException]) -> list[int]:
        """在指定批次注入一次异常，记录跨重试、重载的全部尝试。"""
        original = K2TPipeline._decode_batch
        attempts: list[int] = []

        def decode(
            engine: K2TPipeline, batch: list[LatentItem], cfg: PipelineConfig
        ) -> list[Image.Image]:
            attempts.append(len(batch))
            if len(attempts) == at:
                raise make_error()
            return original(engine, batch, cfg)

        self.enterContext(patch.object(K2TPipeline, "_decode_batch", new=decode))
        return attempts

    def test_interrupted_decode(self) -> None:
        pipe = self.vae_pipe()
        decode = pipe.vae.decode
        args = ["vae", "--cases", "V3", "--compile", "none", "--retry-interrupt"]
        with patch.object(sys, "argv", args):
            self.assertEqual(vae.main(), 0)
        self.assertIs(pipe.vae.decode, decode)
        self.assertEqual([len(c.args[0]) for c in decode.call_args_list], [2, 2, 1])
        pipe.vae.clear_cache.assert_called_once()
        self.assertEqual(pipe.transformer.set_attention_backend.call_count, 2)
        (event,) = self.events("interrupted")
        self.assertEqual((event["case"], event["phase"]), ("001-V3", "decode"))
        self.send.assert_called_once_with(signal.SIGINT)
        self.assertEqual(self.events("inject")[0]["point"], "vae.decoder.mid_block")
        self.assertEqual((event["attempts"], event["batches"]), ([2], []))
        self.assertTrue(event["target_hit"])
        self.assertEqual(self.events("summary")[0]["interrupt_missed"], [])
        (row,) = self.events("decode")
        self.assertEqual(
            (row["case"], row["attempts"], row["status"]), ("001-V3-retry", [2, 1], "PASS")
        )
        self.assertEqual(event["png"], [])
        self.assertEqual(event["source"], "auto")
        self.assertEqual(self.events("closed"), [{"event": "closed", "case": "001-V3"}])
        self.assertEqual(self.events("reloaded"), [{"event": "reloaded", "case": "001-V3"}])
        self.assertEqual(len(list((self.root / "001-V3-retry").glob("*.png"))), 3)

    def test_interrupt_budget_before_reload(self) -> None:
        self.vae_pipe()
        args = ["vae", "--cases", "V3", "--retry-interrupt", "--compile", "none"]
        # 第一次只能解码一张，重载后恢复两张。重跑正常仍需单独补测。
        readings = [(10 << 30, 16 << 30), (16 << 30, 16 << 30)]
        with (
            patch.object(sys, "argv", args),
            patch.object(torch.cuda, "mem_get_info", side_effect=readings),
        ):
            self.assertEqual(vae.main(), 3)
        self.assertEqual(self.events("interrupted")[0]["status"], "LIMITED")
        self.assertEqual(self.events("decode")[0]["status"], "PASS")
        self.assertEqual(self.events("summary")[0]["limited"], 1)

    def test_rearm_only_for_new_case(self) -> None:
        self.vae_pipe()
        args = ["vae", "--retry-interrupt", "--rounds", "2", "--compile", "none"]
        with patch.object(sys, "argv", args):
            self.assertEqual(vae.main(), 0)
        expected = ["001-V1", "001-V3", "002-V1", "002-V3"]
        self.assertEqual([e["case"] for e in self.events("inject")], expected)
        self.assertEqual([e["case"] for e in self.events("decode")], [n + "-retry" for n in expected])
        self.assertEqual(self.send.call_count, 4)

    def test_missing_hooks_do_not_pass(self) -> None:
        pipe = self.vae_pipe()
        pipe.side_effect = pipe.vae.decode.side_effect = None
        args = ["vae", "--cases", "V1", "V3", "--compile", "none", "--retry-interrupt"]
        with patch.object(sys, "argv", args):
            self.assertEqual(vae.main(), 1)
        self.send.assert_not_called()
        self.assertFalse(self.events("interrupted"))
        self.assertEqual(self.events("summary")[0]["failed"], 2)
        self.assertEqual(self.events("summary")[0]["interrupt_missed"], ["001-V1", "001-V3"])

    def test_inherited_sigint_ignore(self) -> None:
        self.vae_pipe()
        args = ["vae", "--cases", "V1", "--compile", "none", "--retry-interrupt"]
        with (
            patch.object(sys, "argv", args),
            patch.object(signal, "getsignal", return_value=signal.SIG_IGN),
            patch.object(signal, "signal") as install,
        ):
            self.assertEqual(vae.main(), 0)
        self.assertEqual(
            [call.args for call in install.call_args_list],
            [(signal.SIGINT, signal.default_int_handler), (signal.SIGINT, signal.SIG_IGN)],
        )

    def test_ignored_signal_does_not_pass(self) -> None:
        self.vae_pipe()
        self.send.side_effect = None
        args = ["vae", "--cases", "V1", "--compile", "none", "--retry-interrupt"]
        with (
            patch.object(sys, "argv", args),
            self.assertLogs("tests.longrun.vae", "ERROR"),
            self.assertRaisesRegex(RuntimeError, "SIGINT"),
        ):
            vae.main()
        self.assertFalse(self.events("reloaded"))

    def test_external_interrupt_during_warmup(self) -> None:
        pipe = self.vae_pipe()
        pipe.side_effect = KeyboardInterrupt
        args = ["vae", "--cases", "V1", "--compile", "none", "--retry-interrupt"]
        with patch.object(sys, "argv", args), self.assertRaises(KeyboardInterrupt):
            vae.main()
        (event,) = self.events("interrupted")
        self.assertEqual((event["phase"], event["source"]), ("warmup", "external"))
        self.assertFalse(event["will_retry"])
        self.send.assert_not_called()

    def test_external_interrupt_during_decode(self) -> None:
        pipe = self.vae_pipe()
        pipe.vae.decode.side_effect = KeyboardInterrupt
        args = ["vae", "--cases", "V3", "--compile", "none", "--retry-interrupt"]
        with patch.object(sys, "argv", args), self.assertRaises(KeyboardInterrupt):
            vae.main()
        (event,) = self.events("interrupted")
        self.assertEqual((event["phase"], event["source"]), ("decode", "external"))
        self.assertFalse(event["target_hit"])
        self.assertFalse(self.events("reloaded"))

    def test_second_interrupt_aborts(self) -> None:
        self.vae_pipe()
        self.fail_decode(2, KeyboardInterrupt)
        args = ["vae", "--cases", "V3", "--compile", "none", "--retry-interrupt"]
        with patch.object(sys, "argv", args), self.assertRaises(KeyboardInterrupt):
            vae.main()
        first, second = self.events("interrupted")
        self.assertEqual((first["case"], second["case"]), ("001-V3", "001-V3-retry"))
        self.assertEqual((first["attempts"], second["attempts"]), ([2], [2]))
        self.assertTrue(first["will_retry"])
        self.assertFalse(second["will_retry"])
        self.assertTrue(first["target_hit"])
        self.assertFalse(second["target_hit"])
        self.assertFalse(self.events("summary"))

    def test_vae_recovery_is_reported(self) -> None:
        self.vae_pipe()
        # 对首个三张批次注入 MIOpen 异常。恢复成功也不能算正常批量通过。
        self.fail_decode(1, lambda: RuntimeError("miopenStatusUnknownError"))
        with (
            patch.object(sys, "argv", ["vae", "--cases", "V1", "--compile", "none"]),
            self.assertLogs("pipeline", "WARNING"),
        ):
            self.assertEqual(vae.main(), 1)
        row = self.events("decode")[0]
        self.assertEqual(row["attempts"], [3, 2, 2])
        self.assertEqual(row["batches"], [2, 2])

    def test_vae_limits_and_retries(self) -> None:
        engine = vae.MeasuredK2T()
        case = vae.CASES["V1"]
        engine.retries = engine.ooms = 0
        engine.batches = engine.attempts = [2, 2]
        engine.usable = 12374 * common.MIB
        self.assertEqual(engine.status(case), "LIMITED")
        engine.usable += common.MIB
        self.assertEqual(engine.status(case), "FAIL")
        engine.attempts = [3, 2, 2]
        self.assertEqual(engine.status(case), "FAIL")
        engine.batches = engine.attempts = [3, 1]
        engine.retries = 1
        self.assertEqual(engine.status(case), "FAIL")

    def test_switch(self) -> None:
        # 不让 Mock 保存模型引用，验证真正的对象释放。
        def init(engine: Any, *args: object, **kwargs: object) -> None:
            engine._pipe = SimpleNamespace(transformer=torch.nn.Linear(2, 2))

        def dispatch(engine: Any, cfg: PipelineConfig, options: object) -> None:
            self.assertEqual(engine.model_type, cfg.model_type)
            cfg.dump_toml()
            name = cfg.format_filename(cfg.seeds[0], "sample")
            Image.new("L", (cfg.width, cfg.height)).save(cfg.outdir / name)
            cfg.dump_toml(is_final=True)

        for cls in (ZitPipeline, K2TPipeline):
            self.enterContext(patch.object(cls, "init_pipeline", new=init))
            self.enterContext(patch.object(cls, "dispatch_pipeline", new=dispatch))
        rss = [20, 30, 25, 35, 28, 41]
        with (
            patch("tests.longrun.switch.psutil.Process") as proc,
            patch.object(
                sys,
                "argv",
                ["switch", "--compile", "none", "--rounds", "3", "--max-rss-growth-mib", "5"],
            ),
        ):
            proc.return_value.memory_info.side_effect = [
                SimpleNamespace(rss=n * common.MIB) for n in rss
            ]
            self.assertEqual(switch.main(), 1)
        rows = self.events("close")
        self.assertEqual([r["model"] for r in rows], ["zit", "k2t"] * 3)
        self.assertEqual([r["rss_growth_mib"] for r in rows], [None, None, 0, 0, 3, 6])
        self.assertEqual([r["status"] for r in rows], ["PASS"] * 5 + ["FAIL"])
        self.assertEqual(self.events("summary")[0]["closed"], 6)

    def test_switch_detects_live_weights(self) -> None:
        session = switch.SwitchSession(self.root, None)
        weight = torch.nn.Linear(32, 32)
        with (
            patch.object(ZitPipeline, "_load_pipeline", return_value=MagicMock(transformer=weight)),
            patch.object(ZitPipeline, "dispatch_pipeline"),
        ):
            session.run(self.cfg, OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
            session.close()
        self.assertEqual(session.failed, 1)
        self.assertEqual(self.events("close")[0]["live_dit_bytes"], (32 * 32 + 32) * 4)

    def test_switch_init_error(self) -> None:
        with (
            patch.object(ZitPipeline, "_load_pipeline", side_effect=ValueError("missing weights")),
            self.assertRaisesRegex(ValueError, "missing weights"),
            self.assertLogs(level="ERROR"),
            patch.object(sys, "argv", ["switch"]),
        ):
            switch.main()
