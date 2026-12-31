"""不依赖 GPU 或模型文件，验证 LoRA 的配置、归档、会话和失败回收。"""

import hashlib
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import save_file

from tests.engine import (
    CompileMode,
    LoraError,
    LoraSpec,
    OffloadStrategy,
    PipelineConfig,
    PipelineSession,
    VaeDecodeOptions,
    ZitPipeline,
    load_config,
    load_loras,
    verify_loras,
)


class LoraTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = (self.root / f"{x}.safetensors" for x in "ab")
        self.a.write_bytes(b"first")
        self.b.write_bytes(b"second")
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.session = PipelineSession()
        self.addCleanup(self.session.close)
        self.args = OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions()

    def test_config(self) -> None:
        self.assertNotIn("loras", PipelineConfig().to_toml_dict())
        cases: tuple[object, ...] = (
            {},
            [{}],
            ["a"],
            [{"path": "a.bin"}],
            [{"path": "a.safetensors", "scale": 1}],
            [{"path": "a.safetensors", "sha256": "abcd"}],
            *(
                [{"path": "a.safetensors", "weight": w}]
                for w in (True, "1", float("nan"), float("inf"))
            ),
        )
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(LoraError):
                PipelineConfig.from_toml_dict({"model": {"model_type": "zit"}, "loras": raw})
        with self.assertRaises(LoraError):
            verify_loras((LoraSpec(str(self.a)), LoraSpec(str(self.a))))
        with self.assertRaises(LoraError):
            verify_loras((LoraSpec(str(self.root / "missing.safetensors")),))

    def test_reuse_and_replay(self) -> None:
        path = self.root / "input.toml"
        path.write_text(
            '[model]\nmodel_type = "zit"\nmodel_id = "local"\n'
            '[[loras]]\npath = "a.safetensors"\nweight = 0\n[[loras]]\npath = "~/b.safetensors"\n',
            encoding="utf-8",
        )
        self.enterContext(patch.dict("os.environ", HOME=str(self.root)))
        cfg, ok = load_config(str(path))
        self.assertTrue(ok)
        cfg.outdir = self.root / "out"
        cfg.outdir.mkdir()
        a, b = cfg.loras
        self.assertEqual((a.weight, b.weight), (0.0, 1.0))
        self.assertEqual(a.path, str(self.a))
        pipe = MagicMock()
        with (
            patch.object(ZitPipeline, "_load_pipeline", return_value=pipe) as load,
            patch.object(ZitPipeline, "_run", side_effect=lambda c, _: c.format_filename(42, "x")),
            patch("pipeline.check_vram", return_value=None),
            patch("lora._load_one") as inject,
            patch("hashlib.file_digest", wraps=hashlib.file_digest) as digest,
        ):
            self.session.run(cfg, *self.args)
            cfg.loras = (replace(a, weight=-0.5), b)
            self.session.run(cfg, *self.args)
            self.session.run(cfg, *self.args)
            self.assertEqual((load.call_count, inject.call_count, digest.call_count), (1, 2, 2))
            self.assertEqual(pipe.set_adapters.call_count, 2)
            self.assertEqual(pipe.set_adapters.call_args.kwargs["adapter_weights"], [-0.5, 1.0])
            archive = cfg.outdir / "zit.toml"
            data = tomllib.loads(archive.read_text(encoding="utf-8"))
            self.assertEqual(data["generation"]["seeds"], [42])
            self.assertEqual(
                data["loras"][0],
                {
                    "path": str(self.a),
                    "weight": -0.5,
                    "sha256": hashlib.sha256(b"first").hexdigest(),
                },
            )
            self.assertEqual(data["loras"][1]["path"], "~/b.safetensors")
            replay, ok = load_config(str(archive))
            self.assertTrue(ok)
            self.session.run(replay, *self.args)
            self.a.write_bytes(b"other")
            with self.assertRaisesRegex(LoraError, "SHA-256"):
                self.session.run(replay, *self.args)
            self.assertEqual(load.call_count, 1)
            self.session.run(cfg, *self.args)
            self.assertEqual(digest.call_count, 3)
            for order in ((b, a), (a,), (), (a, b)):
                cfg.loras = order
                self.session.run(cfg, *self.args)
            self.assertEqual(load.call_count, 6)

    def test_order_and_cleanup(self) -> None:
        cfg = PipelineConfig(model_id="local", loras=(LoraSpec(str(self.a)),), outdir=self.root)
        pipe = MagicMock()
        steps = MagicMock()
        steps.preflight.return_value = None
        steps.attach_mock(pipe, "pipe")
        with (
            patch.object(ZitPipeline, "_load_pipeline", return_value=pipe) as load,
            patch.object(ZitPipeline, "_run"),
            patch("pipeline.check_vram", new=steps.preflight),
            patch("lora._load_one", new=steps.inject),
            patch("pipeline.CompiledLoraScales", new=steps.scales),
        ):
            args = OffloadStrategy.MODULE, CompileMode.DEFAULT, VaeDecodeOptions()
            self.session.run(cfg, *args)
            calls = [c[0] for c in steps.mock_calls]
            events = [
                "inject",
                "pipe.set_adapters",
                "preflight",
                "scales",
                "pipe.enable_model_cpu_offload",
                "pipe.transformer.compile",
            ]
            self.assertEqual([c for c in calls if c in events], events)
            steps.scales.assert_called_once_with(
                pipe.transformer, verify_loras(cfg.loras), device="cuda"
            )
            cfg.loras = (replace(cfg.loras[0], weight=0.25),)
            update = steps.scales.return_value.update
            update.side_effect = RuntimeError("adapter failure")
            with self.assertRaisesRegex(LoraError, "adapter failure"):
                self.session.run(cfg, *args)
            update.assert_called_once_with([0.25])
            pipe.set_adapters.assert_called_once()
            pipe.remove_all_hooks.assert_called_once()
            update.side_effect = None
            self.session.run(cfg, *args)
            self.assertEqual(load.call_count, 2)

    def test_partial_load_discarded(self) -> None:
        cfg = PipelineConfig(
            model_id="local", loras=(LoraSpec(str(self.a)), LoraSpec(str(self.b))), outdir=self.root
        )
        with (
            patch.object(
                ZitPipeline, "_load_pipeline", side_effect=[MagicMock(), MagicMock()]
            ) as load,
            patch.object(ZitPipeline, "_run") as run,
            patch("pipeline.check_vram", return_value=None) as preflight,
            patch("lora._load_one", side_effect=[None, ValueError("bad layer"), None, None]),
        ):
            with self.assertRaisesRegex(LoraError, "b.safetensors.*bad layer"):
                self.session.run(cfg, *self.args)
            preflight.assert_not_called()
            run.assert_not_called()
            self.assertFalse((self.root / "zit.toml").exists())
            self.session.run(cfg, *self.args)
            self.assertEqual(load.call_count, 2)
            run.assert_called_once()

    def test_bad_checkpoint(self) -> None:
        pipe = MagicMock()
        for key in (
            "transformer.layer.dora_scale",
            "transformer.layer.lokr_w1",
            "text_encoder.layer.lora_A.weight",
            "transformer.layer.lora_A.weight",
            "diffusion_model.txtfusion.projector.diff",
        ):
            tensors = {key: torch.ones(1, 2)}
            save_file(tensors, self.a)
            pipe.lora_state_dict.return_value = tensors, None
            with self.subTest(key=key), self.assertRaises(LoraError):
                load_loras(pipe, (LoraSpec(str(self.a)),))
        pipe.load_lora_into_transformer.assert_not_called()
        pipe.set_adapters.assert_not_called()
