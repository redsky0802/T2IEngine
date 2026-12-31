"""从公开配置派生用例，检查资源依赖、产物和验收边界。"""

import io
import json
import os
import sys
import tomllib
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

import run_test as runner
from tests.acceptance import fixtures, flows, resources
from tests.acceptance.observe import Cancelled, ObservedSession, SlowSample, cancel
from tests.acceptance.plan import PROFILES, plan
from tests.engine import K2TPipeline, PipelineConfig


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_existing_model_wins_and_invalid_is_preserved(self) -> None:
        inventory = resources.inventory(self.root)
        self.assertEqual(len(inventory), 4)
        self.assertFalse(any(inventory.values()))
        commands: list[list[str]] = []
        check = resources.check_model
        self.assertEqual(check("zit", self.root, True, commands.append), "MISSING")
        self.assertFalse(commands)
        src = self.root / "ai/zit-model/model_index.json"
        src.parent.mkdir(parents=True)
        src.touch()
        self.assertEqual(check("zit", self.root, False, commands.append), "NEEDS_BUILD")
        self.assertEqual(check("zit", self.root, True, commands.append), "BUILT")
        self.assertEqual([cmd[5] for cmd in commands], ["plan", "plan", "build", "check"])
        src.unlink()
        dst = self.root / "ai/zit-bf16"
        dst.mkdir()
        commands.clear()
        self.assertEqual(check("zit", self.root, True, commands.append), "VERIFIED")
        self.assertEqual([cmd[5] for cmd in commands], ["check"])

        def invalid(cmd: list[str]) -> None:
            self.assertIn("check", cmd)
            raise OSError("bad product")

        with self.assertRaises(OSError):
            check("zit", self.root, True, invalid)
        self.assertTrue(dst.is_dir())

    def test_environment_requires_active_profile(self) -> None:
        check = resources.environment_errors
        self.assertTrue(check("wsl2", self.root))
        private = self.root / ".config/t2iengine/env.sh"
        private.parent.mkdir(parents=True)
        private.write_text("T2I_GPU_PROFILE=gfx1201\n")
        with (
            patch.dict(os.environ, {"HOME": str(self.root)}, clear=False),
            patch("tests.acceptance.resources.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            run.return_value.stdout = b"wrong"
            self.assertTrue(check("gentoo", self.root))
            self.assertNotIn("T2I_GPU_PROFILE=gfx1201", str(run.call_args))

    def test_profile_contracts(self) -> None:
        for name in PROFILES:
            cfg = fixtures.task(name, self.root, 512, 512, 2)
            self.assertEqual(cfg.fp8_gemm, name == "fp8")
            self.assertEqual(cfg.k2t.attention == "compact-gqa", name in ("bf16", "fp8"))
            self.assertFalse(cfg.loras)
            self.assertEqual(cfg.seeds, [42])
            self.assertEqual(cfg.count, 1)
            self.assertEqual(cfg.model_type, "zit" if name == "zit" else "k2t")
            self.assertEqual(
                cfg.model_id,
                "~/ai/"
                + ("k2t-model" if name == "original" else resources.PRODUCT[str(cfg.model_type)]),
            )
        with self.assertRaises(ValueError):
            plan(["attention"], "gentoo", ["fp8"], False)
        with self.assertRaises(ValueError):
            plan(["session"], "gentoo", ["k2t"], False)
        self.assertEqual(plan(["benchmark"], "wsl2", ["fp8"], True)[-1].size, 768)
        self.assertEqual(plan(["quick"], "wsl2", ["original"], False)[0].requirements, ["original"])

    def test_deterministic_lora_matches_real_target_shape(self) -> None:
        for name, target in (
            ("zit", "layers.0.attention.to_q"),
            ("k2t", "transformer_blocks.0.attn.to_q"),
        ):
            dst = self.root / name / "transformer"
            dst.mkdir(parents=True)
            save_file({target + ".weight": torch.empty(12, 9)}, dst / "tiny.safetensors")
            cfg = replace(fixtures.task(name, self.root, 512, 512, 2), model_id=str(dst.parent))
            first = fixtures.synthetic(cfg, self.root / "a")
            second = fixtures.synthetic(cfg, self.root / "b")
            self.assertEqual(len(first), 2 if name == "zit" else 3)
            self.assertEqual([s.sha256 for s in first], [s.sha256 for s in second])
            pair = load_file(first[0].path)
            self.assertEqual(pair[f"transformer.{target}.lora_A.weight"].shape, (1, 9))
            self.assertEqual(pair[f"transformer.{target}.lora_B.weight"].shape, (12, 1))

    def image(self, cfg: PipelineConfig) -> None:
        cfg.outdir.mkdir(exist_ok=True)
        fixtures.write_config(
            cfg.outdir / "k2t.toml", replace(cfg, runtime=cfg.runtime.resolved(cfg.model_type, cfg.k2t))
        )
        for i, seed in enumerate(cfg.seeds):
            for j, prompt in enumerate(cfg.prompts):
                pic = Image.new("RGB", (cfg.width, cfg.height))
                pic.putpixel((i, j), (255, 1, 0))
                pic.save(cfg.outdir / f"k2t-{seed}-{prompt}.png")

    def test_replay_from_actual_archive(self) -> None:
        cfg = fixtures.task("k2t", self.root / "first", 64, 64, 2)
        sources: list[Path] = []

        def run(cmd: list[str], **opts: object) -> None:
            self.assertIn("src/main.py", cmd)
            source = Path(cmd[-1])
            sources.append(source)
            self.image(PipelineConfig.from_toml_dict(tomllib.loads(source.read_text())))

        with patch("tests.acceptance.flows.subprocess.run", new=run):
            flows.replay(self.root, cfg)
        self.assertEqual([p.name for p in sources], ["batch.toml", "replay.toml"])
        self.assertEqual(len(list((self.root / "replay").glob("*.png"))), 4)

    def test_decode_pairing_allows_rounding_and_rejects_swapped_images(self) -> None:
        cfg = replace(fixtures.task("k2t", self.root / "parallel", 64, 64, 2), seeds=[42, 43], count=2)
        serial = replace(cfg, outdir=self.root / "serial")
        self.image(serial)
        self.image(cfg)
        reference = fixtures.verify(serial)
        names = sorted(reference)
        for i, name in enumerate(names):
            with Image.open(serial.outdir / name) as pic:
                changed = pic.copy()
            changed.putpixel((60, 60), (0, 0, 1))
            changed.save(cfg.outdir / name)
        flows.compare_decode(self.root, cfg, reference, fixtures.verify(cfg))
        a, b = [cfg.outdir / name for name in names]
        first, second = a.read_bytes(), b.read_bytes()
        a.write_bytes(second)
        b.write_bytes(first)
        with self.assertRaisesRegex(RuntimeError, "唯一匹配"):
            flows.compare_decode(self.root, cfg, reference, fixtures.verify(cfg))

    def test_reject_invalid_outputs(self) -> None:
        cfg = fixtures.task("k2t", self.root, 64, 64, 2)
        self.image(cfg)
        self.assertEqual(len(fixtures.verify(cfg)), 1)
        with self.assertRaisesRegex(ValueError, "归档"):
            fixtures.verify(replace(cfg, steps=3))
        image = next(self.root.glob("*.png"))
        Image.new("RGB", (64, 64)).save(image)
        with self.assertRaisesRegex(ValueError, "纯色"):
            fixtures.verify(cfg)
        image.unlink()
        with self.assertRaisesRegex(ValueError, "清单"):
            fixtures.verify(cfg)

    def test_sample_budget_excludes_warmup(self) -> None:
        cfg = fixtures.task("k2t", self.root, 64, 64, 2)
        session = ObservedSession(self.root, 60)
        timed = session.timed(lambda *a, **kw: torch.ones(1))
        engine = K2TPipeline()
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "memory_allocated", return_value=0),
            patch.object(torch.cuda, "mem_get_info", return_value=(9, 16)),
            patch("tests.acceptance.observe.time.monotonic", side_effect=[0, 99, 99, 160]),
        ):
            timed(engine, cfg, None, None, latent=True)
            with self.assertRaises(SlowSample):
                timed(engine, cfg, None, torch.Generator(), latent=True)
        with self.assertRaises(Cancelled):
            cancel(2, None)

    def test_skip_dependent_jobs_and_stop_after_slow_sample(self) -> None:
        def simulate(job: runner.Job, engine: Path, batch: Path) -> runner.REPORT:
            if job.name == "preflight":
                path = batch / "longrun-preflight-sim"
                path.mkdir()
                event = {"event": "summary", "models": {"zit": "MISSING", "k2t": "VERIFIED"}}
                (path / "results.jsonl").write_text(json.dumps(event))
                return {"name": job.name, "exit": 0, "runs": [path.name]}
            self.assertEqual(job.name, "quick-k2t")
            return {"name": job.name, "exit": 4, "runs": []}

        report: runner.REPORT = {"jobs": []}
        with (
            patch.object(sys, "argv", ["test", "--tests", "quick", "--plan"]),
            patch.object(runner, "run_job", side_effect=simulate),
        ):
            runner.execute(runner.parse(), self.root, report)
        self.assertEqual([j["status"] for j in report["jobs"]], ["LIMITED", "SKIP", "DEGRADED", "SKIP"])
        self.assertIn("时间预算", report["jobs"][-1]["reason"])
