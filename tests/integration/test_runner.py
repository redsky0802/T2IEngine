"""运行器菜单、单项补测和历史中断证据。无需实卡、模型和归档仓库。"""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_test as runner
from tests.acceptance.plan import MENU


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def plan(self, *args: str) -> list[runner.Job]:
        with patch.object(sys, "argv", ["run_test.py", "--engine", str(self.root), "--plan", *args]):
            a = runner.parse()
        return runner.jobs(a, self.root)

    def test_menu(self) -> None:
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["6", "recover", "k2t"]),
        ):
            jobs = self.plan()
        self.assertEqual(
            [j.name for j in jobs], ["preflight", "recover-k2t-sample", "recover-k2t-decode"]
        )
        rows = self.output.getvalue().splitlines()
        descriptions = ["导入", *MENU.values()]
        columns = {
            row.index(desc, 10)
            for row, desc in zip(rows[: len(descriptions)], descriptions, strict=True)
        }
        self.assertEqual(len(columns), 1)

    def test_collect_columns(self) -> None:
        paths = [self.root / "outputs" / ("longrun-vae-" + "x" * n) for n in range(1, 11)]
        for path in paths:
            path.mkdir(parents=True)
        with (
            patch.object(sys, "argv", ["runner", "--plan", "--engine", str(self.root)]),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch("builtins.input", side_effect=["0", "10 1", "", "", ""]),
        ):
            self.assertEqual(runner.parse().collect, [paths[-1], paths[0]])
        rows = [s for s in self.output.getvalue().splitlines() if "longrun-vae-" in s]
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({(len(s), s.index("longrun-")) for s in rows}), 1)

    def test_interrupt_selection(self) -> None:
        _, both = self.plan("--platform", "gentoo", "--tests", "interrupt")
        self.assertIn("--cases V1 V3 --retry-interrupt", runner.describe(both))
        for case in ("V1", "V3"):
            _, only = self.plan(
                "--platform", "gentoo", "--tests", "interrupt", "--cases", case, "--w9-rounds", "2"
            )
            self.assertIn(f"--cases {case} --retry-interrupt --rounds 2", runner.describe(only))
        _, w9, interrupt = self.plan(
            "--platform", "gentoo", "--tests", "w9", "interrupt", "--cases", "V3"
        )
        self.assertNotIn("--retry-interrupt", w9.argv)
        self.assertIn("--retry-interrupt", interrupt.argv)
        self.assertNotIn("V1", w9.argv + interrupt.argv)
        for options in (
            ["interrupt", "--cases", "V2"],
            ["interrupt", "--cases", "V3", "V3"],
            ["w10", "--cases", "V3"],
        ):
            with self.assertRaises(ValueError):
                self.plan("--tests", *options)

    def test_evidence_per_round(self) -> None:
        path = self.root / "results.jsonl"
        start = {"event": "start", "command": ["vae", "--cases", "V3", "--retry-interrupt"]}
        event = {"event": "interrupted", "case": "001-V3"}
        path.write_text(json.dumps(start) + "\n" + json.dumps(event) + "\n")
        info = runner.inspect_run(self.root)
        self.assertEqual(info["interruptions"], ["001-V3"])
        self.assertIn("legacy", info["interrupt_pending"])
        targets = {"001-V3": "decode", "002-V3": "decode"}
        events = [
            dict(start, interrupt_targets=targets),
            dict(event, phase="decode", target_hit=True),
            {"event": "decode", "case": "001-V3-retry", "status": "PASS"},
            dict(event, case="002-V3", phase="finish", target_hit=False),
            {"event": "decode", "case": "002-V3-retry", "status": "PASS"},
        ]
        for length, expected in ((2, list(targets)), (3, ["002-V3"]), (5, ["002-V3"])):
            path.write_text("".join(json.dumps(e) + "\n" for e in events[:length]))
            info = runner.inspect_run(self.root)
            self.assertEqual(list(info["interrupt_pending"]), expected)
            self.assertEqual(info["interrupt_events"][0], events[1])

    def test_automatic_plan(self) -> None:
        jobs = self.plan("--platform", "wsl2", "--tests", "strict", "all")
        names = [job.name for job in jobs]
        self.assertEqual(len(set(names)), len(jobs))
        self.assertFalse(set(runner.DIAGNOSTICS).intersection(names))
        self.assertIn("strict", names)
        self.assertIn("quick-fp8", names)
        self.assertIn("replay-zit", names)
        self.assertIn("recover-k2t-decode", names)
        for job in jobs:
            if job.needs:
                self.assertIn("--size 512 --steps 2", runner.describe(job))
                self.assertIn("--max-sample-seconds 60.0", runner.describe(job))
        with self.assertRaises(ValueError):
            self.plan("--platform", "wsl2", "--tests", "w9")
        _, job = self.plan("--platform", "gentoo", "--tests", "decode")
        self.assertIn("--size 1024", runner.describe(job))

    def test_interactive_trace_requires_verified_r(self) -> None:
        path = self.root / "results.jsonl"
        events: list[runner.REPORT] = [
            {"event": "start", "workflow": "recover", "variant": "sample"},
            {"event": "inject", "target": "sample", "signal": "SIGINT"},
            {"event": "interrupted", "phase": "sample", "target_hit": True},
            {"event": "closed"},
            {
                "event": "recovered",
                "phase": "sample",
                "command": "r",
                "loaded": True,
                "same_pixels": True,
            },
        ]
        for length in range(1, 6):
            path.write_text("".join(json.dumps(e) + "\n" for e in events[:length]))
            self.assertEqual(bool(runner.inspect_run(self.root)["interrupt_pending"]), length < 5)

    def test_auto_evidence_requires_reload(self) -> None:
        path = self.root / "results.jsonl"
        label = "001-V3"
        events: list[runner.REPORT] = [
            {"event": "start", "interrupt_mode": "auto", "interrupt_targets": {label: "decode"}},
            {
                "event": "inject",
                "case": label,
                "target": "decode",
                "signal": "SIGINT",
                "point": "vae.decoder.mid_block",
            },
            {
                "event": "interrupted",
                "case": label,
                "phase": "decode",
                "source": "auto",
                "target_hit": True,
                "will_retry": True,
                "status": "PASS",
            },
            {"event": "closed", "case": label},
            {"event": "reloaded", "case": label},
            {"event": "decode", "case": label + "-retry", "status": "PASS"},
        ]

        def pending(items: list[runner.REPORT]) -> list[str]:
            path.write_text("".join(json.dumps(item) + "\n" for item in items))
            return list(runner.inspect_run(self.root)["interrupt_pending"])

        self.assertEqual(pending(events), [])
        for i in range(1, len(events)):
            self.assertEqual(pending(events[:i] + events[i + 1 :]), [label])
            self.assertEqual(pending(events[:i] + [events[i]] + events[i:]), [label])

    def test_cancel_saves_new_batch_without_publishing(self) -> None:
        for name in ("src/k2t.py", "tests/longrun/common.py"):
            path = self.root / name
            path.parent.mkdir(parents=True)
            path.touch()

        def cancel(job: runner.Job, engine: Path, batch: Path) -> runner.REPORT:
            (batch / (job.name + ".log.gz")).touch()
            return {"name": job.name, "exit": 130, "signals": [{"number": 2}], "runs": []}

        args = ["runner", "--engine", str(self.root), "--tests", "full", "--commit", "--push"]
        with (
            patch.object(sys, "argv", args),
            patch.object(runner, "snapshot", return_value={"head": "test"}),
            patch.object(runner, "environment", return_value={}),
            patch.object(runner, "run_job", side_effect=cancel) as run,
            patch.object(runner, "publish") as publish,
        ):
            self.assertEqual(runner.main(), 130)
            run.assert_called_once()
            publish.assert_not_called()
        (batch,) = (self.root / "outputs").iterdir()
        self.assertTrue(batch.name.startswith("test-0008-"))
        self.assertEqual(runner.BASE, Path("results/test/0008"))
        report = json.loads((batch / "run.json").read_text())
        self.assertIn("test/0008", runner.message(report))
        self.assertIn("files.json", runner.payload(batch, report))
        with self.assertRaisesRegex(ValueError, "运行器版本"):
            runner.payload(batch, dict(report, series="0004"))
