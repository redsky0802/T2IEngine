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


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def plan(self, *args: str) -> list[runner.Job]:
        with patch.object(sys, "argv", ["run_test.py", "--engine", str(self.root), "--plan", *args]):
            a = runner.parse()
        return runner.jobs(a, self.root)

    def test_menu(self) -> None:
        with patch.object(sys.stdin, "isatty", return_value=True), patch(
            "builtins.input", side_effect=["9", "v3"]
        ):
            (job,) = self.plan()
        self.assertEqual(job.name, "interrupt")
        self.assertIn("V3", job.argv)
        self.assertNotIn("V1", job.argv)
        rows = self.output.getvalue().splitlines()
        self.assertTrue(rows[0].startswith(" 0  collect"))
        self.assertTrue(rows[9].startswith(" 9  interrupt"))
        self.assertTrue(rows[10].startswith("10  strict"))
        descriptions = ["导入", *runner.SUITES.values(), " ".join(runner.BUNDLE)]
        columns = {row.index(desc, 12) for row, desc in zip(rows[:len(descriptions)], descriptions, strict=True)}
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
        (both,) = self.plan("--tests", "interrupt")
        self.assertIn("--cases V1 V3 --retry-interrupt", runner.describe(both))
        for case in ("V1", "V3"):
            (only,) = self.plan("--tests", "interrupt", "--cases", case, "--w9-rounds", "2")
            self.assertIn(f"--cases {case} --retry-interrupt --rounds 2", runner.describe(only))
        w9, interrupt = self.plan("--tests", "w9", "interrupt", "--cases", "V3")
        self.assertNotIn("--retry-interrupt", w9.argv)
        self.assertIn("--retry-interrupt", interrupt.argv)
        self.assertNotIn("V1", w9.argv + interrupt.argv)
        for options in (["interrupt", "--cases", "V2"], ["interrupt", "--cases", "V3", "V3"],
                        ["w10", "--cases", "V3"]):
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
