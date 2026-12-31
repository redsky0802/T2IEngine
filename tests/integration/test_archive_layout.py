"""使用临时 Git 仓库覆盖两套归档入口和 test/0008 跨布局续交。"""

import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_test as runner


class ArchiveLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {
            "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
        }))

    def archive(self, numbered: bool) -> Path:
        repo = self.root / ("new" if numbered else "legacy")
        repo.mkdir()
        runner.git(repo, "init", "-q")
        roots = runner.NUMBERED if numbered else {key: key for key in runner.ROOTS}
        if numbered:
            (repo / runner.LAYOUT_FILE).write_text(json.dumps({"version": 2, "roots": roots}))
        index = repo / roots["patches"] / "test/README.md"
        verify = repo / roots["tools"] / "verify.py"
        base = repo / roots["results"] / "test/0008"
        prior = base / "gentoo/longrun-accept-old/engine.log"
        for path in (prior, index, verify):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (base / "RUNS.txt").write_text("gentoo/longrun-accept-old\n")
        verify.write_text(
            "import hashlib, pathlib\n"
            "for line in pathlib.Path('SHA256SUMS').read_text().splitlines():\n"
            "    digest, name = line.split('  ', 1)\n"
            "    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == digest\n"
        )
        paths = sorted(p for p in repo.rglob("*") if ".git" not in p.parts and p.is_file())
        (repo / "SHA256SUMS").write_text(
            "".join(f"{runner.sha(p)}  {p.relative_to(repo)}\n" for p in paths)
        )
        runner.git(repo, "add", ".")
        runner.git(repo, "commit", "-qm", "fixture")
        return repo

    def test_resume_same_failed_batch_in_both_layouts(self) -> None:
        batch = self.root / "test-0008-previous"
        name = "longrun-accept-existing"
        (batch / name).mkdir(parents=True)
        (batch / name / "engine.log").write_text("original")
        (batch / name / "results.jsonl").write_text('{"event":"summary","status":"FAIL"}\n')
        report: runner.REPORT = {
            "id": batch.name, "series": "0008", "platform": "wsl2", "mode": "run",
            "runs": {name: {}}, "engine": {"head": "c6604136"}, "ended": "done",
            "jobs": [{"name": "session", "status": "FAIL", "exit": 1, "runs": [name]}],
        }
        (batch / "session.log.gz").touch()
        (batch / "commit.txt").write_text(runner.message(report))
        runner.save(batch / "run.json", report)
        runner.save(batch / "files.json", runner.payload(batch, report, seal=True))
        for file in ("tests/longrun/common.py", "src/k2t.py"):
            (self.root / file).parent.mkdir(parents=True)
            (self.root / file).touch()
        for numbered in (False, True):
            repo = self.archive(numbered)
            args = ["runner", "--engine", str(self.root), "--archive", str(repo),
                    "--resume", str(batch), "--commit"]
            with patch.object(sys, "argv", args):
                self.assertEqual(runner.main(), 1)
            base = repo / ("9902-results" if numbered else "results") / "test/0008"
            self.assertEqual((base / "RUNS.txt").read_text().splitlines(),
                             ["gentoo/longrun-accept-old", f"wsl2/{name}"])
            self.assertEqual((base / "wsl2" / name / "engine.log").read_text(), "original")
            archived = base / "wsl2/sessions" / batch.name / "run.json"
            self.assertEqual(archived.read_bytes(), (batch / "run.json").read_bytes())
            self.assertFalse((repo / ("results" if numbered else "9902-results")).exists())
            head = runner.git(repo, "rev-parse", "HEAD")
            with self.assertRaises(FileExistsError):
                runner.publish(repo, batch, report, False)
            self.assertEqual(runner.git(repo, "rev-parse", "HEAD"), head)
            self.assertFalse(runner.git(repo, "status", "--porcelain"))

    def test_reject_unknown_missing_or_mixed_layout(self) -> None:
        repo = self.archive(True)
        marker = repo / runner.LAYOUT_FILE
        data = marker.read_text()
        marker.unlink()
        with self.assertRaises(ValueError):
            runner.archive_layout(repo)
        for invalid in ("{", data.replace("9907-tools", "../other"), data.replace('": 2', '": 3')):
            marker.write_text(invalid)
            with self.assertRaises(ValueError):
                runner.archive_layout(repo)
        marker.write_text(data)
        (repo / "results").mkdir()
        with self.assertRaises(ValueError):
            runner.archive_layout(repo)

    def test_reject_symlinks(self) -> None:
        repo = self.archive(False)
        index = repo / "results/test/0008/RUNS.txt"
        index.unlink()
        index.symlink_to(repo / "SHA256SUMS")
        with self.assertRaises(ValueError):
            runner.archive_layout(repo)
        numbered = self.archive(True)
        marker = numbered / runner.LAYOUT_FILE
        marker.rename(self.root / "outside")
        marker.symlink_to(self.root / "outside")
        with self.assertRaises(ValueError):
            runner.archive_layout(numbered)
