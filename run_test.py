#!/usr/bin/env python3
"""按平台和工作流选测，封存证据并按需归档。"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple

from tests.acceptance.plan import FLOWS, MENU, PROFILES, plan
from tests.acceptance.resources import inventory

# This identifies the test suite. The collector can be installed after the run.
SERIES = "0008"
LAYOUT_FILE = "archive-layout.json"
ROOTS = ("patches", "results", "catalog", "handoff", "provenance", "payload", "tools")
NUMBERED = {name: f"{i}-{name}" for i, name in enumerate(ROOTS, 9901)}
PYTHON = [sys.executable, "-B", "-u"]
RUN_NAME = re.compile(r"longrun-(vae|switch|accept|preflight)-[a-zA-Z0-9_-]+")
BATCH_NAME = re.compile(rf"test-{SERIES}-[a-zA-Z0-9_-]+")
BASIC = ["env", "ruff", "zuban", "strict", "unit"]
DIAGNOSTICS = ("w9", "w10", "interrupt")
SUITES = [*list(MENU)[:-1], *FLOWS, *BASIC, "inductor", "aw64", "preview", *DIAGNOSTICS]
INTERRUPT_CASES = ("V1", "V3")
REPORT = dict[str, Any]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def git(root: Path, *args: str) -> str:
    proc = sp.run(["git", "-C", str(root), *args], stdout=sp.PIPE, text=True, check=True)
    return proc.stdout.rstrip("\n")


class ArchiveLayout(NamedTuple):
    base: Path
    verify: Path


def archive_layout(repo: Path) -> ArchiveLayout:
    """只识别两套约定路径。清单用于确认版本，不把任意配置当作可执行路径。"""
    marker = repo / LAYOUT_FILE
    require(not marker.is_symlink(), "布局清单不能是软链接")
    legacy = {name: name for name in ROOTS}
    if marker.exists():
        require(marker.is_file(), "布局清单必须是普通文件")
        data = json.loads(marker.read_text(encoding="utf-8"))
        require(data == {"version": 2, "roots": NUMBERED}, "不支持的 archive 布局")
        roots, other = NUMBERED, legacy
    else:
        roots, other = legacy, NUMBERED
    for name in other.values():
        path = repo / name
        require(not path.exists() and not path.is_symlink(), f"archive 布局混用或清单缺失 {name}")
    base = Path(roots["results"]) / "test" / SERIES
    verify = Path(roots["tools"]) / "verify.py"
    index = Path(roots["patches"]) / "test/README.md"
    for item in (index, verify, Path("SHA256SUMS"), base, base / "RUNS.txt"):
        path = repo / item
        require(path.resolve() == path, f"拒绝归档路径中的软链接 {item}")
    require(all((repo / f).is_file() for f in (index, verify, "SHA256SUMS")),
            "请选择完整的 T2IEngine-archive 仓库根目录")
    return ArchiveLayout(base, verify)


def host() -> str:
    if "microsoft" in platform.release().lower() or os.getenv("WSL_DISTRO_NAME"):
        return "wsl2"
    return "gentoo" if Path("/etc/gentoo-release").exists() else "linux"


def snapshot(root: Path) -> REPORT:
    changes = git(root, "status", "--porcelain", "--untracked-files=normal").splitlines()
    if Path(__file__).resolve() == root / "run_test.py":
        changes = [s for s in changes if s != "?? run_test.py"]
    return {"head": git(root, "rev-parse", "HEAD"), "tree": git(root, "rev-parse", "HEAD^{tree}"),
            "changes": changes}


def environment() -> REPORT:
    packages = {}
    for pkg in ("torch", "torchvision", "triton", "rocm", "rocm-sdk-core", "rocm-sdk-devel",
                "diffusers", "transformers", "accelerate", "peft", "safetensors", "zuban"):
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    sdk = Path(os.getenv("ROCM_PATH") or "/opt/rocm") / ".info/version"
    if shutil.which("zuban"):
        tool = sp.run(["zuban", "--version"], capture_output=True, text=True, check=False)
        if tool.returncode == 0:
            packages["zuban-cli"] = tool.stdout.strip()
    keys = ("MIOPEN_FIND_MODE", "MIOPEN_DEBUG_DISABLE_FIND_DB", "ROCM_PATH", "HSA_XNACK",
            "HSA_OVERRIDE_GFX_VERSION", "TORCH_BLAS_PREFER_HIPBLASLT", "TRITON_DEFAULT_FP_FUSION",
            "TORCHINDUCTOR_COMPILE_THREADS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    return {"os": platform.platform(), "python": platform.python_version(), "packages": packages,
            "sdk_version": sdk.read_text().strip() if sdk.is_file() else packages.get("rocm-sdk-core"),
            "settings": {k: os.getenv(k) for k in keys}}


class Job(NamedTuple):
    name: str
    argv: list[str]
    flag: str = ""
    needs: tuple[str, ...] = ()


def jobs(a: argparse.Namespace, dest: Path) -> list[Job]:
    tasks = list(dict.fromkeys(s for name in a.tests for s in (
        BASIC if name in ("basic", "all") else [name])))
    flows = plan(a.tests, a.platform, a.profiles, a.allow_large)
    requirements: set[str] = {r for task in flows for r in task.requirements}
    if "prepare" in tasks:
        for profile in (a.profiles or ["zit", "k2t"]):
            requirements.add(profile if profile in ("zit", "original") else "k2t")
    if "w10" in tasks:
        requirements.add("zit")
    if set(tasks).intersection(DIAGNOSTICS):
        requirements.add("k2t")
    opts = [part for key in ("compile", "compile_scope") if (v := getattr(a, key))
            for part in ("--" + key.replace("_", "-"), v)]
    vae = PYTHON + ["-m", "tests.longrun.vae", *opts]
    targets = [case for case in (a.cases or INTERRUPT_CASES) if case in INTERRUPT_CASES]
    interrupt = vae + ["--cases", *targets, "--retry-interrupt",
                       "--rounds", str(a.w9_rounds)]
    switch = PYTHON + ["-m", "tests.longrun.switch", *opts]
    if a.cases:
        vae += ["--cases", *a.cases]
    vae += ["--rounds", str(a.w9_rounds)]
    switch += ["--rounds", str(a.w10_rounds)]
    if a.max_rss_growth_mib is not None:
        switch += ["--max-rss-growth-mib", str(a.max_rss_growth_mib)]
    out = ["--outdir", str(dest)]
    unit = PYTHON + ["-m", "unittest"]
    full = [*unit, "discover", "-v"]
    commands = {
        "env": [Job("pip", PYTHON + ["-m", "pip", "check"]), Job("env", ["bash", "tests/test_env.sh"])],
        "ruff": [Job("ruff", ["ruff", "check", "."])],
        "zuban": [Job("zuban", ["zuban", "check", "tests"]),
                  Job("zuban-strict", ["zuban", "check", "--strict", "tests"])],
        "strict": [Job("zuban-repo", ["zuban", "check", "."]), Job("strict", ["zuban", "check", "--strict", "."])],
        "unit": [Job("unit", full)],
        "inductor": [Job("inductor", full, "T2I_TEST_INDUCTOR")],
        "aw64": [Job("aw64", unit + ["-v", "tests.unit.test_k2t_aw64.AW64Tests.test_device_roundtrips"],
                     "T2I_TEST_AW64")],
        "preview": [Job("preview-w9", vae + ["--dry-run"]), Job("preview-w10", switch + ["--dry-run"])],
        "w9": [Job("w9", vae + out)], "w10": [Job("w10", switch + out)],
        "interrupt": [Job("interrupt", interrupt + out)] if targets else [],
    }
    result = [job for name in tasks if name not in DIAGNOSTICS and name != "aw64"
              for job in commands.get(name, []) if not (name == "unit" and "inductor" in tasks)]
    gpu = bool(flows or set(tasks).intersection((*DIAGNOSTICS, "aw64")))
    if gpu or requirements:
        args = [*PYTHON, "-m", "tests.acceptance.resources", "--platform", a.platform,
                "--models", *sorted(requirements), *out]
        if gpu:
            args.append("--gpu")
        if a.build_missing:
            args.append("--build")
        result.append(Job("preflight", args))
    for task in flows:
        args = [*PYTHON, "-m", "tests.acceptance", task.flow, "--profiles", *task.profiles,
                "--size", str(task.size), "--steps", str(task.steps),
                "--rounds", str(a.rounds), "--max-sample-seconds", str(a.max_sample_seconds), *out]
        if task.variant:
            args.extend(["--variant", task.variant])
        if a.compile:
            args.extend(["--compile", a.compile])
        if a.max_rss_growth_mib and task.flow == "stability":
            args.extend(["--max-rss-growth-mib", str(a.max_rss_growth_mib)])
        result.append(Job(task.name, args, needs=tuple(task.requirements)))
    for name in tasks:
        if name in DIAGNOSTICS or name == "aw64":
            deps = () if name == "aw64" else ("zit","k2t") if name == "w10" else ("k2t",)
            result.extend(job._replace(needs=deps) for job in commands[name])
    return result


def describe(job: Job) -> str:
    return (job.flag + "=1 " if job.flag else "") + shlex.join(job.argv)


def run_job(job: Job, engine: Path, folder: Path) -> REPORT:
    print(f"\n[{job.name}] {describe(job)}", flush=True)
    if job.name == "interrupt":
        print("自动发送 SIGINT 并重跑，无需按键。按 Ctrl-C 将取消整个批次。", flush=True)
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    for key in ("T2I_TEST_AW64", "T2I_TEST_INDUCTOR"):
        env.pop(key, None)
    if job.flag:
        env[job.flag] = "1"
    rec: REPORT = {"name": job.name, "command": describe(job), "started": now(), "signals": []}
    start = time.monotonic()
    before = set(folder.glob("longrun-*"))
    with gzip.open(folder / (job.name + ".log.gz"), "wb") as log:
        try:
            child = sp.Popen(job.argv, cwd=engine, env=env, stdin=sp.DEVNULL, stdout=sp.PIPE,
                             stderr=sp.STDOUT, start_new_session=True)
        except OSError as ex:
            log.write(str(ex).encode())
            print(ex, file=sys.stderr)
            rc = 127
        else:
            def forward(sig: int, frame: object) -> None:
                rec["signals"].append({"at": now(), "number": sig})
                if child.poll() is None:
                    if (job.name == "interrupt" or job.name.startswith("recover-")) and sig == signal.SIGINT:
                        child.send_signal(sig)
                    else:
                        try:
                            os.killpg(child.pid, sig)
                        except ProcessLookupError:
                            pass

            old = signal.signal(signal.SIGINT, forward)
            try:
                assert child.stdout is not None
                with child.stdout:
                    while chunk := os.read(child.stdout.fileno(), 65536):
                        log.write(chunk)
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                rc = child.wait()
            finally:
                signal.signal(signal.SIGINT, old)
                if child.poll() is None:
                    child.terminate()
                    child.wait()
    runs = sorted(p.name for p in set(folder.glob("longrun-*")) - before)
    # 自动信号仅在长测进程内产生。运行器收到的 Ctrl-C 始终取消整批。
    if rec["signals"]:
        rc = 130
    rec.update(exit=rc if rc >= 0 else 128 - rc, ended=now(),
               seconds=round(time.monotonic() - start, 3), runs=runs)
    print(f"\n[{job.name}] exit={rec['exit']}  {' '.join(runs)}", flush=True)
    return rec


def run_files(path: Path) -> list[Path]:
    require(not path.is_symlink() and path.is_dir() and bool(RUN_NAME.fullmatch(path.name)),
            f"需要单个真实长测目录 {path}")
    files = []
    for p in path.rglob("*"):
        rel = p.relative_to(path)
        require(not p.is_symlink() and all(re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", v)
                                          for v in rel.parts), f"拒绝异常路径 {p}")
        if p.is_dir():
            continue
        allowed = (str(rel) in {"engine.log", "results.jsonl"} or
                   (len(rel.parts) == 2 and p.suffix.lower() in {".toml", ".png"}))
        require(p.is_file() and allowed, f"未识别的长测文件，未自动归档 {p}")
        files.append(p)
    require(any(p.name in ("results.jsonl", "engine.log") for p in files), f"无长测记录 {path}")
    return files


def inspect_run(path: Path) -> REPORT:
    info: REPORT = {"missing": [s for s in ("engine.log", "results.jsonl") if not (path/s).is_file()],
                    "interruptions": [], "interrupt_events": [], "summary": None,
                    "start": None, "invalid_lines": []}
    recovered = set()
    recovery: list[REPORT] = []
    trace: dict[str, list[str]] = {}
    if (path / "results.jsonl").exists():
        with (path / "results.jsonl").open("rb") as f:
            for n, line in enumerate(f, 1):
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise TypeError
                except (TypeError, ValueError):
                    info["invalid_lines"].append(n)
                    continue
                kind = event.get("event")
                if kind in ("start", "summary"):
                    info[kind] = event
                if kind in ("inject", "interrupted", "closed", "reloaded", "decode"):
                    label = str(event.get("case")).removesuffix("-retry")
                    trace.setdefault(label, []).append(kind)
                if kind in ("inject", "interrupted", "closed", "recovered"):
                    recovery.append(event)
                if kind == "inject":
                    info.setdefault("injections", []).append(event)
                if kind == "interrupted":
                    info["interruptions"].append(event.get("case"))
                    info["interrupt_events"].append(event)
                if kind == "decode" and event.get("status") == "PASS":
                    recovered.add(str(event.get("case")))
    start = info["start"] or {}
    targets = start.get("interrupt_targets")
    if isinstance(targets, dict):
        pending = {}
        auto = start.get("interrupt_mode") == "auto"
        if auto:
            info["interrupt_trace"] = trace
        for label, phase in targets.items():
            hits = [e for e in info["interrupt_events"] if e.get("case") == label]
            injections = [e for e in info.get("injections", []) if e.get("case") == label]
            if len(hits) != 1 or hits[0].get("phase") != phase or hits[0].get("target_hit") is not True:
                pending[label] = f"缺少 {phase} 中断证据"
            elif auto and (
                len(injections) != 1 or injections[0].get("target") != phase
                or injections[0].get("signal") != "SIGINT"
                or hits[0].get("source") != "auto" or hits[0].get("will_retry") is not True
                or trace.get(label) != ["inject", "interrupted", "closed", "reloaded", "decode"]
            ):
                pending[label] = "自动中断、关闭、重载或重跑记录不完整"
            elif auto and hits[0].get("status") != "PASS":
                pending[label] = "首次中断未达到目标批量或出现重试"
            elif label + "-retry" not in recovered:
                pending[label] = "缺少重跑 PASS"
        info["interrupt_pending"] = pending
    elif start.get("workflow") == "recover":
        phase = start.get("variant")
        info["recovery"] = recovery
        ok = ([e["event"] for e in recovery] == ["inject", "interrupted", "closed", "recovered"]
              and recovery[0].get("signal") == "SIGINT" and recovery[0].get("target") == phase
              and recovery[1].get("target_hit") is True and recovery[1].get("phase") == phase
              and recovery[-1].get("phase") == phase and recovery[-1].get("command") == "r"
              and recovery[-1].get("loaded") is True and recovery[-1].get("same_pixels") is True)
        info["interrupt_pending"] = {} if ok else {str(phase): "中断、释放或原图重读证据不足"}
    elif "--retry-interrupt" in (start.get("command") or []):
        info["interrupt_pending"] = {"legacy": "旧记录缺少中断阶段，需人工核对"}
    info["directories"] = sorted(p.name for p in path.iterdir() if p.is_dir())
    return info


def copy_run(src: Path, dst: Path) -> None:
    files = run_files(src)
    initial = {p.relative_to(src): sha(p) for p in files}
    require(not dst.exists(), f"同名目录已存在 {dst}")
    shutil.copytree(src, dst, symlinks=True)
    for root in (dst, src):
        require(initial == {p.relative_to(root): sha(p) for p in run_files(root)},
                f"目录复制期间内容变化 {src}")


def save(path: Path, report: REPORT) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def message(report: REPORT) -> str:
    lines = [f"test(archive): record test/{SERIES} results on {report['platform']}", "",
             f"Session {report['id']} ({report['mode']})",
             f"Tested engine {report['engine'].get('head') or 'unknown'}"]
    if report["mode"] == "import":
        lines.append(f"Collection checkout {report['collection_checkout']['head']}")
    lines.extend([f"Review pending. Details in sessions/{report['id']}/run.json", ""])
    for job in report["jobs"]:
        rc = job["exit"]
        lines.append(f"{job['name']} {job.get('status', '')} exit={rc if rc is not None else 'unknown'} " +
                     " ".join(job["runs"]))
    return "\n".join(s.rstrip() for s in lines) + "\n"


def execute(a: argparse.Namespace, batch: Path, report: REPORT) -> None:
    prepared: REPORT = {}
    halt = ""
    statuses = {0: "PASS", 3: "LIMITED", 4: "DEGRADED", 130: "CANCELLED"}
    for job in jobs(a, batch):
        missing = [m for m in job.needs if prepared.get("models", {}).get(m)
                   not in ("VERIFIED", "BUILT", "SOURCE")]
        reason = halt or ("缺少可用模型 " + ", ".join(missing) if missing else "")
        if "fp8" in job.name.split("-") and prepared.get("scaled_mm") is False:
            reason = reason or "当前 PyTorch 缺少 scaled_mm"
        if job.name == "attention-zit-flash" and not prepared.get("flash_installed"):
            reason = reason or "未安装可选的外置 flash_attn"
        if reason:
            print(f"[{job.name}] SKIP {reason}")
            rec: REPORT = {"name": job.name, "exit": None, "status": "SKIP", "reason": reason,
                           "command": describe(job), "runs": []}
        else:
            rec = run_job(job, a.engine, batch)
            rc = rec["exit"]
            if job.name == "preflight" and rc == 0:
                if len(rec["runs"]) == 1:
                    prepared = inspect_run(batch / rec["runs"][0])["summary"] or {}
                if not prepared or prepared.get("errors"):
                    rc = 1
                else:
                    values = set(prepared["models"].values())
                    if "INVALID" in values:
                        rc = 1
                    elif values.intersection(("MISSING", "NEEDS_BUILD")):
                        rc = 3
                report["preflight"] = prepared
            rec["status"] = statuses.get(rc, "FAIL") if job.name == "preflight" or job.needs else (
                "PASS" if rc == 0 else "CANCELLED" if rc == 130 else "FAIL")
            if job.name == "preflight" and (not prepared or prepared.get("errors")):
                halt = "环境预检失败"
            if rec["status"] == "DEGRADED":
                halt = "正式采样超过时间预算，停止本批后续负载"
            if not halt and job.name.startswith("quick-") and rc:
                halt = "单张预试未通过"
        report["jobs"].append(rec)
        save(batch / "run.json", report)
        if rec["exit"] == 130:
            break


def capture(a: argparse.Namespace, engine: Path) -> Path:
    out = engine / "outputs"
    out.mkdir(exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix=f"test-{SERIES}-{time.strftime('%Y%m%d-%H%M%S')}-", dir=out))
    print(f"本地记录 {batch}", flush=True)
    old = bool(a.collect)
    state = snapshot(engine)
    report: REPORT = {
        "series": SERIES, "id": batch.name, "platform": a.platform, "mode": "import" if old else "run",
        "started": now(), "review": "PENDING", "note": a.note, "jobs": [], "runs": {},
        "runner_sha256": sha(Path(__file__)),
        "engine": {"head": a.engine_sha, "changes": None} if old else state,
        "collection_host" if old else "environment": environment(),
    }
    if old:
        report["collection_checkout"] = state
    record = batch / "run.json"
    save(record, report)
    if old:
        for i, src in enumerate(a.collect):
            copy_run(src, batch / src.name)
            rc = a.exits[i] if a.exits else None
            report["jobs"].append({"name": "import", "exit": rc, "runs": [src.name]})
            save(record, report)
    else:
        execute(a, batch, report)
        report["engine_end"] = snapshot(engine)
    for p in sorted(batch.glob("longrun-*")):
        run_files(p)
        info = report["runs"][p.name] = inspect_run(p)
        if info["missing"] or not info["summary"] or info["invalid_lines"]:
            print(f"记录不完整，保留现场 {p.name}", file=sys.stderr)
        if not old and (info["missing"] or not info["summary"] or info["invalid_lines"]
                        or info.get("interrupt_pending")):
            for job in report["jobs"]:
                if p.name in job["runs"] and job["status"] == "PASS":
                    job.update(status="FAIL", reason="任务退出成功但记录不完整")
        for label, reason in info.get("interrupt_pending", {}).items():
            print(f"{p.name} {label} {reason}", file=sys.stderr)
    report["ended"] = now()
    save(record, report)
    (batch / "commit.txt").write_text(message(report), encoding="utf-8")
    save(batch / "files.json", payload(batch, report, seal=True))
    return batch


def payload(batch: Path, report: REPORT, *, seal: bool = False) -> dict[str, str]:
    require(report.get("series") == SERIES, f"仅支持 test/{SERIES} 批次，请核对运行器版本")
    require(BATCH_NAME.fullmatch(batch.name) is not None and report.get("id") == batch.name
            and bool(report.get("ended")), "需要完整的本地批次目录")
    require(report.get("platform") in {"gentoo", "wsl2", "linux"}, "未知平台")
    files = {"run.json", "commit.txt"}
    if report["mode"] == "run":
        files.update(j["name"] + ".log.gz" for j in report["jobs"] if j.get("status") != "SKIP")
    require(not batch.is_symlink() and all(not f.is_symlink() for f in batch.iterdir()),
            "批次内含软链接")
    expected = files | set(report["runs"]) | (set() if seal else {"files.json"})
    require({f.name for f in batch.iterdir()} == expected, "批次文件清单不符")
    require(all(f in {"run.json", "commit.txt"} or re.fullmatch(r"[a-z0-9-]+\.log\.gz", f)
                for f in files), "控制台文件名异常")
    for name in report["runs"]:
        files.update(str(p.relative_to(batch)) for p in run_files(batch / name))
    hashes = {rel: sha(batch / rel) for rel in sorted(files)}
    if not seal:
        manifest = batch / "files.json"
        require(json.loads(manifest.read_text(encoding="utf-8")) == hashes, "本地记录已变化，停止归档")
        hashes["files.json"] = sha(manifest)
    return hashes


def stage(work: Path, batch: Path, report: REPORT) -> None:
    src = payload(batch, report)
    base, verify = archive_layout(work)
    platform_root = base / report["platform"]
    session = platform_root / "sessions" / batch.name
    original = set(git(work, "ls-files", "-z").strip("\0").split("\0"))
    require("SHA256SUMS" in original and str(verify) in original, "archive 缺少跟踪的校验文件")
    if (work / LAYOUT_FILE).exists():
        require(LAYOUT_FILE in original, "archive 布局清单未跟踪")
    for rel in (base, platform_root, session.parent):
        require((work / rel).resolve() == work / rel, f"拒绝归档路径中的软链接 {rel}")
    (work / session).mkdir(parents=True)
    added: dict[str, str] = {}
    for name in report["runs"]:
        copy_run(batch / name, work / platform_root / name)
    for rel, digest in src.items():
        dst = (platform_root if "/" in rel else session) / rel
        if "/" not in rel:
            shutil.copyfile(batch / rel, work / dst)
        require(sha(work / dst) == digest, f"复制后校验失败 {dst}")
        added[str(dst)] = digest

    index = base / "RUNS.txt"
    if report["runs"]:
        ids: set[str] = set()
        for path in original | set(added):
            if path.startswith(f"{base}/"):
                parts = Path(path).relative_to(base).parts
                if len(parts) >= 3 and RUN_NAME.fullmatch(parts[1]):
                    ids.add("/".join(parts[:2]))
        (work / index).write_text("".join(s + "\n" for s in sorted(ids)), encoding="utf-8")
        added[str(index)] = sha(work / index)

    manifest = work / "SHA256SUMS"
    require(not manifest.is_symlink(), "校验清单不能是软链接")
    sums: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name not in sums, f"校验清单重复 {name}")
        sums[name] = digest
    require(set(sums) == original - {"SHA256SUMS"}, "archive 原校验清单覆盖不全")
    if str(index) in original and report["runs"]:
        previous = git(work, "show", "HEAD:" + str(index))
        require(set(previous.splitlines()) <= ids, "原 RUNS.txt 含其他记录")
    sums.update(added)
    manifest.write_text("".join(f"{sums[n]}  {n}\n" for n in sorted(sums)), encoding="utf-8")
    git(work, "add", "-f", "--", str(session), "SHA256SUMS",
        *([str(index)] if report["runs"] else []),
        *(str(platform_root / name) for name in report["runs"]))
    staged = set(git(work, "diff", "--cached", "--name-only", "-z").strip("\0").split("\0"))
    require(staged == set(added) | {"SHA256SUMS"}, "暂存范围不符，请检查忽略规则或重名文件")
    sp.run(["git", "diff", "--cached", "--check"], cwd=work, check=True)
    sp.run([sys.executable, "-B", str(verify)], cwd=work, check=True)
    require(set(sums) == set(git(work, "ls-files", "-z").strip("\0").split("\0")) - {"SHA256SUMS"},
            "校验清单与跟踪路径不符")


def check_origin(repo: Path, head: str) -> None:
    allowed = {"https://github.com/redsky0802/T2IEngine-archive",
               "git@github.com:redsky0802/T2IEngine-archive",
               "ssh://git@github.com/redsky0802/T2IEngine-archive"}
    for flag in ([], ["--push"]):
        url = git(repo, "remote", "get-url", *flag, "--all", "origin")
        require(url.removesuffix(".git") in allowed, "推送仅支持指定 archive 的唯一 GitHub origin")
    remote = git(repo, "ls-remote", "origin", "refs/heads/master").split()
    require(bool(remote) and remote[0] == head, "远端 master 与本地不一致，请核对后再操作")


def publish(repo: Path, batch: Path, report: REPORT, push: bool) -> None:
    require(Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo,
            "请选择 T2IEngine-archive 仓库根目录")
    archive_layout(repo)
    branch = git(repo, "branch", "--show-current")
    head = git(repo, "rev-parse", "HEAD")
    require(bool(branch) and not git(repo, "status", "--porcelain"), "archive 需要干净的本地分支")
    if push:
        require(branch == "master", "只推送 archive master")
        check_origin(repo, head)
    print(f"归档到 {repo} 分支 {branch}，正在独立工作树中校验", flush=True)
    with tempfile.TemporaryDirectory(prefix="t2i-check-") as tmp:
        work = Path(tmp).resolve() / "archive"
        git(repo, "worktree", "add", "--quiet", "--detach", str(work), head)
        try:
            stage(work, batch, report)
            git(work, "commit", "-m", message(report))
            commit = git(work, "rev-parse", "HEAD")
            require(git(repo, "rev-parse", "HEAD") == head
                    and git(repo, "branch", "--show-current") == branch
                    and not git(repo, "status", "--porcelain"), "归档期间分支或工作树有变化")
            git(repo, "merge", "--ff-only", commit)
            require(git(repo, "rev-parse", "HEAD") == commit, "本地提交核查失败")
        finally:
            git(repo, "worktree", "remove", "--force", str(work))
    print(f"archive 本地提交 {commit}", flush=True)
    if push:
        check_origin(repo, head)
        git(repo, "-c", "push.followTags=false", "push", "origin", commit + ":refs/heads/master")
        check_origin(repo, commit)
        print("远端 master 已回读核对", commit)


def menu(a: argparse.Namespace, root: Path) -> None:
    width = max(map(len, MENU))
    print(f" 0  {'collect':{width}}  导入保留的现场（不重跑）")
    names = list(MENU)
    for i, name in enumerate(names, 1):
        print(f"{i:2}  {name:{width}}  {MENU[name]}")

    selection = input("选编号或名称，空格分隔，回车退出 > ").lower().replace(",", " ").split()
    if not selection:
        raise SystemExit(0)
    if selection in (["0"], ["collect"]):
        choices = sorted(p for p in (root / "outputs").glob("longrun-*")
                         if RUN_NAME.fullmatch(p.name) and not p.is_symlink() and p.is_dir())
        require(bool(choices), "outputs/ 下没有旧长测，其他路径可用 --collect 指定")
        width = max(len(p.name) for p in choices)
        digits = len(str(len(choices)))
        for i, path in enumerate(choices, 1):
            stamp = time.strftime("%F %T", time.localtime(path.stat().st_mtime))
            print(f"{i:>{digits}}  {path.name:{width}}  {stamp}")
        picks = input("输入要导入的编号，按退出码顺序排列 > ").split()
        require(bool(picks) and all(s.isdigit() and 1 <= int(s) <= len(choices) for s in picks),
                "需要有效目录编号")
        a.collect = [choices[int(s) - 1] for s in picks]
        if a.engine_sha:
            print("原测试提交", a.engine_sha)
        else:
            a.engine_sha = input("测试时引擎 SHA，未知留空 > ").strip() or None
        if not a.exits:
            a.exits = input("按所选目录顺序填写退出码，空格分开，未知填 ?，全部未知留空 > ").split()
        a.note = a.note or input("测试时的改动、V1/V3 中断阶段等备注，可留空 > ").strip()
    else:
        a.tests = [names[int(s) - 1] if s.isdigit() and 1 <= int(s) <= len(names) else s
                   for s in selection]
        if a.tests == ["custom"]:
            print("  ".join(f"{key} {desc}" for key,desc in FLOWS.items()))
            a.tests = input("输入工作流名称，空格分隔 > ").lower().split()
            require(bool(a.tests) and all(s in FLOWS for s in a.tests), "无效工作流")
            a.profiles = input("配置 zit / k2t / original / bf16 / fp8，回车默认 > ").lower().split() or None
        require(bool(a.tests) and all(s in SUITES or s == "all" for s in a.tests), "无效测试项目")
    print("归档平台", a.platform)
    if not a.plan and not a.commit:
        action = input("仅本地保存 [回车] / 提交 archive [c] / 提交并推送 [p] > ").strip().lower()
        require(action in {"", "c", "p"}, "无效选项")
        a.commit, a.push = bool(action), action == "p"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"test/{SERIES} 工作流运行器。无参数时开启交互菜单。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tests", nargs="+", type=str.lower, choices=["all", *SUITES])
    mode.add_argument("--collect", nargs="+", type=Path, help="导入指定的旧长测目录，不重新运行")
    mode.add_argument("--resume", type=Path, help="将保存在 outputs/ 下的批次提交，无需重跑")
    parser.add_argument("--engine", type=Path, default=Path.cwd(), help="引擎目录，默认当前目录")
    parser.add_argument("--archive", type=Path, help="默认引擎同级 T2IEngine-archive")
    parser.add_argument("--platform", choices=["gentoo", "wsl2", "linux"], default=host())
    parser.add_argument("--note", default="", help="追加环境说明、历史改动和人工操作")
    parser.add_argument("--engine-sha", help="仅导入，填写原始引擎提交号")
    parser.add_argument("--exits", nargs="+", help="仅导入，按顺序填写退出码，未知填 ?")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, help="仅选择指定的样例派生配置")
    parser.add_argument("--build-missing", action="store_true", help="按需离线制作缺失的成品，绝不覆盖")
    parser.add_argument("--allow-large", action="store_true", help="显式允许 WSL2 大图专项")
    parser.add_argument("--max-sample-seconds", type=float, help="正式单张同步采样时间预算，0 关闭")
    parser.add_argument("--rounds", type=int, default=3, help="稳定性轮数或基准热运行次数")
    parser.add_argument("--cases", nargs="+", type=str.upper, choices=[f"V{i}" for i in range(1, 7)],
                        help="W9 / 预览选 V1–V6，interrupt 仅选 V1 或 V3，默认两项")
    parser.add_argument("--w9-rounds", type=int, default=1)
    parser.add_argument("--w10-rounds", type=int, default=5)
    parser.add_argument("--max-rss-growth-mib", type=int, help="可选 W10 RSS 增长上限")
    parser.add_argument("--compile", choices=["none", "default", "extreme"])
    parser.add_argument("--compile-scope", choices=["auto", "full", "block"])
    parser.add_argument("--plan", "--dry-run", action="store_true", help="只列计划，不运行、写入或推送")
    parser.add_argument("--commit", action="store_true", help="校验后在 archive 本地创建提交")
    parser.add_argument("--push", action="store_true", help="需配合 --commit，推送 archive master")
    a = parser.parse_args()
    a.engine = a.engine.expanduser().resolve()
    a.archive = (a.archive or a.engine.parent / "T2IEngine-archive").expanduser().resolve()
    require(not a.push or a.commit, "--push 需要 --commit")
    if not any((a.collect, a.tests, a.resume)):
        require(sys.stdin.isatty(), "非交互模式请指定 --tests、--collect 或 --resume")
        menu(a, a.engine)
    require(not (a.exits or a.engine_sha) or bool(a.collect), "历史信息只适用于 --collect")
    require(not a.profiles or (set(a.profiles) <= set(PROFILES)
            and len(a.profiles) == len(set(a.profiles))), "配置未知或重复")
    if a.max_sample_seconds is None:
        a.max_sample_seconds = 60.0 if a.platform == "wsl2" else 0.0
    require(0 <= a.max_sample_seconds < float("inf") and a.rounds >= 1, "时间预算或轮数非法")
    if a.tests:
        if a.profiles:
            require(bool(set(a.tests).intersection((*FLOWS, "quick","full","stability","benchmark","all"))),
                    "--profiles 只用于工作流")
        if host() == "wsl2" and not a.plan:
            require(a.platform == "wsl2", "WSL2 不能以其他平台运行")
        if a.platform == "wsl2" and set(a.tests).intersection(DIAGNOSTICS):
            require(a.allow_large, "WSL2 原尺寸历史专项需显式 --allow-large")
        if a.compile_scope or a.cases:
            require(bool(set(a.tests).intersection((*DIAGNOSTICS, "preview"))),
                    "编译范围和旧编号只适用于显式历史专项")
        plan(a.tests, a.platform, a.profiles, a.allow_large)
    require(a.w9_rounds >= 1 and a.w10_rounds >= 1, "轮数必须为正数")
    if a.max_rss_growth_mib is not None:
        require(a.max_rss_growth_mib > 0 and a.w10_rounds >= 3 and a.rounds >= 3, "RSS 上限需大于零且 W10 至少三轮")
    if a.cases:
        require(bool(set(a.tests or []) & {"w9", "preview", "interrupt"}),
                "--cases 只适用于 W9、预览和中断恢复")
        require(len(set(a.cases)) == len(a.cases), "--cases 不能重复")
        if "interrupt" in a.tests:
            require(set(a.cases).issubset(INTERRUPT_CASES), "中断恢复只支持 V1、V3")
    if a.collect:
        a.collect = [p.expanduser().absolute() for p in a.collect]
        require(len({p.name for p in a.collect}) == len(a.collect), "所选目录重名")
        require(not a.engine_sha or bool(re.fullmatch("[0-9a-fA-F]{7,40}", a.engine_sha)), "SHA 格式错误")
        if a.exits:
            require(len(a.exits) == len(a.collect), "每个旧目录对应一个退出码，未知填 ?")
            a.exits = [None if v == "?" else int(v) for v in a.exits]
            require(all(v is None or 0 <= v <= 255 for v in a.exits), "退出码不在 0–255 范围")
    return a


def main() -> int:
    a = parse()
    root = a.engine
    require((root / "tests/longrun/common.py").is_file() and (root / "src/k2t.py").is_file(),
            "请在引擎根目录运行，或使用 --engine")
    if a.tests:
        print("本机资源（仅检查入口文件）", inventory(Path.home()),
              "env.sh", (Path.home() / ".config/t2iengine/env.sh").is_file())
    if a.plan:
        print(f"测试集 test/{SERIES}，本地 outputs/test-{SERIES}-*")
        if a.archive.is_dir():
            layout = archive_layout(a.archive)
            platform_name = a.platform
            if a.resume:
                source = a.resume.expanduser() / "run.json"
                platform_name = json.loads(source.read_text(encoding="utf-8"))["platform"]
            print("归档", layout.base / platform_name, "校验", layout.verify)
        else:
            print("未找到 archive，提交时识别布局")
        if a.tests:
            for job in jobs(a, Path(f"outputs/test-{SERIES}-<batch>")):
                print(job.name, describe(job))
        else:
            print("已有记录", *(a.collect or [a.resume]))
        print("目标", a.archive if a.commit else root / "outputs", "推送", a.push)
        return 0
    batch = a.resume.expanduser().absolute() if a.resume else capture(a, root)
    report = json.loads((batch / "run.json").read_text(encoding="utf-8"))
    if a.resume:
        payload(batch, report)
    print(message(report), flush=True)
    codes = {j["exit"] for j in report["jobs"]}
    if not a.resume and report["mode"] == "run" and 130 in codes:
        print("运行已取消，仅保存到本地", batch)
        return 130
    if a.commit:
        print("本地记录已保留，归档失败可用 --resume", batch, "--commit", flush=True)
        publish(a.archive, batch, report, a.push)
    else:
        print("仅本地保存", batch)
    if report["mode"] == "import":
        return 0
    if 130 in codes:
        return 130
    statuses = {j["status"] for j in report["jobs"]}
    if "FAIL" in statuses:
        return 1
    if "DEGRADED" in statuses:
        return 4
    return 3 if statuses.intersection({"LIMITED", "SKIP"}) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, sp.CalledProcessError, EOFError) as exc:
        sys.exit(f"操作未完成：{exc}")
    except KeyboardInterrupt:
        sys.exit(130)
