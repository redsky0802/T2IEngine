#!/usr/bin/env python3
"""Run or import long tests and archive each batch with its evidence."""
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

# This identifies the test suite. The collector can be installed after the run.
SERIES = "0007"
BASE = Path("results/test") / SERIES
PYTHON = [sys.executable, "-B", "-u"]
RUN_NAME = re.compile(r"longrun-(vae|switch)-[a-zA-Z0-9_-]+")
BATCH_NAME = re.compile(rf"test-{SERIES}-[a-zA-Z0-9_-]+")
GROUPS = {
    "config": "runtime k2t_config session",
    "models": "models lora lora_models",
    "pipeline": "pipeline compile k2t",
    "memory": "vram preflight k2t_vae",
    "ops": "k2t_text k2t_fp8 k2t_a32 k2t_aw64",
    "longrun": "longrun runner",
}
SUITES = {
    "env": "pip check 和 Bash 环境测试",
    "zuban": "tests 普通、严格检查",
    "unit": "默认 CPU 单测",
    "inductor": "完整单测，启用 CPU Inductor",
    "preview": "W9、W10 预览，不加载模型",
    "aw64": "AW64 实卡往返",
    "w9": "K2T VAE，默认 V1–V6",
    "w10": "ZIT / K2T 切换，默认 5 轮",
    "interrupt": "自动中断恢复，可单选 V1 采样或 V3 解码",
    "strict": "全仓 Zuban 严格检查（独立项目）",
    "config": "配置与会话", "models": "模型与 LoRA", "pipeline": "推理与编译",
    "memory": "显存与解码", "ops": "K2T 算子", "longrun": "长测入口单测",
}
BUNDLE = ["env", "zuban", "inductor", "preview", "aw64", "interrupt", "w9", "w10"]
INTERRUPT_CASES = ("V1", "V3")
REPORT = dict[str, Any]
DEVICE_PROBE = """import json, torch
cuda = torch.cuda
gpu = cuda.is_available()
print(json.dumps(dict(torch=torch.__version__, hip=torch.version.hip,
    gpu=cuda.get_device_name() if gpu else None,
    free_total_bytes=cuda.mem_get_info() if gpu else None)))
"""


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


def jobs(a: argparse.Namespace, dest: Path) -> list[Job]:
    tasks = list(dict.fromkeys(s for name in a.tests for s in (BUNDLE if name == "all" else [name])))
    opts = [part for key in ("k2t", "compile", "compile_scope") if (v := getattr(a, key))
            for part in ("--" + key.replace("_", "-"), v)]
    vae = PYTHON + ["-m", "tests.longrun.vae", *opts]
    targets = [case for case in (a.cases or INTERRUPT_CASES) if case in INTERRUPT_CASES]
    interrupt = vae + ["--cases", *targets, "--retry-interrupt",
                       "--rounds", str(a.w9_rounds)]
    switch = PYTHON + ["-m", "tests.longrun.switch", *opts]
    if a.zit:
        switch += ["--zit", a.zit]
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
        "env": [Job("pip", PYTHON + ["-m", "pip", "check"]), Job("env", ["bash", "tests/test_env.sh"]),
                Job("device", PYTHON + ["-c", DEVICE_PROBE])],
        "zuban": [Job("zuban", ["zuban", "check", "tests"]),
                  Job("zuban-strict", ["zuban", "check", "--strict", "tests"])],
        "strict": [Job("strict", ["zuban", "check", "--strict", "."])],
        "unit": [Job("unit", full)],
        "inductor": [Job("inductor", full, "T2I_TEST_INDUCTOR")],
        "aw64": [Job("aw64", unit + ["-v", "tests.test_k2t_aw64.AW64Tests.test_device_roundtrips"],
                     "T2I_TEST_AW64")],
        "preview": [Job("preview-w9", vae + ["--dry-run"]), Job("preview-w10", switch + ["--dry-run"])],
        "w9": [Job("w9", vae + out)], "w10": [Job("w10", switch + out)],
        "interrupt": [Job("interrupt", interrupt + out)] if targets else [],
    }
    for key, group in GROUPS.items():
        commands[key] = [Job(key, unit + ["-v"] + [f"tests.test_{s}" for s in group.split()])]
    return [job for name in tasks for job in commands[name] if not (name == "unit" and "inductor" in tasks)]


def describe(job: Job) -> str:
    return (job.flag + "=1 " if job.flag else "") + shlex.join(job.argv)


def run_job(job: Job, engine: Path, folder: Path) -> REPORT:
    print(f"\n[{job.name}] {describe(job)}", flush=True)
    if job.name == "interrupt":
        print("自动发送 SIGINT 并重跑，无需按键。按 Ctrl-C 将取消整个批次。", flush=True)
    env = os.environ.copy()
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
                    if job.name == "interrupt" and sig == signal.SIGINT:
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
        lines.append(f"{job['name']} exit={rc if rc is not None else 'unknown'} " +
                     " ".join(job["runs"]))
    return "\n".join(s.rstrip() for s in lines) + "\n"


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
    elif (set(a.tests) & {"all", "aw64", "w9", "w10", "interrupt"}
          and (os.getenv("MIOPEN_FIND_MODE"), os.getenv("MIOPEN_DEBUG_DISABLE_FIND_DB")) != ("FAST", "1")):
        print("提示：当前 MIOpen 设置与 FAST / 1 基线不同，请核对 env 入口。", file=sys.stderr)
    record = batch / "run.json"
    save(record, report)
    if old:
        for i, src in enumerate(a.collect):
            copy_run(src, batch / src.name)
            rc = a.exits[i] if a.exits else None
            report["jobs"].append({"name": "import", "exit": rc, "runs": [src.name]})
            save(record, report)
    else:
        for job in jobs(a, batch):
            rec = run_job(job, engine, batch)
            report["jobs"].append(rec)
            save(record, report)
            if rec["exit"] == 130:
                break
        report["engine_end"] = snapshot(engine)
    for p in sorted(batch.glob("longrun-*")):
        run_files(p)
        info = report["runs"][p.name] = inspect_run(p)
        if info["missing"] or not info["summary"] or info["invalid_lines"]:
            print(f"记录不完整，保留现场 {p.name}", file=sys.stderr)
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
        files.update(j["name"] + ".log.gz" for j in report["jobs"])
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
    platform_root = BASE / report["platform"]
    session = platform_root / "sessions" / batch.name
    original = set(git(work, "ls-files", "-z").strip("\0").split("\0"))
    require("SHA256SUMS" in original and "tools/verify.py" in original, "archive 缺少校验文件")
    for rel in (BASE, platform_root, session.parent):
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

    index = BASE / "RUNS.txt"
    if report["runs"]:
        ids = {"/".join(Path(s).parts[3:5]) for s in original | set(added)
               if s.startswith(str(BASE) + "/") and len(Path(s).parts) > 5
               and RUN_NAME.fullmatch(Path(s).parts[4])}
        require(not (work / index).is_symlink(), "索引不能是软链接")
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
    sp.run([sys.executable, "-B", "tools/verify.py"], cwd=work, check=True)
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
    require(Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo and
            (repo / "patches/test/README.md").is_file(), "请选择 T2IEngine-archive 仓库根目录")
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
    width = max(map(len, SUITES))
    print(f" 0  {'collect':{width}}  导入保留的现场（不重跑）")
    names = list(SUITES)
    for i, name in enumerate(names, 1):
        print(f"{i:2}  {name:{width}}  {SUITES[name]}")
    print(f"    {'all':{width}}  " + " ".join(BUNDLE))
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
        require(all(s in SUITES or s == "all" for s in a.tests), "无效测试项目")
        if a.tests == ["interrupt"] and not a.cases:
            pick = input("中断项目 V1 / V3，回车两项都测 > ").strip().upper()
            a.cases = pick.replace(",", " ").split() or None
    print("归档平台", a.platform)
    if not a.plan and not a.commit:
        action = input("仅本地保存 [回车] / 提交 archive [c] / 提交并推送 [p] > ").strip().lower()
        require(action in {"", "c", "p"}, "无效选项")
        a.commit, a.push = bool(action), action == "p"


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"test/{SERIES} 运行器，自动中断并恢复。无参数时开启交互菜单。")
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
    parser.add_argument("--k2t")
    parser.add_argument("--zit")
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
    require(a.w9_rounds >= 1 and a.w10_rounds >= 1, "轮数必须为正数")
    if a.max_rss_growth_mib is not None:
        require(a.max_rss_growth_mib > 0 and a.w10_rounds >= 3, "RSS 上限需大于零且 W10 至少三轮")
    if a.cases:
        require(bool(set(a.tests or []) & {"all", "w9", "preview", "interrupt"}),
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
    if a.plan:
        print(f"测试集 test/{SERIES}，本地 outputs/test-{SERIES}-*，归档 {BASE / a.platform}")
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
    if codes - {0, 3}:
        return 1
    return 3 if 3 in codes else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, sp.CalledProcessError, EOFError) as exc:
        sys.exit(f"操作未完成：{exc}")
    except KeyboardInterrupt:
        sys.exit(130)
