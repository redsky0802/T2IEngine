"""每个工作流只对稳定的行为作断言。派生配置与输出均在本批隔离。"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageChops, ImageStat

from tests.acceptance.fixtures import PROMPTS, synthetic, task, verify, write_config
from tests.acceptance.observe import Limited, ObservedSession, observe
from tests.engine import PipelineConfig, main, pipeline
from tests.events import record
from tests.longrun.vae import MeasuredK2T


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verified(root: Path, cfg: PipelineConfig) -> dict[str, str]:
    pixels = verify(cfg)
    record(root, "verified", case=cfg.outdir.name, rgb_sha256=pixels)
    return pixels


def replay(root: Path, cfg: PipelineConfig) -> None:
    """使用独立 Python 进程，第二次只从首次生成的 TOML 改变输出目录。"""
    first = replace(cfg, prompts=PROMPTS.copy(), seeds=[42, 43], count=2)
    inputs = root / "inputs"
    path = inputs / "batch.toml"
    write_config(path, first)

    def run(source: Path) -> None:
        cmd = [sys.executable, "-B", "-u", "src/main.py", "-c", str(source)]
        with (root / "engine.log").open("ab") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)

    run(path)
    ref = verified(root, first)
    archive = first.outdir / f"{cfg.prefix}.toml"
    second = PipelineConfig.from_toml_dict(tomllib.loads(archive.read_text()), archive.parent)
    second.outdir = root / "replay"
    path = inputs / "replay.toml"
    write_config(path, second)
    run(path)
    require(verified(root, second) == ref, "重放像素与首次任务不符")


def interactive(
    root: Path,
    jobs: list[PipelineConfig],
    session: ObservedSession,
    *,
    phase: str = "",
    backend: str = "",
) -> None:
    """驱动真正的 main()，按 r 前改写临时任务文件，不替用户执行 close 或重新加载。"""
    path = root / "inputs" / "job.toml"
    pending = iter(jobs)
    sent = 0

    def command(prompt: str = "") -> str:
        nonlocal sent
        cfg = next(pending, None)
        if cfg is None:
            return "q"
        if phase and sent == 1:
            require(session.closed == 1, "自动中断后未回到已释放的交互会话")
            require(not session.loaded, "首次任务未中断")
            record(root, "closed", case="interrupted")
        write_config(path, cfg)
        sent += 1
        return str(path) if sent == 1 else "r"

    with (
        observe(session, phase, backend),
        patch("builtins.input", new=command),
        patch.object(sys, "argv", ["src/main.py"]),
    ):
        main()
    require(sent == len(jobs), "交互入口意外提前退出")
    require(session.closed == sum(session.loaded) + int(bool(phase)), "创建和关闭次数不符")


def recover(root: Path, cfg: PipelineConfig, phase: str, limit: float) -> None:
    reference = ObservedSession(root, limit)
    interactive(root, [cfg], reference)
    pixels = verified(root, cfg)
    first, retry = (replace(cfg, outdir=root / name) for name in ("interrupted", "retry"))
    session = ObservedSession(root, limit)
    interactive(root, [first, retry], session, phase=phase)
    require(session.loaded == [True], "未通过 r 重新加载")
    require({p.name for p in first.outdir.iterdir()} == {"k2t.toml"}, "首批中断现场异常")
    interrupted = tomllib.loads((first.outdir / "k2t.toml").read_text())
    retried = tomllib.loads((retry.outdir / "k2t.toml").read_text())
    for data in (interrupted, retried):
        del data["generation"]["outdir"]
    require(interrupted == retried, "首轮与重读任务参数不一致")
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
    trace = [r["event"] for r in rows if r["event"] in ("inject", "interrupted", "closed")]
    require(trace == ["inject", "interrupted", "closed"], "未发生唯一的目标中断或未释放")
    require(verified(root, retry) == pixels, "恢复输出与未中断参照不符")
    record(root, "recovered", phase=phase, command="r", loaded=True, same_pixels=True)


def compare_decode(
    root: Path, job: PipelineConfig, reference: dict[str, str], pixels: dict[str, str]
) -> None:
    """批量和分片会改变舍入顺序。逐张核对种子归属，并保存 RGB 绝对误差。"""
    if reference == pixels:
        record(root, "compare", case=job.outdir.name, exact=True)
        return
    distances: dict[str, dict[str, float]] = {}
    for name in pixels:
        row = distances[name] = {}
        with Image.open(job.outdir / name) as pic:
            sample = pic.convert("RGB")
            for source in reference:
                with Image.open(root / "serial" / source) as base:
                    difference = ImageChops.difference(sample, base.convert("RGB"))
                    row[source] = sum(ImageStat.Stat(difference).mean) / 3
    record(root, "compare", case=job.outdir.name, exact=False, rgb_mae=distances)
    for name, errors in distances.items():
        require(
            all(errors[name] < err for other, err in errors.items() if other != name),
            f"解码输出未唯一匹配对应的串行参照 {name}",
        )


def decode(root: Path, cfg: PipelineConfig) -> None:
    """复用三份确定性的 CPU latent，分别解码，避免反复运行 DiT。"""
    engine = MeasuredK2T()
    engine.load(cfg)
    try:
        # 三份独立且可辨认的合成潜变量。K2T 每个 16×16 图像块对应一个 64 维 token。
        shape = (1, cfg.width * cfg.height // 256, 64)
        latents = [
            (
                s,
                "tram",
                torch.randn(
                    shape, generator=torch.Generator().manual_seed(s), dtype=engine.pipe.vae.dtype
                ),
            )
            for s in (42, 43, 44)
        ]
        record(root, "latents", source="synthetic", shape=shape, seeds=[42, 43, 44])
        reference: dict[str, str] = {}
        for name, parallel, tiled in (
            ("serial", False, False),
            ("parallel", True, False),
            ("tiled", True, True),
        ):
            if tiled and max(cfg.width, cfg.height) <= 512:
                record(root, "skip", case=name, reason="没有超过分片阈值")
                continue
            opts = replace(cfg.runtime.vae, tiling=tiled, parallel=parallel)
            job = replace(
                cfg,
                outdir=root / name,
                count=3,
                seeds=[42, 43, 44],
                runtime=replace(cfg.runtime, vae=opts).resolved(cfg.model_type, cfg.k2t),
            )
            job.outdir.mkdir()
            job.dump_toml()
            engine.begin_attempt(None, False)
            vae = engine.pipe.vae
            if tiled:
                vae.enable_tiling()
            else:
                vae.disable_tiling()
            with pipeline._resident(vae):
                engine._decode_and_save(job, opts, latents)
            job.dump_toml(is_final=True)
            record(
                root,
                "decode",
                case=name,
                attempts=engine.attempts,
                batches=engine.batches,
                usable_bytes=engine.usable,
                retries=engine.retries,
                ooms=engine.ooms,
                peak_mib=engine.peak_alloc,
                reserved_mib=engine.peak_reserved,
            )
            require(
                sum(engine.batches) == 3
                and engine.batches == engine.attempts
                and not (engine.retries or engine.ooms),
                "解码批次、重试或 OOM 异常",
            )
            pixels = verified(root, job)
            if not parallel:
                require(engine.batches == [1, 1, 1], "串行解码没有逐张执行")
                reference = pixels
            else:
                compare_decode(root, job, reference, pixels)
                if max(engine.batches) == 1:
                    raise Limited("可用预算只允许单张，未覆盖并行路径")
    finally:
        engine.close()


def workflow(args: argparse.Namespace, root: Path) -> None:
    def make(profile: str, name: str) -> PipelineConfig:
        return task(
            profile,
            root / name,
            args.size,
            1024 if args.size == 768 else args.size,
            args.steps,
            args.compile,
        )

    profile = args.profiles[0]
    first = make(profile, "first")
    flow = args.flow
    if flow == "replay":
        replay(root, first)
        return
    if flow == "decode":
        decode(root, first)
        return
    if flow == "recover":
        recover(root, first, args.variant, args.max_sample_seconds)
        return
    session = ObservedSession(root, args.max_sample_seconds, args.max_rss_growth_mib)
    jobs = [first]
    expected = [True]
    with tempfile.TemporaryDirectory() as temp:
        if flow == "session":
            resized = replace(first, width=384, outdir=root / "resize")
            jobs.extend(
                [
                    replace(
                        first, prompts={"boat": PROMPTS["boat"]}, seeds=[43], outdir=root / "change"
                    ),
                    resized,
                    replace(
                        resized,
                        outdir=root / "tiling",
                        runtime=replace(resized.runtime, vae=replace(resized.runtime.vae, tiling=True)),
                    ),
                ]
            )
            expected.extend([False] * 3)
            for name in [*args.profiles[1:], profile]:
                jobs.append(make(name, f"switch-{name}"))
                expected.append(True)
        elif flow == "lora":
            a, b, *extra = synthetic(first, Path(temp))
            record(root, "adapters", source="synthetic", sha256=[s.sha256 for s in (a, b, *extra)])
            zeros = tuple(replace(s, weight=0.0) for s in (a, b, *extra))
            for label, adapters, rebuild in [
                ("one", (a,), True),
                ("weight", (replace(a, weight=0.5),), False),
                ("restore", (a,), False),
                ("stack", (a, b, *extra), True),
                ("zero", (a, *zeros[1:]), True),
                ("remove", (a,), False),
                ("all-zero", zeros, True),
                ("base", (), False),
            ]:
                jobs.append(replace(first, outdir=root / label, loras=adapters))
                expected.append(rebuild)
        elif flow == "stability":
            jobs = [make(p, f"{i:03}-{p}") for i in range(1, args.rounds + 1) for p in args.profiles]
            expected = [True] * len(jobs)
        elif flow == "benchmark":
            jobs.extend(make(profile, f"warm-{i:03}") for i in range(1, args.rounds + 1))
            expected.extend([False] * args.rounds)
        interactive(root, jobs, session, backend=args.variant if flow == "attention" else "")
        require(session.loaded == expected, f"管线加载与复用异常 {session.loaded}")
        pictures = [verified(root, cfg) for cfg in jobs]
        if flow == "session":
            require(pictures[0] == pictures[-1], "回切后没有恢复原图")
        if flow == "lora":
            signals = session.samples
            require(
                signals["first"] != signals["one"]
                and signals["one"] != signals["weight"]
                and signals["stack"] != signals["zero"],
                "合成 LoRA 未产生预期变化",
            )
            pixels = {cfg.outdir.name: pic for cfg, pic in zip(jobs, pictures, strict=True)}
            for ref, cases in (
                ("one", ("restore", "zero", "remove")),
                ("first", ("all-zero", "base")),
            ):
                for case in cases:
                    require(signals[ref] == signals[case], f"{case} 与 {ref} 的潜变量不同")
                    require(pixels[ref] == pixels[case], f"{case} 与 {ref} 的 RGB 不同")
        if flow == "benchmark":
            rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
            for event in ("run", "sample"):
                times = [row["seconds"] for row in rows if row["event"] == event]
                require(len(times) == args.rounds + 1, "基准计时不完整")
                record(
                    root,
                    "benchmark",
                    metric=event,
                    first_seconds=times[0],
                    warm_median_seconds=statistics.median(times[1:]),
                    warm_seconds=times[1:],
                )
        if flow in ("benchmark", "stability"):
            period = len(args.profiles)
            require(
                all(image == pictures[i % period] for i, image in enumerate(pictures)),
                "同配置重复运行像素发生变化",
            )
