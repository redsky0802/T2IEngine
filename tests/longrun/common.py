"""实卡长测共用的配置、输出隔离和验收。"""

import argparse
import json
import logging
import os
import platform
import sys
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image

from tests.engine import (
    CompileMode,
    CompileScope,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    RuntimeOverrides,
    load_config,
    lock_glibc_allocator,
    verify_loras,
)

MIB = 1024**2
ROOT = Path(__file__).resolve().parents[2]


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return n


def parser(description: str, rounds: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--k2t", type=Path, default=ROOT / "k2t.toml")
    p.add_argument("--compile", type=CompileMode, choices=list(CompileMode))
    p.add_argument(
        "--compile-scope", type=CompileScope, choices=list(CompileScope),
        help="覆盖 K2T 的编译范围，切换长测中的 ZIT 仍按模板编译",
    )
    p.add_argument("--rounds", type=positive, default=rounds, help=f"重复轮数（默认 {rounds}）")
    p.add_argument("--outdir", type=Path, default=ROOT / "outputs", help="在这里创建独立结果目录")
    p.add_argument("--dry-run", action="store_true", help="只读配置、显示计划，不加载模型")
    return p


def template(
    path: Path, model: ModelType, args: argparse.Namespace | None = None
) -> PipelineConfig:
    cfg, ok = load_config(str(path.expanduser().resolve()))
    if not ok or cfg.model_type != model or not cfg.prompts:
        raise ValueError(f"{path} 需要有效的 {model} 配置和提示词")
    # 只使用第一条展开的提示词，固定键名和文件名前缀，避免覆盖日常输出。
    overrides = RuntimeOverrides(
        offload=OffloadStrategy.ASYM,
        mode=args.compile if args else None,
        scope=args.compile_scope if args and model == ModelType.K2T else None,
    )
    runtime = overrides.apply(cfg.runtime).resolved(model, cfg.k2t)
    cfg.k2t.validate(cfg.fp8_gemm, cfg.precompute_text, runtime.offload)
    return replace(
        cfg, prompts={"sample": next(iter(cfg.prompts.values()))}, prefix=model.value,
        runtime=runtime,
    )


def job(cfg: PipelineConfig, directory: Path, count: int) -> PipelineConfig:
    seed = cfg.seeds[0] if cfg.seeds else 42
    return replace(cfg, count=count, seeds=list(range(seed, seed + count)), outdir=directory)


def verify(cfg: PipelineConfig) -> None:
    expected = {f"{cfg.prefix}-{s}-sample.png" for s in cfg.seeds}
    actual = {p.name for p in cfg.outdir.glob("*.png")}
    if actual != expected:
        raise ValueError(f"图片清单不符，缺少 {expected - actual}，多出 {actual - expected}")
    for name in expected:
        with Image.open(cfg.outdir / name) as im:
            if im.format != "PNG" or im.size != (cfg.width, cfg.height):
                raise ValueError(f"{name} 格式或尺寸异常 {im.format} {im.size}")
            im.load()
    with (cfg.outdir / f"{cfg.prefix}.toml").open("rb") as stream:
        saved = tomllib.load(stream)
    expected_cfg = replace(cfg, loras=verify_loras(cfg.loras)).to_toml_dict()
    for key in ("model", "runtime", "generation", "prompts", "loras"):
        if saved.get(key) != expected_cfg.get(key):
            raise ValueError(f"归档 [{key}] 与用例不一致")


def record(root: Path, event: str, **fields: object) -> None:
    line = json.dumps({"event": event, **fields}, ensure_ascii=False)
    with (root / "results.jsonl").open("a", encoding="utf-8") as stream:
        print(line, file=stream)
    print(line, flush=True)


def start(suite: str, args: argparse.Namespace, **details: object) -> Path:
    lock_glibc_allocator()
    Image.preinit()
    if not torch.cuda.is_available():
        raise RuntimeError("需要可用的 ROCm/CUDA 设备。预览请使用 --dry-run")
    parent = args.outdir.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"longrun-{suite}-", dir=parent))
    print(f"结果目录 {root}", flush=True)
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(root / "engine.log", encoding="utf-8"),
        ],
    )
    # utils 的 DEBUG 模式会在每次 vacuum_memory 后重置区间峰值。长测自行划分区间。
    logging.getLogger("utils").setLevel(logging.INFO)
    logging.getLogger("pipeline").setLevel(logging.DEBUG)
    record(
        root,
        "start",
        suite=suite,
        pid=os.getpid(),
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        hip=torch.version.hip,
        gpu=torch.cuda.get_device_name(),
        compile_override=args.compile,
        k2t_scope_override=args.compile_scope,
        rounds=args.rounds,
        command=sys.argv,
        find_mode=os.getenv("MIOPEN_FIND_MODE"),
        disable_find_db=os.getenv("MIOPEN_DEBUG_DISABLE_FIND_DB"),
        **details,
    )
    return root
