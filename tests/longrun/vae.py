"""W9 / V1～V6。实测 K2T ASYM 解码预算、尾批、重试和图片归档。"""

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from PIL import Image

from tests.engine import (
    K2TPipeline,
    LatentItem,
    ModelType,
    PipelineConfig,
    VaeDecodeOptions,
    vram_reserve_bytes,
)
from tests.longrun import common
from tests.longrun.common import MIB, record

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Case:
    width: int
    count: int
    batch: int
    options: VaeDecodeOptions = field(default_factory=VaeDecodeOptions)

    def batches(self, size: int) -> list[int]:
        return [min(size, self.count - offset) for offset in range(0, self.count, size)]


# 16 GiB gfx1201 的验收值。高度均为 1024，和被测的预算算法分开维护。
CASES = {
    "V1": Case(768, 4, 3),
    "V2": Case(768, 6, 3),
    "V3": Case(1024, 3, 2),
    "V4": Case(1024, 4, 2),
    "V5": Case(1024, 8, 8, VaeDecodeOptions(tiling=True)),
    "V6": Case(1024, 3, 1, VaeDecodeOptions(parallel=False)),
}
INTERRUPT_PHASES = {"V1": "sample", "V3": "decode"}


class MeasuredK2T(K2TPipeline):
    """沿用真实的采样、预算和重试路径，单独统计 VAE 已就位后的解码区间。"""

    def load(self, cfg: PipelineConfig) -> None:
        self.init_pipeline(
            cfg.model_id,
            cfg.runtime.offload,
            cfg.runtime.mode,
            cfg.loras,
            compile_scope=cfg.runtime.scope,
            fp8_gemm=cfg.fp8_gemm,
            precompute_text=cfg.precompute_text,
            k2t=cfg.k2t,
        )

    def begin_attempt(self, target: str | None, retry: bool) -> None:
        self.attempts: list[int] = []
        self.batches: list[int] = []
        self.phase = "prepare"
        self.samples = 0
        self.target = target
        self.prompt_interrupt = not retry

    def _sample(
        self,
        cfg: PipelineConfig,
        prompt: tuple[torch.Tensor, torch.Tensor],
        generator: torch.Generator | None,
        *,
        latent: bool,
    ) -> torch.Tensor | Image.Image:
        if generator is not None:
            self.samples += 1
        if generator is not None and self.target == "sample" and self.prompt_interrupt:
            logger.info("V1 正式采样开始，现在按一次 Ctrl-C")
            self.prompt_interrupt = False
        try:
            return super()._sample(cfg, prompt, generator, latent=latent)
        except KeyboardInterrupt:
            self.phase = "warmup" if generator is None else "sample"
            raise

    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        if self.target != "decode":
            return super()._decode_latents(latents, cfg)
        # 仅在解码中断测试中观察真实调用。解包、后处理、同步和保存都不算命中。
        vae = self.pipe.vae
        decode = vae.decode

        def observe(*args: Any, **kwargs: Any) -> Any:
            if self.prompt_interrupt:
                logger.info("V3 VAE 解码开始，现在按一次 Ctrl-C")
                self.prompt_interrupt = False
            try:
                return decode(*args, **kwargs)
            except KeyboardInterrupt:
                self.phase = "decode"
                raise

        with patch.object(vae, "decode", new=observe):
            return super()._decode_latents(latents, cfg)

    def _decode_batch(self, batch: list[LatentItem], cfg: PipelineConfig) -> list[Image.Image]:
        self.phase = "batch"
        self.attempts.append(len(batch))
        images = super()._decode_batch(batch, cfg)
        self.batches.append(len(images))
        self.phase = "save"
        return images

    def _vae_batch_size(
        self, count: int, sample: torch.Tensor, cfg: PipelineConfig, tiling: bool
    ) -> int:
        # 桌面显存波动可能让相邻两次查询跨过选批门槛。只记录引擎选批时的
        # 实际读数，原样返回驱动结果。验收仍使用独立的批量基准。
        read = torch.cuda.mem_get_info
        readings: list[int] = []

        def observe(*args: Any, **kwargs: Any) -> tuple[int, int]:
            result = read(*args, **kwargs)
            readings.append(result[0])
            return result

        with patch.object(torch.cuda, "mem_get_info", new=observe):
            size = super()._vae_batch_size(count, sample, cfg, tiling)
        if len(readings) != 1:
            raise RuntimeError(f"自动选批期间读取显存 {len(readings)} 次，无法确定选批依据")
        self.usable = max(0, readings[0] - vram_reserve_bytes())
        return size

    def _decode_and_save(
        self, cfg: PipelineConfig, options: VaeDecodeOptions, items: list[LatentItem]
    ) -> None:
        self.phase = "decode_setup"
        if self.pipe.vae.use_tiling != options.tiling or self.pipe.vae.use_slicing:
            raise RuntimeError("VAE 分片或切片设置不符")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()
        if not options.parallel or len(items) <= 1:
            # 串行解码跳过自动选批，单独记录本例的可用量。
            self.usable = max(0, torch.cuda.mem_get_info()[0] - vram_reserve_bytes())
        try:
            super()._decode_and_save(cfg, options, items)
            self.phase = "finish"
        finally:
            after = torch.cuda.memory_stats()
            self.retries = after["num_alloc_retries"] - before["num_alloc_retries"]
            self.ooms = after["num_ooms"] - before["num_ooms"]
            self.peak_alloc = round(after["allocated_bytes.all.peak"] / MIB, 1)
            self.peak_reserved = round(after["reserved_bytes.all.peak"] / MIB, 1)

    def status(self, case: Case) -> str:
        if self.retries or self.ooms or self.attempts != self.batches:
            return "FAIL"
        if self.batches == case.batches(case.batch):
            return "PASS"
        # Windows 桌面也会消耗显存。预算偏低而正常缩批时，保留未覆盖的标记。
        sample_mib = 1124 if case.options.tiling else (4125 if case.width == 768 else 5500)
        capacity = max(1, self.usable // (sample_mib * MIB))
        if capacity < case.batch and self.batches == case.batches(capacity):
            return "LIMITED"
        return "FAIL"


def run_case(
    engine: MeasuredK2T,
    template: PipelineConfig,
    root: Path,
    label: str,
    case: Case,
    retry_interrupt: bool,
    target: str | None,
) -> tuple[str, bool]:
    runtime = replace(template.runtime, vae=case.options)
    cfg = common.job(
        replace(template, width=case.width, height=1024, runtime=runtime), root / label, case.count
    )
    hit = False
    for attempt in range(2):
        engine.begin_attempt(target, retry=bool(attempt))
        cfg.outdir.mkdir()
        record(
            root,
            "begin",
            case=cfg.outdir.name,
            runtime=cfg.runtime.to_dict(),
            tiling=case.options.tiling,
            parallel=case.options.parallel,
            expected=case.batches(case.batch),
        )
        start = time.monotonic()
        try:
            engine.dispatch_pipeline(cfg)
            break
        except KeyboardInterrupt:
            hit = not attempt and engine.phase == target
            record(
                root,
                "interrupted",
                case=cfg.outdir.name,
                phase=engine.phase,
                target=target,
                target_hit=hit,
                will_retry=retry_interrupt and not attempt,
                samples_started=engine.samples,
                attempts=engine.attempts,
                batches=engine.batches,
                png=sorted(p.name for p in cfg.outdir.glob("*.png")),
                seconds=round(time.monotonic() - start, 3),
            )
            if not retry_interrupt or attempt:
                raise
        logger.info("%s 已中断，重新加载后请勿再按 Ctrl-C", label)
        # 离开 except 后再清理，避免回溯持有旧权重。保留中断现场。
        engine.close()
        engine.load(cfg)
        cfg = replace(cfg, outdir=root / (label + "-retry"))
    elapsed = time.monotonic() - start
    common.verify(cfg)
    status = engine.status(case)
    record(
        root,
        "decode",
        case=cfg.outdir.name,
        status=status,
        seconds=round(elapsed, 3),
        usable_mib=round(engine.usable / MIB, 1),
        attempts=engine.attempts,
        batches=engine.batches,
        alloc_peak_mib=engine.peak_alloc,
        reserved_peak_mib=engine.peak_reserved,
        retries=engine.retries,
        ooms=engine.ooms,
    )
    return status, hit


def main() -> int:
    p = common.parser(__doc__ or "", rounds=1)
    p.add_argument("--cases", choices=list(CASES), nargs="+", default=list(CASES))
    p.add_argument(
        "--retry-interrupt", action="store_true", help="每例首次 Ctrl-C 后在本进程重新加载并重跑"
    )
    args = p.parse_args()
    if len(set(args.cases)) != len(args.cases):
        p.error("用 --rounds 重复执行，--cases 不能重复")
    cfg = common.template(args.k2t, ModelType.K2T, args)
    print(f"K2T 模型目录 {cfg.model_id} 编译 {cfg.runtime.to_dict()['compile']}")
    for name in args.cases:
        case = CASES[name]
        print(
            f"{name} {case.width}×1024 count={case.count} tiling={case.options.tiling} "
            f"parallel={case.options.parallel} 目标={case.batches(case.batch)}"
        )
    if args.dry_run:
        return 0
    if torch.version.hip is None:
        p.error("这组 VAE 批量基准针对 ROCm")
    plan = [(f"{i:03}-{name}", name) for i in range(1, args.rounds + 1) for name in args.cases]
    targets = {
        label: INTERRUPT_PHASES[name]
        for label, name in plan
        if args.retry_interrupt and name in INTERRUPT_PHASES
    }
    root = common.start("vae", args, interrupt_targets=targets)
    engine = MeasuredK2T()
    results = []
    missed = []
    try:
        engine.load(cfg)
        for label, name in plan:
            target = targets.get(label)
            status, hit = run_case(
                engine, cfg, root, label, CASES[name], args.retry_interrupt, target
            )
            results.append(status)
            if target and not hit:
                missed.append(label)
                logger.warning("%s 未在 %s 阶段中断，请单独补测", label, target)
    except Exception:
        logger.exception("VAE 长测失败")
        raise
    finally:
        engine.close()
    record(
        root,
        "summary",
        passed=results.count("PASS"),
        failed=results.count("FAIL"),
        limited=results.count("LIMITED"),
        interrupt_missed=missed,
    )
    return 1 if missed or "FAIL" in results else 3 if "LIMITED" in results else 0


if __name__ == "__main__":
    raise SystemExit(main())
