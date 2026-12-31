"""W10。在同一个交互会话反复切换 ZIT 和 K2T，跟踪每次释放后的显存和主进程 RSS。"""

import logging
import time
import weakref
from pathlib import Path

import psutil
import torch

from tests.engine import (
    K2TPipeline,
    ModelType,
    PipelineSession,
    ZitPipeline,
)
from tests.events import record
from tests.longrun import common
from tests.longrun.common import MIB


class SwitchSession(PipelineSession):
    """让 PipelineSession.run 自行触发切换。只在 close 完成后读取旧实例的回收情况。"""

    def __init__(self, root: Path, max_growth: int | None) -> None:
        super().__init__()
        self.root = root
        self.max_growth = max_growth
        self.closed = 0
        self.failed = 0
        self.baseline: dict[ModelType, int] = {}

    def close(self) -> None:
        # 初始化失败时 run 也会调用 close，此时尚无可取样的管线。
        if self._key is None or not isinstance(self._pipe, (ZitPipeline, K2TPipeline)):
            super().close()
            return
        model = self._pipe.model_type
        # 不持有模块或 Parameter。0009a 以前编译图可能一直持有 K2T block。
        weights = [
            (weakref.ref(p), p.numel() * p.element_size())
            for p in self._pipe.pipe.transformer.parameters()
        ]
        super().close()
        self.closed += 1
        live = sum(size for ref, size in weights if ref() is not None)
        rss = psutil.Process().memory_info().rss
        # 第一轮包含两套模型的首次编译。以第二轮同一模型释放后的读数为基准。
        if self.closed > 2:
            self.baseline.setdefault(model, rss)
        delta = rss - self.baseline[model] if model in self.baseline else None
        failed = live > 0 or (
            self.max_growth is not None and delta is not None and delta > self.max_growth * MIB
        )
        self.failed += int(failed)
        record(
            self.root,
            "close",
            model=model,
            case=f"{(self.closed + 1) // 2:03}-{model}",
            status="FAIL" if failed else "PASS",
            rss_mib=round(rss / MIB, 1),
            rss_growth_mib=None if delta is None else round(delta / MIB, 1),
            live_dit_bytes=live,
            allocated_mib=round(torch.cuda.memory_allocated() / MIB, 2),
            reserved_mib=round(torch.cuda.memory_reserved() / MIB, 2),
        )


def main() -> int:
    p = common.parser(__doc__ or "", rounds=5)
    p.add_argument("--zit", type=Path, default=common.ROOT / "zit.toml")
    p.add_argument(
        "--max-rss-growth-mib",
        type=common.positive,
        help="相对第二轮同一模型回收后的主进程 RSS 增长上限（默认只记录）",
    )
    args = p.parse_args()
    if args.max_rss_growth_mib is not None and args.rounds < 3:
        p.error("检查 RSS 增长至少需要三轮")
    templates = (
        common.template(args.zit, ModelType.ZIT, args),
        common.template(args.k2t, ModelType.K2T, args),
    )
    for cfg in templates:
        print(
            f"{cfg.model_type} {cfg.model_id} {cfg.width}×{cfg.height} steps={cfg.steps} "
            f"fp8_gemm={cfg.fp8_gemm} LoRA={len(cfg.loras)} {cfg.runtime.to_dict()}"
        )
    print(f"ZIT → K2T × {args.rounds} 轮，共 {args.rounds * 2} 张")
    if args.dry_run:
        return 0
    root = common.start("switch", args)
    session = SwitchSession(root, args.max_rss_growth_mib)
    try:
        for i in range(1, args.rounds + 1):
            for source in templates:
                label = f"{i:03}-{source.model_type}"
                cfg = common.job(source, root / label, 1)
                cfg.outdir.mkdir()
                record(root, "begin", case=label, runtime=cfg.runtime.to_dict())
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_stats()
                start = time.monotonic()
                session.run(cfg)
                elapsed = time.monotonic() - start
                common.verify(cfg)
                stats = torch.cuda.memory_stats()
                record(
                    root,
                    "run",
                    case=label,
                    retries=stats["num_alloc_retries"] - before["num_alloc_retries"],
                    ooms=stats["num_ooms"] - before["num_ooms"],
                    seconds=round(elapsed, 3),
                    alloc_peak_mib=round(stats["allocated_bytes.all.peak"] / MIB, 1),
                    reserved_peak_mib=round(stats["reserved_bytes.all.peak"] / MIB, 1),
                )
    except Exception:
        logging.getLogger(__name__).exception("切换长测失败")
        raise
    finally:
        session.close()
    record(root, "summary", closed=session.closed, failed=session.failed)
    return int(session.failed > 0 or session.closed != 2 * args.rounds)


if __name__ == "__main__":
    raise SystemExit(main())
