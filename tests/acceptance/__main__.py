"""按单个场景隔离进程，向既有批次写入可复核的事件和产物。"""

import argparse
import logging
import signal
import sys
from pathlib import Path

from tests.acceptance.flows import workflow
from tests.acceptance.observe import Cancelled, Limited, SlowSample, cancel
from tests.acceptance.plan import DEFAULTS, PROFILES
from tests.engine import vram
from tests.events import record
from tests.longrun.common import start


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("flow", choices=DEFAULTS.keys() - {"prepare"})
    p.add_argument("--profiles", nargs="+", choices=PROFILES, required=True)
    p.add_argument("--variant", default="")
    p.add_argument("--size", type=int, choices=(512, 768, 1024), default=512)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-sample-seconds", type=float, default=0)
    p.add_argument("--max-rss-growth-mib", type=int)
    p.add_argument("--compile", choices=("none", "default", "extreme"))
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()
    args.compile_scope = None
    root = start(
        "accept",
        args,
        workflow=args.flow,
        profiles=args.profiles,
        variant=args.variant,
        size=args.size,
        steps=args.steps,
        max_sample_seconds=args.max_sample_seconds,
    )
    previous = signal.signal(signal.SIGINT, cancel)
    try:
        workflow(args, root)
    except Cancelled:
        record(root, "summary", status="CANCELLED")
        return 130
    except SlowSample as exc:
        record(root, "summary", status="DEGRADED", reason=str(exc))
        return 4
    except (Limited, vram.VramPreflightError) as exc:
        record(root, "summary", status="LIMITED", reason=str(exc))
        return 3
    except (Exception, SystemExit) as exc:
        logging.getLogger(__name__).exception("工作流失败")
        record(root, "summary", status="FAIL", reason=str(exc))
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    record(root, "summary", status="PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
