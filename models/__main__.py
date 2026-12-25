"""在仓库根目录运行 python -m models。"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m models", description="离线制作与检查 Diffusers 模型目录"
    )
    commands = parser.add_subparsers(dest="name", required=True)
    ai = Path.home() / "ai"
    for name, target, help_text in (
        ("zit", "zit-bf16", "Z-Image-Turbo / BF16"),
        ("k2t", "k2t-scaled-v2", "Krea-2-Turbo / Scaled FP8 v2"),
    ):
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument(
            "action",
            choices=("plan", "build", "check"),
            nargs="?",
            default="plan",
            help="预览（默认）、制作并回读、单独检查成品",
        )
        cmd.add_argument(
            "--model", type=Path, default=ai / f"{name}-model", help="原版目录，默认 %(default)s"
        )
        cmd.add_argument("--out", type=Path, default=ai / target, help="成品目录，默认 %(default)s")
        if name == "k2t":
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--mixed", type=Path, help="升级 v1 或复用 v2 混合精度 DiT 文件")
            group.add_argument("--stats", action="store_true", help="量化时统计三个矩阵的误差")

    args = parser.parse_args()
    src = args.model.expanduser().absolute()
    out = args.out.expanduser().absolute()
    write = args.action == "build"
    if args.name == "zit":
        from . import pack_zit

        if args.action == "check":
            pack_zit.check(out)
        else:
            pack_zit.pack(src, out, write=write)
    else:
        if args.stats and not write:
            parser.error("--stats 仅用于 build")
        if args.mixed and args.action == "check":
            parser.error("check 只需通过 --out 指定成品目录")
        from . import pack_k2t

        if args.action == "check":
            pack_k2t.check(out)
        else:
            mixed = args.mixed.expanduser() if args.mixed else None
            pack_k2t.pack(src, out, mixed, write=write, stats=args.stats)


if __name__ == "__main__":
    main()
