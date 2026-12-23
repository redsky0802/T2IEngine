"""在仓库根目录运行 python -m models。"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m models", description="离线制作与检查 Diffusers 模型目录"
    )
    commands = parser.add_subparsers(dest="name", required=True)
    ai = Path.home() / "ai"
    help_text = "Z-Image-Turbo / BF16"
    cmd = commands.add_parser("zit", help=help_text, description=help_text)
    cmd.add_argument(
        "action",
        choices=("plan", "build", "check"),
        nargs="?",
        default="plan",
        help="预览（默认）、制作并回读、单独检查成品",
    )
    cmd.add_argument(
        "--model", type=Path, default=ai / "zit-model", help="原版目录，默认 %(default)s"
    )
    cmd.add_argument("--out", type=Path, default=ai / "zit-bf16", help="成品目录，默认 %(default)s")

    args = parser.parse_args()
    src = args.model.expanduser().absolute()
    out = args.out.expanduser().absolute()
    write = args.action == "build"
    from . import pack_zit

    if args.action == "check":
        pack_zit.check(out)
    else:
        pack_zit.pack(src, out, write=write)


if __name__ == "__main__":
    main()
