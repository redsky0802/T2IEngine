"""共用的本地目录检查和写入逻辑。"""

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def read_index(root: Path, pipeline: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    if data.get("_class_name") != pipeline:
        raise ValueError(f"{root} 需要 {pipeline}，实际为 {data.get('_class_name')}")
    for name in ("tokenizer", "scheduler", "text_encoder", "vae", "transformer"):
        component = data.get(name)
        if not isinstance(component, list) or len(component) != 2 or not (root / name).is_dir():
            raise ValueError(f"组件缺失或索引异常 {name}")
        if name != "transformer" and component[0] not in ("diffusers", "transformers"):
            raise ValueError(f"需要原生组件 {name}")
    return data


def validate_target(root: Path, target: Path) -> None:
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"拒绝覆盖 {target}")
    if target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"输出目录不能放在原版目录内 {target}")


@contextmanager
def staging(root: Path, target: Path, size: int) -> Iterator[Path]:
    """在同一文件系统内完成制作和回读。失败时只清理自己的临时文件。"""
    validate_target(root, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < size:
        raise OSError(f"{target.parent} 磁盘空间不足，预计需要 {size / 2**30:.2f} GiB")
    with TemporaryDirectory(dir=target.parent, prefix=".models-") as tmp:
        dest = Path(tmp) / "pipeline"
        dest.mkdir()
        yield dest
        validate_target(root, target)
        dest.rename(target)
    print(f"已生成 {target}")
