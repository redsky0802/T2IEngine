"""从仓库加载原版或混合精度 K2T 目录。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline


def load_scaled_pipeline(root: str | Path) -> Krea2Pipeline:
    """只加载仓库制作的混合精度成品。"""
    return load_k2t_pipeline(root, scaled_only=True)


def load_k2t_pipeline(root: str | Path, *, scaled_only: bool = False) -> Krea2Pipeline:
    """仅在需要 K2T 时导入对应的 Diffusers 组件。"""
    # 直接执行 src/main.py 时只有 src/ 在模块搜索路径中。
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    try:
        import models

        if Path(models.__file__).resolve().parent != repo / "models":
            raise ImportError("同名 models 包已占用，无法导入仓库中的 K2T 实现")
        from models.k2t_local import load_k2t_pipeline as load
    finally:
        sys.path.remove(str(repo))
    return load(root, scaled_only=scaled_only)
