"""从仓库加载 K2T 混合精度目录。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline


def load_scaled_pipeline(root: str | Path) -> Krea2Pipeline:
    """用仓库中的实现加载完整目录。"""
    # 直接执行 src/main.py 时只有 src/ 在模块搜索路径中。
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    try:
        import models

        if Path(models.__file__).resolve().parent != repo / "models":
            raise ImportError("同名 models 包已占用，无法导入仓库中的 K2T 实现")
        from models.k2t_local import load_scaled_pipeline as load
    finally:
        sys.path.remove(str(repo))
    return load(root)
