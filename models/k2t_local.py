"""离线加载原版和仓库制作的混合精度 Krea-2-Turbo。"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline

from .common import read_index
from .k2t_scaled import BF16, K2TScaledTransformer

COMPONENT = ["models.k2t_scaled", K2TScaledTransformer.__name__]


def original_transformer_config(root: Path, index: dict[str, Any]) -> dict[str, Any]:
    """打包和直接推理使用相同的原版目录检查，防止把混精权重当成普通权重。"""
    config = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
    if (
        index.get("is_distilled", True) is not True
        or index.get("patch_size", 2) != 2
        or index["transformer"] != ["diffusers", "Krea2Transformer2DModel"]
        or not isinstance(config, dict)
        or config.get("_class_name") != "Krea2Transformer2DModel"
    ):
        raise ValueError("需要 Krea-2-Turbo 原版 Diffusers 目录")
    return config


def load_scaled_pipeline(root: str | Path) -> Krea2Pipeline:
    """打包器回读成品时只允许仓库的混合精度格式。"""
    return load_k2t_pipeline(root, scaled_only=True)


def load_k2t_pipeline(root: str | Path, *, scaled_only: bool = False) -> Krea2Pipeline:
    """按索引选择 DiT，在 CPU 加载。禁止把混精 DiT 整体转换为 BF16。"""
    path = Path(root).expanduser().resolve(strict=True)
    index = read_index(path, "Krea2Pipeline")
    if index["transformer"] == COMPONENT:
        if index.get("is_distilled") is not True or index.get("patch_size", 2) != 2:
            raise ValueError("需要 Krea-2-Turbo 配置")
        # 直接注入仓库实现，不执行模型目录内的 Python 文件。
        dit = K2TScaledTransformer.from_pretrained(path / "transformer")
    elif scaled_only:
        raise ValueError("Transformer 声明不匹配。旧版自制目录可用 build --mixed 重新打包")
    else:
        original_transformer_config(path, index)
        dit = None

    load: Callable[..., object] = Krea2Pipeline.from_pretrained
    pipe = load(
        str(path),
        **({"transformer": dit} if dit is not None else {}),
        # 原版索引省略此项时也要使用 Turbo 的固定时间步偏移。
        is_distilled=True,
        dtype=BF16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        trust_remote_code=False,
    )
    if not isinstance(pipe, Krea2Pipeline):
        raise TypeError("未加载到 Krea2Pipeline")
    if dit is not None and pipe.transformer is not dit:
        raise RuntimeError("Krea2Pipeline 未使用仓库提供的 Transformer")
    return pipe
