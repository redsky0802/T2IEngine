"""使用仓库里的 DiT 实现加载 K2T 成品，模型目录仅供读取数据。"""

from collections.abc import Callable
from pathlib import Path

from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline

from .common import read_index
from .k2t_scaled import BF16, K2TScaledTransformer

COMPONENT = ["models.k2t_scaled", K2TScaledTransformer.__name__]


def load_scaled_pipeline(root: str | Path) -> Krea2Pipeline:
    """加载到 CPU。由调用方按阶段迁移组件，不执行目录内的组件代码。"""
    path = Path(root).expanduser().resolve(strict=True)
    index = read_index(path, "Krea2Pipeline")
    if index["transformer"] != COMPONENT:
        raise ValueError("Transformer 声明不匹配。旧版自制目录可用 build --mixed 重新打包")
    if index.get("is_distilled") is not True or index.get("patch_size", 2) != 2:
        raise ValueError("需要 Krea-2-Turbo 配置")

    # 索引声明的模块已经由仓库导入。传入实例后 Diffusers 只对它做类型检查。
    dit = K2TScaledTransformer.from_pretrained(path / "transformer")
    load: Callable[..., object] = Krea2Pipeline.from_pretrained
    pipe = load(
        str(path),
        transformer=dit,
        dtype=BF16,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    )
    if not isinstance(pipe, Krea2Pipeline) or pipe.transformer is not dit:
        raise RuntimeError("Krea2Pipeline 未使用仓库提供的 Transformer")
    return pipe
