"""使用上游 ZImagePipeline 离线制作 BF16 目录。"""

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from safetensors import safe_open

from .common import read_index, staging, validate_target


def inspect_weights(root: Path, *, converted: bool) -> int:
    index = read_index(root, "ZImagePipeline")
    if index["transformer"][0] != "diffusers":
        raise ValueError("需要原版 Z-Image Transformer")
    elements = 0
    for name in ("transformer", "text_encoder", "vae"):
        counts: Counter[str] = Counter()
        for path in sorted((root / name).glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.offset_keys():
                    entry = f.get_slice(key)
                    dtype = entry.get_dtype()
                    if dtype not in ("F32", "F16", "BF16") or (converted and dtype != "BF16"):
                        raise ValueError(f"{path.name} 的 {key} 精度异常 {dtype}")
                    counts[dtype] += 1
                    elements += math.prod(entry.get_shape())
        if not counts:
            raise ValueError(f"{name} 缺少 safetensors 权重")
        print(f"{name} {dict(counts)}")
    return elements * 2


def load(root: Path) -> ZImagePipeline:
    loader: Callable[..., object] = ZImagePipeline.from_pretrained
    pipe = loader(str(root), dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
    if not isinstance(pipe, ZImagePipeline):
        raise TypeError("未返回 ZImagePipeline")
    return pipe


def check(path: Path) -> None:
    inspect_weights(path, converted=True)
    load(path)
    print("ZImagePipeline BF16 目录回读通过")


def pack(root: Path, target: Path, *, write: bool) -> None:
    if write:
        validate_target(root, target)
    size = inspect_weights(root, converted=False)
    print(f"BF16 权重预计 {size / 2**30:.2f} GiB，输出 {target}", flush=True)
    if not write:
        return
    with staging(root, target, size) as dest:
        pipe = load(root)
        pipe.save_pretrained(str(dest), safe_serialization=True, max_shard_size="50GB")
        del pipe
        check(dest)
