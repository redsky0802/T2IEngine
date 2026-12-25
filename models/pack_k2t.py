"""离线制作包含自定义 Transformer 的 Krea-2-Turbo 目录。"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from . import k2t_scaled
from .common import read_index, staging, validate_target
from .k2t_local import COMPONENT, load_scaled_pipeline, original_transformer_config
from .k2t_scaled import (
    BF16,
    FORMAT,
    FP8,
    PROJECTOR,
    STEM,
    K2TScaledTransformer,
    layout,
    read_scaled,
)

V1 = "k2t-blocks-e4m3fn-pow2-v1"
PARTS = ("tokenizer", "scheduler", "text_encoder", "vae")
# 独立加载按模块名查找同名文件，文件名中保留点号。
CODE_FILE = COMPONENT[0] + ".py"
CODE = Path(k2t_scaled.__file__).read_text(encoding="utf-8").encode("utf-8")


def make_index(source: dict[str, Any]) -> dict[str, Any]:
    """只沿用四个原生组件及可选的文本层选择，避免带入原目录的其他字段。"""
    index: dict[str, Any] = {
        "_class_name": "Krea2Pipeline",
        "is_distilled": True,
        "patch_size": 2,
        **{name: source[name] for name in PARTS},
        "transformer": COMPONENT,
    }
    if source.get("text_encoder_select_layers") is not None:
        index["text_encoder_select_layers"] = source["text_encoder_select_layers"]
    return index


def inspect_source(root: Path, model: nn.Module) -> list[Path]:
    folder = root / "transformer"
    index = folder / (STEM + ".index.json")
    mapping: dict[str, str] = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    names = sorted(set(mapping.values())) if index.exists() else [STEM]
    expected = model.state_dict()
    found: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"分片路径异常 {name}")
        with safe_open(folder / name, framework="pt", device="cpu") as f:
            for key in f.offset_keys():
                if key in found or key not in expected:
                    raise ValueError(f"{name} 有重复或未知参数 {key}")
                v = f.get_slice(key)
                if (
                    v.get_dtype() not in ("BF16", "F32")
                    or tuple(v.get_shape()) != expected[key].shape
                ):
                    raise ValueError(f"{key} 原版精度或形状异常 {v.get_dtype()} {v.get_shape()}")
                found[key] = name
                counts[v.get_dtype()] += 1
                if key == PROJECTOR:
                    print(f"{key} {v.get_dtype()} {v.get_shape()}")
    if expected.keys() != found.keys() or (index.exists() and found != mapping):
        raise ValueError(f"分片索引或参数不匹配，缺失 {sorted(expected.keys() - found.keys())[:5]}")
    print(f"原版 DiT 共 {len(names)} 个文件，{dict(counts)}")
    return [folder / name for name in names]


def quantize(t: Tensor, key: str) -> tuple[Tensor, Tensor]:
    # 每个矩阵一个 2 的整数次幂。BF16 可精确表示该 scale，无需校准集或 ROCm FP8 GEMM。
    lo, hi = torch.aminmax(t)
    peak = max(abs(float(lo)), abs(float(hi)))
    if not math.isfinite(peak):
        raise ValueError(f"{key} 包含非有限值")
    scale = 2.0 ** math.ceil(math.log2(peak / 448.0)) if peak else 1.0
    if not 2.0**-126 <= scale <= 2.0**119:
        raise ValueError(f"{key} 缩放因子超出范围 {scale}")
    q = (t.float() / scale).to(FP8)
    # E4M3FN 中 0x7f 和 0xff 表示 NaN。
    if (q.view(torch.uint8).bitwise_and(127) == 127).any():
        raise ValueError(f"{key} FP8 转换溢出")
    return q, torch.tensor(scale, dtype=torch.float32)


def compare_errors(key: str, original: Tensor, q: Tensor, scale: Tensor) -> None:
    """对完整矩阵分段统计。误差口径包含 FP8 解码到 BF16 后的缩放。"""
    zeros = [0, 0]
    error = [0.0, 0.0]
    energy = 0.0
    count = 0
    values, raw = original.flatten(), q.flatten()
    chunk = 2**20
    for pos in range(0, values.numel(), chunk):
        x = values[pos : pos + chunk].float()
        codes = raw[pos : pos + chunk]
        nz = x != 0
        count += int(nz.sum())
        energy += float(x.square().sum())
        for i, y in enumerate((x.to(FP8).float(), (codes.bfloat16() * scale.bfloat16()).float())):
            zeros[i] += int(((y == 0) & nz).sum())
            error[i] += float((x - y).square().sum())
    print(f"{key} scale={float(scale):g} 直接转换 → 带缩放转换")
    if count and energy:
        print(
            f"  非零变零 {zeros[0] / count:.5%} → {zeros[1] / count:.5%}"
            f"  相对 L2 {math.sqrt(error[0] / energy):.5%} → {math.sqrt(error[1] / energy):.5%}"
        )


@torch.no_grad()
def convert(shards: list[Path], types: dict[str, torch.dtype], path: Path, stats: bool) -> None:
    out: dict[str, Tensor] = {}
    for shard in shards:
        print(f"转换 {shard.name}", flush=True)
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.offset_keys():
                t = f.get_tensor(key)
                if types[key] == FP8:
                    out[key], out[key + "_scale"] = quantize(t, key)
                    if stats and key in {
                        "transformer_blocks.0.attn.to_q.weight",
                        "transformer_blocks.14.ff.gate.weight",
                        "transformer_blocks.27.ff.down.weight",
                    }:
                        compare_errors(key, t, out[key], out[key + "_scale"])
                else:
                    out[key] = t.to(types[key])
                    if not torch.isfinite(out[key]).all():
                        raise ValueError(f"{key} 非有限值或转换溢出")
    save_file(out, path, metadata={"format": "pt", "recipe": FORMAT})


def import_mixed(
    model: nn.Module, path: Path, types: dict[str, torch.dtype]
) -> dict[str, Tensor] | None:
    """v2 文件原样复制。v1 只转换调制表和文本融合投影，保留已有的 FP8 编码。"""
    with safe_open(path, framework="pt", device="cpu") as f:
        recipe = (f.metadata() or {}).get("recipe")
    if recipe == FORMAT:
        read_scaled(model, path, types, FORMAT)
        return None
    if recipe != V1:
        raise ValueError(f"不支持的 K2T 量化方案 {recipe}")
    changed = [k for k in types if k == PROJECTOR or k.endswith(".scale_shift_table")]
    state = read_scaled(model, path, {**types, **dict.fromkeys(changed, torch.float32)}, V1)
    for key in changed:
        state[key] = state[key].to(BF16)
        if not torch.isfinite(state[key]).all():
            raise ValueError(f"{key} 非有限值或转换溢出")
    print(f"升级 scaled v1 → v2，{len(changed)} 个张量转为 BF16，保留 FP8 和 scale")
    return state


def dump(path: Path, config: dict[str, Any]) -> None:
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def files(root: Path) -> list[Path]:
    # 只带走模型所需的四个子目录，排除 Hub 缓存、外来 Python 模块及 pickle 文件。
    result = []
    for part in PARTS:
        for f in (root / part).rglob("*"):
            relative = f.relative_to(root)
            if any(s.startswith(".") or s == "__pycache__" for s in relative.parts):
                continue
            if f.is_file() and f.suffix.lower() in {
                ".json",
                ".txt",
                ".safetensors",
                ".jinja",
                ".jinja2",
                ".model",
                ".tiktoken",
                ".vocab",
            }:
                result.append(relative)
    for f in root.iterdir():
        if f.is_file() and f.name.upper().startswith(("LICENSE", "NOTICE")):
            result.append(f.relative_to(root))
    return result


@torch.no_grad()
def check(path: Path) -> None:
    folder = path / "transformer"
    code = folder / CODE_FILE
    if not code.is_file() or code.read_bytes() != CODE:
        raise ValueError("独立组件缺失或版本不符，可用 build --mixed 重新打包")
    for f in path.rglob("*"):
        if f.is_symlink() or (f.suffix == ".py" and f != code):
            raise ValueError(f"成品目录出现外部链接或额外的 Python 代码 {f}")
    pipe = load_scaled_pipeline(path)
    dit: nn.Module = pipe.transformer
    params = Counter(t.dtype for t in dit.parameters())
    scales = [s for k, s in dit.named_buffers() if k.endswith(".weight_scale")]
    if (
        len(scales) != params[FP8]
        or not scales
        or any(s.dtype != torch.float32 for s in scales)
        or any(p.device.type != "cpu" for p in (*dit.parameters(), *dit.buffers()))
    ):
        raise RuntimeError("加载后设备、FP8 权重或 scale 不符合预期")
    # 直接用磁盘上的编码值和 scale 重算第一块的 K 投影，检测漏乘或重复乘 scale。
    name = "transformer_blocks.0.attn.to_k"
    layer = dit.get_submodule(name)
    with safe_open(folder / STEM, framework="pt", device="cpu") as f:
        w = f.get_tensor(name + ".weight").bfloat16()
        w.mul_(f.get_tensor(name + ".weight_scale").bfloat16())
    x = torch.randn((2, w.shape[1]), dtype=BF16, generator=torch.Generator().manual_seed(42))
    ref = nn.functional.linear(x, w)
    if not torch.isfinite(ref).all() or not torch.equal(layer(x), ref):
        raise RuntimeError("缩放线性层输出与磁盘权重不符")
    print(
        f"{type(pipe).__name__} / {type(dit).__name__}  is_distilled={pipe.config['is_distilled']}"
    )
    print(f"DiT {dict(params)}，{len(scales)} 个 FP32 scale，K 投影逐值一致")


def pack(root: Path, target: Path, mixed: Path | None, *, write: bool, stats: bool) -> None:
    if write:
        validate_target(root, target)
    source = read_index(root, "Krea2Pipeline")
    config = original_transformer_config(root, source)
    with torch.device("meta"):
        model = cast(K2TScaledTransformer, K2TScaledTransformer.from_config(config))
    types = layout(model)
    sources = files(root)
    shards: list[Path] = []
    size = sum(
        t.numel() * types[k].itemsize + (4 if types[k] == FP8 else 0)
        for k, t in model.state_dict().items()
    )
    upgraded = None
    if mixed is None:
        shards = inspect_source(root, model)
    else:
        upgraded = import_mixed(model, mixed, types)
        if upgraded is None:
            size = mixed.stat().st_size
    del model
    total = size + sum((root / f).stat().st_size for f in sources)
    print(f"DiT {FORMAT} {dict(Counter(types.values()))}，{size / 2**20:.2f} MiB")
    print(f"完整目录预计 {total / 2**30:.2f} GiB，输出 {target}", flush=True)
    if not write:
        return
    with staging(root, target, total) as dest:
        folder = dest / "transformer"
        folder.mkdir()
        config.update(_class_name=COMPONENT[1], _k2t_recipe=FORMAT)
        dump(dest / "model_index.json", make_index(source))
        dump(folder / "config.json", config)
        (folder / CODE_FILE).write_bytes(CODE)
        if mixed is None:
            convert(shards, types, folder / STEM, stats)
        elif upgraded is not None:
            save_file(upgraded, folder / STEM, metadata={"format": "pt", "recipe": FORMAT})
            del upgraded
        else:
            print(f"直接复制 {mixed}，不重复量化", flush=True)
            shutil.copyfile(mixed, folder / STEM)
        for rel in sources:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, dest / rel)
        check(dest)
