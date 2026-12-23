"""Diffusers 0.43 本地组件。只依赖 PyTorch、Diffusers 和 safetensors。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Self, cast

import torch
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

# Diffusers 0.43 从索引指定的模块取 ModelMixin，校验直接传入的 transformer。
__all__ = ["K2TScaledTransformer", "ModelMixin"]

FP8, BF16, F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
FORMAT = "k2t-blocks-e4m3fn-pow2-v1"
PROJECTOR = "text_fusion.projector.weight"
STEM = "diffusion_pytorch_model.safetensors"


def layout(model: nn.Module) -> dict[str, torch.dtype]:
    # 量化范围由模块类型和路径同时限定。调制表虽是二维张量，仍保留 F32。
    types = dict.fromkeys(model.state_dict(), F32)
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            key = name + ".weight"
            if name.startswith("transformer_blocks."):
                if layer.bias is not None:
                    raise ValueError(f"主干出现带偏置的线性层 {name}")
                types[key] = FP8
            elif key != PROJECTOR:
                types[key] = BF16
            if layer.bias is not None:
                types[name + ".bias"] = BF16
    return types


class ScaledLinear(nn.Linear):
    """在当前层解码 FP8。BF16 GEMM，scale 作为 buffer 随设备迁移。"""

    weight_scale: Tensor

    def __init__(self, layer: nn.Linear, scale: Tensor) -> None:
        super().__init__(layer.in_features, layer.out_features, bias=False, device="meta")
        self.weight = layer.weight
        self.register_buffer("weight_scale", scale)

    def forward(self, input: Tensor) -> Tensor:
        if input.dtype != BF16 or self.weight.dtype != FP8 or self.weight_scale.dtype != F32:
            raise TypeError("K2T 需要 BF16 激活、FP8 权重和 FP32 scale。组件迁移请只指定 device")
        w = self.weight.to(BF16)
        w.mul_(self.weight_scale.to(BF16))
        return F.linear(input, w)


class Projector(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input.float(), self.weight).to(input.dtype)


class Modulation(nn.Module):
    def forward(self, table: Tensor) -> Tensor:
        return table.to(BF16)


class K2TScaledTransformer(Krea2Transformer2DModel):
    """沿用 Krea2 的网络和 forward，仅恢复本地混合精度权重。"""

    is_quantized = True

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | os.PathLike[str] | None, **kwargs: Any
    ) -> Self:
        if pretrained_model_name_or_path is None:
            raise ValueError("需要本地 transformer 目录")
        for key in ("dtype", "torch_dtype"):
            if kwargs.get(key) not in (None, BF16, "bfloat16"):
                raise ValueError("请用 dtype=torch.bfloat16 加载整个 Pipeline")
        for key in (
            "device_map",
            "variant",
            "quantization_config",
            "use_flashpack",
            "disable_mmap",
        ):
            if kwargs.get(key) is not None and kwargs.get(key) is not False:
                raise ValueError(f"此离线加载器不支持 {key}，请在 CPU 加载后按阶段迁移")
        path = Path(pretrained_model_name_or_path)
        if kwargs.get("subfolder"):
            path /= kwargs["subfolder"]
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("_k2t_recipe") != FORMAT or config.get("_class_name") != cls.__name__:
            raise ValueError("K2T 组件配置不匹配")
        with torch.device("meta"):
            model = cast(Self, cls.from_config(config))
        model.requires_grad_(False)
        model._restore_scaled(path / STEM)
        return model.eval().requires_grad_(False)

    def _restore_scaled(self, path: Path) -> None:
        types = layout(self)
        state: dict[str, Tensor] = {}
        scales: dict[str, Tensor] = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("recipe") != FORMAT:
                raise ValueError("safetensors 量化方案错误")
            expected = set(types) | {k + "_scale" for k, d in types.items() if d == FP8}
            if set(f.keys()) != expected:
                raise ValueError(f"参数或 scale 不匹配 {sorted(set(f.keys()) ^ expected)[:5]}")
            for key, dtype in types.items():
                t = f.get_tensor(key)
                if t.dtype != dtype:
                    raise ValueError(f"{key} 应为 {dtype}，实际 {t.dtype}")
                state[key] = t
                if dtype == FP8:
                    s = f.get_tensor(key + "_scale")
                    if (
                        s.ndim != 0
                        or s.dtype != F32
                        or not 2.0**-126 <= float(s) <= 2.0**119
                        or math.frexp(float(s))[0] != 0.5
                    ):
                        raise ValueError(f"{key} 的 scale 非法")
                    scales[key.removesuffix(".weight")] = s
        self.load_state_dict(state, strict=True, assign=True)
        for name, scale in scales.items():
            layer = self.get_submodule(name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(name)
            self.set_submodule(name, ScaledLinear(layer, scale))
        proj = self.text_fusion.projector
        replacement = Projector(proj.in_features, 1, bias=False, device="meta")
        replacement.weight = proj.weight
        self.text_fusion.projector = replacement
        for block in [*self.transformer_blocks, self.final_layer]:
            parametrize.register_parametrization(
                block, "scale_shift_table", Modulation(), unsafe=True
            )
        if any(t.device.type != "cpu" for t in (*self.parameters(), *self.buffers())):
            raise RuntimeError("CPU 加载不完整")

    def bfloat16(self) -> Self:
        raise ValueError("禁止将混合精度 DiT 整体转换为 BF16")

    def save_pretrained(self, *args: Any, **kwargs: Any) -> None:
        # 默认序列化会改变调制表键名，也不会自动打包此模块。
        raise NotImplementedError("请复制完整目录或用 pack_k2t.py 重新打包")
