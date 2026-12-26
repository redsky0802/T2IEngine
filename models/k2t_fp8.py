"""K2T 主干可选的 E4M3 × E4M3 推理路径。独立打包组件仍使用 BF16 GEMM。"""

from collections.abc import Callable
from typing import Self

import torch
from torch import Tensor
from torch.nn import functional as F

from .k2t_scaled import BF16, F32, FP8, K2TScaledTransformer, ScaledLinear

_LIMIT = torch.finfo(FP8).max
_MIN_SCALE = torch.finfo(F32).tiny
_DOWN_SHAPE = (6144, 16384)
_ROW_GAP = 64


def _linear(x: Tensor, weight: Tensor, weight_scale: Tensor, *, aw64: bool = False) -> Tensor:
    # scaled_mm 接收反量化因子。归约和缩放均留在设备端，零输入也有有限的倒数。
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    scale = (flat.abs().amax().float() / _LIMIT).clamp_min(_MIN_SCALE)
    # BF16 转 FP32 后的临时张量可原位使用，不能改写残差或 LoRA 共用的输入。
    q = flat.float().mul_(scale.reciprocal()).clamp_(-_LIMIT, _LIMIT).to(FP8)
    if aw64:
        # AMD Tensile 指出，行距恰为 2 的幂时，访存可能过于集中（见 StaggerU）。
        # gfx1201 上的 ff.down 让激活和权重每行各多留 64 B，错开行首。
        # 物理行距 16448，逻辑 K 仍为 16384。不要把这两个 FP8 视图连续化。
        # 量化前的 BF16 输入不受影响。详见 K2T-AW64.md。
        ld = q.shape[1] + _ROW_GAP
        if weight.stride() != (ld, 1):
            raise RuntimeError("ff.down 权重丢失 aw64 行距")
        q = F.pad(q, (0, _ROW_GAP)).as_strided(q.shape, (ld, 1))
    # 权重按 [out, in] 存放，转置后原行距成为右矩阵的列距。
    y = F.scaled_mm(
        q,
        weight.t(),
        scale,
        F.ScalingType.TensorWise,
        weight_scale,
        F.ScalingType.TensorWise,
        output_dtype=BF16,
    )
    return y.reshape(*x.shape[:-1], weight.shape[0])


class FP8Linear(ScaledLinear):
    _aw64 = False

    def forward(self, input: Tensor) -> Tensor:
        if input.dtype != BF16 or self.weight.dtype != FP8 or self.weight_scale.dtype != F32:
            raise TypeError("K2T 需要 BF16 激活、FP8 权重和 FP32 scale。组件迁移请只指定 device")
        return _linear(input, self.weight, self.weight_scale, aw64=self._aw64)


class _AW64Down(FP8Linear):
    """仅在装载时排布一次。Parameter、LoRA 和 state_dict 始终使用逻辑形状。"""

    _aw64 = True

    def __init__(self, layer: ScaledLinear) -> None:
        super().__init__(layer, layer.weight_scale)
        storage = F.pad(layer.weight.detach(), (0, _ROW_GAP))
        self.weight = torch.nn.Parameter(storage[:, : self.in_features], requires_grad=False)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        # 直接 .to() 一个带行间隔的切片会压紧它。让 Module 负责参数和 buffer
        # 的正常迁移，只在复制 weight 时临时展开物理宽度。两次视图操作均零复制。
        def move(t: Tensor) -> Tensor:
            if t is not self.weight:
                return fn(t)
            ld = self.in_features + _ROW_GAP
            if t.stride() != (ld, 1):
                raise RuntimeError("迁移前 ff.down 权重丢失 aw64 行距")
            storage = t.as_strided((self.out_features, ld), (ld, 1))
            return fn(storage)[:, : self.in_features]

        return super()._apply(move, recurse=recurse)


def check_fp8_gemm(device: str, *, aw64: bool = False) -> None:
    """在编译前用非单位 scale 验证实际设备和 PyTorch 后端。"""
    if not hasattr(F, "scaled_mm"):
        raise RuntimeError("当前 PyTorch 缺少 torch.nn.functional.scaled_mm")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 或 ROCm 设备")
    x = torch.ones(128, 128, device=device, dtype=BF16)
    w = x.to(FP8)
    if aw64:
        w = F.pad(w, (0, _ROW_GAP))[:, : x.shape[1]]
    y = _linear(x, w, x.new_tensor(0.125, dtype=F32), aw64=aw64)
    if y.dtype != BF16 or not torch.equal(y, torch.full_like(x, 16)):
        raise RuntimeError("FP8 GEMM 缩放结果异常")


def enable_fp8_gemm(dit: K2TScaledTransformer, *, aw64: bool = False) -> int:
    """在 LoRA 和卸载钩子安装前配置主干，沿用已有的 FP8 编码和 scale。"""
    layers = [(n, m) for n, m in dit.named_modules() if isinstance(m, ScaledLinear)]
    if not layers:
        raise ValueError("没有找到 K2T scaled 主干线性层")
    down = set()
    if aw64:
        if not isinstance(dit, K2TScaledTransformer):
            raise ValueError("aw64 只支持 scaled-v2")
        down = {f"transformer_blocks.{i}.ff.down" for i in range(len(dit.transformer_blocks))}
        if not down or not down.issubset(name for name, _ in layers):
            raise ValueError("aw64 需要全部 ff.down 均为 scaled 线性层")
    for name, layer in layers:
        if layer.in_features % 16 or layer.out_features % 16:
            raise ValueError(f"{name} 的输入、输出维度必须为 16 的倍数")
        if name in down and layer.weight.shape != _DOWN_SHAPE:
            raise ValueError(f"aw64 要求 {name} 权重形状为 {_DOWN_SHAPE}")
    count = len(layers)
    while layers:
        # 逐层解除对原始权重的引用，避免装配期间一直保留两套 Down。
        name, layer = layers.pop()
        replacement = _AW64Down(layer) if name in down else FP8Linear(layer, layer.weight_scale)
        dit.set_submodule(name, replacement.train(layer.training))
    return count
