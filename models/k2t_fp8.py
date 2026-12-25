"""K2T 主干可选的 E4M3 × E4M3 推理路径。独立打包组件仍使用 BF16 GEMM。"""

import torch
from torch import Tensor
from torch.nn import functional as F

from .k2t_scaled import BF16, F32, FP8, K2TScaledTransformer, ScaledLinear

_LIMIT = torch.finfo(FP8).max
_MIN_SCALE = torch.finfo(F32).tiny


def _linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    # scaled_mm 接收反量化因子。归约和缩放均留在设备端，零输入也有有限的倒数。
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    scale = (flat.abs().amax().float() / _LIMIT).clamp_min(_MIN_SCALE)
    # BF16 转 FP32 后的临时张量可原位使用，不能改写残差或 LoRA 共用的输入。
    q = flat.float().mul_(scale.reciprocal()).clamp_(-_LIMIT, _LIMIT).to(FP8)
    # 权重按 [out, in] 连续存放，转置视图满足右矩阵列主序的要求。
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
    def forward(self, input: Tensor) -> Tensor:
        if input.dtype != BF16 or self.weight.dtype != FP8 or self.weight_scale.dtype != F32:
            raise TypeError("K2T 需要 BF16 激活、FP8 权重和 FP32 scale。组件迁移请只指定 device")
        return _linear(input, self.weight, self.weight_scale)


def check_fp8_gemm(device: str) -> None:
    """在编译前用非单位 scale 验证实际设备和 PyTorch 后端。"""
    if not hasattr(F, "scaled_mm"):
        raise RuntimeError("当前 PyTorch 缺少 torch.nn.functional.scaled_mm")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 或 ROCm 设备")
    x = torch.ones(128, 128, device=device, dtype=BF16)
    y = _linear(x, x.to(FP8), x.new_tensor(0.125, dtype=F32))
    if y.dtype != BF16 or not torch.equal(y, torch.full_like(x, 16)):
        raise RuntimeError("FP8 GEMM 缩放结果异常")


def enable_fp8_gemm(dit: K2TScaledTransformer) -> int:
    """在 LoRA 和卸载钩子安装前复用原始 Parameter 和 scale，不重新量化。"""
    layers = [(n, m) for n, m in dit.named_modules() if isinstance(m, ScaledLinear)]
    if not layers:
        raise ValueError("没有找到 K2T scaled 主干线性层")
    for name, layer in layers:
        if layer.in_features % 16 or layer.out_features % 16:
            raise ValueError(f"{name} 的输入、输出维度必须为 16 的倍数")
    for name, layer in layers:
        dit.set_submodule(name, FP8Linear(layer, layer.weight_scale).train(layer.training))
    return len(layers)
