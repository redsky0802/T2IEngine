"""scaled-v2 BF16 的可选下投影布局。复用 ScaledLinear 的权重解码和 GEMM。"""

from torch import Tensor
from torch.nn import functional as F

from .k2t_scaled import K2TScaledTransformer, ScaledLinear

_DOWN_SHAPE = (6144, 16384)
_EXTRA = 16  # 16 个 BF16 元素，即每行 32 B。


class _A32Down(ScaledLinear):
    def forward(self, input: Tensor) -> Tensor:
        # 2 的幂次行距可能导致访存集中，背景见 K2T-AW64.md。
        # gfx1201 上将激活行距从 32768 B 错开到 32800 B。W 仍解码为紧凑 BF16。
        k = input.shape[-1]
        padded = F.pad(input, (0, _EXTRA))
        # 带残差的静态图中，Inductor 2.15 的 comprehensive_padding 会把 view 加切片
        # 的行距从 16400 对齐到 16448。先分配行尾，再显式指定步幅，GEMM 只读前 K 列。
        a = padded.as_strided((input.numel() // k, k), (k + _EXTRA, 1))
        return super().forward(a).view(*input.shape[:-1], self.out_features)


def enable_bf16_a32(dit: K2TScaledTransformer) -> int:
    """在 LoRA 和卸载钩子之前仅替换主干 ff.down，保留原权重和 scale。"""
    if not isinstance(dit, K2TScaledTransformer) or not dit.transformer_blocks:
        raise ValueError("a32 需要 scaled-v2 主干")
    modules = dict(dit.named_modules())
    layers: list[tuple[str, ScaledLinear]] = []
    for i in range(len(dit.transformer_blocks)):
        name = f"transformer_blocks.{i}.ff.down"
        layer = modules.get(name)
        # FP8Linear 也继承 ScaledLinear，不能把已特化的层改回 BF16。
        if type(layer) is not ScaledLinear:
            raise ValueError(f"a32 要求 {name} 为未特化的 ScaledLinear")
        if layer.weight.shape != _DOWN_SHAPE or not layer.weight.is_contiguous():
            raise ValueError(f"a32 要求 {name} 使用形状为 {_DOWN_SHAPE} 的连续权重")
        layers.append((name, layer))
    for name, layer in layers:
        dit.set_submodule(name, _A32Down(layer, layer.weight_scale).train(layer.training))
    return len(layers)
