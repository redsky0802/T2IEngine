"""K2T 紧凑采样。先在完整文本上融合，再对有效文本和图像执行分组注意力。"""

from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from itertools import chain
from typing import Any, cast

import torch
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import (
    Krea2Attention,
    Krea2TextFusion,
    Krea2Transformer2DModel,
)
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Diffusers 0.43 的实数 RoPE 分支接收 (cos, sin)，返回单个张量。
_rotate = cast(Callable[..., Tensor], apply_rotary_emb)


def compact_prompt(projected: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """在 CPU 上按真实 mask 保序选择。Krea2 的 PAD 后面还有有效后缀。"""
    if (
        projected.ndim != 4
        or projected.shape[0] != 1
        or projected.shape[2] != 1
        or mask.shape != projected.shape[:2]
        or mask.dtype != torch.bool
        or mask.device.type != "cpu"
        or projected.device.type != "cpu"
    ):
        raise ValueError("compact-gqa 需要 CPU 上的 [1,T,1,D] 文本和 [1,T] 布尔 mask")
    rows = mask[0].nonzero(as_tuple=True)[0]
    if not rows.numel():
        raise ValueError("compact-gqa 没有有效文本 token")
    return projected.index_select(1, rows), mask.index_select(1, rows)


def _project(attn: Krea2Attention, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    q = attn.to_q(x).unflatten(-1, (attn.num_heads, attn.head_dim))
    k = attn.to_k(x).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    v = attn.to_v(x).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    gate = attn.to_gate(x)
    return attn.norm_q(q), attn.norm_k(k), v, gate


class _TextMath:
    """只提升 TextFusion 的 SDPA 精度，保留投影、归一化和门控的原始 dtype。"""

    def __call__(
        self,
        attn: Krea2Attention,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        image_rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if image_rotary_emb is not None:
            raise ValueError("TextFusion 不应带有图像 RoPE")
        q, k, v, gate = _project(attn, hidden_states)
        # layerwise 沿文本编码器的层轴计算，无 mask。refiner 保留完整的 key mask。
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                attn_mask=attention_mask,
                enable_gqa=attn.num_heads != attn.num_kv_heads,
            )
        out = out.to(q.dtype).transpose(1, 2).flatten(2, 3)
        project: Callable[[Tensor], Tensor] = attn.to_out[0]
        return project(out * torch.sigmoid(gate))


class _CompactGQA:
    def __call__(
        self,
        attn: Krea2Attention,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        image_rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        # compact_prompt 已保证文本全有效，Diffusers 追加的图像 mask 也全为真。
        # 只接受这种联合 padding mask，不能把区域掩码当成 padding 丢弃。
        if attention_mask is not None and (
            attention_mask.dtype != torch.bool
            or attention_mask.shape != (1, 1, 1, hidden_states.shape[1])
        ):
            raise ValueError("compact-gqa 不支持额外的注意力掩码")
        q, k, v, gate = _project(attn, hidden_states)
        if image_rotary_emb is not None:
            q = _rotate(q, image_rotary_emb, sequence_dim=1)
            k = _rotate(k, image_rotary_emb, sequence_dim=1)

        # 删除 PAD 后无需联合 mask。保留分组头，让 SDPA 按设备和形状选择后端。
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True
        )
        project: Callable[[Tensor], Tensor] = attn.to_out[0]
        return project(out.transpose(1, 2).flatten(2, 3) * torch.sigmoid(gate))


def text_math(fusion: Krea2TextFusion) -> AbstractContextManager[None]:
    blocks = chain(fusion.layerwise_blocks, fusion.refiner_blocks)
    return _processors((cast(Krea2Attention, b.attn) for b in blocks), _TextMath())


def compact_attention(dit: Krea2Transformer2DModel) -> AbstractContextManager[None]:
    layers = (cast(Krea2Attention, b.attn) for b in dit.transformer_blocks)
    return _processors(layers, _CompactGQA())


@contextmanager
def _processors(
    layers: Iterable[Krea2Attention], processor: _TextMath | _CompactGQA
) -> Iterator[None]:
    """只替换当前阶段的处理器，正常退出或中断后均恢复。"""
    saved = [(attn, attn.get_processor()) for attn in layers]
    try:
        for attn, _ in saved:
            # Diffusers 0.43 的处理器联合类型尚未列出 Krea2。
            attn.set_processor(cast(Any, processor))
        yield
    finally:
        for attn, previous in saved:
            attn.set_processor(previous)
