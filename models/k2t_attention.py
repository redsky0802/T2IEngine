"""K2T 的单提示词 Flash GQA。只在文本融合并剔除 PAD 后替换主干处理器。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import (
    Krea2Attention,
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
        q = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        k = attn.to_k(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        v = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = attn.to_gate(hidden_states)
        q, k = attn.norm_q(q), attn.norm_k(k)
        if image_rotary_emb is not None:
            q = _rotate(q, image_rotary_emb, sequence_dim=1)
            k = _rotate(k, image_rotary_emb, sequence_dim=1)

        # 限定当前调用，避免影响文本融合和非 ASYM 路径中的 VAE。
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True
            )
        return attn.to_out[0](out.transpose(1, 2).flatten(2, 3) * torch.sigmoid(gate))


@contextmanager
def compact_attention(dit: Krea2Transformer2DModel) -> Iterator[None]:
    """采样期间生效，正常退出或中断后均恢复原处理器。"""
    layers = (cast(Krea2Attention, b.attn) for b in dit.transformer_blocks)
    saved = [(attn, attn.get_processor()) for attn in layers]
    processor = _CompactGQA()
    try:
        for attn, _ in saved:
            # Diffusers 0.43 的处理器联合类型尚未列出 Krea2。
            attn.set_processor(cast(Any, processor))
        yield
    finally:
        for attn, previous in saved:
            attn.set_processor(previous)
