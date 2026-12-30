"""供打包、管线、LoRA 和 FP8 测试共用的本地微型模型。"""

from pathlib import Path
from typing import Protocol, cast

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage,
)
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel


class _ProgressConfig(Protocol):
    def set_progress_bar_config(self, *, disable: bool) -> None: ...


def disable_progress(pipe: _ProgressConfig) -> None:
    """静默运行微型管线，保留 Diffusers 的正常采样流程。"""
    pipe.set_progress_bar_config(disable=True)


def tokenizer() -> AutoTokenizer:
    # 两个 Pipeline 的形参都标注为 AutoTokenizer，其工厂实际返回具体 tokenizer。
    return cast(AutoTokenizer, Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}, merges=[]))


def tiny_k2t(root: Path, *, kv_heads: int = 1) -> Krea2Transformer2DModel:
    config = Qwen3VLConfig.from_dict(
        {
            "text_config": {
                "vocab_size": 8,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "pad_token_id": 0,
            },
            "vision_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "depth": 1,
                "deepstack_visual_indexes": [],
            },
        }
    )
    dit = Krea2Transformer2DModel(
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=kv_heads,
        intermediate_size=32,
        timestep_embed_dim=8,
        text_hidden_dim=16,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=32,
        axes_dims_rope=(2, 2, 4),
    )
    pipe = Krea2Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
        vae=AutoencoderKLQwenImage(base_dim=8, num_res_blocks=1),
        text_encoder=Qwen3VLModel(config),
        tokenizer=tokenizer(),
        transformer=dit,
        is_distilled=True,
    )
    pipe.save_pretrained(str(root), safe_serialization=True, max_shard_size="32KB")
    return dit
