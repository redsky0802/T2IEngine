"""Krea-2-Turbo 的文本条件、蒸馏采样及 Qwen Image VAE 解码。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch.nn.utils import parametrize

from config import CompileMode, ModelType, PipelineConfig
from k2t_weights import load_k2t_pipeline
from pipeline import DiffusersPipeline

if TYPE_CHECKING:
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
    from diffusers.pipelines.krea2.pipeline_output import Krea2PipelineOutput
    from PIL import Image

Prompt = tuple[torch.Tensor, torch.Tensor]


class K2TPipeline(DiffusersPipeline["Krea2Pipeline", Prompt], model_type=ModelType.K2T):
    """原版和 scaled 共用 Krea2Pipeline 的文本模板与采样器。"""

    def _load_pipeline(self, model_id: str) -> Krea2Pipeline:
        pipe = load_k2t_pipeline(model_id)
        # 文本在 PAD 之后还有有效后缀，主干还会追加图像 token。
        # 不能丢弃 mask，或用只按有效长度截取前缀的 Flash 实现。
        pipe.transformer.set_attention_backend("native")
        pipe.vae.disable_slicing()
        return pipe

    def _release_pipeline(self, pipe: Krea2Pipeline) -> None:
        super()._release_pipeline(pipe)
        if self.compile_mode == CompileMode.NONE:
            return

        # 加载器已从仓库导入该组件。只清理自制模型的调制表。
        from models.k2t_scaled import K2TScaledTransformer

        dit = pipe.transformer
        if not isinstance(dit, K2TScaledTransformer):
            return

        # FX 图可保留参数化生成的动态类，其属性闭包又持有整个 block。
        # 仅在销毁时移除属性，保留原始 FP32 参数，不清空全局编译缓存。
        for block in (*dit.transformer_blocks, dit.final_layer):
            if parametrize.is_parametrized(block, "scale_shift_table"):
                parametrize.remove_parametrizations(
                    block, "scale_shift_table", leave_parametrized=False
                )

    def _encode_prompt(self, text: str) -> Prompt:
        embeds, mask = self.pipe.encode_prompt(prompt=text)
        return embeds.to(device="cpu", copy=True), mask.to(device="cpu", copy=True)

    def _sample(
        self,
        cfg: PipelineConfig,
        prompt: Prompt,
        generator: torch.Generator | None,
        *,
        latent: bool,
    ) -> torch.Tensor | Image.Image:
        embeds, mask = prompt
        device = self.pipe._execution_device
        output = cast(
            "Krea2PipelineOutput",
            self.pipe(
                prompt_embeds=embeds.to(device=device),
                prompt_embeds_mask=mask.to(device=device),
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=1 if generator is None else cfg.steps,
                guidance_scale=0.0,
                generator=generator,
                output_type="latent" if latent else "pil",
            ),
        )
        if latent:
            return cast(torch.Tensor, output.images)
        return cast("Image.Image", output.images[0])

    def _vae_batch_size(
        self, count: int, sample: torch.Tensor, cfg: PipelineConfig, tiling: bool
    ) -> int:
        # Qwen Image VAE 的激活和分片布局不同，不能套用 ZIT 的显存预算。
        return 1

    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        pipe = self.pipe
        # __call__ 向上对齐像素尺寸，_unpack_latents 本身却会向下取整。
        multiple = pipe.vae_scale_factor * pipe.patch_size
        height = math.ceil(cfg.height / multiple) * multiple
        width = math.ceil(cfg.width / multiple) * multiple
        z = pipe._unpack_latents(latents, height, width)

        vae = pipe.vae
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = torch.tensor(vae.config.latents_mean).view(shape).to(z)
        # 与 Diffusers 保持相同的 BF16 舍入顺序。
        inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(shape).to(z)
        pixels = vae.decode(z / inv_std + mean, return_dict=False)[0]
        return cast(torch.Tensor, pixels[:, :, 0])
