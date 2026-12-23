"""Z-Image-Turbo 的权重、文本特征、采样及 VAE 约定。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import torch

from config import ModelType, PipelineConfig
from pipeline import DiffusersPipeline
from utils import calculate_vae_batch_size, resolve_attention_backend

if TYPE_CHECKING:
    from diffusers.pipelines.z_image.pipeline_output import ZImagePipelineOutput
    from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
    from PIL import Image

logger = logging.getLogger(__name__)


class ZitPipeline(
    DiffusersPipeline["ZImagePipeline", list[torch.Tensor]], model_type=ModelType.ZIT
):
    """Z-Image-Turbo 推理管线。"""

    def _load_pipeline(self, model_id: str) -> ZImagePipeline:
        from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        pipe.transformer.set_attention_backend(resolve_attention_backend())
        pipe.vae.disable_slicing()
        pipe.vae.tile_sample_min_size = 512
        pipe.vae.tile_latent_min_size = 64
        pipe.vae.tile_overlap_factor = 0.25
        return pipe

    def _encode_prompt(self, text: str) -> list[torch.Tensor]:
        encoded = self.pipe._encode_prompt(prompt=text)
        return [t.to(device="cpu", copy=True) for t in encoded]

    def _prepare_rope_cache(self, inference_device: torch.device) -> None:
        """首次预热时由 Diffusers 在 CPU 建表，并在推理设备上复用原版复数表。"""
        rope = self.pipe.transformer.rope_embedder
        tables = rope.freqs_cis
        if tables is None:
            tables = rope.precompute_freqs_cis(rope.axes_dims, rope.axes_lens, theta=rope.theta)
        elif tables[0].device == inference_device:
            return

        rope.freqs_cis = [table.to(inference_device) for table in tables]
        logger.debug("RoPE 频率表已就绪 | 推理设备: %s", inference_device)

    def _sample(
        self,
        cfg: PipelineConfig,
        prompt: list[torch.Tensor],
        generator: torch.Generator | None,
        *,
        latent: bool,
    ) -> torch.Tensor | Image.Image:
        embeds = cast(
            list[torch.FloatTensor],
            [t.to(device="cuda", dtype=self.pipe.transformer.dtype) for t in prompt],
        )
        warmup = generator is None
        if warmup:
            self._prepare_rope_cache(embeds[0].device)
        # ZIT 实测去掉 +1 会残留噪声。单步预热和正式采样的步数必须分开。
        output = cast(
            "ZImagePipelineOutput",
            self.pipe(
                prompt_embeds=embeds,
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=1 if warmup else cfg.steps + 1,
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
        height, width = sample.shape[-2:]
        return calculate_vae_batch_size(
            count,
            height,
            width,
            self.pipe.vae.dtype,
            tile_latent_size=self.pipe.vae.tile_latent_min_size if tiling else None,
        )

    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        vae = self.pipe.vae
        latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
        return cast(torch.Tensor, vae.decode(latents, return_dict=False)[0])
