"""Z-Image-Turbo 的权重、文本特征、采样及 VAE 约定。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import torch

from config import ModelType, PipelineConfig
from pipeline import DiffusersPipeline
from utils import resolve_attention_backend
from vram import VaeEstimate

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
        output = cast(
            "ZImagePipelineOutput",
            self.pipe(
                prompt_embeds=embeds,
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=1 if warmup else cfg.steps,
                guidance_scale=0.0,
                generator=generator,
                output_type="latent" if latent else "pil",
            ),
        )
        if latent:
            return cast(torch.Tensor, output.images)
        return cast("Image.Image", output.images[0])

    def _vae_estimate(self, cfg: PipelineConfig, sample: torch.Tensor | None = None) -> VaeEstimate:
        scale = self.pipe.vae_scale_factor
        if sample is None:
            # ZImagePipeline 要求输入尺寸为 2 × scale 的整数倍。
            height, width = cfg.height, cfg.width
        else:
            height, width = (n * scale for n in sample.shape[-2:])
        tile = self.pipe.vae.tile_latent_min_size * scale
        # 采用 ComfyUI 的 AutoencoderKL 基础系数 2178，按 8×8 将 latent 面积换算为输出像素数。
        # MIOpen 的卷积工作空间随输入形状和算法变化，因此不套用固定的 AMD 倍率 2.73。
        # 在 Gentoo（gfx1201，ROCm 10.2，FAST）上实测 ZIT 单张 1024×1024 BF16 整图解码，
        # 设置 MIOPEN_DEBUG_DISABLE_FIND_DB=1 后，扣除基线的显存峰值从 6016 降至 2434 MiB。
        per_pixel = 2178 * self.pipe.vae.dtype.itemsize
        return VaeEstimate(
            height,
            width,
            per_pixel * height * width,
            per_pixel * min(height, tile) * min(width, tile),
        )

    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        vae = self.pipe.vae
        latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
        return cast(torch.Tensor, vae.decode(latents, return_dict=False)[0])
