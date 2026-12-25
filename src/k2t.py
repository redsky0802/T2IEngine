"""Krea-2-Turbo 的文本条件、蒸馏采样及 Qwen Image VAE 解码。"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

import torch
from torch.nn.utils import parametrize

from config import CompileMode, FP8GemmError, ModelType, PipelineConfig
from k2t_weights import load_k2t_pipeline
from pipeline import DiffusersPipeline
from utils import vae_batch_size_for_budget

if TYPE_CHECKING:
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
    from diffusers.pipelines.krea2.pipeline_output import Krea2PipelineOutput
    from PIL import Image

Prompt = tuple[torch.Tensor, torch.Tensor]
logger = logging.getLogger(__name__)


class K2TPipeline(DiffusersPipeline["Krea2Pipeline", Prompt], model_type=ModelType.K2T):
    """原版和 scaled 共用 Krea2Pipeline 的文本模板与采样器。"""

    def _load_pipeline(self, model_id: str) -> Krea2Pipeline:
        if self._fp8_gemm:
            try:
                pipe = load_k2t_pipeline(model_id, scaled_only=True)
            except ValueError as exc:
                raise FP8GemmError(f"fp8_gemm 需要 K2T scaled 目录，{exc}") from exc

            from models.k2t_fp8 import check_fp8_gemm, enable_fp8_gemm

            try:
                check_fp8_gemm("cuda")
                count = enable_fp8_gemm(pipe.transformer)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError) as exc:
                raise FP8GemmError(f"FP8 GEMM 初始化失败，请检查设备或关闭 fp8_gemm。{exc}") from exc
            logger.info("K2T 主干 | FP8 GEMM | %d 层 | E4M3 × E4M3 → BF16", count)
        else:
            pipe = load_k2t_pipeline(model_id)
            logger.info("K2T 主干 | BF16 GEMM")
        # 文本在 PAD 之后还有有效后缀，主干还会追加图像 token。
        # 不能丢弃 mask，或用只按有效长度截取前缀的 Flash 实现。
        pipe.transformer.set_attention_backend("native")
        pipe.vae.disable_slicing()
        # 与 ZIT 同为 512 像素、25% 重叠。分片开关仍由每次运行决定。
        pipe.vae.tile_sample_min_height = pipe.vae.tile_sample_min_width = 512
        pipe.vae.tile_sample_stride_height = pipe.vae.tile_sample_stride_width = 384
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

    def _decode_size(self, cfg: PipelineConfig) -> tuple[int, int]:
        # 打包后的潜变量只有 token 和通道两个非批量维度。
        # __call__ 向上对齐像素尺寸，_unpack_latents 本身却会向下取整。
        multiple = self.pipe.vae_scale_factor * self.pipe.patch_size
        height = math.ceil(cfg.height / multiple) * multiple
        width = math.ceil(cfg.width / multiple) * multiple
        return height, width

    def _vae_batch_size(
        self, count: int, sample: torch.Tensor, cfg: PipelineConfig, tiling: bool
    ) -> int:
        vae = self.pipe.vae
        height, width = self._decode_size(cfg)
        tile_h = min(height, vae.tile_sample_min_height) if tiling else height
        tile_w = min(width, vae.tile_sample_min_width) if tiling else width
        tiled = (tile_h, tile_w) != (height, width)
        # ComfyUI 的 2200 接近单帧 allocated 增量。gfx1201 / ROCm 10.2 整图
        # 768×1024 每张 reserved 增量约 3921–4118 MiB，1024² 单张约 5244 MiB。
        # 按实测上沿取 2750，BF16 分别预算 4125 和 5500 MiB。分片单独估算。
        coefficient = 2750 if torch.version.hip is not None and not tiled else 2200
        elements = coefficient * tile_h * tile_w
        if tiled:
            # Qwen 保留重叠分片（面积约为全图的 16/9）、拼好的行和最终 RGB 图。
            elements += 4 * 3 * height * width
        return vae_batch_size_for_budget(count, elements * vae.dtype.itemsize)

    def _vae_retry_size(self, size: int, error: RuntimeError, *, retrying: bool) -> int | None:
        rocm = torch.version.hip is not None
        if isinstance(error, torch.cuda.OutOfMemoryError) or (
            rocm and str(error) == "miopenStatusAllocFailed"
        ):
            # 小批量逐张回退，避免 3 张失败就直接退回单张。
            return size - 1 if size <= 4 else (size + 1) // 2
        # MIOpen 的未知错误无法确认是 OOM。同一批只允许一次缩批探测。
        if rocm and not retrying and str(error) == "miopenStatusUnknownError":
            return (size + 1) // 2
        return None

    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        z = self.pipe._unpack_latents(latents, *self._decode_size(cfg))

        vae = self.pipe.vae
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = torch.tensor(vae.config.latents_mean).view(shape).to(z)
        # 与 Diffusers 保持相同的 BF16 舍入顺序。
        inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(shape).to(z)
        try:
            pixels = vae.decode(z / inv_std + mean, return_dict=False)[0]
        except BaseException:
            # Qwen 的帧缓存可能在异常退出后继续持有 GPU 张量。
            vae.clear_cache()
            raise
        return cast(torch.Tensor, pixels[:, :, 0])
