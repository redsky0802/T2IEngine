"""Krea-2-Turbo 的文本条件、蒸馏采样及 Qwen Image VAE 解码。"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, cast

import torch

from config import (
    CompileMode,
    CompileScope,
    FP8GemmError,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
)
from k2t_weights import load_k2t_pipeline
from pipeline import DiffusersPipeline, _resident
from vram import VaeEstimate

if TYPE_CHECKING:
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
    from diffusers.pipelines.krea2.pipeline_output import Krea2PipelineOutput
    from PIL import Image

    from pipeline import _CompileOptions

Prompt = tuple[torch.Tensor, torch.Tensor]
TextProjector = Callable[
    [torch.nn.Module, torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor
]
logger = logging.getLogger(__name__)


def _project_text(
    fusion: torch.nn.Module,
    projection: Callable[[torch.Tensor], torch.Tensor],
    embeds: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    # 与 Krea2Transformer2DModel.forward 一致，保留 PAD 和有效后缀。
    return projection(fusion(embeds, attention_mask=mask[:, None, None, :]))


class _ProjectedText(torch.nn.Module):
    """Krea2Pipeline.encode_prompt 要求四维输入，主干需要三维文本条件。"""

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if hidden_states.ndim != 4 or hidden_states.shape[2] != 1:
            raise ValueError("预计算文本应为 [batch, tokens, 1, hidden]")
        return hidden_states.squeeze(2)


class K2TPipeline(DiffusersPipeline["Krea2Pipeline", Prompt], model_type=ModelType.K2T):
    """原版和 scaled 共用 Krea2Pipeline 的文本模板与采样器。"""

    _precompute_modules = ("text_fusion", "txt_in")

    def __init__(self) -> None:
        super().__init__()
        self._compiled_text: TextProjector | None = None

    def _release_pipeline(self, pipe: Krea2Pipeline) -> None:
        self._compiled_text = None
        super()._release_pipeline(pipe)

    def _load_pipeline(self, model_id: str) -> Krea2Pipeline:
        # BF16 的 a32 和紧凑注意力可独立使用，两者都需要 scaled-v2。
        a32 = self._k2t.down_layout == "a32"
        feature = "a32" if a32 else self._k2t.attention
        if self._fp8_gemm:
            feature = "FP8 GEMM"
        if feature == "native" and self.compile_scope == CompileScope.BLOCK:
            feature = "scope = 'block'"
        if feature != "native":
            try:
                pipe = load_k2t_pipeline(model_id, scaled_only=True)
            except ValueError as exc:
                raise FP8GemmError(f"{feature} 需要 K2T scaled-v2 目录，{exc}") from exc
        else:
            pipe = load_k2t_pipeline(model_id)

        if self._fp8_gemm:
            from models.k2t_fp8 import check_fp8_gemm, enable_fp8_gemm

            aw64 = self._k2t.down_layout == "aw64"
            try:
                check_fp8_gemm("cuda", aw64=aw64)
                count = enable_fp8_gemm(pipe.transformer, aw64=aw64)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, ValueError) as exc:
                raise FP8GemmError(
                    f"FP8 GEMM 初始化失败，请检查设备或改用 gemm = 'bf16'。{exc}"
                ) from exc
            logger.info(
                "K2T 主干 | FP8 GEMM | %d 层 | E4M3 × E4M3 → BF16 | ff.down %s",
                count,
                self._k2t.down_layout,
            )
        elif a32:
            from models.k2t_bf16 import enable_bf16_a32

            try:
                count = enable_bf16_a32(pipe.transformer)
            except ValueError as exc:
                raise FP8GemmError(f"BF16 a32 初始化失败，{exc}") from exc
            logger.info("K2T 主干 | BF16 GEMM | %d 层 ff.down a32", count)
        else:
            logger.info("K2T 主干 | BF16 GEMM")
        # 文本融合始终使用完整 mask。compact-gqa 仅在预计算完成后替换主干。
        pipe.transformer.set_attention_backend("native")
        logger.info("K2T 主干注意力 | %s", self._k2t.attention)
        pipe.vae.disable_slicing()
        # 与 ZIT 同为 512 像素、25% 重叠。分片开关仍由每次运行决定。
        pipe.vae.tile_sample_min_height = pipe.vae.tile_sample_min_width = 512
        pipe.vae.tile_sample_stride_height = pipe.vae.tile_sample_stride_width = 384
        return pipe

    @property
    def _compact_default(self) -> bool:
        return self.compile_mode == CompileMode.DEFAULT and self._k2t.attention == "compact-gqa"

    def _compile_transformer(self, options: _CompileOptions) -> None:
        dit = self.pipe.transformer
        if self.compile_scope == CompileScope.BLOCK:
            compile_dit = dit.compile_repeated_blocks
            logger.info("K2T 编译 | 重复块 | %d 层", len(dit.transformer_blocks))
        else:
            compile_dit = dit.compile

        # 范围只改变编译入口。native 文本定长，compact 保留动态形状和相同的数值策略。
        if self._compact_default:
            from torch._inductor import list_options

            reduction = {
                "test_configs.force_filter_reduction_configs": True,
                "dynamic_scale_rblock": False,
            }
            missing = reduction.keys() - set(list_options())
            if not missing:
                # options 与 mode 互斥。绑定在主干入口，覆盖惰性编译和重编译。
                compile_dit(fullgraph=options["fullgraph"], dynamic=True, options=reduction)
                return
            logger.warning("Inductor 缺少 %s，沿用默认归约策略", sorted(missing))
        elif self.compile_mode == CompileMode.DEFAULT:
            options["dynamic"] = False
        compile_dit(**options)

    def _encode_prompt(self, text: str) -> Prompt:
        embeds, mask = self.pipe.encode_prompt(prompt=text)
        return embeds.to(device="cpu", copy=True), mask.to(device="cpu", copy=True)

    @contextmanager
    def _prepare_sampling(
        self, cfg: PipelineConfig, prompts: list[tuple[str, Prompt]]
    ) -> Iterator[None]:
        if not cfg.precompute_text:
            yield
            return

        start = time.perf_counter()
        dit = self.pipe.transformer
        compact = self._k2t.attention == "compact-gqa"
        if compact:
            from models.k2t_attention import compact_attention, compact_prompt

        fusion, projection = dit.text_fusion, dit.txt_in
        if self._compact_default:
            from models.k2t_attention import text_math

            # 每次派发按当前 LoRA 强度计算一次。完整投影完成后才剔除 PAD。
            project = _project_text
            attention = text_math(fusion)
        else:
            # 其余路径沿用原编译档位，只缓存入口，不缓存投影值。
            if self._compiled_text is None:
                options = self._compile_options()
                if options is not None:
                    self._compiled_text = torch.compile(_project_text, **options)
            project = self._compiled_text or _project_text
            attention = nullcontext()
        # ASYM / TEXT 的相邻阶段已负责回收，避免多做两轮全量 GC。NONE 已在推理设备上。
        stage = (
            _resident(fusion, projection, collect=False)
            if self.strategy in (OffloadStrategy.ASYM, OffloadStrategy.TEXT)
            else nullcontext()
        )
        with stage, torch.no_grad(), attention:
            device = next(fusion.parameters()).device
            for i, (key, (embeds, mask)) in enumerate(prompts):
                x = project(fusion, projection, embeds.to(device), mask.to(device))
                projected = x.unsqueeze(2).to(device="cpu", copy=True)
                pair = compact_prompt(projected, mask) if compact else (projected, mask)
                prompts[i] = key, pair
                del x, embeds
        logger.info(
            "文本融合预计算完成 | %d 条 | 耗时 %.2fs", len(prompts), time.perf_counter() - start
        )

        # 由上游按实际文本长度生成位置和图像网格。图只接收当前提示词的张量。
        # 手动卸载时这两组权重留在 CPU，待主干迁回后再恢复，供下次更改 LoRA 强度。
        try:
            dit.set_submodule("text_fusion", _ProjectedText())
            dit.set_submodule("txt_in", torch.nn.Identity())
            with compact_attention(dit) if compact else nullcontext():
                yield
        finally:
            dit.set_submodule("text_fusion", fusion)
            dit.set_submodule("txt_in", projection)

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

    def _vae_estimate(self, cfg: PipelineConfig, sample: torch.Tensor | None = None) -> VaeEstimate:
        vae = self.pipe.vae
        height, width = self._decode_size(cfg)
        tile_h = min(height, vae.tile_sample_min_height)
        tile_w = min(width, vae.tile_sample_min_width)
        # ComfyUI 的 2200 接近单帧 allocated 增量。gfx1201 / ROCm 10.2 整图
        # 768×1024 每张 reserved 增量约 3921–4118 MiB，1024² 单张约 5244 MiB。
        # 按实测上沿取 2750，BF16 分别预算 4125 和 5500 MiB。分片单独估算。
        coefficient = 2750 if torch.version.hip is not None else 2200
        whole = coefficient * height * width * vae.dtype.itemsize
        tiled = whole
        if (tile_h, tile_w) != (height, width):
            # Qwen 保留重叠分片（面积约为全图的 16/9）、拼好的行和最终 RGB 图。
            tiled = (2200 * tile_h * tile_w + 4 * 3 * height * width) * vae.dtype.itemsize
        return VaeEstimate(height, width, whole, tiled)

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
        unpack: Callable[[torch.Tensor, int, int], torch.Tensor] = self.pipe._unpack_latents
        z = unpack(latents, *self._decode_size(cfg))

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
