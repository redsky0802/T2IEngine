"""Diffusers 管线共用的推理调度与组件生命周期。"""

from __future__ import annotations

import cProfile
import io
import logging
import os
import pstats
import time
from abc import abstractmethod
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import copy
from typing import TYPE_CHECKING, Generic, NotRequired, TypedDict, TypeVar, cast

import torch

from base import BasePipeline
from config import (
    DEFAULT_K2T_KERNELS,
    CompileMode,
    CompileScope,
    FP8GemmError,
    K2TKernels,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    RuntimeOptions,
    VaeDecodeOptions,
    resolve_compile_scope,
)
from lora import (
    CompiledLoraScales,
    LoraError,
    LoraSpec,
    active_loras,
    load_loras,
    lora_key,
    set_lora_weights,
    verify_loras,
)
from utils import save_image_task, vacuum_memory, vae_batch_size_for_budget
from vram import VaeEstimate, VramBudget, check_vram

if TYPE_CHECKING:
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline
    from PIL import Image

logger = logging.getLogger(__name__)
ENABLE_PROFILING = os.environ.get("DEBUG_PROFILE", "0") == "1"

PipeT = TypeVar("PipeT", bound="DiffusionPipeline")
PromptT = TypeVar("PromptT")
LatentItem = tuple[int, str, torch.Tensor]


class _CompileOptions(TypedDict):
    mode: str
    fullgraph: bool
    dynamic: NotRequired[bool]


@contextmanager
def _resident(*modules: torch.nn.Module, collect: bool = True) -> Iterator[None]:
    """仅用于手动卸载。阶段中断或部分加载失败时也要迁回 CPU。"""
    try:
        for module in modules:
            module.to("cuda")
        if collect:
            vacuum_memory()
        yield
    finally:
        for module in modules:
            module.to("cpu")
        if collect:
            vacuum_memory()


@contextmanager
def _profile_sample() -> Iterator[None]:
    with cProfile.Profile() as profile:
        yield
        torch.cuda.synchronize()
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(15)
    logger.debug("\n=== Pipeline 性能分析 ===\n%s", stream.getvalue())


class DiffusersPipeline(BasePipeline, Generic[PipeT, PromptT]):
    """只调度组件和任务。文本特征、采样参数及潜变量布局由具体模型解释。"""

    _precompute_modules: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self._pipe: PipeT | None = None
        self._fp8_gemm = False
        self._k2t = DEFAULT_K2T_KERNELS
        self._checked_precompute_text: bool | None = None
        self._vram: VramBudget | None = None
        self._checked_decode: tuple[int, int, bool] | None = None
        self._loras: tuple[LoraSpec, ...] = ()
        self._lora_scales: CompiledLoraScales | None = None

    @property
    def pipe(self) -> PipeT:
        if self._pipe is None:
            raise RuntimeError("管线尚未初始化或已关闭")
        return self._pipe

    @abstractmethod
    def _load_pipeline(self, model_id: str) -> PipeT:
        """在 CPU 加载并配置模型。"""
        raise NotImplementedError

    @abstractmethod
    def _encode_prompt(self, text: str) -> PromptT:
        """返回一条提示词的 CPU 特征。"""
        raise NotImplementedError

    @abstractmethod
    def _sample(
        self,
        cfg: PipelineConfig,
        prompt: PromptT,
        generator: torch.Generator | None,
        *,
        latent: bool,
    ) -> torch.Tensor | Image.Image:
        """generator 为 None 时执行单步预热，正式采样使用传入的种子。"""
        raise NotImplementedError

    @abstractmethod
    def _vae_estimate(self, cfg: PipelineConfig, sample: torch.Tensor | None = None) -> VaeEstimate:
        """预检按配置估算，ASYM 选批时还可以使用实际潜变量形状。"""
        raise NotImplementedError

    def _vae_batch_size(
        self, count: int, sample: torch.Tensor, cfg: PipelineConfig, tiling: bool
    ) -> int:
        """VAE 已就位，按实时可用显存和单张增量选批。"""
        return vae_batch_size_for_budget(count, self._vae_estimate(cfg, sample).extra(tiling))

    @abstractmethod
    def _decode_latents(self, latents: torch.Tensor, cfg: PipelineConfig) -> torch.Tensor:
        """将一批潜变量解码为 BCHW。"""
        raise NotImplementedError

    def init_pipeline(
        self,
        model_id: str,
        strategy: OffloadStrategy,
        compile_mode: CompileMode,
        loras: tuple[LoraSpec, ...] = (),
        *,
        compile_scope: CompileScope = CompileScope.AUTO,
        fp8_gemm: bool = False,
        precompute_text: bool = False,
        k2t: K2TKernels = DEFAULT_K2T_KERNELS,
    ) -> None:
        self.close()
        if fp8_gemm and self.model_type != ModelType.K2T:
            raise FP8GemmError("fp8_gemm 仅支持 K2T scaled 模型")
        if k2t != DEFAULT_K2T_KERNELS and self.model_type != ModelType.K2T:
            raise FP8GemmError(f"{self.model_type} 不支持 K2T 内核选项")
        k2t.validate(fp8_gemm, precompute_text, strategy)
        self._fp8_gemm = fp8_gemm
        self._k2t = k2t
        self.strategy = strategy
        self.compile_mode = compile_mode
        self.compile_scope = resolve_compile_scope(self.model_type, k2t, compile_mode, compile_scope)
        start = time.time()
        logger.info(
            "初始化 %s | 权重 %s | 卸载 %s | 编译 %s",
            self.model_type.upper(),
            model_id,
            strategy.name,
            compile_mode.name,
        )
        self._pipe = self._load_pipeline(os.path.expanduser(model_id))
        logger.debug("权重加载与模型配置完成 | 耗时 %.2fs", time.time() - start)
        try:
            # 在 CPU 上完成注入，让预检、Accelerate 和编译器都能看到完整的 DiT。
            self._loras = load_loras(self.pipe, loras)
            self._check_vram(precompute_text)
            self._configure_pipeline()
        except BaseException:
            self.close()
            raise
        logger.info("管线初始化完毕 | 总耗时 %.2fs", time.time() - start)

    def _compile_options(self) -> _CompileOptions | None:
        """主干和独立子图共用编译档位，每次返回独立选项。"""
        if self.compile_mode == CompileMode.DEFAULT:
            return {"mode": "default", "fullgraph": False, "dynamic": True}
        if self.compile_mode == CompileMode.EXTREME:
            return {"mode": "reduce-overhead", "fullgraph": False}
        return None

    def _check_vram(self, precompute_text: bool) -> None:
        pipe = self.pipe
        # 若切换失败，下一次派发（包括切回原设置）也要重新读取当前空闲量。
        self._checked_precompute_text = None
        self._checked_decode = None
        self._vram = check_vram(
            pipe.text_encoder,
            pipe.transformer,
            pipe.vae,
            self.strategy,
            precompute_modules=self._precompute_modules if precompute_text else (),
        )
        self._checked_precompute_text = precompute_text

    def _check_decode(self, cfg: PipelineConfig, tiling: bool) -> None:
        # 交互模式可以原位修改 cfg，缓存值而非对象。文本驻留方式变化会重置此记录。
        key = (cfg.width, cfg.height, tiling)
        if self._vram is None or key == self._checked_decode:
            return
        self._checked_decode = None
        pipe = self.pipe
        available = self._vram.available(
            self.strategy, pipe.text_encoder, pipe.transformer, pipe.vae
        )
        self._vram.report(self.strategy, self._vae_estimate(cfg), tiling, available)
        self._checked_decode = key

    def _configure_pipeline(self) -> None:
        pipe = self.pipe
        if self._loras and self.compile_mode != CompileMode.NONE:
            # PEFT 的 scaling 是普通字典，不随 .to() 或卸载钩子迁移。标量留在推理设备上。
            self._lora_scales = CompiledLoraScales(pipe.transformer, self._loras, device="cuda")

        start = time.time()
        if self.strategy == OffloadStrategy.NONE:
            pipe.to("cuda")
        elif self.strategy == OffloadStrategy.MODULE:
            pipe.enable_model_cpu_offload()
        elif self.strategy == OffloadStrategy.SEQ:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cpu")
        logger.debug("显存调度策略配置完成 | 耗时 %.2fs", time.time() - start)

        options = self._compile_options()
        if options is None:
            return

        # 原位编译保留模块身份，避免 Accelerate 在包装器和原模块上重复挂钩。
        start = time.time()
        self._compile_transformer(options)
        logger.debug("编译器挂载完成 | 耗时 %.2fs", time.time() - start)

    def _compile_transformer(self, options: _CompileOptions) -> None:
        self.pipe.transformer.compile(**options)

    def _release_pipeline(self, pipe: PipeT) -> None:
        """卸除钩子。子类可在此之后解除模型特有的引用。"""
        # SEQ 可能持有 meta 参数，不能在这里对整条管线调用 to("cpu")。
        if self.strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
            remove_hooks: Callable[[], None] = pipe.remove_all_hooks
            remove_hooks()

    def close(self) -> None:
        pipe, self._pipe = self._pipe, None
        self._checked_precompute_text = None
        self._checked_decode = None
        self._vram = None
        self._loras = ()
        self._lora_scales = None
        if pipe is None:
            return
        try:
            self._release_pipeline(pipe)
        finally:
            del pipe
            vacuum_memory()

    def dispatch_pipeline(
        self, cfg: PipelineConfig, vae_options: VaeDecodeOptions | None = None
    ) -> None:
        if cfg.fp8_gemm != self._fp8_gemm:
            raise FP8GemmError("fp8_gemm 已变化，请重新初始化管线")
        if cfg.k2t != self._k2t:
            raise FP8GemmError("K2T 内核选项已变化，请重新初始化管线")
        cfg.k2t.validate(cfg.fp8_gemm, cfg.precompute_text, self.strategy)
        if not isinstance(cfg.prompts, dict) or not cfg.prompts:
            raise ValueError("prompts 参数必须为非空字典")
        # 只有手动卸载会改变权重驻留。此时上一轮的组件均已迁回 CPU。
        if (
            self.strategy in (OffloadStrategy.ASYM, OffloadStrategy.TEXT)
            and cfg.precompute_text != self._checked_precompute_text
        ):
            logger.info("重新检查显存 | 文本预计算 %s", "开启" if cfg.precompute_text else "关闭")
            self._check_vram(cfg.precompute_text)
        if vae_options is None:
            vae_options = cfg.runtime.vae
        self._check_decode(cfg, vae_options.tiling)
        # 初始、完成和中断归档均使用真实管线设置，不能把覆盖写回下一次任务。
        cfg = copy(cfg)
        cfg.runtime = RuntimeOptions(
            self.strategy, self.compile_mode, self.compile_scope, vae_options
        ).resolved(self.model_type, self._k2t)
        if cfg.loras != self._loras:
            # 归档保留完整清单和摘要。管线只跟踪实际挂载项，编号与注入顺序一致。
            cfg.loras = verify_loras(cfg.loras)
            active = active_loras(cfg.loras)
            if lora_key(active) != lora_key(self._loras):
                raise LoraError("挂载的 LoRA 已变化，请重新初始化管线")
            if active != self._loras:
                set_lora_weights(self.pipe, active, self._lora_scales)
                self._loras = active
        if cfg.precompute_text and self.strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
            # Accelerate 需要从完整的 DiT 入口触发卸载钩子。归档实际执行的路径。
            logger.info("%s 使用逐步文本融合", self.strategy.name)
            cfg.precompute_text = False
        if vae_options.tiling:
            self.pipe.vae.enable_tiling()
        else:
            self.pipe.vae.disable_tiling()
        logger.debug("VAE 解码 | dtype=%s | tiling=%s", self.pipe.vae.dtype, vae_options.tiling)
        start = time.time()
        cfg.dump_toml(is_final=False)
        try:
            # Dynamo 在首次调用和重编译时追踪，预热与正式采样都需要此设置。
            float_config = (
                torch._dynamo.config.patch(specialize_float=True)
                if self.compile_mode == CompileMode.DEFAULT
                else nullcontext()
            )
            with float_config:
                self._run(cfg, cfg.runtime.vae)
            logger.info("管线执行完毕 | 总耗时 %.2fs", time.time() - start)
        finally:
            if cfg._executed_seeds:
                path = cfg.dump_toml(is_final=True)
                if path is not None:
                    logger.info("运行配置已归档至 %s", path)

    def _run(self, cfg: PipelineConfig, options: VaeDecodeOptions) -> None:
        pipe = self.pipe
        manual = self.strategy in (OffloadStrategy.TEXT, OffloadStrategy.ASYM)
        asym = self.strategy == OffloadStrategy.ASYM
        logger.info("阶段一: 提取文本特征")
        start = time.time()
        # 保留编码器注册。预热和采样均复用已编码的特征。
        encoder_stage = _resident(pipe.text_encoder) if manual else nullcontext()
        with encoder_stage, torch.no_grad():
            prompts = [(key, self._encode_prompt(text)) for key, text in cfg.prompts.items()]
        if not manual:
            vacuum_memory()
        logger.info("文本特征提取完成 | 耗时 %.2fs", time.time() - start)

        # Accelerate 管理 MODULE/SEQ，不能在这两条路径手动迁移组件。
        logger.info("阶段二: 启动推理循环 (%s)", self.strategy.name)
        if asym:
            stage = _resident(pipe.transformer)
        elif self.strategy == OffloadStrategy.TEXT:
            stage = _resident(pipe.transformer, pipe.vae)
        else:
            stage = nullcontext()
        with self._prepare_sampling(cfg, prompts), stage:
            items = self._run_sampling(cfg, prompts, asym)
            del prompts
        if not manual:
            vacuum_memory()

        if items:
            logger.info("阶段三: Transformer 已卸载，加载 VAE")
            with _resident(pipe.vae):
                self._decode_and_save(cfg, options, items)

    def _prepare_sampling(
        self, cfg: PipelineConfig, prompts: list[tuple[str, PromptT]]
    ) -> AbstractContextManager[None]:
        """在编码器卸载后、采样组件就位前准备本次任务的条件。"""
        return nullcontext()

    def _run_sampling(
        self, cfg: PipelineConfig, prompts: list[tuple[str, PromptT]], asym: bool
    ) -> list[LatentItem]:
        start = time.time()
        for key, prompt in prompts:
            self._sample(cfg, prompt, None, latent=True)
            logger.debug("[%s] 单步预热完成", key)
        vacuum_memory()
        logger.info("管线预热与资源预分配完成 | 耗时 %.2fs", time.time() - start)

        items: list[LatentItem] = []
        for i in range(cfg.count):
            seed = (
                cfg.seeds[i]
                if isinstance(cfg.seeds, list) and i < len(cfg.seeds)
                else round(time.time() * 1000)
            )
            generator = torch.Generator(device="cpu")
            logger.info("[迭代 %d/%d] 设定随机种子: %d", i + 1, cfg.count, seed)
            for key, prompt in prompts:
                start = time.time()
                # 同一轮的所有提示词使用相同的初始噪声。
                generator.manual_seed(seed)
                with _profile_sample() if asym and ENABLE_PROFILING else nullcontext():
                    result = self._sample(cfg, prompt, generator, latent=asym)
                if asym:
                    assert isinstance(result, torch.Tensor)
                    items.append((seed, key, result.to(device="cpu", copy=True)))
                    logger.debug("[%s] 潜变量已缓冲 | 耗时 %.2fs", key, time.time() - start)
                else:
                    assert not isinstance(result, torch.Tensor)
                    name = cfg.format_filename(seed, key)
                    result.save(cfg.outdir / name)
                    logger.info("%s 保存完成 | 耗时 %.2fs", name, time.time() - start)
                del result
        return items

    def _decode_batch(self, batch: list[LatentItem], cfg: PipelineConfig) -> list[Image.Image]:
        z = torch.cat([item[2] for item in batch], dim=0).to(
            device="cuda", dtype=self.pipe.vae.dtype, non_blocking=True
        )
        pixels = self._decode_latents(z, cfg)
        images = self.pipe.image_processor.postprocess(pixels, output_type="pil")
        torch.cuda.synchronize()
        return cast("list[Image.Image]", images)

    def _vae_retry_size(self, size: int, error: RuntimeError, *, retrying: bool) -> int | None:
        """返回失败批次的重试张数，None 表示原样抛出异常。"""
        return size // 2 if isinstance(error, torch.cuda.OutOfMemoryError) else None

    def _decode_and_save(
        self, cfg: PipelineConfig, options: VaeDecodeOptions, items: list[LatentItem]
    ) -> None:
        count = len(items)
        batch_size = 1
        if options.parallel and count > 1:
            batch_size = self._vae_batch_size(count, items[0][2], cfg, options.tiling)
        logger.info("阶段四: VAE 解码与保存 | batch_size = %d", batch_size)
        futures: list[Future[None]] = []
        workers = min(os.cpu_count() or 1, count)
        with ThreadPoolExecutor(max_workers=workers) as pool, torch.inference_mode():
            offset = 0
            batch_no = 0
            retrying = False
            while offset < count:
                start = time.time()
                batch = items[offset : offset + batch_size]
                try:
                    images = self._decode_batch(batch, cfg)
                except RuntimeError as exc:
                    if len(batch) == 1:
                        raise
                    smaller = self._vae_retry_size(len(batch), exc, retrying=retrying)
                    if smaller is None or not 0 < smaller < len(batch):
                        raise
                    reason = (
                        "显存不足" if isinstance(exc, torch.cuda.OutOfMemoryError) else str(exc)
                    )
                    logger.warning(
                        "VAE 解码 %d 张失败 (%s)，改用 %d 张重试", len(batch), reason, smaller
                    )
                    batch_size = smaller
                    images = None
                if images is None:
                    # 离开 except 后回溯才会释放失败批次的张量。仅重试未保存的潜变量。
                    retrying = True
                    vacuum_memory()
                    continue

                retrying = False
                offset += len(batch)
                batch_no += 1
                logger.debug(
                    "VAE 批次 %d 完成 | %d 张 | 耗时 %.2fs",
                    batch_no,
                    len(batch),
                    time.time() - start,
                )
                for (seed, key, _), image in zip(batch, images, strict=True):
                    # format_filename 会写入实际种子，在主线程按生成顺序调用。
                    path = cfg.outdir / cfg.format_filename(seed, key)
                    futures.append(pool.submit(save_image_task, image, path))
        for future in futures:
            future.result()
