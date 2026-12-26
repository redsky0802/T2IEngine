"""预检驻留权重下限，按本次尺寸和分片设置估算单张 VAE 解码峰值。"""

import logging
from dataclasses import dataclass
from itertools import chain

import torch
from torch import nn

from config import OffloadStrategy
from utils import vram_reserve_bytes

logger = logging.getLogger(__name__)
_MIB = 1024**2


class VramPreflightError(MemoryError):
    """当前空闲显存不足以容纳所选策略需要同时驻留的权重。"""


@dataclass(frozen=True, slots=True)
class VaeEstimate:
    """实际解码尺寸及两种模式下每张图的额外字节数，均不含权重。"""

    height: int
    width: int
    whole: int
    tiled: int

    def extra(self, tiling: bool) -> int:
        return self.tiled if tiling else self.whole


@dataclass(slots=True)
class VramBudget:
    """在安装卸载钩子前统计，只保留字节数，避免持有模型或读取 meta 参数。"""

    required: dict[OffloadStrategy, int]
    decode: dict[OffloadStrategy, int]
    initial_free: int | None
    reserve: int

    def peak(self, strategy: OffloadStrategy, extra: int) -> int:
        return max(self.required[strategy], self.decode[strategy] + extra)

    def available(self, strategy: OffloadStrategy, *components: nn.Module) -> int:
        # 第一次派发沿用安装钩子和搬运权重前的读数。之后重检时只加回已驻留的权重。
        if self.initial_free is not None:
            free, self.initial_free = self.initial_free, None
            return free
        free, _ = torch.cuda.mem_get_info()
        resident = 0
        if strategy == OffloadStrategy.NONE:
            resident = self.required[strategy]
        elif strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
            # Accelerate 可能留下常驻 buffer，跳过 CPU 和 meta 张量。
            resident = _weight_bytes(*components, cuda_only=True)
        logger.info(
            "复用管线显存预检 | 空闲 %.1f MiB，已驻留权重 %.1f MiB，安全余量 %.1f MiB",
            free / _MIB,
            resident / _MIB,
            self.reserve / _MIB,
        )
        return free + resident

    def check_weights(self, strategy: OffloadStrategy, available: int) -> None:
        if self.required[strategy] <= available:
            return
        self._table(available)
        hint = "请释放显存或更换模型"
        for alternative in (OffloadStrategy.ASYM, OffloadStrategy.SEQ):
            if self.required[alternative] <= available:
                hint = f"请手动指定 --offload {alternative.value}"
                break
        raise VramPreflightError(
            f"{strategy.name} 至少需要 {self.required[strategy] / _MIB:.1f} MiB 显存，"
            f"当前可用 {available / _MIB:.1f} MiB。{hint}"
        )

    def _table(self, available: int, extra: int | None = None) -> None:
        logger.info("各策略显存预检（SEQ 按最大单层估算，不含编码和采样激活）")
        for option, size in self.required.items():
            peak = self.peak(option, extra) if extra is not None else size
            if size > available:
                status = "显存不足"
            elif peak > available:
                status = "解码有 OOM 风险"
            elif peak + self.reserve > available:
                status = "余量偏低"
            else:
                status = "可尝试"
            estimate = f" | 含单张解码 {peak / _MIB:8.1f} MiB" if extra is not None else ""
            logger.info(
                "  %-6s 权重下限 %8.1f MiB%s  %s", option.name, size / _MIB, estimate, status
            )

    def report(
        self, strategy: OffloadStrategy, vae: VaeEstimate, tiling: bool, available: int
    ) -> None:
        self.check_weights(strategy, available)
        extra = vae.extra(tiling)
        mode = "整图"
        if tiling:
            mode = "分片" if vae.tiled != vae.whole else "整图（未超过分片阈值）"
        logger.info(
            "VAE 单张预检 | %dx%d %s | 额外 %.1f MiB | %s 解码阶段 %.1f MiB | 可用 %.1f MiB",
            vae.width,
            vae.height,
            mode,
            extra / _MIB,
            strategy.name,
            (self.decode[strategy] + extra) / _MIB,
            available / _MIB,
        )
        self._table(available, extra)
        peak = self.peak(strategy, extra)
        if peak > available:
            hints: list[str] = []
            if not tiling and self.peak(strategy, vae.tiled) <= available:
                hints.append("--vae-tiling")
            if strategy in (OffloadStrategy.NONE, OffloadStrategy.TEXT) and (
                self.peak(OffloadStrategy.ASYM, extra) <= available
            ):
                hints.append("--offload asym")
            hint = "可尝试 " + " 或 ".join(hints) if hints else "可降低分辨率或释放显存"
            logger.warning(
                "%s 单张解码估算超出可用显存 %.1f MiB，仍按当前配置运行。%s",
                strategy.name,
                (peak - available) / _MIB,
                hint,
            )


def _weight_bytes(*modules: nn.Module, recurse: bool = True, cuda_only: bool = False) -> int:
    """按实际 dtype 统计参数和 buffer，合并共享权重及重叠切片的字节区间。"""
    spans: list[tuple[int, int]] = []
    for module in modules:
        for tensor in chain(module.parameters(recurse=recurse), module.buffers(recurse=recurse)):
            if cuda_only and not tensor.is_cuda:
                continue
            start = tensor.data_ptr()
            size = tensor.numel() * tensor.element_size()
            # K2T 的 FP8 下投影按完整物理行迁移，包括最后一行的填充。
            # 只在行距和行数恰好覆盖底层存储时计入，避免把其他权重算进来。
            if (
                tensor.dtype == torch.float8_e4m3fn
                and tensor.ndim == 2
                and tensor.stride(1) == 1
                and tensor.stride(0) > tensor.shape[1]
                and tensor.storage_offset() == 0
            ):
                pitched = tensor.shape[0] * tensor.stride(0) * tensor.element_size()
                if tensor.untyped_storage().nbytes() == pitched:
                    size = pitched
            spans.append((start, start + size))

    total = end = 0
    for start, stop in sorted(spans):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def check_vram(
    text_encoder: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    strategy: OffloadStrategy,
    *,
    precompute_modules: tuple[str, ...] = (),
) -> VramBudget:
    """按阶段检查驻留权重。precompute_modules 指采样前单独迁入的 DiT 直属子模块。"""
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 或 ROCm 设备，无法执行显存预检")
    components = (text_encoder, transformer, vae)
    text, dit, decoder = (_weight_bytes(component) for component in components)
    if precompute_modules:
        prep = _weight_bytes(*(transformer.get_submodule(name) for name in precompute_modules))
        # 按路径排除预计算子树。共享参数和重叠 buffer 在每个阶段独立去重，
        # 直接用完整 DiT 减去预计算权重会漏算采样时仍有引用的部分。
        layers = [
            module
            for name, module in transformer.named_modules(remove_duplicate=False)
            if name.partition(".")[0] not in precompute_modules
        ]
        sampling = _weight_bytes(*layers, recurse=False)
        sampling_vae = _weight_bytes(*layers, *vae.modules(), recurse=False)
    else:
        prep, sampling = 0, dit
        sampling_vae = _weight_bytes(transformer, vae)
    # SEQ 按最大单层的直属参数和 buffer 估算，父层及常驻 buffer 可能额外占用显存。
    encoder_layer, dit_layer, vae_layer = (
        max(_weight_bytes(module, recurse=False) for module in component.modules())
        for component in components
    )
    required = {
        OffloadStrategy.NONE: _weight_bytes(*components),
        OffloadStrategy.MODULE: max(text, dit, decoder),
        OffloadStrategy.SEQ: max(encoder_layer, dit_layer, vae_layer),
        # TEXT 逐张解码时 DiT 仍驻留。即使权重能放下，VAE 的激活和卷积工作空间也可能导致 OOM。
        OffloadStrategy.TEXT: max(text, prep, sampling_vae),
        OffloadStrategy.ASYM: max(text, prep, sampling, decoder),
    }
    decode = {
        OffloadStrategy.NONE: required[OffloadStrategy.NONE],
        OffloadStrategy.MODULE: decoder,
        OffloadStrategy.SEQ: vae_layer,
        OffloadStrategy.TEXT: sampling_vae,
        OffloadStrategy.ASYM: decoder,
    }
    free, _ = torch.cuda.mem_get_info()
    reserve = vram_reserve_bytes()
    logger.info(
        "显存预检 | 空闲 %.1f MiB，安全余量 %.1f MiB | 编码器 %.1f，DiT %.1f，VAE %.1f MiB",
        free / _MIB,
        reserve / _MIB,
        text / _MIB,
        dit / _MIB,
        decoder / _MIB,
    )
    if precompute_modules:
        logger.info(
            "ASYM / TEXT 分阶段权重 | 文本预计算 %.1f，采样主干 %.1f，主干与 VAE 合计 %.1f MiB",
            prep / _MIB,
            sampling / _MIB,
            sampling_vae / _MIB,
        )
    budget = VramBudget(required, decode, free, reserve)
    budget.check_weights(strategy, free)
    return budget
