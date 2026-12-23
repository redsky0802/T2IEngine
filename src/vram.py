"""在 CPU 加载完成后、安装卸载钩子前，检查各策略的显存下限。"""

import logging
from itertools import chain

import torch
from torch import nn

from config import OffloadStrategy
from utils import vram_reserve_bytes

logger = logging.getLogger(__name__)
_MIB = 1024**2


def _weight_bytes(*modules: nn.Module, recurse: bool = True) -> int:
    """按实际 dtype 统计参数和 buffer，合并共享权重及重叠切片的字节区间。"""
    spans: list[tuple[int, int]] = []
    for module in modules:
        for tensor in chain(module.parameters(recurse=recurse), module.buffers(recurse=recurse)):
            start = tensor.data_ptr()
            spans.append((start, start + tensor.numel() * tensor.element_size()))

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
) -> None:
    """仅当驻留权重本身已放不下时拒绝本次加载，不自动切换策略。"""
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 或 ROCm 设备，无法执行显存预检")
    components = (text_encoder, transformer, vae)
    text, dit, decoder = (_weight_bytes(component) for component in components)
    # SEQ 按最大单层的直属参数和 buffer 估算，父层及常驻 buffer 可能额外占用显存。
    layer = max(
        _weight_bytes(module, recurse=False)
        for component in components
        for module in component.modules()
    )
    required = {
        OffloadStrategy.NONE: _weight_bytes(*components),
        OffloadStrategy.MODULE: max(text, dit, decoder),
        OffloadStrategy.SEQ: layer,
        # TEXT 逐张解码时 DiT 仍驻留。即使权重能放下，VAE 的激活和卷积工作空间也可能导致 OOM。
        OffloadStrategy.TEXT: max(text, _weight_bytes(transformer, vae)),
        OffloadStrategy.ASYM: max(text, dit, decoder),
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
    logger.info("各策略的权重下限（SEQ 仅计最大单层，不含激活和临时显存）")
    for option, size in required.items():
        if size > free:
            status = "显存不足"
        elif size + reserve > free:
            status = "余量偏低"
        else:
            status = "可尝试"
        logger.info("  %-6s %8.1f MiB  %s", option.name, size / _MIB, status)

    if required[strategy] > free:
        hint = "请释放显存或更换模型"
        for alternative in (OffloadStrategy.ASYM, OffloadStrategy.SEQ):
            if required[alternative] <= free:
                hint = f"请手动指定 --offload {alternative.value}"
                break
        raise MemoryError(
            f"{strategy.name} 至少需要 {required[strategy] / _MIB:.1f} MiB 显存，"
            f"当前空闲 {free / _MIB:.1f} MiB。{hint}"
        )
