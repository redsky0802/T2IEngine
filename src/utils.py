from __future__ import annotations

import ctypes
import gc
import logging
import os
import time
from importlib.util import find_spec
from pathlib import Path
from PIL import Image

import psutil
import torch

from config import PipelineConfig

# 获得当前模块独立的 Logger 实例 (依赖标准库层级冒泡)
logger: logging.Logger = logging.getLogger(__name__)

# 上次 DEBUG 采样时各设备的累计分配重试数和 OOM 数
_last_allocator_counts: dict[int, tuple[int, int]] = {}


def lock_glibc_allocator() -> None:
    """在初始化阶段锁死 glibc ptmalloc 的动态阈值，强制 >128KB 的张量直接走 mmap/munmap"""
    try:
        libc = ctypes.CDLL("libc.so.6")
        M_TRIM_THRESHOLD = -1
        M_MMAP_THRESHOLD = -3
        M_ARENA_MAX = -8

        libc.mallopt(M_TRIM_THRESHOLD, 131072)  # 128 KB
        libc.mallopt(M_MMAP_THRESHOLD, 131072)  # 128 KB (禁止动态上调阈值)
        libc.mallopt(M_ARENA_MAX, 2)            # 限制多线程 Arena 数量
    except Exception:
        pass


def vacuum_memory() -> None:
    """执行垃圾回收与显存缓存清理"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()

    if not logger.isEnabledFor(logging.DEBUG):
        return

    # 读取当前主进程的常驻内存 (RSS)
    process = psutil.Process(os.getpid())
    mib = 1024**2
    ram_rss_mib = process.memory_info().rss / mib

    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        stats = torch.cuda.memory_stats(device)
        logger.debug(
            "显存回收完毕 | 进程 RAM: %.0f MiB | VRAM 占用: %.0f MiB (分配器预留: %.0f MiB)",
            ram_rss_mib,
            stats["allocated_bytes.all.current"] / mib,
            stats["reserved_bytes.all.current"] / mib,
        )
        retries, ooms = stats["num_alloc_retries"], stats["num_ooms"]
        prev_retries, prev_ooms = _last_allocator_counts.get(device, (0, 0))
        logger.debug(
            "VRAM 区间峰值 | 占用 %.0f MiB | 预留 %.0f MiB | 重试 %d | OOM %d",
            stats["allocated_bytes.all.peak"] / mib,
            stats["reserved_bytes.all.peak"] / mib,
            retries - prev_retries,
            ooms - prev_ooms,
        )
        _last_allocator_counts[device] = (retries, ooms)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        logger.debug("内存回收完毕 | 进程 RAM: %.0f MiB", ram_rss_mib)


def resolve_attention_backend() -> str:
    """探测运行环境是否包含 flash_attn，若未安装则回退至 PyTorch 原生 _native_flash"""
    if find_spec("flash_attn") is not None:
        return "flash"
    logger.debug("未检测到 flash_attn，Attention 后端已自动回退至 _native_flash")
    return "_native_flash"


def calculate_vae_batch_size(
    num_samples: int,
    latent_height: int,
    latent_width: int,
    dtype: torch.dtype,
    *,
    tile_latent_size: int | None = None,
) -> int:
    """按驱动报告的空闲显存和 8× AutoencoderKL 的单张解码预算估算批量。"""
    if num_samples <= 1:
        return 1

    if tile_latent_size is not None:
        latent_height = min(latent_height, tile_latent_size)
        latent_width = min(latent_width, tile_latent_size)
    # ComfyUI 的基础估算：每个 latent 像素对应 8×8 个输出像素。
    sample_bytes = 2178 * latent_height * latent_width * 8 * 8 * dtype.itemsize

    gib = 1024**3
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    # ROCm/WSL2 的 ROCDXG 与 Linux 一样报告整卡物理空闲量。
    # 其他 WSL 后端沿用原有的 3.5 GiB 余量。
    reserve_gib = 3.5 if torch.version.hip is None and os.path.exists("/dev/dxg") else 1
    usable_bytes = max(0, free_bytes - int(reserve_gib * gib))
    logger.debug(
        "VRAM 已用 %.2f / %.2f GiB | 空闲 %.2f GiB | 安全余量 %.2f GiB",
        (total_bytes - free_bytes) / gib, total_bytes / gib, free_bytes / gib, reserve_gib,
    )
    logger.debug(
        "VAE 解码预算 | 可用 %.2f GiB | 单张 %.2f GiB",
        usable_bytes / gib, sample_bytes / gib,
    )
    return max(1, min(num_samples, 8, usable_bytes // sample_bytes))


def save_image_task(
    img: Image.Image,
    cfg: PipelineConfig,
    seed: int,
    key: str,
) -> None:
    """后台线程异步执行 PNG 压缩与落盘，统一提供目录检查与 I/O 异常保护"""
    if not cfg.outdir.is_dir():
        logger.error(
            f"输出目录不存在，跳过图片保存 (seed={seed}, key={key}): {cfg.outdir}"
        )
        return

    out_file: str = cfg.format_filename(seed, key)
    out_path: Path = cfg.outdir / out_file
    try:
        t0: float = time.time()
        img.save(out_path)
        logger.info(
            f"{out_file} 保存完成 | 异步I/O: {time.time() - t0:.2f}s"
        )
    except OSError as e:
        logger.error(f"{out_file} 保存失败: {e}")
