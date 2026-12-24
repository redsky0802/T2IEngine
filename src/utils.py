from __future__ import annotations

import ctypes
import gc
import logging
import os
import time
from importlib.util import find_spec
from pathlib import Path

import psutil
import torch
from PIL import Image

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


def vram_reserve_bytes() -> int:
    """Linux 和 WSL2 ROCm 留 1 GiB，WSL2 的其他后端保留 3.5 GiB。"""
    reserve_gib = 3.5 if torch.version.hip is None and os.path.exists("/dev/dxg") else 1
    return int(reserve_gib * 1024**3)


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
    # 采用 ComfyUI 的 AutoencoderKL 基础系数 2178，按 8×8 将 latent 面积换算为输出像素数。
    # MIOpen 的卷积工作空间随输入形状和算法变化，因此不套用固定的 AMD 倍率 2.73。
    # 在 Gentoo（gfx1201，ROCm 10.2，FAST）上实测 ZIT 单张 1024×1024 BF16 整图解码，
    # 设置 MIOPEN_DEBUG_DISABLE_FIND_DB=1 后，扣除基线的显存峰值从 6016 降至 2434 MiB。
    sample_bytes = 2178 * latent_height * latent_width * 8 * 8 * dtype.itemsize
    return vae_batch_size_for_budget(num_samples, sample_bytes)


def vae_batch_size_for_budget(num_samples: int, sample_bytes: int) -> int:
    """VAE 就位后按驱动空闲量扣除安全余量，至少尝试一张。"""
    gib = 1024**3
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    reserve_bytes = vram_reserve_bytes()
    usable_bytes = max(0, free_bytes - reserve_bytes)
    logger.debug(
        "VRAM 已用 %.2f / %.2f GiB | 空闲 %.2f GiB | 安全余量 %.2f GiB",
        (total_bytes - free_bytes) / gib, total_bytes / gib, free_bytes / gib, reserve_bytes / gib,
    )
    logger.debug(
        "VAE 解码预算 | 可用 %.2f GiB | 单张 %.2f GiB",
        usable_bytes / gib, sample_bytes / gib,
    )
    return max(1, min(num_samples, 8, usable_bytes // sample_bytes))


def save_image_task(img: Image.Image, out_path: Path) -> None:
    """后台线程只负责 PNG 压缩和写入，文件名和种子由主线程确定。"""
    out_file = out_path.name
    if not out_path.parent.is_dir():
        logger.error("输出目录不存在，跳过图片保存: %s", out_path)
        return

    try:
        t0: float = time.time()
        img.save(out_path)
        logger.info(
            f"{out_file} 保存完成 | 异步I/O: {time.time() - t0:.2f}s"
        )
    except OSError as e:
        logger.error(f"{out_file} 保存失败: {e}")
