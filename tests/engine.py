"""按命令行入口的模块名导入 src，避免测试同时加载两份管线注册表。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import pipeline
    import vram
    from base import BasePipeline
    from config import (
        CompileMode,
        CompileScope,
        FP8GemmError,
        ModelType,
        OffloadStrategy,
        PipelineConfig,
        RuntimeConfigError,
        RuntimeOptions,
        RuntimeOverrides,
        VaeDecodeOptions,
        load_config,
    )
    from k2t import K2TPipeline
    from lora import (
        CompiledLoraScales,
        LoraError,
        LoraSpec,
        load_loras,
        set_lora_weights,
        verify_loras,
    )
    from main import PipelineSession, main
    from pipeline import LatentItem
    from utils import lock_glibc_allocator, save_image_task, vram_reserve_bytes
    from zit import ZitPipeline
finally:
    sys.path.pop(0)

__all__ = [
    "BasePipeline",
    "CompileMode",
    "CompileScope",
    "CompiledLoraScales",
    "FP8GemmError",
    "K2TPipeline",
    "LatentItem",
    "LoraError",
    "LoraSpec",
    "ModelType",
    "OffloadStrategy",
    "PipelineConfig",
    "PipelineSession",
    "RuntimeConfigError",
    "RuntimeOptions",
    "RuntimeOverrides",
    "VaeDecodeOptions",
    "ZitPipeline",
    "load_config",
    "load_loras",
    "lock_glibc_allocator",
    "main",
    "pipeline",
    "save_image_task",
    "set_lora_weights",
    "verify_loras",
    "vram",
    "vram_reserve_bytes",
]
