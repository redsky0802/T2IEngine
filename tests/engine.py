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
        FP8GemmError,
        ModelType,
        OffloadStrategy,
        PipelineConfig,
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
    from main import PipelineSession
    from zit import ZitPipeline
finally:
    sys.path.pop(0)

__all__ = [
    "BasePipeline",
    "CompileMode",
    "CompiledLoraScales",
    "FP8GemmError",
    "K2TPipeline",
    "LoraError",
    "LoraSpec",
    "ModelType",
    "OffloadStrategy",
    "PipelineConfig",
    "PipelineSession",
    "VaeDecodeOptions",
    "ZitPipeline",
    "load_config",
    "load_loras",
    "pipeline",
    "set_lora_weights",
    "verify_loras",
    "vram",
]
