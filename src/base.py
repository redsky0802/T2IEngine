from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from config import (
    DEFAULT_K2T_KERNELS,
    CompileMode,
    CompileScope,
    K2TKernels,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    VaeDecodeOptions,
)
from lora import LoraSpec


class BasePipeline(ABC):
    """T2I 推理管线抽象基类与子类注册表"""

    model_type: ClassVar[ModelType]
    _REGISTRY: ClassVar[dict[ModelType, type[BasePipeline]]] = {}

    def __init_subclass__(cls, model_type: ModelType | None = None, **kwargs: Any) -> None:
        """在子类定义时自动将其注册到对应的 ModelType 枚举键下"""
        super().__init_subclass__(**kwargs)
        if model_type is not None:
            cls.model_type = model_type
            cls._REGISTRY[model_type] = cls

    @classmethod
    def create(cls, model_type: ModelType) -> BasePipeline:
        """工厂方法: 根据模型类型枚举实例化对应的管线子类"""
        target_cls: type[BasePipeline] | None = cls._REGISTRY.get(model_type)
        if target_cls is None:
            raise ValueError(f"未注册的模型管线类型: {model_type}")
        return target_cls()

    def __init__(self) -> None:
        self.strategy = OffloadStrategy.ASYM
        self.compile_mode = CompileMode.NONE
        self.compile_scope = CompileScope.AUTO

    @abstractmethod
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
        """按首次任务预检并初始化管线，后续派发可以切换文本预计算。"""
        raise NotImplementedError

    @abstractmethod
    def dispatch_pipeline(
        self, cfg: PipelineConfig, vae_options: VaeDecodeOptions | None = None
    ) -> None:
        """根据当前配置与卸载策略分发推理任务"""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """释放管线资源，重复调用应当安全。"""
        raise NotImplementedError
