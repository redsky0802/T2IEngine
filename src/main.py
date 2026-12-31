from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, replace

from PIL import Image

import k2t  # noqa: F401  # 触发 K2TPipeline 子类注册
import zit  # noqa: F401  # 触发 ZitPipeline 子类注册
from base import BasePipeline
from config import (
    CompileMode,
    CompileScope,
    FP8GemmError,
    K2TKernels,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    RuntimeConfigError,
    RuntimeOptions,
    RuntimeOverrides,
    VaeDecodeOptions,
    init_config,
    load_config,
    prompt_runtime_env,
)
from logger import setup_pipeline_logger
from lora import LoraError, active_loras, lora_key, verify_loras
from utils import lock_glibc_allocator
from vram import VramPreflightError

# 获得当前模块独立的 Logger 实例
logger: logging.Logger = logging.getLogger(__name__)


def display_runtime_status(
    name: str | None,
    cfg: PipelineConfig | None,
    runtime: RuntimeOptions,
    *,
    interactive: bool = True,
) -> None:
    print("=" * 55)
    print(f" 运行模式 : {'交互式终端' if interactive else 'CLI 批处理'}")
    print(f" 配置文件 : {name or '未选择'}")
    if cfg is not None:
        print(f" 模型类型 : {cfg.model_type.upper()}")
    print(f" 卸载策略 : {runtime.offload.upper()}")
    print(f" 编译档位 : {runtime.mode.upper()}")
    if runtime.mode != CompileMode.NONE:
        print(f" 编译范围 : {runtime.scope.upper()}")
    print(f" VAE 分片 : {'开启' if runtime.vae.tiling else '关闭'}")
    if runtime.offload == OffloadStrategy.ASYM:
        print(f" VAE 批量 : {'自动' if runtime.vae.parallel else '单张'}")
    print("=" * 55 + "\n")


@dataclass(frozen=True, slots=True)
class PipelineKey:
    """只有影响加载的选项参与缓存，提示词、分辨率和 VAE 选项逐次派发。"""

    model_type: ModelType
    model_id: str
    strategy: OffloadStrategy
    compile_mode: CompileMode
    compile_scope: CompileScope
    loras: tuple[tuple[str, str | None], ...]
    fp8_gemm: bool
    k2t: K2TKernels


class PipelineSession:
    """CLI 和交互模式共用的单实例缓存。"""

    def __init__(self) -> None:
        self._key: PipelineKey | None = None
        self._pipe: BasePipeline | None = None

    def close(self) -> None:
        pipe, self._pipe = self._pipe, None
        self._key = None
        if pipe is not None:
            pipe.close()

    def run(
        self,
        cfg: PipelineConfig,
        strategy: OffloadStrategy | None = None,
        compile_mode: CompileMode | None = None,
        vae_options: VaeDecodeOptions | None = None,
        *,
        compile_scope: CompileScope | None = None,
    ) -> None:
        # 保留 Python 调用方的显式参数，省略时采用任务设置。
        runtime = RuntimeOverrides(strategy, compile_mode, compile_scope).apply(cfg.runtime)
        if vae_options is not None:
            runtime = replace(runtime, vae=vae_options)
        runtime = runtime.resolved(cfg.model_type, cfg.k2t)
        cfg.k2t.validate(cfg.fp8_gemm, cfg.precompute_text, runtime.offload)
        loras = active_loras(verify_loras(cfg.loras))
        key = PipelineKey(
            cfg.model_type, os.path.expanduser(cfg.model_id), runtime.offload, runtime.mode,
            runtime.scope, lora_key(loras), cfg.fp8_gemm, cfg.k2t,
        )
        if self._pipe is None or self._key != key:
            # 在新实例的显存预检前释放旧权重。加载失败时不能命中旧缓存。
            self.close()
            self._pipe = BasePipeline.create(cfg.model_type)
            try:
                self._pipe.init_pipeline(
                    cfg.model_id,
                    runtime.offload,
                    runtime.mode,
                    loras,
                    compile_scope=runtime.scope,
                    fp8_gemm=cfg.fp8_gemm,
                    precompute_text=cfg.precompute_text,
                    k2t=cfg.k2t,
                )
            except BaseException:
                self.close()
                raise
            self._key = key
        else:
            logger.info("复用当前管线实例")
        try:
            self._pipe.dispatch_pipeline(cfg, runtime.vae)
        except LoraError:
            self.close()
            raise


def _job(cfg: PipelineConfig, overrides: RuntimeOverrides) -> PipelineConfig:
    """对当前任务应用覆盖，保留源配置，供 reset 和下一次派发使用。"""
    runtime = overrides.apply(cfg.runtime).resolved(cfg.model_type, cfg.k2t)
    cfg.k2t.validate(cfg.fp8_gemm, cfg.precompute_text, runtime.offload)
    return replace(cfg, runtime=runtime)


def _interactive(session: PipelineSession, overrides: RuntimeOverrides) -> None:
    cfg: PipelineConfig | None = None
    name: str | None = None
    display_runtime_status(name, cfg, overrides.apply(RuntimeOptions()))
    while True:
        try:
            print("-" * 55)
            run = f"r 重新读取并运行 {name}，i 手动生成，" if cfg is not None else ""
            choice = input(f"输入配置路径，{run}e 环境，reset 清除运行参数覆盖，q 退出\n> ").strip()
            command = choice.lower()
            if not choice:
                continue
            if command in ("q", "quit", "exit"):
                return
            if command in ("e", "reset"):
                overrides = (
                    RuntimeOverrides() if command == "reset" else prompt_runtime_env(cfg, overrides)
                )
                display_runtime_status(
                    name, cfg, overrides.apply(cfg.runtime if cfg else RuntimeOptions())
                )
                continue
            if command in ("i", "r") and cfg is None:
                print("请先输入配置文件路径。")
                continue

            if command == "i":
                assert cfg is not None
                if not cfg.prompt_generation_params():
                    continue
                job = _job(cfg, overrides)
            else:
                path = name if command == "r" else choice
                assert path is not None
                candidate, ok = load_config(path)
                if not ok:
                    continue
                job = _job(candidate, overrides)
                # 无效路径和不兼容的覆盖不能替换上一个可用的配置。
                name, cfg = path, candidate
            display_runtime_status(name, job, job.runtime)
            if job.prepare_outdir():
                session.run(job)
        except EOFError:
            print()
            return
        except (LoraError, FP8GemmError, RuntimeConfigError, VramPreflightError) as exc:
            logger.error("%s", exc)
            continue
        except KeyboardInterrupt:
            print()
            logger.warning("捕捉到中断信号，当前任务已终止")
        else:
            continue
        # 离开 except 后释放中断回溯中的模型和张量。
        session.close()


def main() -> None:
    setup_pipeline_logger("T2I")
    lock_glibc_allocator()
    Image.preinit()
    name, overrides = init_config()
    session = PipelineSession()
    try:
        if name is None:
            _interactive(session, overrides)
            return
        cfg, ok = load_config(name)
        if not ok:
            sys.exit(1)
        job = _job(cfg, overrides)
        display_runtime_status(name, job, job.runtime, interactive=False)
        if not job.prepare_outdir():
            sys.exit(1)
        session.run(job)
        logger.info("批处理任务完成，系统安全退出")
    except (MemoryError, LoraError, FP8GemmError, RuntimeConfigError, VramPreflightError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
    finally:
        session.close()


if __name__ == "__main__":
    main()
