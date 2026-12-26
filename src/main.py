from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

from PIL import Image

import k2t  # noqa: F401  # 触发 K2TPipeline 子类注册
import zit  # noqa: F401  # 触发 ZitPipeline 子类注册
from base import BasePipeline
from config import (
    CompileMode,
    FP8GemmError,
    K2TKernels,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    VaeDecodeOptions,
    init_config,
    load_config,
    prompt_runtime_env,
)
from logger import setup_pipeline_logger
from lora import LoraError, lora_key, verify_loras
from utils import lock_glibc_allocator
from vram import VramPreflightError

# 获得当前模块独立的 Logger 实例
logger: logging.Logger = logging.getLogger(__name__)


def display_runtime_status(
    is_interactive: bool,
    cfg_name: str,
    model_type: ModelType,
    strategy: OffloadStrategy,
    compile_mode: CompileMode,
    vae_options: VaeDecodeOptions,
) -> None:
    """展示系统当前运行模式与基础环境配置"""
    print("=" * 55)
    mode_str = (
        "交互式终端 (Ctrl-D/'q'/'quit'/'exit' 退出, 生成中按 Ctrl+C 中断)"
        if is_interactive
        else "CLI 批处理"
    )
    print(f" 运行模式 : {mode_str}")
    print(f" 配置文件 : {cfg_name if cfg_name else '未指定'}")
    print(f" 模型类型 : {model_type.upper()}")
    print(f" 卸载策略 : {strategy.upper()}")
    print(f" 编译档位 : {compile_mode.upper()}")
    print(f" VAE 分片 : {'开启' if vae_options.tiling else '关闭'}")
    if strategy == OffloadStrategy.ASYM:
        print(f" VAE 批量 : {'自动' if vae_options.parallel else '单张'}")
    print("=" * 55 + "\n")


@dataclass(frozen=True, slots=True)
class PipelineKey:
    """只有影响加载的选项参与缓存，提示词、分辨率和 VAE 选项逐次派发。"""

    model_type: ModelType
    model_id: str
    strategy: OffloadStrategy
    compile_mode: CompileMode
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
        strategy: OffloadStrategy,
        compile_mode: CompileMode,
        vae_options: VaeDecodeOptions,
    ) -> None:
        # 先验证归档校验值。强度可单独切换，文件、内容或顺序变化才重建管线。
        loras = verify_loras(cfg.loras)
        key = PipelineKey(
            cfg.model_type, cfg.model_id, strategy, compile_mode, lora_key(loras), cfg.fp8_gemm, cfg.k2t
        )
        if self._pipe is None or self._key != key:
            # 在新实例的显存预检前释放旧权重。加载失败时不能命中旧缓存。
            self.close()
            self._pipe = BasePipeline.create(cfg.model_type)
            try:
                self._pipe.init_pipeline(
                    cfg.model_id,
                    strategy,
                    compile_mode,
                    loras,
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
            self._pipe.dispatch_pipeline(cfg, vae_options)
        except LoraError:
            self.close()
            raise


def main() -> None:
    # 顶层入口注入通用业务标识 "T2I"，完成系统 Handler 挂载
    setup_pipeline_logger("T2I")

    # 锁定 glibc allocator
    lock_glibc_allocator()

    # 预加载 Pillow 核心插件，杜绝后台多线程并发保存时的插件导入竞争
    Image.preinit()

    init_ok, is_interactive, strategy, compile_mode, vae_options, cfg_name, cfg = init_config()
    if not init_ok or cfg is None:
        sys.exit(1)

    session = PipelineSession()
    display_runtime_status(
        is_interactive, cfg_name, cfg.model_type, strategy, compile_mode, vae_options
    )
    try:
        if not is_interactive:
            if not cfg.prepare_outdir():
                sys.exit(1)
            session.run(cfg, strategy, compile_mode, vae_options)
            logger.info("批处理任务完成，系统安全退出")
            return

        while True:
            try:
                print("-" * 55)
                print(
                    f"输入指令 ['r': 运行 '{cfg_name}', 'i': 参数, 'e': 环境, 或直接输入新的配置路径]:"
                )
                choice = input().strip()
                command = choice.lower()
                if not choice:
                    continue
                if command in ("q", "quit", "exit"):
                    logger.info("收到退出指令，系统安全退出")
                    return
                if command == "e":
                    strategy, compile_mode, vae_options = prompt_runtime_env(
                        cfg, strategy, compile_mode, vae_options
                    )
                    display_runtime_status(
                        True, cfg_name, cfg.model_type, strategy, compile_mode, vae_options
                    )
                    continue
                if command == "i":
                    if not cfg.prompt_generation_params():
                        continue
                else:
                    if command != "r":
                        cfg_name = choice
                    loaded_cfg, loaded_ok = load_config(cfg_name)
                    if not loaded_ok:
                        continue
                    cfg = loaded_cfg

                if cfg.prepare_outdir():
                    session.run(cfg, strategy, compile_mode, vae_options)
            except EOFError:
                print()
                logger.info("收到 EOF 信号，系统安全退出")
                return
            except (LoraError, FP8GemmError, VramPreflightError) as exc:
                logger.error("%s", exc)
                continue
            except KeyboardInterrupt:
                print()
                logger.warning("捕捉到中断信号，当前任务已终止")
            else:
                continue
            # 退出 except 后，中断回溯不再持有模型及生成中的张量。
            session.close()
    except (MemoryError, LoraError, FP8GemmError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
    finally:
        session.close()


if __name__ == "__main__":
    main()
