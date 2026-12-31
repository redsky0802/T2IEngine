"""保留真实的 CLI、会话与恢复逻辑。只在测试子进程内挂接观测点。"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import logging
import signal
import sys
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Never
from unittest.mock import patch

import psutil
import torch
from PIL import Image

from tests.engine import (
    BasePipeline,
    K2TPipeline,
    ModelType,
    PipelineConfig,
    PipelineSession,
    VaeDecodeOptions,
    ZitPipeline,
    vram,
)
from tests.events import record
from tests.longrun.common import MIB
from tests.longrun.vae import MeasuredK2T


class Limited(RuntimeError):
    """资源受限，未验证完整目标。"""


class SlowSample(RuntimeError):
    """正式采样用时超出当前平台的时间预算。"""


class Cancelled(BaseException):
    """用户取消整个测试，不允许交互命令行把它当作单项自动中断。"""


def cancel(sig: int, frame: object) -> Never:
    raise Cancelled


class ObservedSession(PipelineSession):
    def __init__(self, root: Path, limit: float, rss_limit: int | None = None) -> None:
        super().__init__()
        self.root = root
        self.limit = limit
        self.rss_limit = rss_limit
        self.rss: dict[str, list[int]] = {}
        self.loaded: list[bool] = []
        self.closed = 0
        self.samples: dict[str, list[str]] = {}

    def close(self) -> None:
        old = self._pipe
        if self._key is None or not isinstance(old, (K2TPipeline, ZitPipeline)):
            super().close()
            return
        name = str(self._key.model_type)
        refs = [
            (weakref.ref(p), p.numel() * p.element_size()) for p in old.pipe.transformer.parameters()
        ]
        super().close()
        gc.collect()
        self.closed += 1
        live = sum(s for p, s in refs if p() is not None)
        rss = psutil.Process().memory_info().rss
        series = self.rss.setdefault(name, [])
        series.append(rss)
        growth = (rss - series[1]) / MIB if len(series) >= 2 else None
        record(
            self.root,
            "close",
            model=name,
            live_dit_bytes=live,
            rss_mib=rss / MIB,
            rss_growth_mib=growth,
            allocated_mib=torch.cuda.memory_allocated() / MIB,
            reserved_mib=torch.cuda.memory_reserved() / MIB,
        )
        # 异常尚在传播时，回溯本身可能持有旧权重。保留真正的失败或用户取消。
        if sys.exception() is not None:
            return
        if live:
            raise RuntimeError(f"关闭后仍有 {live} 字节 DiT 参数存活")
        if growth is not None and self.rss_limit is not None and growth > self.rss_limit:
            raise RuntimeError("回收后 RSS 变化超过指定上限")

    def run(self, cfg: PipelineConfig, *args: Any, **kwargs: Any) -> None:
        old = self._pipe
        name = cfg.outdir.name
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()
        record(
            self.root,
            "begin",
            case=name,
            size=[cfg.width, cfg.height],
            steps=cfg.steps,
            free_total_bytes=torch.cuda.mem_get_info(),
        )
        try:
            super().run(cfg, *args, **kwargs)
        except vram.VramPreflightError as exc:
            # 交互入口通常会记录后继续等待输入。批次必须能识别预算不足。
            raise Limited(str(exc)) from exc
        torch.cuda.synchronize()
        if cfg.loras and isinstance(self._pipe, (K2TPipeline, ZitPipeline)):
            mounted = self._pipe.pipe.get_list_adapters().get("transformer", [])
            weights = [s.weight for s in cfg.loras if s.weight != 0.0]
            record(self.root, "mounted", case=name, adapters=mounted, expected_weights=weights)
            if mounted != [f"lora_{i}" for i in range(len(weights))]:
                raise RuntimeError(f"{name} 挂载的 LoRA 与非零配置不符")
        new = old is not self._pipe
        self.loaded.append(new)
        stats = torch.cuda.memory_stats()
        record(
            self.root,
            "run",
            case=name,
            loaded=new,
            seconds=time.monotonic() - start,
            retries=stats["num_alloc_retries"] - before["num_alloc_retries"],
            ooms=stats["num_ooms"] - before["num_ooms"],
            peak_mib=stats["allocated_bytes.all.peak"] / MIB,
            reserved_mib=stats["reserved_bytes.all.peak"] / MIB,
            rss_mib=psutil.Process().memory_info().rss / MIB,
        )
        if (
            stats["num_ooms"] > before["num_ooms"]
            or stats["num_alloc_retries"] > before["num_alloc_retries"]
        ):
            raise RuntimeError("运行时出现 OOM 或显存分配重试")
        if len(self.samples.get(name, [])) != len(cfg.prompts) * cfg.count:
            raise RuntimeError(f"{name} 采样次数不符")

    def timed(self, call: Callable[..., torch.Tensor | Image.Image]) -> Callable[..., torch.Tensor]:
        def sample(
            engine: BasePipeline,
            cfg: PipelineConfig,
            prompt: object,
            generator: torch.Generator | None,
            *,
            latent: bool,
        ) -> torch.Tensor:
            torch.cuda.synchronize()
            start = time.monotonic()
            result = call(engine, cfg, prompt, generator, latent=latent)
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            if not isinstance(result, torch.Tensor):
                raise TypeError("验收需要 ASYM 潜变量")
            key = cfg.outdir.name
            if generator is None:
                record(self.root, "warmup", case=key, seconds=seconds)
                return result
            cpu = result.detach().cpu().contiguous()
            if not torch.isfinite(cpu).all():
                raise ValueError("采样输出出现非有限数值")
            digest = hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
            self.samples.setdefault(key, []).append(digest)
            record(
                self.root,
                "sample",
                case=key,
                seconds=seconds,
                latent_sha256=digest,
                seed=generator.initial_seed(),
                allocated_mib=torch.cuda.memory_allocated() / MIB,
                free_total_bytes=torch.cuda.mem_get_info(),
            )
            if self.limit and seconds > self.limit:
                raise SlowSample(f"单张正式采样 {seconds:.2f}s 超过预算 {self.limit}s")
            return result

        return sample


@contextmanager
def observe(session: ObservedSession, phase: str = "", backend: str = "") -> Iterator[None]:
    root = session.root

    class InterruptProbe(MeasuredK2T):
        def dispatch_pipeline(
            self, cfg: PipelineConfig, vae_options: VaeDecodeOptions | None = None
        ) -> None:
            self.begin_attempt(phase if cfg.outdir.name == "interrupted" else None, False)
            try:
                super().dispatch_pipeline(cfg, vae_options)
            except KeyboardInterrupt:
                good = (
                    self.injected
                    and self.phase == phase
                    and self.samples == 1
                    and not self.batches
                    and self.attempts == ([1] if phase == "decode" else [])
                )
                record(
                    root,
                    "interrupted",
                    case=cfg.outdir.name,
                    source="auto",
                    phase=self.phase,
                    target_hit=good,
                    attempts=self.attempts,
                    batches=self.batches,
                )
                if not good:
                    raise RuntimeError("未命中指定中断点") from None
                raise

        def _inject(self, cfg: PipelineConfig, point: str) -> Never:
            handler = signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                super()._inject(cfg, point)
            finally:
                signal.signal(signal.SIGINT, handler)

    with ExitStack() as stack:
        stack.enter_context(patch("main.PipelineSession", new=lambda: session))
        for cls in (K2TPipeline, ZitPipeline):
            stack.enter_context(patch.object(cls, "_sample", new=session.timed(cls._sample)))
        if phase:
            stack.enter_context(patch.dict(BasePipeline._REGISTRY, {ModelType.K2T: InterruptProbe}))
        if backend:
            stack.enter_context(
                patch(
                    "zit.resolve_attention_backend",
                    return_value="_native_flash" if backend == "native" else "flash",
                )
            )
        # 记录实际选定的处理器，防止安装成功却回退到另一实现。
        load = ZitPipeline._load_pipeline

        def checked(engine: ZitPipeline, model_id: str) -> Any:
            pipe = load(engine, model_id)
            selected = {
                getattr(p._attention_backend, "value", p._attention_backend)
                for m in pipe.transformer.modules()
                if (p := getattr(m, "processor", None)) is not None and hasattr(p, "_attention_backend")
            }
            record(root, "attention", requested=backend or "auto", selected=sorted(selected))
            expected = "_native_flash" if backend == "native" else "flash"
            if not backend:
                expected = "flash" if importlib.util.find_spec("flash_attn") else "_native_flash"
            if selected != {expected}:
                raise RuntimeError(f"注意力后端不符 {selected}")
            return pipe

        stack.enter_context(patch.object(ZitPipeline, "_load_pipeline", new=checked))
        logging.getLogger("pipeline").setLevel(logging.DEBUG)
        yield
