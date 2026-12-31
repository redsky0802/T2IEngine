"""本地 DiT LoRA 的校验、加载和强度切换。"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import stat
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing import Protocol

    import torch

    class _TorchTensorFile(Protocol):
        """仅描述 safe_open(framework="pt") 使用的读取接口。"""

        def keys(self) -> list[str]: ...
        def metadata(self) -> dict[str, str] | None: ...
        def get_tensor(self, name: str, /) -> torch.Tensor: ...

logger = logging.getLogger(__name__)
_K2T_PROJECTOR_DIFF = "diffusion_model.txtfusion.projector.diff"


class LoraError(ValueError):
    """当前配置无法完整应用，不应继续出图。"""


@dataclass(frozen=True, slots=True)
class LoraSpec:
    path: str
    weight: float = 1.0
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def parse_loras(raw: object, directory: Path) -> tuple[LoraSpec, ...]:
    if not isinstance(raw, list):
        raise LoraError("请使用 [[loras]] 数组表")
    specs = []
    for i, row in enumerate(raw, 1):
        if not isinstance(row, dict) or row.keys() - {"path", "weight", "sha256"}:
            raise LoraError(f"LoRA #{i} 仅支持 path、weight、sha256")
        path, weight, digest = row.get("path"), row.get("weight", 1.0), row.get("sha256")
        if not isinstance(path, str) or "\0" in path or not path.endswith(".safetensors"):
            raise LoraError(f"LoRA #{i} 请指定本地 .safetensors 文件")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
        ):
            raise LoraError(f"LoRA #{i} 的 weight 必须是有限数值")
        if digest is not None:
            if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
                raise LoraError(f"LoRA #{i} 的 sha256 应为 64 位十六进制")
            digest = digest.lower()
        # 归档会移到 outdir，相对路径要在读取配置时固定下来。
        if not Path(path).is_absolute() and not path.startswith("~/"):
            path = str((directory / path).absolute())
        specs.append(LoraSpec(path, float(weight), digest))
    return tuple(specs)


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise LoraError(f"LoRA 需要普通文件 {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=64)
def _sha256(path: Path, stamp: tuple[int, ...]) -> str:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if _stamp(path) != stamp:
        raise LoraError(f"校验期间 LoRA 文件发生变化 {path}")
    return digest


def verify_loras(specs: tuple[LoraSpec, ...]) -> tuple[LoraSpec, ...]:
    """保留输入的可选校验值，另为本次运行生成带实际摘要的配置。"""
    result = []
    seen = set()
    for spec in specs:
        try:
            path = Path(spec.path).expanduser().resolve(strict=True)
            stamp = _stamp(path)
            if stamp[:2] in seen:
                raise LoraError(f"重复的 LoRA 文件 {spec.path}")
            seen.add(stamp[:2])
            digest = _sha256(path, stamp)
        except (OSError, RuntimeError) as exc:
            raise LoraError(f"无法读取 LoRA {spec.path}，{exc}") from exc
        if spec.sha256 is not None and digest != spec.sha256:
            raise LoraError(f"LoRA {spec.path} SHA-256 不符，预期 {spec.sha256}，实际 {digest}")
        result.append(replace(spec, sha256=digest))
    return tuple(result)


def active_loras(specs: tuple[LoraSpec, ...]) -> tuple[LoraSpec, ...]:
    """只挂载非零项。保留乘零分支也可能改变编译器的融合与舍入。"""
    return tuple(spec for spec in specs if spec.weight != 0.0)


def lora_key(specs: tuple[LoraSpec, ...]) -> tuple[tuple[str, str | None], ...]:
    return tuple((spec.path, spec.sha256) for spec in specs)


def _prepare_targets(dit: Any, state: dict[str, torch.Tensor]) -> set[str]:
    import torch

    targets = set()
    for key in state:
        match = re.fullmatch(r"transformer\.(.+)\.lora_[AB]\.weight", key)
        if not match:
            raise LoraError(f"仅支持 Transformer 线性层的 LoRA，无法加载 {key}")
        targets.add(match[1])
    for target in targets:
        layer = dit.get_submodule(target)
        # 多个适配器可以命中同一层，之前的 PEFT 包装器仍然持有原始层。
        base = layer.get_base_layer() if hasattr(layer, "get_base_layer") else layer
        a = state.get(f"transformer.{target}.lora_A.weight")
        b = state.get(f"transformer.{target}.lora_B.weight")
        if not (
            isinstance(base, torch.nn.Linear)
            and a is not None
            and b is not None
            and a.ndim == b.ndim == 2
            and a.shape[0] == b.shape[1] > 0
            and a.shape[1] == base.in_features
            and b.shape[0] == base.out_features
            and a.is_floating_point()
            and b.is_floating_point()
        ):
            raise LoraError(f"{target} 缺少配对的 A/B 权重或维度不符")
        if base.weight.dtype == torch.float8_e4m3fn:
            from models.k2t_scaled import ScaledLinear

            if not isinstance(base, ScaledLinear):
                raise LoraError(f"不支持的 FP8 层 {target}")
            # 两种主干 GEMM 均输入、输出 BF16。这里只提示 PEFT 分支的计算精度，
            # FP8 权重必须与 FP32 scale 配套，禁止 fuse_lora() 或 merge_and_unload()。
            cast(Any, base).compute_dtype = torch.bfloat16
    return targets


def _k2t_projector_lora(dit: Any, file: _TorchTensorFile) -> dict[str, torch.Tensor]:
    import torch
    from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel

    if not isinstance(dit, Krea2Transformer2DModel):
        raise LoraError(f"仅 K2T 支持 {_K2T_PROJECTOR_DIFF}")
    # 将其余张量交给 Diffusers 时使用内存字典，不能静默丢弃文件中的 PEFT 配置。
    if (file.metadata() or {}).get("lora_adapter_metadata"):
        raise LoraError("K2T Projector 增量不能与 PEFT 配置混用")
    delta = file.get_tensor(_K2T_PROJECTOR_DIFF)
    if delta.shape != (1, 12) or not delta.is_floating_point():
        raise LoraError(f"{_K2T_PROJECTOR_DIFF} 应为 [1, 12] 浮点张量")
    delta = delta.to(dit.text_fusion.projector.weight.dtype)
    if not torch.isfinite(delta).all():
        raise LoraError(f"{_K2T_PROJECTOR_DIFF} 含非有限值")

    # 单输出投影的 ΔW 可直接写成 B @ A = [1] @ ΔW。强度仍由 PEFT 分支应用。
    return {
        "transformer.text_fusion.projector.lora_A.weight": delta,
        "transformer.text_fusion.projector.lora_B.weight": delta.new_ones((1, 1)),
    }


def _read_lora_state(
    pipe: Any, path: Path
) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    from safetensors import safe_open

    source: str | dict[str, torch.Tensor] = str(path)
    projector: dict[str, torch.Tensor] = {}
    # Diffusers 会过滤部分 DoRA 键。必须先检查原件，避免只加载其中的普通 LoRA。
    file: _TorchTensorFile
    with safe_open(path, framework="pt", device="cpu") as file:
        keys = file.keys()
        for key in keys:
            if "dora_scale" in key or "lora_magnitude_vector" in key or ".lokr_" in key:
                raise LoraError(f"不支持 DoRA 或 LoKr 权重 {key}")
            if key.endswith(".diff") and key != _K2T_PROJECTOR_DIFF:
                raise LoraError(f"不支持直接增量 {key}")
            if key.endswith(".alpha"):
                alpha = file.get_tensor(key).item()
                if not math.isfinite(alpha) or alpha <= 0:
                    raise LoraError(f"无效的 LoRA alpha {key}")
        if _K2T_PROJECTOR_DIFF in keys:
            projector = _k2t_projector_lora(pipe.transformer, file)
            if len(keys) == 1:
                return projector, None
            source = {k: file.get_tensor(k) for k in keys if k != _K2T_PROJECTOR_DIFF}

    # 先统一普通 LoRA 的键名，以便识别同一文件内重复定义的 Projector。
    state, metadata = pipe.lora_state_dict(
        source, local_files_only=True, use_safetensors=True, return_lora_metadata=True
    )
    if projector:
        if state.keys() & projector.keys():
            raise LoraError("同一文件不能同时包含 Projector 的直接增量和 LoRA 权重")
        state.update(projector)
    return state, metadata


def _load_one(pipe: Any, spec: LoraSpec, name: str) -> None:
    path = Path(spec.path).expanduser().resolve(strict=True)
    stamp = _stamp(path)
    if not spec.path.endswith(".safetensors") or _sha256(path, stamp) != spec.sha256:
        raise LoraError("文件格式或校验值不符")
    state, metadata = _read_lora_state(pipe, path)
    if not state:
        raise LoraError("缺少 DiT LoRA 权重")
    if metadata and (
        metadata.get("transformer.use_dora")
        or metadata.get("transformer.init_lora_weights", True) not in (True, False, "gaussian")
        or metadata.get("transformer.modules_to_save")
        or metadata.get("transformer.layer_replication")
    ):
        raise LoraError("仅支持普通 LoRA，不能使用改写基础模型的 PEFT 配置")
    targets = _prepare_targets(pipe.transformer, state)
    # PEFT 的低内存加载会直接接管张量。切断文件映射，避免原地改写文件改变驻留权重。
    pipe.load_lora_into_transformer(
        {key: tensor.clone() for key, tensor in state.items()},
        transformer=pipe.transformer,
        adapter_name=name,
        metadata=metadata,
        low_cpu_mem_usage=True,
        _pipeline=pipe,
    )
    if _stamp(path) != stamp:
        raise LoraError("加载期间文件发生变化")
    actual = {
        key
        for key, layer in pipe.transformer.named_modules()
        if name in getattr(layer, "lora_A", {})
    }
    if actual != targets:
        raise LoraError(f"实际注入的目标层不符 {sorted(actual ^ targets)[:3]}")
    for target in targets:
        layer = pipe.transformer.get_submodule(target)
        base = layer.get_base_layer()
        dtype = getattr(base, "compute_dtype", base.weight.dtype)
        for weight in (layer.lora_A[name].weight, layer.lora_B[name].weight):
            if weight.dtype != dtype or weight.device.type != "cpu":
                raise LoraError(f"{target} 的 LoRA 应为 CPU {dtype}，请检查 PEFT 版本")
    logger.info("已加载 LoRA %s | %d 层 | SHA-256 %s", spec.path, len(targets), spec.sha256)


class CompiledLoraScales:
    """每个适配器按层的单位缩放系数共享零维张量，不持有模型引用。"""

    def __init__(self, dit: Any, specs: tuple[LoraSpec, ...], *, device: str) -> None:
        import torch

        self._groups: tuple[dict[float, torch.Tensor], ...] = tuple({} for _ in specs)
        indices = {f"lora_{i}": i for i in range(len(specs))}
        try:
            for layer in dit.modules():
                for name in getattr(layer, "lora_A", ()):
                    i = indices[name]
                    # 让 PEFT 处理每层的 alpha/rank。初始强度可能为零，不能反除。
                    layer.set_scale(name, 1.0)
                    unit = layer.scaling[name]
                    group = self._groups[i]
                    if unit not in group:
                        group[unit] = torch.full(
                            (), unit * specs[i].weight, dtype=torch.float32, device=device
                        )
                    layer.scaling[name] = group[unit]
        except Exception as exc:
            raise LoraError(f"初始化 LoRA 缩放系数失败，{exc}") from exc
        if not all(self._groups):
            raise LoraError("未找到已加载的 LoRA 缩放系数")

    def update(self, weights: list[float]) -> None:
        # 保持张量地址和共享关系不变，避免 Dynamo 将强度作为 Python 常量特化。
        for group, weight in zip(self._groups, weights, strict=True):
            for unit, value in group.items():
                value.fill_(unit * weight)


def set_lora_weights(
    pipe: Any, specs: tuple[LoraSpec, ...], scales: CompiledLoraScales | None = None
) -> None:
    weights = [spec.weight for spec in specs]
    try:
        if scales is None:
            names = [f"lora_{i}" for i in range(len(specs))]
            pipe.set_adapters(names, adapter_weights=weights)
            pipe.transformer.eval().requires_grad_(False)
        else:
            scales.update(weights)
    except Exception as exc:
        raise LoraError(f"设置 LoRA 强度失败，{exc}") from exc
    logger.info("LoRA 强度（按配置顺序）%s", weights)


def load_loras(pipe: Any, specs: tuple[LoraSpec, ...]) -> tuple[LoraSpec, ...]:
    active = active_loras(verify_loras(specs))
    for i, spec in enumerate(active):
        try:
            _load_one(pipe, spec, f"lora_{i}")
        except Exception as exc:
            raise LoraError(f"加载 LoRA {spec.path} 失败，{exc}") from exc
    if active:
        set_lora_weights(pipe, active)
    return active
