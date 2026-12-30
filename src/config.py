import argparse
import itertools
import logging
import re
import tomllib
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

import tomli_w

from lora import LoraSpec, parse_loras

# 获得当前模块独立的 Logger 实例 (依赖标准库层级冒泡)
logger: logging.Logger = logging.getLogger(__name__)


# ==========================================
# 2. 全局配置与参数解析
# ==========================================
class ModelType(StrEnum):
    """模型架构类型"""

    ZIT = "zit"  # Z-Image-Turbo
    K2T = "k2t"  # Krea-2-Turbo


class FP8GemmError(ValueError):
    """K2T 内核选项不兼容，保留原异常名供调用方捕获。"""


class OffloadStrategy(StrEnum):
    """硬件显存调度策略"""

    NONE = "none"  # 全量加载至显存
    MODULE = "module"  # Accelerate 模型级卸载
    SEQ = "seq"  # Accelerate 序列化卸载
    TEXT = "text"  # 文本编码器独立卸载
    ASYM = "asym"  # 非对称卸载的潜变量缓冲调度


class CompileMode(StrEnum):
    """torch.compile 编译档位。"""

    NONE = "none"  # 原生 Eager 模式
    DEFAULT = "default"  # 基础算子融合 (兼容动态输入)
    EXTREME = "extreme"  # 极速模式 (降低额外开销)


@dataclass(frozen=True, slots=True)
class K2TKernels:
    """随管线实例固定的 K2T 特化选项。文本预计算仍可逐次切换。"""

    attention: str = "native"
    down_layout: str = "native"

    def validate(
        self, fp8_gemm: bool, precompute_text: bool, strategy: OffloadStrategy | None = None
    ) -> None:
        if self.attention not in ("native", "compact-gqa"):
            raise FP8GemmError("model.k2t.attention 仅支持 native 或 compact-gqa")
        if self.attention == "compact-gqa":
            if not precompute_text:
                raise FP8GemmError("compact-gqa 需要 precompute_text = true")
            if strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
                raise FP8GemmError("compact-gqa 需要文本预计算，请使用 asym、text 或 none")
        gemm, layout = ("fp8", "aw64") if fp8_gemm else ("bf16", "a32")
        if self.down_layout not in ("native", layout):
            raise FP8GemmError(
                f"model.k2t.{gemm}.down_layout 仅支持 native 或 {layout}，收到 {self.down_layout!r}"
            )
        if self.down_layout == "aw64" and strategy == OffloadStrategy.SEQ:
            # Accelerate 逐参数替换会丢失 aw64 的权重行距。a32 只调整临时激活。
            raise FP8GemmError("seq 不保留 aw64 行距，请改用 native 布局或其他卸载策略")


def _parse_k2t(model: dict[str, Any], model_type: ModelType) -> tuple[bool, bool, K2TKernels]:
    misplaced = {"gemm", "attention", "down_layout", "bf16", "fp8"}
    if model_type == ModelType.K2T and model.keys() & misplaced:
        raise ValueError("请将 K2T 内核选项放在 [model.k2t] 子表中")
    if "k2t" in model:
        if model_type != ModelType.K2T:
            raise ValueError("[model.k2t] 仅支持 K2T")
        if "fp8_gemm" in model or "precompute_text" in model:
            raise ValueError("[model.k2t] 不能与旧版 model.fp8_gemm 或 model.precompute_text 混用")
        table = model["k2t"]
        fields = {"gemm", "precompute_text", "attention", "bf16", "fp8"}
        if not isinstance(table, dict) or table.keys() - fields:
            raise ValueError("请检查 [model.k2t] 的字段")
        gemm = table.get("gemm", "bf16")
        if gemm not in ("bf16", "fp8"):
            raise FP8GemmError("model.k2t.gemm 仅支持 bf16 或 fp8")
        fp8 = gemm == "fp8"
        other = "bf16" if fp8 else "fp8"
        if other in table:
            raise FP8GemmError(f"[model.k2t.{other}] 需要 gemm = '{other}'")
        options = table.get(gemm, {})
        if not isinstance(options, dict) or options.keys() - {"down_layout"}:
            raise ValueError(f"[model.k2t.{gemm}] 仅支持 down_layout")
        kernels = K2TKernels(
            attention=table.get("attention", "native"),
            down_layout=options.get("down_layout", "native"),
        )
    else:
        # 保留已有配置与历史出图归档的读取能力。
        table = model
        fp8 = model.get("fp8_gemm", False)
        if not isinstance(fp8, bool):
            raise FP8GemmError("model.fp8_gemm 必须为布尔值")
        if fp8 and model_type != ModelType.K2T:
            raise FP8GemmError("fp8_gemm 仅支持 K2T scaled 模型")
        kernels = K2TKernels()

    precompute = table.get("precompute_text", False)
    if not isinstance(precompute, bool):
        raise TypeError("precompute_text 必须为布尔值")
    if precompute and model_type != ModelType.K2T:
        raise ValueError("precompute_text 仅支持 K2T")
    kernels.validate(fp8, precompute)
    return fp8, precompute, kernels


@dataclass(frozen=True, slots=True)
class VaeDecodeOptions:
    parallel: bool = True
    tiling: bool = False


DEFAULT_K2T_KERNELS = K2TKernels()
DEFAULT_VAE_OPTIONS = VaeDecodeOptions()
DEFAULT_OFFLOAD_STRATEGY: OffloadStrategy = OffloadStrategy.ASYM
DEFAULT_COMPILE_MODE: CompileMode = CompileMode.DEFAULT


class CompileScope(StrEnum):
    """Transformer 的编译边界，与 torch.compile 的 fullgraph 参数无关。"""

    AUTO = "auto"
    FULL = "full"
    BLOCK = "block"


class RuntimeConfigError(ValueError):
    """运行选项不兼容。"""


def resolve_compile_scope(
    model: ModelType, kernels: K2TKernels, mode: CompileMode, scope: CompileScope
) -> CompileScope:
    if mode == CompileMode.NONE:
        if scope != CompileScope.AUTO:
            raise RuntimeConfigError("关闭编译时请省略 scope 或使用 auto")
        return CompileScope.AUTO  # 不挂载编译器，归档省略 scope
    if scope == CompileScope.BLOCK and (model != ModelType.K2T or mode != CompileMode.DEFAULT):
        raise RuntimeConfigError("scope = 'block' 仅支持 K2T scaled-v2 和 mode = 'default'")
    if scope != CompileScope.AUTO:
        return scope
    if model == ModelType.K2T and mode == CompileMode.DEFAULT and kernels.attention == "compact-gqa":
        return CompileScope.BLOCK
    return CompileScope.FULL


def _runtime_table(value: Any, name: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeConfigError(f"[{name}] 必须为表")
    unknown = value.keys() - allowed
    if unknown:
        raise RuntimeConfigError(f"[{name}] 未知字段 {', '.join(sorted(unknown))}")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeOptions:
    offload: OffloadStrategy = DEFAULT_OFFLOAD_STRATEGY
    mode: CompileMode = DEFAULT_COMPILE_MODE
    scope: CompileScope = CompileScope.AUTO
    vae: VaeDecodeOptions = DEFAULT_VAE_OPTIONS

    @classmethod
    def from_dict(cls, value: Any) -> "RuntimeOptions":
        table = _runtime_table(value, "runtime", {"offload", "compile", "vae"})
        comp = _runtime_table(table.get("compile", {}), "runtime.compile", {"mode", "scope"})
        vae = _runtime_table(table.get("vae", {}), "runtime.vae", {"tiling", "parallel"})
        for key, item in vae.items():
            if not isinstance(item, bool):
                raise RuntimeConfigError(f"runtime.vae.{key} 必须为布尔值")
        try:
            return cls(
                offload=OffloadStrategy(table.get("offload", DEFAULT_OFFLOAD_STRATEGY)),
                mode=CompileMode(comp.get("mode", DEFAULT_COMPILE_MODE)),
                scope=CompileScope(comp.get("scope", CompileScope.AUTO)),
                vae=VaeDecodeOptions(**vae),
            )
        except ValueError as exc:
            raise RuntimeConfigError(f"请检查 [runtime] 的枚举选项，{exc}") from exc

    def resolved(self, model: ModelType, kernels: K2TKernels) -> "RuntimeOptions":
        scope = resolve_compile_scope(model, kernels, self.mode, self.scope)
        vae = self.vae if self.offload == OffloadStrategy.ASYM else replace(self.vae, parallel=False)
        return replace(self, scope=scope, vae=vae)

    def to_dict(self) -> dict[str, Any]:
        comp = {"mode": self.mode.value}
        if self.mode != CompileMode.NONE:
            comp["scope"] = self.scope.value
        return {
            "offload": self.offload.value,
            "compile": comp,
            "vae": {"tiling": self.vae.tiling, "parallel": self.vae.parallel},
        }


@dataclass(frozen=True, slots=True)
class RuntimeOverrides:
    """只保留显式指定的字段。每次读取 TOML 时重新合并，False 也是有效覆盖。"""

    offload: OffloadStrategy | None = None
    mode: CompileMode | None = None
    scope: CompileScope | None = None
    parallel: bool | None = None
    tiling: bool | None = None

    def apply(self, base: RuntimeOptions) -> RuntimeOptions:
        scope = self.scope or base.scope
        # 单独指定 --compile none/extreme 也能重放带有具体范围的归档。
        if self.scope is None and self.mode in (CompileMode.NONE, CompileMode.EXTREME):
            scope = CompileScope.AUTO
        return RuntimeOptions(
            offload=self.offload or base.offload,
            mode=self.mode or base.mode,
            scope=scope,
            vae=VaeDecodeOptions(
                parallel=base.vae.parallel if self.parallel is None else self.parallel,
                tiling=base.vae.tiling if self.tiling is None else self.tiling,
            ),
        )


# 匹配花括号参数块，如 {A, B, C} 或 {1..5}
_BRACE_PATTERN: re.Pattern[str] = re.compile(r"\{([^{}]+)\}")


def _parse_brace_token(token: str) -> list[str]:
    """解析单个花括号内的语法，支持 .. 连续范围与逗号枚举"""
    token_str: str = token.strip()
    if ".." in token_str:
        parts: list[str] = [x.strip() for x in token_str.split("..", 1)]
        if len(parts) == 2:
            start, end = parts[0], parts[1]
            # 1. 整数范围展开 (支持正序/逆序，如 1..3 或 3..1)
            if start.isdigit() and end.isdigit():
                s_idx, e_idx = int(start), int(end)
                step: int = 1 if s_idx <= e_idx else -1
                return [str(i) for i in range(s_idx, e_idx + step, step)]
            # 2. 单字符 ASCII 字母范围展开 (如 A..C 或 c..a)
            if len(start) == 1 and len(end) == 1 and start.isalpha() and end.isalpha():
                s_code, e_code = ord(start), ord(end)
                step = 1 if s_code <= e_code else -1
                return [chr(i) for i in range(s_code, e_code + step, step)]

    return [x.strip() for x in token_str.split(",") if x.strip()]


def _expand_prompts(raw_prompts: dict[str, str]) -> dict[str, str]:
    """将含花括号语法的提示词字典按笛卡尔积展开为扁平字典"""
    expanded: dict[str, str] = {}

    for base_key, template in raw_prompts.items():
        matches: list[re.Match[str]] = list(_BRACE_PATTERN.finditer(template))
        if not matches:
            expanded[base_key] = template
            continue

        param_lists: list[list[str]] = [_parse_brace_token(m.group(1)) for m in matches]
        if any(not plist for plist in param_lists):
            raise ValueError(f"提示词 [{base_key}] 包含空的花括号参数块: {template}")

        num_params: int = len(param_lists)
        key_placeholders: int = base_key.count("{}")

        if key_placeholders > num_params:
            raise ValueError(
                f"键名 [{base_key}] 的占位符 '{{}}' 数量 ({key_placeholders}) "
                f"超出了提示词中的参数维度 ({num_params})"
            )

        # 将 Value 中的 {xxx} 替换为标准 {} 以便后续填充
        clean_template: str = _BRACE_PATTERN.sub("{}", template)

        for combo in itertools.product(*param_lists):
            # 清洗特殊字符生成安全的文件名片段 (空串兜底为 'empty')
            safe_tokens: list[str] = [
                re.sub(r"\W+", "", c) or "empty" for c in combo
            ]

            # 满秩与欠秩统一路由：前 K 个填入 Key 的 {}，剩余 N-K 个追加在末尾
            if key_placeholders > 0:
                head_part: str = base_key.format(*safe_tokens[:key_placeholders])
                tail_tokens: list[str] = safe_tokens[key_placeholders:]
                new_key: str = (
                    f"{head_part}_{'_'.join(tail_tokens)}" if tail_tokens else head_part
                )
            else:
                new_key = f"{base_key}_{'_'.join(safe_tokens)}"

            expanded[new_key] = clean_template.format(*combo)

    return expanded


@dataclass(slots=True)
class PipelineConfig:
    # 保留 Python 侧构造参数的兼容性。读取文件时必须显式声明模型。
    model_type: ModelType = ModelType.ZIT
    model_id: str = ""
    width: int = 1024
    height: int = 1024
    count: int = 1
    seeds: list[int] = field(default_factory=list)
    steps: int = 8
    outdir: Path = field(default_factory=lambda: Path("./outputs"))
    prefix: str = "zit"
    prompts: dict[str, str] = field(
        default_factory=lambda: {"base": "The quick brown fox jumps over the lazy dog."}
    )
    loras: tuple[LoraSpec, ...] = ()
    fp8_gemm: bool = False
    precompute_text: bool = False
    k2t: K2TKernels = DEFAULT_K2T_KERNELS
    runtime: RuntimeOptions = RuntimeOptions()
    # 内部运行态记录：通过命名回调收集实际执行的随机种子
    _executed_seeds: list[int] = field(default_factory=list, init=False, repr=False)

    @classmethod
    def default(cls) -> "PipelineConfig":
        return cls()

    def to_toml_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "model": {
                "model_type": str(self.model_type),
                "model_id": self.model_id,
            },
            "runtime": self.runtime.to_dict(),
            "generation": {
                "width": self.width,
                "height": self.height,
                "count": self.count,
                "seeds": self.seeds,
                "steps": self.steps,
                "outdir": str(self.outdir),
                "prefix": self.prefix,
            },
            "prompts": self.prompts,
        }
        if self.model_type == ModelType.K2T:
            gemm = "fp8" if self.fp8_gemm else "bf16"
            data["model"]["k2t"] = {
                "gemm": gemm,
                "precompute_text": self.precompute_text,
                "attention": self.k2t.attention,
            }
            # 保持原有 BF16 默认归档不变，按需写入行距特化。
            if self.fp8_gemm or self.k2t.down_layout != "native":
                data["model"]["k2t"][gemm] = {"down_layout": self.k2t.down_layout}
        if self.loras:
            data["loras"] = [spec.to_dict() for spec in self.loras]
        return data

    @classmethod
    def from_toml_dict(cls, data: dict[str, Any], directory: Path = Path(".")) -> "PipelineConfig":
        default_inst: PipelineConfig = cls.default()
        gen_data = data.get("generation", {})
        model_data = data.get("model", {})
        if not isinstance(model_data, dict) or not isinstance(gen_data, dict):
            raise ValueError("[model] 和 [generation] 必须为表")

        if "model_type" not in model_data:
            raise ValueError("请在 [model] 显式指定 model_type 为 zit 或 k2t")
        model_type = ModelType(str(model_data["model_type"]).lower())
        model_id = model_data.get("model_id", "")
        if not isinstance(model_id, str):
            raise ValueError("model.model_id 必须为字符串")
        fp8_gemm, precompute_text, k2t = _parse_k2t(model_data, model_type)

        outdir_val: Any = gen_data.get("outdir")
        outdir_path: Path = (
            Path(outdir_val)
            if isinstance(outdir_val, (str, Path))
            else default_inst.outdir
        )

        seeds_val: Any = gen_data.get("seeds")
        seeds_list: list[int] = (
            [int(s) for s in seeds_val]
            if isinstance(seeds_val, list)
            else default_inst.seeds
        )

        prompts_val: Any = data.get("prompts")
        clean_prompts: dict[str, str] = (
            {str(k): str(v) for k, v in prompts_val.items()}
            if isinstance(prompts_val, dict)
            else default_inst.prompts
        )

        return cls(
            model_type=model_type,
            runtime=RuntimeOptions.from_dict(data.get("runtime", {})),
            model_id=model_id,
            fp8_gemm=fp8_gemm,
            precompute_text=precompute_text,
            k2t=k2t,
            width=int(gen_data.get("width") or default_inst.width),
            height=int(gen_data.get("height") or default_inst.height),
            count=int(gen_data.get("count") or default_inst.count),
            seeds=seeds_list,
            steps=int(gen_data.get("steps") or default_inst.steps),
            outdir=outdir_path,
            prefix=str(gen_data.get("prefix") or model_type.value),
            prompts=_expand_prompts(clean_prompts),
            loras=parse_loras(data.get("loras", []), directory),
        )

    def format_filename(self, seed: int, key: str) -> str:
        """生成输出图片文件名，并顺带捕获实际执行的随机种子"""
        if seed not in self._executed_seeds:
            self._executed_seeds.append(seed)
        return f"{self.prefix}-{seed}-{key}.png"

    def prepare_outdir(self) -> bool:
        """创建输出目录，若权限不足或路径非法则记录错误并返回 False"""
        if self.outdir.is_dir():
            logger.info(f"已存在输出目录: {self.outdir}")
            return True

        try:
            self.outdir.mkdir(parents=True, exist_ok=True)
            logger.info(f"成功准备输出目录: {self.outdir}")
            return True
        except PermissionError:
            logger.error(f"权限不足，无法创建目录: {self.outdir}")
            return False
        except OSError as e:
            logger.error(f"创建输出目录失败 ({self.outdir}): {e}")
            return False

    def dump_toml(self, is_final: bool = False) -> Path | None:
        """
        将当前配置（含展开后的 prompts）落盘至 outdir/{prefix}.toml。
        - is_final=False: 初始落盘，清空历史执行记录，原样写入配置。
        - is_final=True: 结束落盘，注释原始 seeds 块（兼容多行），并写入实际执行的 seeds。
        """
        if not is_final:
            self._executed_seeds.clear()

        if not self.outdir.is_dir():
            logger.error(f"输出目录不存在，跳过配置归档: {self.outdir}")
            return None

        dump_path: Path = self.outdir / f"{self.prefix}.toml"
        toml_str: str = tomli_w.dumps(self.to_toml_dict())

        if is_final and self._executed_seeds:
            # 交由 tomli_w 独立渲染 seeds 键值对，确保单行/多行格式与全文一致
            orig_block: str = tomli_w.dumps({"seeds": self.seeds}).strip()
            actual_block: str = tomli_w.dumps({"seeds": self._executed_seeds}).strip()

            # 对原始 seeds 块的每一行统一追加 '# ' 注释前缀
            commented_orig: str = "\n".join(
                f"# {line}" for line in orig_block.splitlines()
            )
            toml_str = toml_str.replace(
                orig_block, f"{commented_orig}\n{actual_block}", 1
            )

        dump_path.write_text(toml_str, encoding="utf-8")
        return dump_path

    def prompt_generation_params(self) -> bool:
        """交互式采集并更新生成参数，返回是否成功完成设置"""
        print("交互设置: 请输入生成参数 (直接回车保持默认): ")
        try:
            print(f"图片宽度 (默认 {self.width}):")
            w = input().strip()
            self.width = int(w) if w else self.width

            print(f"图片高度 (默认 {self.height}):")
            h = input().strip()
            self.height = int(h) if h else self.height

            prompt = list(self.prompts.values())[0] if self.prompts else ""
            if prompt:
                print(f"当前提示词: {prompt[:50]}...")
                print("输入提示词 (直接回车复用):")
                p = input().strip()
                prompt = p if p else prompt
            else:
                print("输入提示词 (必填):")
                prompt = input().strip()
                if not prompt:
                    logger.warning("提示词不可为空，已退回主菜单")
                    return False
            self.prompts = _expand_prompts({"manual": prompt})

            print(f"生成数量 (默认 {self.count}):")
            c = input().strip()
            self.count = int(c) if c else self.count

            print("随机种子 (多种子用逗号分隔，留空则随机):")
            s_input = input().strip()
            self.seeds = (
                [int(s.strip()) for s in s_input.split(",")]
                if s_input
                else []
            )

            print(f"推理步数 (默认 {self.steps}):")
            st = input().strip()
            self.steps = int(st) if st else self.steps

            print(f"输出目录 (默认 {self.outdir}):")
            out = input().strip()
            self.outdir = Path(out) if out else self.outdir

            print(f"文件前缀 (默认 {self.prefix}):")
            pre = input().strip()
            self.prefix = pre if pre else self.prefix

            return True
        except ValueError:
            logger.warning("参数格式错误 (需要输入整数)，本次设置已中断")
            return False


_Choice = TypeVar("_Choice", bound=StrEnum)


def prompt_runtime_env(
    cfg: PipelineConfig | None, overrides: RuntimeOverrides
) -> RuntimeOverrides:
    """回车保留已有覆盖，不把当前 TOML 的值固定到下一个配置。"""
    current = overrides.apply(cfg.runtime if cfg else RuntimeOptions())
    print("交互设置，回车保持，输入 - 取消对应运行参数的覆盖。")
    if cfg is not None:
        print("本次手动模型设置只用于 i，重读配置时恢复文件的值。")
        model = input(f"模型类型 zit/k2t [{cfg.model_type}]: ").strip().lower()
        if model:
            try:
                cfg.model_type = ModelType(model)
            except ValueError:
                logger.warning("忽略未知模型类型 %s", model)
        cfg.model_id = input(f"模型路径 [{cfg.model_id}]: ").strip() or cfg.model_id

    def choice(label: str, value: _Choice, previous: _Choice | None) -> _Choice | None:
        choices = {member.value: member for member in type(value)}
        answer = input(f"{label} {'/'.join(choices)} [{value}]: ").strip().lower()
        if answer == "-":
            return None
        if answer in choices:
            return choices[answer]
        if answer:
            logger.warning("忽略无效选项 %s", answer)
        return previous

    def flag(label: str, value: bool, previous: bool | None) -> bool | None:
        answer = input(f"{label} y/n [{'y' if value else 'n'}]: ").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
        if answer == "-":
            return None
        if answer:
            logger.warning("忽略无效选项 %s", answer)
        return previous

    return RuntimeOverrides(
        offload=choice("卸载策略", current.offload, overrides.offload),
        mode=choice("编译档位", current.mode, overrides.mode),
        scope=choice("编译范围", current.scope, overrides.scope),
        parallel=flag("VAE 自动批量解码 (ASYM)", current.vae.parallel, overrides.parallel),
        tiling=flag("VAE 分片解码", current.vae.tiling, overrides.tiling),
    )


def load_config(toml_path: str) -> tuple[PipelineConfig, bool]:
    """只读取显式指定的文件。失败时调用方保留当前配置。"""
    try:
        path = Path(toml_path).expanduser()
        with path.open("rb") as f:
            cfg = PipelineConfig.from_toml_dict(tomllib.load(f), path.parent)
        if not cfg.model_id.strip():
            raise ValueError("配置文件缺少 model.model_id")
        return cfg, True
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        logger.error("配置文件 %s 加载失败，%s", toml_path, exc)
        return PipelineConfig.default(), False


def init_config() -> tuple[str | None, RuntimeOverrides]:
    parser = argparse.ArgumentParser(description="T2I 本地推理引擎")
    parser.add_argument(
        "-c", "--config", help="指定 TOML 批处理，省略时进入待选配置的交互模式"
    )
    parser.add_argument(
        "-o", "--offload", type=OffloadStrategy, choices=list(OffloadStrategy), help="卸载策略"
    )
    parser.add_argument(
        "--compile", type=CompileMode, choices=list(CompileMode), help="编译档位"
    )
    parser.add_argument(
        "--compile-scope", type=CompileScope, choices=list(CompileScope),
        help="主干编译范围，block 仅支持 K2T scaled-v2 的 default 档位",
    )
    parser.add_argument(
        "--vae-parallel", action=argparse.BooleanOptionalAction,
        help="ASYM 自动按显存选择 VAE 解码批量（1–8 张）",
    )
    parser.add_argument(
        "--vae-tiling", action=argparse.BooleanOptionalAction,
        help="VAE 分片解码（512 像素，重叠 25%%）",
    )
    args = parser.parse_args()
    return args.config, RuntimeOverrides(
        offload=args.offload, mode=args.compile, scope=args.compile_scope,
        parallel=args.vae_parallel, tiling=args.vae_tiling,
    )
