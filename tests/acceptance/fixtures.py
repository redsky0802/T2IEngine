"""从公开样例派生任务。测试只生成确定性的低秩增量，不接收第三方权重。"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import replace
from pathlib import Path

import tomli_w
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from tests.acceptance.plan import PROFILES
from tests.acceptance.resources import PRODUCT, ROOT
from tests.engine import (
    CompileMode,
    CompileScope,
    LoraSpec,
    PipelineConfig,
    verify_loras,
)

PROMPTS = {
    "tram": "A red tram crossing a bridge in the rain.",
    "boat": "A blue boat on a misty lake at dawn.",
}


def task(
    profile: str, directory: Path, width: int, height: int, steps: int, compile_mode: str | None = None
) -> PipelineConfig:
    if profile not in PROFILES:
        raise ValueError(profile)
    kind = "zit" if profile == "zit" else "k2t"
    data = tomllib.loads((ROOT / f"{kind}.toml").read_text())
    if data.pop("loras", None):
        raise ValueError("请使用未配置私人 LoRA 的仓库样例")
    if data["model"]["model_type"] != kind:
        raise ValueError("样例模型类型不符")
    if data["model"]["model_id"] != f"~/ai/{PRODUCT[kind]}" or data["runtime"]["offload"] != "asym":
        raise ValueError("请恢复仓库样例中的本地成品路径和 ASYM 卸载策略")
    if profile == "original":
        data["model"]["model_id"] = "~/ai/k2t-model"
    if profile in ("bf16", "fp8"):
        layout = "a32" if profile == "bf16" else "aw64"
        data["model"]["k2t"].update(
            gemm=profile,
            attention="compact-gqa",
            precompute_text=True,
            **{profile: {"down_layout": layout}},
        )
    data["prompts"] = {"tram": PROMPTS["tram"]}
    data["generation"].update(
        width=width, height=height, steps=steps, count=1, seeds=[42], outdir=str(directory), prefix=kind
    )
    cfg = PipelineConfig.from_toml_dict(data)
    if compile_mode:
        cfg.runtime = replace(cfg.runtime, mode=CompileMode(compile_mode), scope=CompileScope.AUTO)
    cfg.k2t.validate(cfg.fp8_gemm, cfg.precompute_text, cfg.runtime.offload)
    return cfg


def write_config(path: Path, cfg: PipelineConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(cfg.to_toml_dict()), encoding="utf-8")


def verify(cfg: PipelineConfig) -> dict[str, str]:
    """以输入任务为参照，核对归档和实际解码后的内容。"""
    saved = tomllib.loads((cfg.outdir / f"{cfg.prefix}.toml").read_text())
    expected = replace(
        cfg, runtime=cfg.runtime.resolved(cfg.model_type, cfg.k2t), loras=verify_loras(cfg.loras)
    ).to_toml_dict()
    if saved != expected:
        raise ValueError(f"{cfg.outdir.name} 实际归档与任务不符")
    names = {f"{cfg.prefix}-{s}-{p}.png" for s in cfg.seeds for p in cfg.prompts}
    if len(names) != cfg.count * len(cfg.prompts) or names != {p.name for p in cfg.outdir.glob("*.png")}:
        raise ValueError("输出清单与提示词、种子不符")
    pixels = {}
    for name in sorted(names):
        with Image.open(cfg.outdir / name) as im:
            if im.format != "PNG" or im.size != (cfg.width, cfg.height):
                raise ValueError(f"图片格式或尺寸异常 {name}")
            rgb = im.convert("RGB")
            if rgb.getcolors(maxcolors=1) is not None:
                raise ValueError(f"固定测试场景出现纯色图 {name}")
            pixels[name] = hashlib.sha256(rgb.tobytes()).hexdigest()
    if len(set(pixels.values())) != len(names):
        raise ValueError("不同测试输入产生完全相同的图片")
    return pixels


def synthetic(cfg: PipelineConfig, directory: Path) -> tuple[LoraSpec, ...]:
    """从 safetensors 头部确定首层形状，不读入整模。固定稀疏系数，重放可重建。"""
    zit = cfg.prefix == "zit"
    target = "layers.0.attention.to_q" if zit else "transformer_blocks.0.attn.to_q"
    folder = Path(cfg.model_id).expanduser() / "transformer"
    key = target + ".weight"
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as file:
            keys = file.keys()
            if key in keys:
                outputs, inputs = file.get_slice(key).get_shape()
                break
    else:
        raise ValueError(f"缺少目标层 {key}")
    files: list[LoraSpec] = []
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        a = torch.zeros((1, inputs), dtype=torch.bfloat16)
        b = torch.zeros((outputs, 1), dtype=torch.bfloat16)
        a[0, i] = 0.5
        b[i::2, 0] = 0.25
        name = directory / f"rank1-{i}.safetensors"
        save_file(
            {f"transformer.{target}.lora_A.weight": a, f"transformer.{target}.lora_B.weight": b},
            str(name),
        )
        files.append(LoraSpec(str(name), 1.0))
    if not zit:
        name = directory / "projector.safetensors"
        delta = torch.arange(-6, 6, dtype=torch.float32).reshape(1, 12) / 128
        save_file({"diffusion_model.txtfusion.projector.diff": delta}, str(name))
        files.append(LoraSpec(str(name), 1.0))
    return verify_loras(tuple(files))
