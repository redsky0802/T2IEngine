"""离线资源预检。仅在选中相应模型后执行深度回读。"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from tests.acceptance.plan import PROFILES

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = {"zit": "zit-bf16", "k2t": "k2t-scaled-v2"}
KEYS = {
    "HSA_XNACK": "0",
    "HSA_OVERRIDE_GFX_VERSION": "12.0.1",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
    "AITER_USE_SYSTEM_TRITON": "1",
    "MIOPEN_FIND_MODE": "FAST",
    "MIOPEN_DEBUG_DISABLE_FIND_DB": "1",
}


def inventory(home: Path) -> dict[str, bool]:
    return {
        name: (home / "ai" / name / "model_index.json").is_file()
        for name in ("zit-model", "k2t-model", *PRODUCT.values())
    }


def environment_errors(platform: str, home: Path) -> list[str]:
    if platform == "linux":
        return []
    config = home / ".config/t2iengine/env.sh"
    if not config.is_file():
        return [f"缺少 {config}，请按 env/README.md 配置后重新加载平台入口"]
    if subprocess.run(["bash", "-n", str(config)], check=False).returncode:
        return ["本机 env.sh 语法错误"]
    # 由可信的 Bash 入口读取私有变量。在新进程重建预期值，不把文件原文写入报告。
    entry = "env-wsl2.sh" if platform == "wsl2" else "env-linux_pip.sh"
    expected = dict(KEYS)
    if platform == "gentoo":
        expected["TRITON_DEFAULT_FP_FUSION"] = "1"
    errors = [f"{k} 应为 {v}" for k, v in expected.items() if os.getenv(k) != v]
    keys = [*expected, "ROCM_PATH", "TORCHINDUCTOR_CACHE_DIR", "MIOPEN_CUSTOM_CACHE_DIR"]
    env = {k: v for k, v in os.environ.items() if k not in keys}
    # 使用间接变量展开，只提取白名单，不解析用户 Bash 语句。
    script = 'source "$1" >/dev/null || exit 1; shift; for k; do printf "%s\\0" "${!k}"; done'
    proc = subprocess.run(
        ["bash", "-c", script, str(ROOT), str(ROOT / "env" / entry), *keys],
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode or proc.stdout != b"".join(os.fsencode(os.getenv(k, "")) + b"\0" for k in keys):
        errors.append(f"实际环境与 env.sh 不一致，请在新终端 source env/{entry}")
    return errors


def check_model(model: str, home: Path, build: bool, run: Callable[[list[str]], None]) -> str:
    root = home / "ai"
    kind = "k2t" if model == "original" else model
    src = root / (kind + "-model")
    dst = root / PRODUCT[kind]
    cmd = [sys.executable, "-B", "-m", "models", kind]
    if model == "original":
        if not (src / "model_index.json").is_file():
            return "MISSING"
        run([*cmd, "plan", "--model", str(src), "--out", str(root / ".probe-original")])
        return "SOURCE"
    if dst.exists() or dst.is_symlink():
        run([*cmd, "check", "--out", str(dst)])
        return "VERIFIED"
    if not (src / "model_index.json").is_file():
        return "MISSING"
    args = ["--model", str(src), "--out", str(dst)]
    run([*cmd, "plan", *args])
    if not build:
        return "NEEDS_BUILD"
    run([*cmd, "build", *args])
    run([*cmd, "check", "--out", str(dst)])
    return "BUILT"


def probe(platform: str, models: list[str], gpu: bool, build: bool) -> dict[str, object]:
    home = Path.home()
    errors = environment_errors(platform, home)
    root = home / "ai"
    result: dict[str, object] = {
        "inventory": inventory(home),
        "config": (home / ".config/t2iengine/env.sh").is_file(),
        "free_disk_gib": round(shutil.disk_usage(root if root.is_dir() else home).free / 2**30, 1),
        "flash_installed": importlib.util.find_spec("flash_attn") is not None,
        "aiter_installed": importlib.util.find_spec("aiter") is not None,
        "gpu_requested": gpu,
        "errors": errors,
    }
    if gpu and not errors:
        import torch

        if not torch.cuda.is_available():
            errors.append("没有可用的 GPU")
        else:
            result.update(
                device=torch.cuda.get_device_name(),
                hip=torch.version.hip,
                torch=torch.__version__,
                free_total_bytes=torch.cuda.mem_get_info(),
                scaled_mm=hasattr(torch.nn.functional, "scaled_mm"),
            )
            if platform != "linux" and not torch.version.hip:
                errors.append("当前 PyTorch 没有 ROCm 支持")
    statuses: dict[str, str] = {}
    result["models"] = statuses
    if not errors:
        for model in models:
            if model not in PROFILES[:3]:
                raise ValueError(model)
            try:
                statuses[model] = check_model(model, home, build, _run)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(exc, file=sys.stderr)
                statuses[model] = "INVALID"
    return result


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> int:
    import argparse

    from tests.events import record

    p = argparse.ArgumentParser()
    p.add_argument("--platform", required=True)
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()
    import tempfile

    folder = Path(tempfile.mkdtemp(dir=args.outdir, prefix="longrun-preflight-"))
    record(folder, "start", suite="preflight", platform=args.platform)
    data = probe(args.platform, args.models, args.gpu, args.build)
    (folder / "engine.log").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    record(folder, "summary", **data)
    return 1 if data["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
