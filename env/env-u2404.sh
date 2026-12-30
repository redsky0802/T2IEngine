# WSL2 / Ubuntu 24.04 · 在安装 Flash Attention 或运行 T2IEngine 前用 source 加载本文件。

# 将 pip 缓存保存在 AI 工作目录，供同一用户的虚拟环境复用。
export PIP_CACHE_DIR="$HOME/ai/pip-cache"

# 使用系统安装的 ROCm 10.0 开发文件和运行库。
export ROCM_PATH="/opt/rocm/core-10.0"
export CPLUS_INCLUDE_PATH="${ROCM_PATH}/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export C_INCLUDE_PATH="${ROCM_PATH}/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export LD_LIBRARY_PATH="/opt/rocm/core/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Radeon gfx1201 设备与矩阵运算设置
export HSA_OVERRIDE_GFX_VERSION=12.0.1
export HSA_XNACK=0
export TORCH_BLAS_PREFER_HIPBLASLT=1

# Flash Attention 使用 Triton 后端。安装 AITER 时保留当前环境中的 Triton。
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export AITER_USE_SYSTEM_TRITON=1

# 沿用 Gentoo 的 MIOpen 设置，禁用 FindDb 以控制 ZIT 整图解码的显存峰值。
export MIOPEN_FIND_MODE=FAST
export MIOPEN_DEBUG_DISABLE_FIND_DB=1
export MIOPEN_USER_DB_PATH="/mnt/wsl/PHYSICALDRIVE6p1/ai/.cache/miopen/config"
export MIOPEN_CUSTOM_CACHE_DIR="/mnt/wsl/PHYSICALDRIVE6p1/ai/.cache/miopen/cache"

# TorchInductor 缓存
export AMD_COMGR_CACHE_DIR="/mnt/wsl/PHYSICALDRIVE6p1/ai/.cache/comgr"
export TORCHINDUCTOR_CACHE_DIR="/mnt/wsl/PHYSICALDRIVE6p1/ai/.cache/inductor"
export TRITON_CACHE_DIR="/mnt/wsl/PHYSICALDRIVE6p1/ai/.cache/triton"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1

# 强制 AMD-SMI 使用 WSL 专用版本及系统 Python。
# 避免虚拟环境内的 ROCm SDK CLI 混用 ROCDXG 的 Python 模块。
amd-smi() (
    export PATH=/usr/bin:/bin
    export PYTHONNOUSERSITE=1
    unset PYTHONHOME
    export PYTHONPATH= LD_LIBRARY_PATH=

    source /etc/profile.d/rocdxg-amd-smi-lib.sh || exit 1
    exec /opt/rocm-wsl/bin/amd-smi "$@"
)
