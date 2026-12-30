# Gentoo · 在安装 Flash Attention 或运行 T2IEngine 前用 source 加载本文件。

# 将 pip 缓存保存在 AI 工作目录，供同一用户的虚拟环境复用。
export PIP_CACHE_DIR="$HOME/ai/pip-cache"

# ROCm 开发文件位于虚拟环境中，由 rocm-sdk init 展开。
export ROCM_PATH="/media/SE10/ai/venv-gentoo/lib/python3.14/site-packages/_rocm_sdk_devel"
export CPLUS_INCLUDE_PATH="${ROCM_PATH}/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export C_INCLUDE_PATH="${ROCM_PATH}/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Radeon gfx1201 设备与矩阵运算设置
export HSA_OVERRIDE_GFX_VERSION=12.0.1
export HSA_XNACK=0
export TORCH_BLAS_PREFER_HIPBLASLT=1

# Flash Attention 使用 Triton 后端。安装 AITER 时保留当前环境中的 Triton。
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export AITER_USE_SYSTEM_TRITON=1

# Gentoo 实测，FAST 配合禁用 FindDb 可降低 ZIT 整图解码时的显存峰值。
export MIOPEN_FIND_MODE=FAST
export MIOPEN_DEBUG_DISABLE_FIND_DB=1
export MIOPEN_USER_DB_PATH="/media/SE10/ai/.cache/miopen/config"
export MIOPEN_CUSTOM_CACHE_DIR="/media/SE10/ai/.cache/miopen/cache"

# TorchInductor 缓存
export AMD_COMGR_CACHE_DIR="/media/SE10/ai/.cache/comgr"
export TORCHINDUCTOR_CACHE_DIR="/media/SE10/ai/.cache/inductor"
export TRITON_CACHE_DIR="/media/SE10/ai/.cache/triton"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1

# Preserve Triton 3.9 implicit floating-point FMA defaults.
export TRITON_DEFAULT_FP_FUSION=1
