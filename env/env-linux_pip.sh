# Bash · Linux，先激活安装了 ROCm SDK 的 Python 环境。
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh" || return 1
_t2i_setup || return 1

# 保持 Linux pip 测试环境中 Triton 3.9 的浮点融合行为。
export TRITON_DEFAULT_FP_FUSION=1
