# Bash · WSL2，使用系统安装的 ROCm 和 ROCDXG。
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh" || return 1
_t2i_setup /opt/rocm/core-10.0 /opt/rocm/core/lib/rocm_sysdeps/lib || return 1

# 强制 AMD-SMI 使用 WSL 专用版本及系统 Python。
# 避免虚拟环境内的 ROCm SDK CLI 混用 ROCDXG 的 Python 模块。
amd-smi() (
    export PATH=/usr/bin:/bin
    export PYTHONNOUSERSITE=1
    unset PYTHONHOME
    export PYTHONPATH="" LD_LIBRARY_PATH=""

    # shellcheck source=/dev/null
    source /etc/profile.d/rocdxg-amd-smi-lib.sh || exit 1
    exec /opt/rocm-wsl/bin/amd-smi "$@"
)
