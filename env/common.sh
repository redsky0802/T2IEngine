# 由两个 Bash 入口加载。只在当前 shell 设置环境，不安装软件或改动硬件。
source "$(dirname -- "${BASH_SOURCE[0]}")/t2i-cache.sh" || return 1

_t2i_prepend() {
    local key=$1 path=$2 value
    value=${!key-}
    if [[ :$value: != *":$path:"* ]]; then
        value="$path${value:+:$value}"
    fi
    export "$key=$value"
}

_t2i_setup() {
    # 每次加载重新读取本机配置。局部变量不会成为 Python 子进程的接口。
    local T2I_WORKDIR="$HOME/ai" T2I_GPU_PROFILE=native
    local T2I_ROCM_PATH=${1-} T2I_ROCM_SYSLIB=${2-}
    local config="$HOME/.config/t2iengine/env.sh" work sdk syslib
    if [[ -e $config ]]; then
        # shellcheck source=env.sh.example
        source "$config" || return 1
    fi

    if [[ $T2I_WORKDIR != /* || ! -d $T2I_WORKDIR ]]; then
        printf '请在 %s 中指定已存在的工作目录，当前为 %q\n' "$config" "$T2I_WORKDIR" >&2
        return 1
    fi
    work=$(realpath -e -- "$T2I_WORKDIR") || return 1
    if [[ $work == / || ( $T2I_GPU_PROFILE != native && $T2I_GPU_PROFILE != gfx1201 ) ]]; then
        printf '请检查 %s 中的工作目录和 GPU 配置。\n' "$config" >&2
        return 1
    fi
    sdk=$T2I_ROCM_PATH
    if [[ -z $sdk ]]; then
        sdk=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/_rocm_sdk_devel")') || return 1
    fi
    syslib=${T2I_ROCM_SYSLIB:-$sdk/lib/rocm_sysdeps/lib}
    if [[ $sdk != /* || $syslib != /* || ! -d $sdk/include || ! -d $syslib ]]; then
        printf '请检查 ROCm SDK 和运行库路径 %q %q\n' "$sdk/include" "$syslib" >&2
        return 1
    fi

    export ROCM_PATH="$sdk"
    _t2i_prepend CPLUS_INCLUDE_PATH "$sdk/include"
    _t2i_prepend C_INCLUDE_PATH "$sdk/include"
    _t2i_prepend LD_LIBRARY_PATH "$syslib"
    if [[ $T2I_GPU_PROFILE == gfx1201 ]]; then
        export HSA_OVERRIDE_GFX_VERSION=12.0.1
        export HSA_XNACK=0
        export TORCH_BLAS_PREFER_HIPBLASLT=1
    fi

    # 外部 Flash Attention 和 AITER。K2T 的自动 SDPA 不依赖它们。
    export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
    export AITER_USE_SYSTEM_TRITON=1

    # Gentoo 上的 ZIT 整图 VAE 峰值测试，WSL2 沿用同一策略。
    export MIOPEN_FIND_MODE=FAST
    export MIOPEN_DEBUG_DISABLE_FIND_DB=1
    export TORCHINDUCTOR_FX_GRAPH_CACHE=1
    export TORCHINDUCTOR_AUTOGRAD_CACHE=1
    _t2i_cache_setup "$work"
}
