#!/usr/bin/env bash
# 只使用临时 HOME、虚拟环境和模拟 SDK。不会调用 AMD-SMI 或访问实际缓存。
# 两个平台故意使用不同的子 shell，确保 HOME 和各自的导出互相隔离。
# shellcheck disable=SC2030,SC2031
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
cd "$fixture"
export HOME="$fixture/linux" C_INCLUDE_PATH=/existing
unset CPLUS_INCLUDE_PATH LD_LIBRARY_PATH HSA_OVERRIDE_GFX_VERSION HSA_XNACK
unset TORCH_BLAS_PREFER_HIPBLASLT TRITON_DEFAULT_FP_FUSION
mkdir -p "$HOME/.config/t2iengine" "$HOME/work disk" "$HOME/pip root"
ln -s "$HOME/pip root" "$HOME/ai"
python3 -m venv --without-pip "$fixture/venv"
export PATH="$fixture/venv/bin:$PATH"
sdk=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/_rocm_sdk_devel
mkdir -p "$sdk/include" "$sdk/lib/rocm_sysdeps/lib"

reject() {
    if "$@" >/dev/null 2>&1; then
        printf '意外接受了命令 %s\n' "$*" >&2
        exit 1
    fi
}

# 配置可省略。即使当前目录与仓库不同，也能加载同目录的公共函数。
(
    source "$repo/env/env-linux_pip.sh"
    [[ $ROCM_PATH == "$sdk" && ! -v HSA_OVERRIDE_GFX_VERSION ]]
    [[ $TORCHINDUCTOR_CACHE_DIR == "$HOME/pip root/.cache/inductor" ]]
)
(
    export HOME="$fixture/wsl"
    mkdir -p "$HOME/.config/t2iengine" "$HOME/core-10.0/include" "$HOME/core/syslib" "$HOME/ai"
    cat > "$HOME/.config/t2iengine/env.sh" <<'CONFIG'
T2I_ROCM_PATH="$HOME/core-10.0"
T2I_ROCM_SYSLIB="$HOME/core/syslib"
CONFIG
    source "$repo/env/env-wsl2.sh"
    declare -F amd-smi >/dev/null
    [[ $ROCM_PATH == "$HOME/core-10.0" && $LD_LIBRARY_PATH == "$HOME/core/syslib" ]]
    [[ $PIP_CACHE_DIR == "$HOME/ai/pip-cache" && ! -v TRITON_DEFAULT_FP_FUSION ]]
)

printf 'T2I_WORKDIR=/\n' > "$HOME/.config/t2iengine/env.sh"
reject source "$repo/env/env-linux_pip.sh"
printf 'T2I_GPU_PROFILE=unknown\n' > "$HOME/.config/t2iengine/env.sh"
reject source "$repo/env/env-linux_pip.sh"
cat > "$HOME/.config/t2iengine/env.sh" <<'CONFIG'
T2I_WORKDIR="$HOME/work disk"
T2I_GPU_PROFILE=gfx1201
CONFIG
source "$repo/env/env-linux_pip.sh"
source "$repo/env/env-linux_pip.sh"
[[ $C_INCLUDE_PATH == "$sdk/include:/existing" && $CPLUS_INCLUDE_PATH == "$sdk/include" ]]
[[ $LD_LIBRARY_PATH == "$sdk/lib/rocm_sysdeps/lib" && $TRITON_DEFAULT_FP_FUSION == 1 ]]
[[ $HSA_OVERRIDE_GFX_VERSION == 12.0.1 && $HSA_XNACK == 0 && $TORCH_BLAS_PREFER_HIPBLASLT == 1 ]]
[[ $MIOPEN_FIND_MODE == FAST && $MIOPEN_DEBUG_DISABLE_FIND_DB == 1 ]]
[[ $PIP_CACHE_DIR == "$HOME/ai/pip-cache" && $AMD_COMGR_CACHE_DIR == "$HOME/work disk/.cache/comgr" ]]
[[ $MIOPEN_USER_DB_PATH == "$HOME/work disk/.cache/miopen/config" ]]
for dir in "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$AMD_COMGR_CACHE_DIR" \
           "$MIOPEN_CUSTOM_CACHE_DIR" "$MIOPEN_USER_DB_PATH" "$PIP_CACHE_DIR"; do
    [[ $dir == "$fixture/"* ]]
    mkdir -p "$dir"
    touch "$dir/marker"
done
t2i_cache --help >/dev/null
t2i_cache >/dev/null
reject t2i_cache --apply
reject t2i_cache --apply --invalid
reject t2i_cache --cold
reject t2i_cache --apply --cold true
reject t2i_cache --cold --apply
[[ -f $TORCHINDUCTOR_CACHE_DIR/marker ]]

# 默认只隔离两处。组合冷启动不污染已加载的路径，失败同样回收。
t2i_cache --cold bash -eu -c '
    [[ -d $TORCHINDUCTOR_CACHE_DIR && ! -e $TORCHINDUCTOR_CACHE_DIR/marker ]]
    [[ -d $TRITON_CACHE_DIR && ! -e $TRITON_CACHE_DIR/marker ]]
    [[ -f $AMD_COMGR_CACHE_DIR/marker && $1 == "two words" ]]
' _ "two words"
rc=0
t2i_cache --all --miopen-db --cold bash -eu -c '
    for dir in "$MIOPEN_CUSTOM_CACHE_DIR" "$MIOPEN_USER_DB_PATH" "$PIP_CACHE_DIR" "$AMD_COMGR_CACHE_DIR"; do
        [[ -d $dir && ! -e $dir/marker ]]
    done
    exit 17
' || rc=$?
[[ $rc == 17 && -z $(find "$HOME" -name 't2i-cold.*') ]]

# 末项非法时，不能先删除前项。内部链接只删除链接自身。
TRITON_CACHE_DIR=/ reject t2i_cache --compile --apply
mv "$TRITON_CACHE_DIR" "$TRITON_CACHE_DIR.saved"
ln -s "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR"
reject t2i_cache --compile --apply
[[ -f $TORCHINDUCTOR_CACHE_DIR/marker ]]
unlink "$TRITON_CACHE_DIR"
mv "$TRITON_CACHE_DIR.saved" "$TRITON_CACHE_DIR"
ln -s "$MIOPEN_USER_DB_PATH" "$TORCHINDUCTOR_CACHE_DIR/link"
t2i_cache --inductor --comgr --apply >/dev/null
[[ ! -e $TORCHINDUCTOR_CACHE_DIR/marker && ! -e $AMD_COMGR_CACHE_DIR/marker ]]
[[ -f $TRITON_CACHE_DIR/marker && -f $MIOPEN_CUSTOM_CACHE_DIR/marker ]]
t2i_cache --rocm --apply >/dev/null
[[ ! -e $MIOPEN_CUSTOM_CACHE_DIR/marker && -f $TRITON_CACHE_DIR/marker ]]
[[ -f $PIP_CACHE_DIR/marker && -f $MIOPEN_USER_DB_PATH/marker ]]
t2i_cache --all --apply >/dev/null
[[ ! -e $TRITON_CACHE_DIR/marker && ! -e $MIOPEN_CUSTOM_CACHE_DIR/marker ]]
[[ ! -e $PIP_CACHE_DIR/marker && -f $MIOPEN_USER_DB_PATH/marker ]]
t2i_cache --miopen-db --apply >/dev/null
[[ -d $MIOPEN_USER_DB_PATH && ! -e $MIOPEN_USER_DB_PATH/marker ]]
printf '环境与缓存测试通过\n'
