#!/usr/bin/env bash
# 在 env-gentoo.sh 或 env-u2404.sh 末尾 source 本文件。加载时不改环境，也不清理。
# t2i_cache_clean             查看共享缓存目录和占用
# t2i_cache_clean --apply     关闭所有使用这两个目录的进程后，清空目录内容
# t2i_cache_cold python3 ...  仅这条命令使用空的本地 Inductor / Triton 缓存
# 需要 Bash、GNU coreutils、findutils 和 util-linux。禁止对运行中的缓存做清理。

_t2i_cache_parent() {
    local ind=${TORCHINDUCTOR_CACHE_DIR-} tri=${TRITON_CACHE_DIR-} root
    root=${ind%/inductor}
    if [[ $root != /*/.cache || $ind != "$root/inductor" || $tri != "$root/triton" ||
          ! -d $root || -L $root || ! -O $root || $(realpath -e -- "$root") != "$root" ]]; then
        printf '%s\n' '请先加载 env。要求同一个已有的绝对路径 .cache 下的 inductor 和 triton，且 .cache 归当前用户所有，不经过符号链接。' >&2
        return 2
    fi
    printf '%s\n' "$root"
}

t2i_cache_clean() (
    if (( $# > 1 )) || [[ $# == 1 && $1 != --apply ]]; then
        printf '%s\n' '用法  t2i_cache_clean [--apply]' >&2
        return 2
    fi
    local root dir
    root=$(_t2i_cache_parent) || return
    command -v mountpoint >/dev/null || { printf '缺少 mountpoint，取消清理。\n' >&2; return 2; }
    local -a targets=()
    # 两个目录全部通过检查后才动手。拒绝根目录别名、链接和挂载点。
    for dir in "$root/inductor" "$root/triton"; do
        if [[ -L $dir ]]; then
            printf '拒绝符号链接 %q\n' "$dir" >&2
            return 2
        elif [[ ! -e $dir ]]; then
            printf '尚未创建 %q\n' "$dir"
            continue
        elif [[ ! -d $dir || ! -O $dir ]] || mountpoint -q -- "$dir"; then
            printf '拒绝清理 %q\n' "$dir" >&2
            return 2
        fi
        targets+=("$dir")
        du -shx -- "$dir" || return
    done
    if (( $# == 0 )); then
        printf '%s\n' '仅预览。清理会影响共用这两处缓存的所有项目。'
        return 0
    fi
    for dir in "${targets[@]}"; do
        find -P "$dir" -xdev -mindepth 1 -delete || return
        printf '已清空 %q\n' "$dir"
    done
)

t2i_cache_cold() (
    if (( $# == 0 )); then
        printf '%s\n' '用法  t2i_cache_cold 命令 [参数...]' >&2
        return 2
    fi
    local root scratch_dir
    root=$(_t2i_cache_parent) || return
    scratch_dir=$(mktemp -d -- "$root/t2i-cold.XXXXXXXX") || return
    readonly scratch_dir
    trap 'rm -rf --one-file-system -- "$scratch_dir"' EXIT
    export TORCHINDUCTOR_CACHE_DIR="$scratch_dir/inductor" TRITON_CACHE_DIR="$scratch_dir/triton"
    "$@"
)
