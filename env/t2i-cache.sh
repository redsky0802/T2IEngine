# 由 common.sh 初始化。所有目标都从这份映射导出，维护时核对原始路径。
_t2i_cache_setup() {
    local root=$1/.cache name
    declare -gA _t2i_vars=(
        [inductor]=TORCHINDUCTOR_CACHE_DIR [triton]=TRITON_CACHE_DIR
        [comgr]=AMD_COMGR_CACHE_DIR [miopen]=MIOPEN_CUSTOM_CACHE_DIR
        [miopen-db]=MIOPEN_USER_DB_PATH [pip]=PIP_CACHE_DIR
    )
    declare -gA _t2i_dirs=(
        [inductor]="$root/inductor" [triton]="$root/triton"
        [comgr]="$root/comgr" [miopen]="$root/miopen/cache"
        [miopen-db]="$root/miopen/config" [pip]="$HOME/ai/pip-cache"
    )
    for name in "${!_t2i_vars[@]}"; do
        export "${_t2i_vars[$name]}=${_t2i_dirs[$name]}"
    done
}

_t2i_cache_help() {
    cat <<'HELP'
t2i_cache [目标...] [--apply | --cold 命令 [参数...]]
  无参数         显示全部目录、占用和用户数据库
  --inductor     TorchInductor 含 FXGraph 和 AOTAutograd
  --triton       Triton
  --comgr        AMD COMGR
  --miopen       MIOpen 编译内核
  --pip          当前 HOME 下共用的 pip 缓存
  --miopen-db    MIOpen 用户数据库，清空后丢失调优记录，须单独指定
  --compile      --inductor --triton
  --rocm         --comgr --miopen
  --all          --compile --rocm --pip，不含 --miopen-db
  --apply        清空所选目录的内容，必须指定目标并先退出共用缓存的进程
  --cold         仅在本次命令中隔离所选目录，默认 --compile，退出时移除临时目录
  -h, --help     显示帮助
目标可以组合。除 --apply 和 --cold 外只预览。--cold 后的参数交给命令。
HELP
}

t2i_cache() (
    local -a names=(inductor triton comgr miopen pip miopen-db) targets=()
    local -A selected=()
    local mode=show name var dir tmp parent
    while (( $# )); do
        case $1 in
            -h|--help) _t2i_cache_help; return 0 ;;
            --inductor|--triton|--comgr|--miopen|--pip|--miopen-db)
                selected[${1#--}]=1 ;;
            --compile) selected[inductor]=1; selected[triton]=1 ;;
            --rocm) selected[comgr]=1; selected[miopen]=1 ;;
            --all)
                for name in inductor triton comgr miopen pip; do selected[$name]=1; done ;;
            --apply) mode=apply ;;
            --cold)
                shift
                if [[ $mode == apply || $# == 0 || $1 == -* ]]; then
                    printf '请单独使用 --cold 命令 [参数...]。\n' >&2
                    return 2
                fi
                mode=cold
                break ;;
            *) printf '未知选项 %q，请查看 t2i_cache --help。\n' "$1" >&2; return 2 ;;
        esac
        shift
    done
    if (( ${#selected[@]} == 0 )); then
        case $mode in
            apply) printf '清理前请明确指定目标。\n' >&2; return 2 ;;
            cold) selected[inductor]=1; selected[triton]=1 ;;
            show) for name in "${names[@]}"; do selected[$name]=1; done ;;
        esac
    fi

    if ! declare -p _t2i_dirs _t2i_vars >/dev/null 2>&1; then
        printf '请先 source 对应平台的 env 入口。\n' >&2
        return 2
    fi
    if [[ $mode == cold ]]; then
        # 临时目录位于工作盘。子 shell 保留原命令的退出码，父 shell 的变量不变。
        parent=${_t2i_dirs[inductor]%/.cache/inductor}
        tmp=$(mktemp -d -- "$parent/t2i-cold.XXXXXXXX") || return 1
        readonly tmp
        trap 'rm -rf --one-file-system -- "$tmp"' EXIT
        for name in "${!selected[@]}"; do
            mkdir -- "$tmp/$name" || return 1
            export "${_t2i_vars[$name]}=$tmp/$name"
        done
        ( "$@" )
        return $?
    fi

    command -v mountpoint >/dev/null || { printf '缺少 mountpoint。\n' >&2; return 1; }
    # 先检查所有目标，避免第二个路径有误时第一个已经被清空。
    for name in "${names[@]}"; do
        [[ ${selected[$name]-} ]] || continue
        var=${_t2i_vars[$name]}
        dir=${_t2i_dirs[$name]}
        if [[ ${!var-} != "$dir" || $dir != /* ]]; then
            printf '%s 与加载时的目录不符，取消操作。\n' "$var" >&2
            return 2
        fi
        # 允许 ~/ai 是工作盘的链接，但缓存目录本身和 .cache 下的路径不能是链接。
        if [[ $name == pip ]]; then
            parent=$(realpath -m -- "${dir%/*}") || return 1
            dir=$parent/pip-cache
        fi
        if [[ -L $dir || $(realpath -m -- "$dir") != "$dir" ]]; then
            printf '拒绝包含链接的缓存路径 %q\n' "$dir" >&2
            return 2
        fi
        printf '%-12s ' "$name"
        if [[ ! -e $dir ]]; then
            printf '尚未创建 %q\n' "$dir"
            continue
        fi
        if [[ ! -d $dir || ! -O $dir ]] || mountpoint -q -- "$dir"; then
            printf '拒绝操作 %q\n' "$dir" >&2
            return 2
        fi
        du -shx -- "$dir" || return 1
        targets+=("$dir")
    done
    [[ $mode == apply ]] || return 0
    for dir in "${targets[@]}"; do
        find -P "$dir" -xdev -mindepth 1 -delete || return 1
        printf '已清空 %q\n' "$dir"
    done
)
