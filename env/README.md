# ROCm 运行环境

在 Bash 中用 `source` 加载一个入口。Linux pip 和 WSL2 各自读取
`~/.config/t2iengine/env.sh`。同一用户的主线和开发工作树共用这份文件。
仓库只提供模板。升级脚本不会写入用户配置，也不会启动风扇控制或清理缓存。

## 首次配置

先安装对应平台的 ROCm 和 Python 依赖。进入仓库根目录，准备本机配置。

```bash
mkdir -p "$HOME/.config/t2iengine"
cp -n env/env.sh.example "$HOME/.config/t2iengine/env.sh"
```

该文件会作为 Bash 脚本执行，只放可信的本机设置。若使用已有的工作盘和
RX 9070 XT，可将文件内容精简为以下两行，替换为实际挂载路径。

```bash
T2I_WORKDIR="/path/to/ai"
T2I_GPU_PROFILE=gfx1201
```

| 本机变量 | 默认行为 |
| --- | --- |
| `T2I_WORKDIR` | 使用已存在的 `$HOME/ai`。允许它指向工作盘，按物理路径定位缓存 |
| `T2I_GPU_PROFILE` | `native` 沿用已有设备设置。复现实测的 RX 9070 XT 环境请显式选择 `gfx1201` |
| `T2I_ROCM_PATH` | Linux pip 自动查找开发目录，WSL2 使用 `/opt/rocm/core-10.0` |
| `T2I_ROCM_SYSLIB` | Linux pip 使用 SDK 下的 `lib/rocm_sysdeps/lib`，WSL2 使用 `/opt/rocm/core/lib/rocm_sysdeps/lib` |

未创建私有配置时使用上述默认值。工作目录、头文件或运行库目录缺失会导致加载失败。
脚本不改 TOML 中的模型、LoRA 或输出路径。切换平台、SDK 或 GPU 配置请使用新的 shell。

## 加载入口

**Linux pip**　先激活已安装并初始化 ROCm SDK 的 Python 虚拟环境。入口通过
当前 `python3` 的 `sysconfig` 查找 `purelib/_rocm_sdk_devel`，不依赖发行版或 Python 小版本。

```bash
source env/env-linux_pip.sh
```

**WSL2**　使用系统安装的 ROCm SDK 和 ROCDXG。保留独立的头文件与运行库路径。
`amd-smi` 函数在子 shell 中使用系统 Python 和 WSL 专用工具。

```bash
source env/env-wsl2.sh
```

在同一环境中重复加载不会重复添加头文件和动态库目录。确认加载成功后可运行
`python3 -B src/main.py -c k2t-fp8.toml`。先按[模型说明](../models/README.md)准备权重。

## 复现实测设置

| 范围 | 设置与理由 |
| --- | --- |
| 两个入口 | `MIOPEN_FIND_MODE=FAST`、`MIOPEN_DEBUG_DISABLE_FIND_DB=1`，沿用 Gentoo 的 ZIT 整图 VAE 显存测试设置。禁用 FindDb 后仍保留用户性能库和内核缓存 |
| 两个入口 | `TORCHINDUCTOR_FX_GRAPH_CACHE=1`、`TORCHINDUCTOR_AUTOGRAD_CACHE=1`，允许跨进程复用编译结果。编译线程数由外部环境或框架决定 |
| 两个入口 | `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`、`AITER_USE_SYSTEM_TRITON=1` 供可选的外部算子使用。K2T 自动 SDPA 不要求安装它们 |
| 仅 Linux pip | `TRITON_DEFAULT_FP_FUSION=1`，保留 Gentoo 上 Triton 3.9 的浮点融合设置。WSL2 沿用原环境 |
| 仅 gfx1201 | `HSA_OVERRIDE_GFX_VERSION=12.0.1`、`HSA_XNACK=0`、`TORCH_BLAS_PREFER_HIPBLASLT=1`，复现 RX 9070 XT 的运行条件 |

既有测试组合为 Gentoo + PyTorch 2.15 / ROCm 10.2 和 WSL2 Ubuntu 24.04 +
PyTorch 2.13 / ROCm 10.0。P0 性能与数值对照来自前者。复测请同时记录代码版本、
软件栈、GPU、模型、TOML、编译档位和缓存条件。K2T 的局部归约设置仍由引擎管理。

## 缓存管理

加载入口即获得 `t2i_cache`。需要 GNU coreutils、findutils 和 util-linux。
不带参数预览六个目录，`--help` 查看完整语法。

| 目标 | 环境变量 | 目录 |
| --- | --- | --- |
| `--inductor` | `TORCHINDUCTOR_CACHE_DIR` | 工作盘 `.cache/inductor`，含 FXGraph 和 AOTAutograd |
| `--triton` | `TRITON_CACHE_DIR` | 工作盘 `.cache/triton` |
| `--comgr` | `AMD_COMGR_CACHE_DIR` | 工作盘 `.cache/comgr` |
| `--miopen` | `MIOPEN_CUSTOM_CACHE_DIR` | 工作盘 `.cache/miopen/cache` |
| `--pip` | `PIP_CACHE_DIR` | `$HOME/ai/pip-cache`，沿用每个系统原有的共享位置 |
| `--miopen-db` | `MIOPEN_USER_DB_PATH` | 工作盘 `.cache/miopen/config`，包含用户调优记录 |

`--compile` 选择 Inductor 和 Triton，`--rocm` 选择 COMGR 和 MIOpen 编译内核。
`--all` 选择这四项和 pip。可组合多个目标。用户数据库必须显式指定
`--miopen-db`，清空后会丢失调优记录。命令不处理模型权重、输出或系统数据库。

```bash
t2i_cache
t2i_cache --inductor --comgr
t2i_cache --all --miopen-db

# 只隔离 Inductor 和 Triton，保留日常缓存
t2i_cache --cold python3 -B src/main.py -c k2t-fp8.toml

# 同时隔离 ROCm 编译缓存及用户数据库
t2i_cache --compile --rocm --miopen-db --cold python3 -B src/main.py -c k2t-fp8.toml
```

`--cold` 后紧跟命令及参数，默认选择 `--compile`。临时目录位于工作盘，
命令结束时删除。只重定向所选变量，仍可使用系统预编译内核及随软件提供的数据库。

确需释放空间时，先退出所有共用目标目录的进程。清理要求同时指定目标和
`--apply`，只删除目录内容。路径检查在删除前完成，实际删除不能撤销。

```bash
t2i_cache --compile
t2i_cache --compile --apply
```

原来的 `t2i_cache_clean`、`t2i_cache_cold` 分别改用
`t2i_cache --compile`、`t2i_cache --cold`。环境入口已从
`env-gentoo.sh` 和 `env-u2404.sh` 更名，记得更新自己的启动脚本。

`amdgpu_fan.sh` 独立运行，会通过 sudo 写入 card0 的风扇控制接口。
使用前先核对设备。运行 `bash tests/test_env.sh` 可在临时目录验证两个入口和缓存操作，
无需 GPU，也不会运行硬件控制脚本。
