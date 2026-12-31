# test/0008 运行手册

在引擎根目录运行 `python -B run_test.py` 打开菜单。先选基础检查、功能快测、功能验收、稳定性、性能基准或自定义工作流，再选择只保存、提交或推送。无人值守时使用下列参数。具体操作、默认模型与通过条件见[测试用例](tests/README.md)。

## 首次准备

Gentoo 和 WSL2 可以共用模型与工作树。切换系统后请重新激活对应 Python 虚拟环境，在新 Bash 会话只加载当前平台的入口。按 [env/README.md](env/README.md) 配置本机的 `~/.config/t2iengine/env.sh`。两套实验环境沿用 RX 9070 XT 的 `gfx1201` 设置。

```bash
# Gentoo，Python 3.14，ROCm 10.2
source env/env-linux_pip.sh
# WSL2，Python 3.12，ROCm 10.0 时改用下一行
# source env/env-wsl2.sh

python -B run_test.py --tests full --plan
python -B run_test.py --tests prepare
```

`--plan` 只打印入口文件是否存在、命令和归档目标，不加载模型、不创建批次。实际准备和实卡任务会在 Gentoo、WSL2 检查本机 Bash 配置，并从平台入口重新计算预期值，核对当前 ROCm 路径、缓存、HSA、MIOpen 等设置。该文件由本机 Bash 加载，请只使用你信任的配置。单独 `prepare` 无需 GPU。实卡工作流还要通过设备预检，环境失败时停止后续负载。通用 Linux 只记录本机环境。

[模型工具](models/README.md) 在本地工作。预检会清点 `~/ai/` 下的四个入口，按选中的配置执行详细回读。

| 样例 | 原版目录 | 成品目录 | 可选配置名 |
| --- | --- | --- | --- |
| [zit.toml](zit.toml) | `zit-model` | `zit-bf16` | `zit` |
| [k2t.toml](k2t.toml) | `k2t-model` | `k2t-scaled-v2` | `k2t` 原生注意力，`bf16` 使用 compact-gqa 与 a32，`fp8` 使用 compact-gqa 与 aw64，`original` 直接加载原版 |

- 已有成品通过 `check` 即可复用。损坏的成品记为 `INVALID`，保留现场。成品缺失且有原版时先跑 `plan`，默认记为 `NEEDS_BUILD`。有意制作时运行 `python -B run_test.py --tests prepare --build-missing`，依次离线制作并回读。两者都缺时标记 `MISSING`，跳过关联任务。
- 请保留仓库样例的模型路径和 ASYM 策略。运行器在批次目录写入测试用的提示词、种子、尺寸和输出位置。无需另存加速配置。LoRA 只用临时合成数据，样例中启用的私人 LoRA 会被标准工作流拒绝。
- 预检与实测都会留下记录。模型深度回读需要时间、内存和磁盘空间，`--plan` 不能代替回读。

## 按风险选测

```bash
# 无需实卡。pip、Bash、Ruff、Zuban 与 CPU 回归，额外启用 CPU Inductor
python -B run_test.py --tests basic inductor
# 常用功能按需单独运行
python -B run_test.py --tests quick
python -B run_test.py --tests replay --profiles zit
python -B run_test.py --tests session --profiles zit k2t fp8
python -B run_test.py --tests lora --profiles zit k2t
python -B run_test.py --tests recover
python -B run_test.py --tests decode
python -B run_test.py --tests attention
python -B run_test.py --tests stability --rounds 5
python -B run_test.py --tests benchmark --profiles k2t fp8 --rounds 3
```

`basic` 含 `env ruff zuban strict unit`，Zuban 普通和严格模式分别检查测试目录和全仓。选 `inductor` 时只跑一次开启编译的 CPU 集合。AW64 设备往返单选 `aw64`。支持 `--compile none` 做 eager 诊断。单一配置无法验证切换，单选 `session` 或 `stability` 需要至少两种配置。`--profiles` 会改变覆盖范围，单配置的 `full` 会省略切换及不适用的专项。

| 范围 | Gentoo 默认 | WSL2 默认 |
| --- | --- | --- |
| 功能、恢复和稳定性 | 512×512，2 步 | 512×512，2 步 |
| 独立 VAE 解码 | 1024×1024，含分片 | 512×512，串行与自动批量 |
| 单选性能基准 | 768×1024，8 步 | 512×512，2 步 |
| 单选历史原尺寸诊断 | 显式按名选测 | 还须指定 `--allow-large` |

`full` 包括小图预试和六项功能工作流。`all` 为 `basic full`，不含稳定性、性能基准、额外编译和设备专项。完整验收时可额外选择 `inductor aw64`。重放、稳定性和性能基准也会自动先做小图预试。预试失败停止后续负载。

WSL2 默认按每张正式采样同步后 60 秒设置保护预算。这个数可调，尚未用该机标定。超时记为 `DEGRADED`，停止后续负载。它在采样返回后判定，无法中止正在执行的内核。预热、模型加载、独立批处理子进程、VAE 和历史专项不计入该预算。可用 `--max-sample-seconds 90` 调整或用 0 关闭。Gentoo 默认关闭。`--allow-large` 也会将 WSL2 的独立解码和基准切换到表中 Gentoo 尺寸。

```bash
# 两个平台分别加载对应环境，先预览。确认后才加提交选项
python -B run_test.py --tests all inductor aw64 --plan
python -B run_test.py --tests all inductor aw64 --commit --push

# 仅用于复查历史问题，下面三项都不在 all 内
python -B run_test.py --tests w9 --cases V3 --platform gentoo
python -B run_test.py --tests w10 --w10-rounds 5 --platform gentoo
python -B run_test.py --tests interrupt --cases V1 V3 --platform gentoo
```

## 读结果和归档

每次运行创建 `outputs/test-0008-日期-时间-随机后缀/`。查看 `run.json` 中的平台、版本、工作树、环境、预检、任务状态、跳过原因、退出码及原始目录名。每个已执行任务有 `<任务>.log.gz`。在对应的 `longrun-preflight-*`、`longrun-accept-*` 或历史专项目录查 `engine.log` 与 `results.jsonl`，再核对各子目录的 PNG 和 TOML。`commit.txt` 提供提交说明，`files.json` 用于复核本地批次完整性。

- 总退出码 0 表示所选任务成功，1 表示失败，3 表示资源受限或有整项跳过，4 表示超过采样时间预算。外置 flash_attn 缺失会明确标为 SKIP 并返回 3。检查单项状态区分已通过和未覆盖。命令行解析错误另见终端提示。
- 恢复测试无需手动卡时机。用户按 Ctrl-C 取消整批时返回 130，仅保存本地。其他失败和受限记录仍按指定选项归档，保留原始 `review=PENDING`。
- 默认只保存。可用 `--commit` 提交本地私有 archive 当前分支。要求工作树干净、已配置 Git 身份、有容纳临时副本和结果的空间。两仓库默认同级，可用 `--archive` 指定目录。执行前 `git -C ../T2IEngine-archive pull --ff-only`。
- `--commit --push` 额外要求 archive 位于 master，origin 指向指定的私有仓库，提交前与远端同步。运行器校验清单和暂存范围，执行仓库校验后提交并回读远端。推送失败时若本地已有提交，检查本地与远端差异，避免重复导入。
- 归档位于新版 `9902-results/test/0008/<平台>/` 或旧版 `results/test/0008/<平台>/`，批次元数据在同层 `sessions/<批次>/`。本机配置原文和权重不打包。日志、图片、TOML 和本机路径按私有资料管理。

```bash
# 替换为实际目录。封存后补交，不继续运行
python -B run_test.py --resume outputs/test-0008-YYYYMMDD-HHMMSS-xxxxxxxx --commit --push
# 导入同一测试集单独保留的原始目录，未知退出码写问号
python -B run_test.py --collect outputs/longrun-accept-xxxxxxxx --exits '?' --platform gentoo
```

导入用 `--engine-sha` 指明实测版本，未知留空，用 `--note` 补充现场信息。实测与采集环境分开记录。旧批次请保留原编号并使用对应版本的运行器处理。

## test/0009 归档布局适配

本次只更新运行器。测试内容、`outputs/test-0008-*`、旧批次校验和退出码保持不变。请在使用新版 archive 的 `--commit` 前先应用本补丁。旧运行器无法提交到编号布局，已封存的 0008 批次可直接续交。

| 布局 | 识别 | 验证程序 |
| --- | --- | --- |
| 旧版 | 无布局清单，保留 `patches/test/README.md` | `tools/verify.py` |
| 编号版 | 根目录 `archive-layout.json` 版本 2，使用 `9901-patches/test/README.md` | `9907-tools/verify.py` |

运行器只接受预定的两套路径。缺少清单的编号版、未知版本、混合目录和归档路径中的软链接都会中止提交。先检查仓库分支和本地未跟踪文件，避免手工创建旧目录或用软链接绕过检查。无需改写批次内的旧路径或重新生成 `files.json`。

在引擎根目录用 `python -B run_test.py --tests quick --plan` 查看当前布局。续交使用原批次的实测平台。以下命令将路径替换为本机保留的完整批次，仅对未归档的结果执行。

```bash
python -B run_test.py --resume outputs/test-0008-实际批次名 --plan
python -B run_test.py --resume outputs/test-0008-实际批次名 --commit
```

需要自动推送时，在提交命令上追加 `--push`。已在本地成功提交但推送失败时，先检查 archive 的提交历史，再从原分支推送已有提交。
