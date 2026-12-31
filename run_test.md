# T2IEngine 测试与长测归档

`test/0007` 开始新批次。运行器使用 Python 3.11+ 标准库和系统 Git，测试复用引擎依赖。默认从引擎根目录运行，私有归档仓库 `T2IEngine-archive` 与引擎同级。使用本机 Git 身份和凭据。日志、图片、提示词和路径请保留在私有仓库。

## 无人值守全测

激活对应平台的 ROCm venv，确认 Zuban、C++ 编译器、实卡和模型可用。默认权重位于 `~/ai/k2t-scaled-v2` 与 `~/ai/zit-bf16`。用一个干净的 Bash 会话加载对应环境。以下两条运行命令分别预览计划和执行全测并推送。

```bash
# Gentoo，Python 3.14
source env/env-linux_pip.sh
# WSL2，Python 3.12 时将上行改为 source env/env-wsl2.sh

git -C ../T2IEngine-archive pull --ff-only
python -B run_test.py --tests strict all --commit --push --plan
python -B run_test.py --tests strict all --commit --push
```

自动恢复测试安排在 W9、W10 之前，**全程无需按键**。运行中按 Ctrl-C 将取消整批并停止自动提交。若要只保存本地，去掉 `--commit --push`。无参数运行 `python -B run_test.py` 可通过菜单选测，输入 `strict all` 再选择 `p` 也可执行上述计划。默认识别平台，需要时可指定 `--platform gentoo` 或 `--platform wsl2`。

## 选测

| 选项 | 范围 |
| --- | --- |
| `env` | pip check、Bash 测试、单独的 Torch 设备探测 |
| `zuban` / `strict` | 测试目录普通和严格检查 / 全仓严格检查 |
| `unit` / `inductor` | 默认单测 / 开启 CPU Inductor 的完整单测 |
| `config models pipeline memory ops longrun` | 分别对应 tests/README.md 的六组单测，longrun 只测入口逻辑 |
| `preview` | 运行 W9、W10 的 --dry-run，检查真实配置 |
| `aw64` | 真实设备单层 FP8 往返 |
| `w9` / `w10` | 完整 VAE 矩阵 / 默认五轮模型切换 |
| `interrupt` | 自动中断 V1 采样、V3 解码，分别重载和重跑 |
| `all` | env、zuban、inductor、preview、aw64、interrupt、w9、w10 |

全仓严格检查用 `strict` 单独选择。`strict all interrupt` 对重复项目去重。只打印命令用 `--plan`。运行器沿用当前的环境变量和模板，按项目设置可选单测开关。每项启动独立子进程，W9 和 W10 各自仍在原来的一次进程中完成全部用例。常用组合如下。

```bash
python -B run_test.py --tests env zuban config memory longrun
python -B run_test.py --tests all --commit --push
python -B run_test.py --tests w9 --cases V1 V3 --w9-rounds 3 --k2t conf/aw64.toml
python -B run_test.py --tests w10 --w10-rounds 5 --compile default
python -B run_test.py --tests interrupt
```

### 单独补测中断恢复

菜单单选 `9` 时输入 V1 或 V3，回车默认两项。`--w9-rounds` 默认一轮，每轮重新启用一次性信号。`--tests interrupt` 显式选例只允许 V1、V3。`--tests all --cases V2 V3` 中 W9 跑两项，中断只跑 V3。若指定的用例均无中断目标，`all` 跳过中断任务。`--tests w9 --cases V3` 只跑正常解码。

在 Gentoo 的 ROCm 环境下仅补 V3，以下第二条命令会把结果提交并推送到私有 archive。只保存在本地可省略 `--commit --push`。

```bash
python -B run_test.py --tests interrupt --cases V3 --plan
python -B run_test.py --tests interrupt --cases V3 --platform gentoo --commit --push
```

### 核对中断和恢复

每例首次派发在真实调用内发送一次 SIGINT，捕获 Python 的 KeyboardInterrupt，退出异常处理后关闭管线并在同一进程重新加载。保留原始目录，重跑写入独立的 `-retry` 目录，重跑不再注入信号。若后台任务从 Bash 继承了忽略 SIGINT 的设置，自动中断子进程仅在测试期间恢复 Python 默认处理器。

| 项目 | 触发位置 | 首次命中证据 | 重跑要求 |
|---|---|---|---|
| V1 | 预热结束，首张正式采样的第一步 scheduler.step 已执行 | sample，samples_started=1，attempts=[]，batches=[] | 3+1，4 张 PNG 和 TOML |
| V3 | 第一批 vae.decode 内的 decoder.mid_block 前向结束 | decode，samples_started=3，attempts=[2]，batches=[] | 2+1，3 张 PNG 和 TOML |

- `results.jsonl` 的 `start.interrupt_targets` 按轮列出目标。依次检查 `inject`、`interrupted`、`closed`、`reloaded` 和重跑 `decode`。核对 `source=auto`、`target_hit=true`、首次与重跑状态、PNG 及 TOML。自动信号不会出现在父进程的 `jobs[].signals` 中。
- 缺少触发点或未命中时不能通过。正常完成但没有触发的用例列入 `summary.interrupt_missed` 并计为失败。首批显存不足时即使重跑正常，整项仍为 LIMITED。只有首次中断与重跑均达标才计为通过。异常退出可能没有 summary。
- `run.json` 的长测条目含 `injections`、`interrupt_events`、`interrupt_trace` 和待复核的 `interrupt_pending`。使用者按 Ctrl-C 属于取消，不能代替自动中断。重跑期间也可取消。

Gentoo 与 WSL2 共用同一 SSD 上的工作树时只应用一次补丁。切换系统后使用各自的 venv 和环境入口，按实际运行平台分别归档。日常按改动范围选测，涉及平台差异时再做双平台验证。

## 导入独立长测

菜单选 `0` 或使用 `--collect` 导入本测试集下单独运行的 `outputs/longrun-*`。只复制已结束的同一平台、同一版本的目录，保留原件。按顺序填写退出码，未知用 `?`，实测 SHA 可用 `--engine-sha` 指定，未知留空。用 `--note` 补充当时的改动或环境差异。

```bash
# 替换为真实目录名
python -B run_test.py --collect outputs/longrun-vae-AAAAAAAA outputs/longrun-switch-BBBBBBBB \
  --exits '?' '?' --platform gentoo
```

实测版本写入 `engine.head`，采集环境和版本另记在 `collection_host`、`collection_checkout`。原始目录中的 engine.log、results.jsonl、用例 PNG 和 TOML 会保留。拒绝软链接、意外文件和重名目录。空目录只在 run.json 记录。

## 本地核对和提交

`--resume` 只校验并提交已封存的 `test/0007` 批次，不继续运行。旧 `test/0004` 记录仍在原目录，请使用对应版本的运行器处理旧批次，不要将其导入新测试集。

每次创建 `outputs/test-0007-日期-时间-随机后缀/`。其中有 `run.json`、`commit.txt`、`files.json`、逐项压缩的控制台日志和原始长测子目录。新测试记录引擎 SHA、文件树、运行前后工作树状态、依赖版本、部分 ROCm 环境变量、命令、耗时、信号和退出码。采集工具自身单独记录 SHA-256。引擎根目录未跟踪的 run_test.py 本身不计入改动。机器上原来存在的私有配置源码和整个环境变量表不会打包。提交前请核对原始日志和 TOML 里的本地信息。

```bash
# 用实际批次目录替换示例值。可在首次运行后再决定是否提交
python -B run_test.py --resume outputs/test-0007-YYYYMMDD-HHMMSS-xxxxxxxx --commit
```

- 不加提交选项时只在引擎 `outputs/` 下保存。旧现场会复制一份以保持原目录不变，注意预留磁盘空间。
- `--commit` 只提交本地 archive 当前分支。默认两仓库同级，可用 `--engine` 和 `--archive` 指定实际根目录。archive 须有干净工作树，且 Git 用户身份已配置。运行器会创建临时工作树，约需另一个 archive 工作副本和本批结果的空间。
- 原始目录按原名放在 `results/test/0007/<平台>/`，采集记录放在同层的 `sessions/<批次>/`。运行器更新 `results/test/0007/RUNS.txt` 和根 `SHA256SUMS`，检查暂存范围、空白、跟踪文件清单和 `tools/verify.py`，成功后快进 archive 分支。
- `--commit --push` 额外要求 archive 当前分支为 master，origin 指向 redsky0802/T2IEngine-archive，提交前本地与远端一致。推送仅包含该分支并回读远端 SHA。两平台独立检出时，第二个平台请先在干净 archive 上执行 `git pull --ff-only`。推送失败若已打印本地提交号，保留该提交并核对远端，无需重提。若尚未创建本地提交，排除问题后用 `--resume`。
- 常规失败继续记录后续项目，显式选择提交时失败记录也会归档。运行器返回 0 表示各命令正常结束，3 表示仅有预算受限，1 表示有失败或归档错误，130 表示本次运行取消，取消时只保存本地。导入模式的 0 仅表示导入成功。提交信息和报告保留原始结果，验收状态始终从 PENDING 开始。

两个平台的 W9、W10 和中断恢复按证据分别审核。请提供推送完成的 archive 提交号。没有随本批归档的项目不自动计为通过。
