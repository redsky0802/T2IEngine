# T2IEngine 测试与长测归档

`test/0006` 在 `test/0005` 的运行器上增加单项中断补测，沿用 `test/0004` 测试集和结果路径。运行器只用 Python 3.11+ 标准库和系统 Git，各项目复用引擎自己的依赖与测试。默认在当前目录查找引擎，在同级目录查找 `T2IEngine-archive`。使用自己的本机 Git 身份和凭据。日志、图片、提示词和路径只适合放在私有仓库。

## 补交安装运行器之前的结果

在引擎根目录执行。导入会复制已结束的长测目录，不重跑测试，不加载权重。无参数时显示交互菜单。

```bash
python -B run_test.py
```

选 `0`，从 `outputs/longrun-*` 中按编号选取本次已结束的目录。填写原始引擎提交号、各目录退出码和可确认的细节，例如工作树是否有改动、V1 和 V3 各在哪个阶段按了 Ctrl-C。提交号可以留空，个别退出码未知填 `?`。直接回车仅保存本地，输入 `c` 提交至本地 archive，输入 `p` 额外推送。原件保留。

若刚好在实测的 `0004` 提交上直接应用了 `0005`，先核对最近两次提交。确认父提交就是测试时的版本后，可用下面的命令预填原 SHA，菜单仍选 `0`。

```bash
git log -2 --format='%h %s'
python -B run_test.py --engine-sha "$(git rev-parse HEAD^)"
```

原测试版本写入 `run.json` 的 `engine.head`，导入时的引擎版本写入 `collection_checkout.head`。两者也会分别出现在归档提交说明中。若期间换过分支或有其他提交，请使用真实的测试 SHA。没有证据时留空，脚本不会推测历史 SHA 或从汇总反推退出码。每批只选同一平台、同一测试版本的目录。

也可以显式指定目录。下列后缀替换为真实目录名。按实际情况补充 `--engine-sha`、`--exits` 和 `--note`。如果测试后换过环境或机器，请用 `--platform gentoo` 或 `--platform wsl2` 指明测试平台。旧现场的采集机环境及当前代码另记在 `collection_host` 和 `collection_checkout`，运行时信息以原始记录为准。

```bash
python -B run_test.py --collect outputs/longrun-vae-AAAAAAAA outputs/longrun-switch-BBBBBBBB \
  --exits '?' '?' --platform gentoo
```

只导入指定的长测目录。可接收根目录的 `engine.log`、`results.jsonl` 和各用例目录里的 PNG、TOML。发现符号链接、意外文件或归档重名则停止。日志不完整、退出码缺失、异常退出和预算受限都可保留。空目录的名字会记录在 `run.json` 中，Git 本身不跟踪空目录。补交另一批结果时只选尚未归档的目录。已归档的同名目录不会被覆盖或合并。

## 后续运行

在对应平台激活 ROCm venv，在引擎根目录加载环境。脚本不会改动用户环境、安装依赖、清缓存或切换分支。

```bash
# Gentoo，Python 3.14
source env/env-linux_pip.sh
# WSL2，Python 3.12 则改用下面这一行
# source env/env-wsl2.sh

python -B run_test.py --tests all --plan
python -B run_test.py --tests w9 w10 --commit
```

| 选项 | 范围 |
| --- | --- |
| `env` | pip check、Bash 测试、单独的 Torch 设备探测 |
| `zuban` / `strict` | 测试目录普通和严格检查 / 全仓严格检查 |
| `unit` / `inductor` | 默认单测 / 开启 CPU Inductor 的完整单测 |
| `config models pipeline memory ops longrun` | 分别对应 tests/README.md 的六组单测，longrun 只测入口逻辑 |
| `preview` | 运行 W9、W10 的 --dry-run，检查真实配置 |
| `aw64` | 真实设备单层 FP8 往返 |
| `w9` / `w10` | 完整 VAE 矩阵 / 默认五轮模型切换 |
| `interrupt` | V1、V3 中断恢复，需要本人操作 |
| `all` | env、zuban、inductor、preview、aw64、w9、w10 |

`all` 需要安装 Zuban 和实卡模型。全仓严格检查和人工中断单独选择。只打印命令用 `--plan`。运行器沿用当前的环境变量和模板，按项目设置可选单测开关。每项启动独立子进程，W9 和 W10 各自仍在原来的一次进程中完成全部用例。常用组合如下。

```bash
python -B run_test.py --tests env zuban config memory longrun
python -B run_test.py --tests all --commit --push
python -B run_test.py --tests w9 --cases V1 V3 --w9-rounds 3 --k2t conf/aw64.toml
python -B run_test.py --tests w10 --w10-rounds 5 --compile default
python -B run_test.py --tests interrupt
```

### 单独补测中断恢复

无参数运行时单选 `9`，输入 `V3` 或 `V1`，回车默认两项。命令行同样支持单选，`--w9-rounds` 指定轮数，默认一轮。若同时选择 W9 和中断，显式传入的 `--cases` 作用于两者，只能选 V1、V3。单独运行 `--tests w9 --cases V3` 只检查正常解码。

在 Gentoo 的 ROCm 环境下仅补 V3，以下第二条命令会把结果提交并推送到私有 archive。只保存在本地可省略 `--commit --push`。

```bash
python -B run_test.py --tests interrupt --cases V3 --plan
python -B run_test.py --tests interrupt --cases V3 --platform gentoo --commit --push
```

等到提示 **V3 VAE 解码开始，现在按一次 Ctrl-C**，立即按一次，随后等待自动重载和重跑。V1 的提示在正式采样开始时出现。重跑期间再按会取消。运行器记录信号转发时间，子进程单独记录实际捕获中断的位置。

- `results.jsonl` 的 `start.interrupt_targets` 按轮列出目标。`interrupted` 记录实际阶段、是否命中、开始采样的次数、尝试批量、完成批量、异常返回时的 PNG 清单和是否将重跑。保存线程可能已在异常退栈期间完成，不能仅凭文件数判断阶段。
- V3 首次派发需有 `phase=decode` 和 `target_hit=true`，例如首批被打断时 `attempts=[2]`、`batches=[]`。保留原目录和 `001-V3-retry`，核对重跑 `decode.status=PASS`、批次 `[2,1]`、三张 PNG 和 TOML。V1 的目标是 `sample`，预热不计。
- `summary.passed` 只统计正常解码或重跑结果。漏按或错过目标会列入 `interrupt_missed` 并退出 1，即使重跑通过。选了提交时失败记录也会归档。`run.json` 的各长测条目保留 `interrupt_events` 和待复核的 `interrupt_pending`。旧记录缺少阶段时需人工核对，不改写原件。

Gentoo 与 WSL2 共用同一 SSD 上的工作树时只应用一次补丁。切换系统后使用各自的 venv 和环境入口，按实际运行平台分别归档。日常按改动范围选测，涉及平台差异时再做双平台验证。

## 本地核对和提交

每次创建 `outputs/test-0004-日期-时间-随机后缀/`。其中有 `run.json`、`commit.txt`、`files.json`、逐项压缩的控制台日志和原始长测子目录。新测试记录引擎 SHA、文件树、运行前后工作树状态、依赖版本、部分 ROCm 环境变量、命令、耗时、信号和退出码。采集工具自身单独记录 SHA-256。引擎根目录未跟踪的 run_test.py 本身不计入改动。机器上原来存在的私有配置源码和整个环境变量表不会打包。提交前请核对原始日志和 TOML 里的本地信息。

```bash
# 用实际批次目录替换示例值。可在首次运行后再决定是否提交
python -B run_test.py --resume outputs/test-0004-YYYYMMDD-HHMMSS-xxxxxxxx --commit
```

- 不加提交选项时只在引擎 `outputs/` 下保存。旧现场会复制一份以保持原目录不变，注意预留磁盘空间。
- `--commit` 只提交本地 archive 当前分支。默认两仓库同级，可用 `--engine` 和 `--archive` 指定实际根目录。archive 须有干净工作树，且 Git 用户身份已配置。运行器会创建临时工作树，约需另一个 archive 工作副本和本批结果的空间。
- 原始目录按原名放在 `results/test/0004/<平台>/`，采集记录放在同层的 `sessions/<批次>/`。运行器更新 `results/test/0004/RUNS.txt` 和根 `SHA256SUMS`，检查暂存范围、空白、跟踪文件清单和 `tools/verify.py`，成功后快进 archive 分支。
- `--commit --push` 额外要求 archive 当前分支为 master，origin 指向 redsky0802/T2IEngine-archive，提交前本地与远端一致。推送仅包含该分支并回读远端 SHA。两平台独立检出时，第二个平台请先在干净 archive 上执行 `git pull --ff-only`。推送失败若已打印本地提交号，保留该提交并核对远端，无需重提。若尚未创建本地提交，排除问题后用 `--resume`。
- 常规失败继续记录后续项目，显式选择提交时失败记录也会归档。运行器返回 0 表示各命令正常结束，3 表示仅有预算受限，1 表示有失败或归档错误，130 表示本次运行取消，取消时只保存本地。导入模式的 0 仅表示导入成功。提交信息和报告保留原始结果，验收状态始终从 PENDING 开始。

两个平台的 W9、W10 和中断恢复按证据分别审核。请提供推送完成的 archive 提交号，必要时附上实际中断阶段。没有随本批归档的项目不自动计为通过。
