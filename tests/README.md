# 回归测试

在仓库根目录运行。普通单测只使用 CPU、小型本地模型和模拟设备，不下载权重。

```bash
bash tests/test_env.sh
python -B -m unittest discover -v
python -B -m unittest tests.test_k2t_vae tests.test_longrun -v
```

| 文件 | 覆盖范围 |
| --- | --- |
| `test_env.sh` | 两个 Bash 入口、临时 HOME、SDK 发现、缓存预览、隔离、清理与路径检查 |
| `test_runtime.py` | 合并后的样例、未选模型时的交互、命令行覆盖、编译范围、复用和中断归档 |
| `test_models.py`、`test_k2t.py`、`test_k2t_fp8.py` | 权重打包、回读、采样、FP8 和编译引用释放 |
| `test_k2t_text.py` | 文本预计算、掩码与有效后缀、scaled-v2 BF16 和 FP8 的紧凑采样与 无掩码 GQA 参数、热身和多种子复用、LoRA 强度切换与中断恢复 |
| `test_k2t_a32.py` | BF16 行距配置与归档、激活与权重步幅、动态图捕获、两种注意力下的 LoRA 采样 |
| `test_k2t_aw64.py` | 下投影行距、量化输出、LoRA、显存计数、反复迁移与中断 |
| `test_lora.py`、`test_lora_models.py` | 配置、校验、会话复用、PEFT 和强度更新 |
| `test_pipeline.py`、`test_vram.py` | 卸载、编译、管线生命周期、归档和显存准入 |
| `test_k2t_vae.py` | 解码预算、缩批上限、异常传播和缓存清理 |
| `test_longrun.py` | 用模拟设备验证下面两个入口的调度和判定 |

### K2T 文本预计算的编译对照

默认单测检查编译范围、归约选项及缺失时的警告、按需编译和 LoRA 调权后的图复用。
`compact-gqa` 的两种编译范围还会与独立的 FP32 MATH 文本投影对照，核对两类
注意力的输入精度、掩码、有效行及中断时的处理器恢复。

可选测试使用 CPU Inductor 编译微型 scaled-v2 模型，需要本地 C++ 工具链。
`native` 反复切换预计算开关，逐位比较最终 BF16 潜变量，检查关闭管线后能否释放参数。
另测 native 静态分块、compact 动态分块和动态完整主干。使用两种有效文本长度，
检查同一路径重复派发时潜变量是否有限且相同，并逐位比较两种 compact 路径的文本投影。

```bash
T2I_TEST_INDUCTOR=1 python -B -m unittest tests.test_k2t_text -v
```

### a32 静态图行距

可选的 CPU Inductor 测试需要本地 C++ 工具链。用真实的 K=16384 编译带残差的
下投影，在测试内部启用自动填充，检查传给 GEMM 的激活和权重行距。

```bash
T2I_TEST_INDUCTOR=1 python3 -B -m unittest tests.test_k2t_a32 -v
```

### aw64 实卡往返

在支持 FP8 GEMM 的设备上可额外检查真实尺寸的单层 Down。此项不加载模型。
它按 ASYM 的 `_resident` 往返 5 次，交替使用两种 M，检查行距、行尾标记和 BF16 输出。

```bash
T2I_TEST_AW64=1 python3 -B -m unittest tests.test_k2t_aw64 -v
```

整模检查先把 [k2t.toml](../k2t.toml) 复制为 `conf/aw64.toml`，按
[样例迁移说明](../docs/configuration.md) 启用 FP8、compact-gqa 和 aw64。
在同一管线中连续运行多个 VAE 用例，
可以覆盖采样、卸载、解码和再次驻留。下方的分批验收值针对 16 GiB 的测试环境。

```bash
python3 -B -m tests.longrun.vae --k2t conf/aw64.toml --cases V1 V3 --rounds 3
```

## 实卡长测

Gentoo 和 WSL2 使用相同命令。先进入各自的 ROCm 环境。长测固定使用 ASYM。
默认沿用模板中的编译设置，`--compile` 覆盖档位，`--compile-scope` 仅覆盖 K2T 的编译范围。
切换长测采用模板中的 VAE 选项，VAE 长测则使用各用例固定的解码选项。
加 `--dry-run` 可只预览计划，加 `--compile none` 可做不编译的对照。

默认读取根目录的 `k2t.toml` 和 `zit.toml`，可用 `--k2t` 和切换测试的 `--zit` 另选模板。
沿用权重、步数、LoRA 和 `[model.k2t]` 配置，只取第一条展开后的提示词。每例从首个 seed 开始连续编号，缺省从 42 开始。
每次在 `outputs/` 下新建独立目录，可用 `--outdir` 更换父目录。脚本不写回模板，不使用模板的输出目录和前缀。

每例检查 PNG 文件清单、可读性、尺寸、归档的推理配置、实际运行参数和种子。查看 `engine.log` 和逐行写入的
`results.jsonl`。日志和归档可能包含本地路径及提示词。异常会以非零状态退出，已写入的记录和图片保留。

### W9 · K2T VAE

```bash
python -B -m tests.longrun.vae
python -B -m tests.longrun.vae --cases V1 V3 --rounds 3
```

每轮完整执行 28 张。复用同一条 K2T 管线，每例重新采样并按实际可用显存选择解码批量。
以下目标基于 16 GiB gfx1201 和 ROCm 的 BF16 VAE。

| 用例 | 分辨率 | 张数 | 模式 | 目标批次 |
| --- | --- | ---: | --- | --- |
| V1 | 768×1024 | 4 | 整图 | 3+1 |
| V2 | 768×1024 | 6 | 整图 | 3+3 |
| V3 | 1024×1024 | 3 | 整图 | 2+1 |
| V4 | 1024×1024 | 4 | 整图 | 2+2 |
| V5 | 1024×1024 | 8 | 分片 | 8 |
| V6 | 1024×1024 | 3 | 整图，关闭并行 | 1+1+1 |

`decode` 记录的峰值和分配器计数仅覆盖 VAE 就位后至解码保存结束的区间。
`attempts` 含失败的解码尝试，`batches` 只含成功的批次。按以下规则汇总退出码。

- `0 PASS` 全部达到目标，没有分配器重试、OOM 或解码重试。
- `3 LIMITED` 没有失败，但可用预算不足，至少一例按预算选择了更小批量。需空出显存后复验。
- `1 FAIL` 批次异常、重试或 OOM。即使缩批后保存成功，也会报告这次回归。

手动复现中断时运行以下命令。在 V1 正式采样、V3 阶段四各按一次 Ctrl-C。
本选项只处理每例派发期间的首次中断，在同一进程释放并重新加载管线，改用 `-retry` 子目录重跑。
重跑时再次中断会退出。检查 `interrupted` 事件确认确实触发过中断。

```bash
python -B -m tests.longrun.vae --cases V1 V3 --retry-interrupt
```

### W10 · ZIT 与 K2T 切换

```bash
python -B -m tests.longrun.switch
python -B -m tests.longrun.switch --rounds 10 --max-rss-growth-mib 512
```

一个进程、一个 `PipelineSession`。每轮依次运行 ZIT 和 K2T，各按模板分辨率生成一张，默认五轮。
由会话自动切换，最后显式关闭。每轮应有两条 `run` 和两条 `close`，可按 `case` 关联。

- `run` 包含切换、加载、预热、推理及保存的总耗时，以及区间显存峰值和分配器计数。
- `close` 在旧管线回收后、下一条管线加载前记录主进程 RSS 和分配器占用、预留量。
  `live_dit_bytes` 是弱引用仍存活的 DiT 参数字节数，不能与 RSS 相加。
- 第一轮含首次加载和编译。从第二轮开始，各模型独立记录回收后的 RSS 基线。
  默认只报告 RSS 变化。可按机器实测指定增长上限，示例的 512 MiB 仅作演示，至少运行三轮才可设置。
- 旧 DiT 参数仍存活、RSS 超出指定上限或回收次数不符时退出码为 1。否则为 0。
  单独查看显存和 RSS 趋势，主进程 RSS 不含编译子进程。
