# 任务配置与运行参数

从 [zit.toml](../zit.toml) 或 [k2t.toml](../k2t.toml) 复制一份配置。
每个文件在 `[model]` 中明确声明 `model_type` 和 `model_id`。本地路径可用 `~/`，
ZIT 的 Hugging Face 仓库名需要已缓存到本机。相对 LoRA 路径以配置文件所在目录为准，
相对输出目录以启动引擎的工作目录为准。

## LoRA 强度

`[[loras]]` 按配置顺序挂载，省略 `weight` 时使用 1。权重恰为 0（含 -0.0）时跳过挂载，
全部为零时按无 LoRA 推理。负数和很小的非零值仍生效。零权重文件仍需可读，照常检查
重复路径和 SHA-256，归档保留其位置、强度和摘要。仅在挂载时解析权重和检查目标层。

交互重载时，增删零权重项可复用原管线。非零项之间调权也可复用。
若强度变更使某个适配器加入或退出实际挂载清单，会重建管线，可能需要重新预热。
旧版曾将零权重分支保留在编译图中，重放这类旧配置时像素可能变化。

## 样例迁移

- 原 `default.toml` 改名为 `zit.toml`。批处理脚本应显式传入 `-c zit.toml`。
- 原 `k2t-fp8.toml` 的选项并入 `k2t.toml`。直接运行新样例会使用 BF16 和 native。
  要复现原 FP8 样例，使用 scaled-v2 目录，将 `gemm` 改为 `"fp8"`，将 `attention`
  改为 `"compact-gqa"`，保留 `precompute_text = true`，取消 `[model.k2t.fp8]` 和
  `down_layout = "aw64"` 两行注释。把 `[generation]` 的 `prefix` 改为
  `"k2t-fp8-compact-aw64"`，避免覆盖 BF16 输出。
- 自己保存的配置可以沿用原文件名。没有 `[runtime]` 的文件沿用下面的运行默认值。
  旧文件如果省略了模型类型或路径，请补齐。K2T 的两种 GEMM 子表互斥，
  具体组合见[模型说明](../models/README.md)。

## 运行参数

以下三节可全部省略，也可以只写需要修改的字段。`[runtime]` 及其子表会检查字段名、
枚举和布尔值。模型精度、注意力、行距和文本预计算仍放在 `[model.k2t]`。

```toml
[runtime]
offload = "asym"

[runtime.compile]
mode = "default"
scope = "auto"

[runtime.vae]
tiling = false
parallel = true
```

| 字段 | 命令行 | 含义 |
| --- | --- | --- |
| `runtime.offload` | `-o` 或 `--offload` | `asym`、`text`、`module`、`seq`、`none` |
| `runtime.compile.mode` | `--compile` | `default` 常规编译，`none` 关闭编译，`extreme` 使用 `reduce-overhead` |
| `runtime.compile.scope` | `--compile-scope` | `auto` 按模型选择，`full` 编译完整 DiT，`block` 编译重复的 Transformer 块 |
| `runtime.vae.tiling` | `--vae-tiling` / `--no-vae-tiling` | VAE 分片解码，可降低峰值显存，图像细节可能改变 |
| `runtime.vae.parallel` | `--vae-parallel` / `--no-vae-parallel` | ASYM 按显存预算自动选批，关闭时逐张解码 |

### 编译范围

`mode = "default"` 时，编译范围和形状策略如下。`full` 指主干编译入口，
`torch.compile` 的 `fullgraph` 仍为 `False`。两种范围都独立于 VAE 分片。

| 主干 | `auto` 实际范围 | 可显式指定 | 形状策略 |
| --- | --- | --- | --- |
| ZIT | `full` | `full` | 动态 |
| K2T 原版 native | `full` | `full` | 静态 |
| K2T scaled-v2 native | `full` | `full` 或 `block` | 静态 |
| K2T scaled-v2 compact-gqa | `block` | `full` 或 `block` | 动态 |

scaled-v2 的两种 GEMM 适用同一张表。切换范围会改变编译边界，可能改变最终 latent。
compact 在 `default` 下的两种范围都沿用 TextFusion 的 FP32 MATH 注意力和主干的局部归约选项。
native 的静态分块需要显式开启。`extreme` 只支持 `auto` 或 `full`，形状由 PyTorch 决定。
`none` 时省略 `scope` 或设为 `"auto"`。

## 运行与覆盖

命令行只覆盖显式指定的选项，其余字段依次取任务文件和内置值。
临时指定 `--compile none` 或 `--compile extreme` 时，若未同时传 `--compile-scope`，
会忽略文件中的编译范围。这样可以直接对已有的分块归档做无编译对照。
同时指定互相冲突的参数会报错。

```bash
# 用 scaled-v2 的 native 注意力对照静态完整主干和静态重复块
python3 -B src/main.py -c k2t.toml --compile-scope full
python3 -B src/main.py -c k2t.toml --compile-scope block

# 临时关闭编译或切换 VAE 策略
python3 -B src/main.py -c k2t.toml --compile none
python3 -B src/main.py -c zit.toml --vae-tiling --no-vae-parallel
```

同一输出目录、前缀、种子和提示词键会得到相同文件名。做对照时请分别设置输出目录或前缀。

### 交互模式

省略 `-c` 即进入交互模式。启动时不读任何任务文件，也不加载模型。

| 输入 | 行为 |
| --- | --- |
| TOML 路径 | 读取并运行，路径错误或解析失败时保留上次选择 |
| `r` | 重新读取并运行已选文件，适合在编辑器中修改参数后重跑 |
| `i` | 在已选配置基础上手动填写生成参数并运行 |
| `e` | 设置会话覆盖，回车保留，输入 `-` 清除单项运行参数覆盖 |
| `reset` | 一次清除运行参数覆盖，包括启动命令传入的覆盖，下一次按文件取值 |
| `q` | 退出并释放管线 |

选文件前就可以用 `e`。会话覆盖从启动参数开始，随后在 `e` 中逐项修改，切换文件时继续生效。
选文件后 `e` 还允许临时修改手动任务的模型类型和路径，`r` 或重新选文件时恢复。
修改生成参数、VAE 分片或批量解码选项不会重载权重。改变卸载策略、编译档位或实际编译范围
会重建管线。`auto` 与其解析到的显式范围共享同一实例。

## 归档与复跑

引擎在输出目录的 `{prefix}.toml` 中记录本次生效的卸载、编译和 VAE 参数。
`auto` 写成最终的 `full` 或 `block`，关闭编译时只记录 `mode = "none"`。
非 ASYM 的 `parallel` 记录为 `false`。自动选批记录的是策略，每一批的大小由当时可用显存决定。
开始运行时先写一次，结束或中断时如果已记录种子，再回填实际种子。
复跑使用 `-c` 显式指定归档。为保留原结果，可复制归档后修改 `generation.outdir`。

运行参数不包含驱动版本、编译缓存、设备或具体算子选择。跨环境对照时请另外记录
[ROCm 环境和缓存状态](../env/README.md)。
