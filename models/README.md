# 离线模型制作

在 T2IEngine 根目录执行 `python -m models`。工具使用 CPU 和本地 Diffusers 目录，不调用 `src/main.py`，不需要设置 `PYTHONPATH`。生成的权重放在仓库外。

| 子命令 | 默认输入 `--model` | 默认输出 `--out` |
| --- | --- | --- |
| `zit` | `~/ai/zit-model` | `~/ai/zit-bf16` |
| `k2t` | `~/ai/k2t-model` | `~/ai/k2t-scaled-v2` |

- `plan` 预览精度和预计大小，不写入成品。省略动作时默认执行它。
- `build` 在目标目录的同级临时目录中制作，回读通过后再改名。目标已存在或位于原版内部时拒绝写入。
- `check` 只读取 `--out` 指向的成品，不依赖原版。检查范围包括目录、参数和加载行为，不验证文件来源或逐字节完整性。

## Z-Image-Turbo

```bash
python -m models zit plan
python -m models zit build
python -m models zit check
```

按 BF16 加载并用 safetensors 保存。分片上限为每个组件 50 GB。回读前先检查磁盘上的权重精度，以免加载时的类型转换掩盖问题。已有 BF16 目录可直接运行 `check`。

## Krea-2-Turbo

```bash
python -m models k2t plan
python -m models k2t build --stats
python -m models k2t check
```

输入使用官方 Turbo 的完整 Diffusers 目录。只量化主干 block 的线性权重，每个矩阵搭配一个 FP32 标量，取 2 的整数次幂。默认逐层还原为 BF16，支持原生 FP8 GEMM 的设备可在 `[model.k2t]` 中设置 `gemm = "fp8"`。v2 按 Diffusers 的 BF16 路径保存调制表和 12 层文本融合投影，归一化权重与缩放因子仍用 FP32。`--stats` 额外报告三个矩阵的归零率和相对 L2 误差。

打包器重新生成 `model_index.json`。它保留原版的 tokenizer、scheduler、文本编码器、VAE 声明和可选的 `text_encoder_select_layers`，设置 `is_distilled=true` 和 `patch_size=2`。Transformer 固定声明为 `["models.k2t_scaled", "K2TScaledTransformer"]`。

### 从 scaled v1 生成 v2

引擎仅直接加载 scaled v2 和原版。保留 v1 目录，用同一套原版的配置和四个配套组件生成新目录。
`--mixed` 接受 v1 或 v2 的 DiT 文件。升级 v1 时只转换 29 张调制表和 Projector，
已有的 FP8 编码和 scale 不变。输入已经是 v2 时直接复制 DiT 文件。
预留一份成品的空间，目标目录必须不存在。

```bash
old="$HOME/ai/k2t-scaled/transformer/diffusion_pytorch_model.safetensors"
new="$HOME/ai/k2t-scaled-v2"
python -B -m models k2t plan --mixed "$old" --out "$new"
python -B -m models k2t build --mixed "$old" --out "$new"
DIFFUSERS_DISABLE_REMOTE_CODE=1 python -B -m models k2t check --out "$new"
```

也可去掉 `--mixed "$old"` 从原版重新量化。仓库的 `k2t.toml` 和打包器均默认使用
`~/ai/k2t-scaled-v2`。自定义配置请同步修改 `model_id`。
Projector 及其 LoRA 分支改为 BF16 后，同 seed 的图像可能改变。
复现旧版结果时请保留旧配置、代码和 v1 模型。

### 在 T2IEngine 中加载

在仓库根目录运行 [k2t.toml](../k2t.toml) 示例。保持 `model_type = "k2t"`，只改 `model_id` 即可在 `~/ai/k2t-scaled-v2` 和 `~/ai/k2t-model` 之间切换。引擎按本地索引和组件配置识别两种格式。

```bash
python src/main.py -c k2t.toml --offload asym --compile none
```

K2T 默认采样 8 步，关闭 CFG，使用保留布尔掩码的原生 SDPA。可选 `asym`（默认）、`text`、`module`、`seq` 和 `none`。若 ASYM 放不下 DiT，可手动指定 `--offload seq`。

ASYM 先缓存潜变量，卸载 DiT 后用 Qwen Image VAE 按显存预算成批解码。`--no-vae-parallel` 可切换为逐张解码。`--vae-tiling` 使用 VAE 自带的分片参数。

### scaled-v2 的 GEMM 与紧凑注意力

在 `[model]` 保留 `model_type` 和 `model_id`，将 K2T 选项放到子表。
使用 scaled-v2 目录时，可在 [k2t.toml](../k2t.toml) 中分别选择注意力和主干 `ff.down` 的行距。
下面的 BF16 示例同时启用紧凑注意力和激活行距特化。

```toml
[model.k2t]
gemm = "bf16"
precompute_text = true
attention = "compact-gqa"

[model.k2t.bf16]
down_layout = "a32"
```

切换到 FP8 GEMM 时，换用同名子表。[k2t.toml](../k2t.toml) 中对应的 FP8 段落默认注释。

```toml
[model.k2t]
gemm = "fp8"
precompute_text = true
attention = "compact-gqa"

[model.k2t.fp8]
down_layout = "aw64"
```

旧配置和历史归档中的 `model.fp8_gemm`、`model.precompute_text` 仍可读取，不能与新子表混用。
新归档统一写子表。省略时使用 BF16、逐步文本融合和 `native` 注意力。
原版只支持 BF16 和 `native` 注意力。scaled-v2 的 `gemm = "fp8"` 使用 E4M3 激活和权重，输出 BF16。

默认的 `native` 保留全部文本行。scaled-v2 的两种 GEMM 都可使用 `compact-gqa`，
需要 `precompute_text = true`，卸载策略可选 `asym`、`text` 或 `none`。
完整文本先经过带掩码的融合与投影，再在 CPU 按布尔掩码依次保留有效行，
包括 PAD 后面的后缀。图像位置仍由 Diffusers 按网格生成。
每条提示词单独采样。主干把 48 个 Q 头和 12 个 KV 头直接交给 SDPA，
使用 `enable_gqa=True`，不传掩码，也不强制后端。RX 9070 XT 上的 PyTorch 2.15 /
ROCm 10.2 实测命中 Flash。其他环境可能选择 MATH，长序列请留意显存占用。
此路径不处理区域掩码或含不同长度的混合批次。

两种 GEMM 下，序列长度和注意力内核的变化都可能影响舍入。
使用 FP8 GEMM 时，删除 PAD 还会改变参与激活量化峰值归约的行。
同一 seed 下 latent 和画面可能不同，复现历史结果请保留原来的 GEMM 和注意力设置。

### 默认编译的范围和形状

`[runtime.compile]` 的 `mode = "default"` 和 `scope = "auto"` 沿用以下策略。

| 主干 | 编译范围 | `dynamic` | 原因 |
| --- | --- | --- | --- |
| K2T `native`（原版和 scaled-v2） | 完整主干 | `False` | 保留全部文本位置，输入长度固定 |
| K2T `compact-gqa` | 重复块 | `True` | 同一分辨率的序列长度也随有效文本变化 |
| ZIT | 完整主干 | `True` | 文本长度可变 |

scaled-v2 在 `default` 档位可用 `--compile-scope full` 或 `--compile-scope block`
覆盖编译范围。native 分块保持静态，compact 完整主干保持动态。原版和 ZIT 只支持
完整主干。详见[运行参数与归档](../docs/configuration.md)。

`block` 使用 Diffusers 的 `compile_repeated_blocks` 原位编译各层
`Krea2TransformerBlock`。结构相同的层可复用编译结果，权重仍各自独立。
分块指编译范围，与 VAE 分片无关。切换编译范围可能改变舍入和最终 latent。

P0.3 的 `compact-gqa` 对照在 RX 9070 XT 上以 768×1024 起步，首个单步减去预热后单步中位数，
BF16 a32 的冷启动额外开销从 36.36 s 降至 3.21 s，FP8 aw64 从 60.76 s 降至
4.94 s。两个分辨率的热八步配对耗时中位数分别增加 0.08%～0.28% 和
1.13%～1.35%。这组编译范围对照不含文本投影、权重搬运和 VAE。

K2T `native` 适合反复使用少数分辨率。首次遇到新的图像序列长度时可能重新编译，
回到已预热的形状时可复用原图。静态编译不保证采样更快。GEMM 精度和
`ff.down` 行距不影响形状策略。`--compile none` 关闭编译，`extreme` 仍对完整主干
使用 `reduce-overhead`，由 PyTorch 决定形状策略。

`compact-gqa` 的 `default` 档位在 `full` 和 `block` 下都向主干传入以下两项 Inductor 选项。

- `test_configs.force_filter_reduction_configs=True` 限制归约候选。
- `dynamic_scale_rblock=False` 禁止动态追加归约分块候选，输入序列仍可变长。

选项随编译入口传递，首次调用和后续重编译均有效。逐点调优保持开启。升级 PyTorch 后
请复核这两项私有选项。如果选项列表缺少任意一项，引擎会记录警告并沿用默认归约策略。
无需全局设置归约环境变量。此策略降低选核波动，不能保证跨版本或设备逐位复现。

升级后重启引擎即可，日常使用可保留 Inductor 和 Triton 磁盘缓存。需要独立冷启动对照时，
在启动新进程前同时将 `TORCHINDUCTOR_CACHE_DIR` 和 `TRITON_CACHE_DIR` 指向空目录。
记录代码版本、设备、PyTorch、ROCm、Triton、编译档位和是否复用缓存。

### scaled-v2 的下投影行距

`down_layout` 默认 `native`。只保留与 `gemm` 同名的子表，切换精度时删除另一张子表，即使它为空。
两种特化都只调整主干的 `ff.down`，可以搭配任一种注意力，无需重新制作模型。
切换注意力或布局会重新初始化管线。

- **BF16 的 `a32`** 只给激活每行多留 16 个 BF16 元素（32 字节），把 32 KiB 的行距错开到 32800 字节。
  GEMM 仍只读取 16384 列。权重沿用原来的逐层解码，ASYM 往返无需打包权重。
- **FP8 的 [`aw64`](K2T-AW64.md)** 给激活和权重每行各多留 64 字节。ASYM 复用首次装配的权重。
  `seq` 会逐参数替换权重，无法保留行距，使用 FP8 和 `seq` 时请选 `native` 布局。

检查 `a32` 时要保留 Down 后的残差加法。在 PyTorch 2.15 的静态图中，原先的
`view` 加切片单独测试时行距为 16400 个元素，接上残差后 Inductor 自动对齐到
16448 个元素（每行多 128 字节）。现在对已填充的激活用 `as_strided` 显式指定
步幅 `(16400, 1)`，无需全局关闭自动填充。

在 RX 9070 XT、PyTorch 2.15 和 ROCm 10.2 上，早期 BF16 测试覆盖两种注意力和
768×1024、1024×1024 两种分辨率，`a32` 相对无填充布局的耗时降幅为 1.02% 至 1.33%。
改用显式步幅后，复测 `native` 注意力静态图，两个尺寸的 28 层均保留了预期步幅。
每个尺寸预热后测 6 对 8 步采样，以下为配对降幅的中位数。每对最终 latent 逐位一致。

| 分辨率 | 相对无填充布局 | 相对原先的 `a32` 静态图 |
| --- | ---: | ---: |
| 768×1024 | 1.26% | 0.59% |
| 1024×1024 | 1.00% | 0.60% |

更换设备或编译配置后建议重新核对 GEMM 实参。

### 显存预检

ZIT 和 K2T 都显示权重下限和包含单张 VAE 解码的估算值。后者取权重下限与
「解码时驻留的权重 + 单张解码增量」的较大值，不含编码和采样阶段的激活。
TEXT 解码时主干仍在显卡上，ASYM 已卸载主干。NONE 计入全部权重，MODULE
按 VAE 权重估算，SEQ 按 VAE 最大单层估算。

单张增量按解码尺寸、VAE 精度和分片设置计算。K2T 先向上对齐尺寸，分片时另计
拼图开销。宽高均未超过分片阈值时仍按整图计算。交互模式下通过 `i` 调整分辨率、
通过 `e` 切换分片或载入不同尺寸的配置，下次运行会刷新预检，沿用已加载的管线。

只有权重下限超过可用显存才会阻止运行。单张解码估算超出预算或安全余量偏低时
仅提示，不会自动切换策略或分片。实际工作空间随卷积算法变化。ASYM 仍在 VAE
就位后根据当时的空闲显存选择批量，预检不按图片数量放大。

### 预计算文本融合

在 `[model.k2t]` 中设置 `precompute_text = true`。仓库的 `k2t.toml` 已开启。
其他配置如果省略该字段，保留逐步融合。这个选项适用于原版和 scaled v2，
可配合两种 GEMM。独立的 Diffusers Pipeline 仍逐步融合。

每次运行在应用当前 LoRA 强度后，逐条执行 `text_fusion` 和 `txt_in`。`native` 保留全部文本位置、
原始布尔 mask 和 RoPE 位置。融合结果缓存在 CPU，仅本次预热和全部 seed 共用。
每次派发重新计算，切换开关时可复用管线。

`compact-gqa` 配合 `--compile default` 时，无论 `full` 或 `block`，`text_fusion` 和 `txt_in` 在预计算阶段
直接执行。仅 TextFusion 的两次 layerwise 和两次 refiner 注意力将 Q、K、V 转为
FP32 并使用 MATH，输出在门控前转回原精度。线性层保留 BF16。layerwise 沿编码层
计算，refiner 沿完整文本计算并保留布尔 mask。文本处理器在采样前恢复，
主干仍用无掩码的自动 SDPA。

P0.4a 用 1024×1024、seed 42 和同一条提示词做对照。BF16 a32 与 FP8 aw64 的
完整投影和有效投影均与原版 SEQ 的 FP32 MATH 注意力参照逐位一致。相对编译文本，
ASYM 每条提示词的热调度增加约 10～18 ms，文本阶段首次分配峰值增加约 322 MiB。
这些结果只覆盖该样本的文本投影，最终 latent 仍可能随采样路径变化。

`--compile none` 保留原始的直接执行路径。`native` 的 `default` 以及两种注意力的
`extreme` 仍把 `text_fusion` 和 `txt_in` 一起编译，后续任务只复用编译入口。
`native` 首次切换预计算开关时，主干接收的文本特征从 12 层变为 1 层或反向变化，
可能触发一次主干重编译。

- ASYM、TEXT 在编码器卸载后单独迁入文本融合权重，采样前迁回 CPU。
  预检按 LoRA 加载后的实际权重和缓冲区估算，取各阶段同时驻留量的最大值。
  ASYM 分开计算编码器、文本预计算、采样主干和 VAE。TEXT 在采样时同时计入主干和 VAE。
  关闭预计算时，采样阶段按完整 DiT 计算。安全余量只影响提示，实际峰值可查看 `DEBUG_LOG=1`。
- NONE 保持所有权重驻留，只省去重复计算。
- MODULE、SEQ 仍由 Accelerate 处理完整的 DiT，自动使用逐步融合并归档为 `false`。

交互模式下使用 `native` 时切换 `precompute_text` 可复用同一条管线。ASYM、TEXT 在开关变化时重新读取
空闲显存。若权重放不下，本次任务在写入配置归档前停止，返回命令提示符。可切回原配置，
也可释放显存后重试。直接使用 Python 接口时，初始化请传入
`fp8_gemm=cfg.fp8_gemm, precompute_text=cfg.precompute_text, k2t=cfg.k2t`。

对照时使用同一套 v2 权重、分辨率、seed、步数、LoRA 和 GEMM 设置。
先用 `--compile none` 比较输出，再用 `--compile default` 分别预热，两次都记录
文本预计算用时、每张潜变量就绪耗时和整轮用时。编译器可能改变舍入顺序。

### 从仓库加载

在仓库根目录使用 Python 加载混合精度成品时，可以直接调用以下函数。在 `src/` 中可从 `k2t_weights` 导入同名函数。

```python
from models.k2t_local import load_scaled_pipeline

pipe = load_scaled_pipeline("~/ai/k2t-scaled-v2")
```

本地入口从仓库导入 `K2TScaledTransformer`，检查配置、权重和缩放因子，直接把实例传给 `Krea2Pipeline.from_pretrained(..., transformer=dit)`。Diffusers 加载另外四个组件。整个过程不执行模型目录的 Python 文件，也不修改磁盘上的索引。

`build` 和 `check` 使用同一条本地加载路径。它们还会核对随目录分发的组件源码，以便发现文件缺失或版本差异。可以在禁用动态代码的环境中检查已有成品。

```bash
DIFFUSERS_DISABLE_REMOTE_CODE=1 python -m models k2t check
```

### 脱离仓库独立加载

保留完整目录和其中的 `transformer/models.k2t_scaled.py`。文件名中的点号是模块名的一部分。独立加载会执行该组件，只对自己制作或已审阅的目录启用 `trust_remote_code`。

```python
from pathlib import Path

import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    str(Path.home() / "ai/k2t-scaled-v2"),
    dtype=torch.bfloat16,
    use_safetensors=True,
    local_files_only=True,
    trust_remote_code=True,
)
```

保留 CPU 初始加载和按阶段迁移的方式，迁移时只指定设备。完整目录直接复制即可，自定义组件不支持再次调用 `save_pretrained()`。随目录打包的源码必须独立于仓库内的其他模块。不同版本共用固定模块名，若要同时独立加载不同版本的组件，可为各进程分别设置 `HF_MODULES_CACHE`。

## 离线测试

缩小模型的测试使用本地随机权重，按 Diffusers 0.43.0 和 Transformers 5.24.1 验证。

```bash
python -m unittest discover -s tests -v
```
