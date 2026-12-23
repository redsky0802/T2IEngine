# 离线模型制作

在 T2IEngine 根目录执行 `python -m models`。工具使用 CPU 和本地 Diffusers 目录，不调用 `src/main.py`，不需要设置 `PYTHONPATH`。生成的权重放在仓库外。

| 子命令 | 默认输入 `--model` | 默认输出 `--out` |
| --- | --- | --- |
| `zit` | `~/ai/zit-model` | `~/ai/zit-bf16` |
| `k2t` | `~/ai/k2t-model` | `~/ai/k2t-scaled` |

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

输入使用官方 Turbo 的完整 Diffusers 目录。只量化主干 block 的线性权重，每个矩阵搭配一个 FP32 标量，取 2 的整数次幂。前向时逐层恢复为 BF16。调制表、归一化参数和 12 层文本特征的融合投影保留 FP32 存储。`--stats` 额外报告三个矩阵的归零率和相对 L2 误差。

打包器重新生成 `model_index.json`。它保留原版的 tokenizer、scheduler、文本编码器、VAE 声明和可选的 `text_encoder_select_layers`，设置 `is_distilled=true` 和 `patch_size=2`。Transformer 固定声明为 `["models.k2t_scaled", "K2TScaledTransformer"]`。

如果已经用早期的 `trans_k2t.py` 生成了 v1 单文件，下面的命令可复用 DiT。其他四个组件仍从官方原版复制。

```bash
python -m models k2t build --mixed ~/ai/k2t-mixed.safetensors
```

旧版成品若使用带哈希的组件名，需要重新打包后才能用新版引擎加载。下面的命令保留旧目录，逐字节复制已量化的 DiT，无需重新量化。请预留另一份成品的磁盘空间。

```bash
python -m models k2t build \
    --mixed ~/ai/k2t-scaled/transformer/diffusion_pytorch_model.safetensors \
    --out ~/ai/k2t-repacked
DIFFUSERS_DISABLE_REMOTE_CODE=1 python -m models k2t check --out ~/ai/k2t-repacked
```

### 在 T2IEngine 中加载

在仓库根目录运行 [k2t.toml](../k2t.toml) 示例。保持 `model_type = "k2t"`，只改 `model_id` 即可在 `~/ai/k2t-scaled` 和 `~/ai/k2t-model` 之间切换。引擎按本地索引和组件配置识别两种格式。

```bash
python src/main.py -c k2t.toml --offload asym --compile none
```

K2T 默认采样 8 步，关闭 CFG，使用保留布尔掩码的原生 SDPA。可选 `asym`（默认）、`text`、`module`、`seq` 和 `none`。显存预检只估算权重下限。若 ASYM 放不下 DiT，可手动指定 `--offload seq`。

ASYM 先缓存潜变量，卸载 DiT 后用 Qwen Image VAE 逐张解码。`--vae-parallel` 暂不改变 K2T 的解码批量。`--vae-tiling` 使用 VAE 自带的分片参数。

在仓库根目录使用 Python 加载混合精度成品时，可以直接调用以下函数。在 `src/` 中可从 `k2t_weights` 导入同名函数。

```python
from models.k2t_local import load_scaled_pipeline

pipe = load_scaled_pipeline("~/ai/k2t-scaled")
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
    str(Path.home() / "ai/k2t-scaled"),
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
