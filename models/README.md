# 离线模型制作

在 T2IEngine 根目录执行 `python -m models`。工具使用 CPU 和本地 Diffusers 目录，不调用 `src/main.py`，不需要设置 `PYTHONPATH`。生成的权重放在仓库外。

| 子命令 | 默认输入 `--model` | 默认输出 `--out` |
| --- | --- | --- |
| `zit` | `~/ai/zit-model` | `~/ai/zit-bf16` |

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

## 离线测试

缩小模型的测试使用本地随机权重，按 Diffusers 0.43.0 和 Transformers 5.24.1 验证。

```bash
python -m unittest discover -s tests -v
```
