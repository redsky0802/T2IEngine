# 回归测试

在仓库根目录运行。普通单测只使用 CPU、小型本地模型和模拟设备，不下载权重。

```bash
python -B -m unittest discover -v
python -B -m unittest tests.test_k2t_vae -v
```

| 文件 | 覆盖范围 |
| --- | --- |
| `test_models.py`、`test_k2t.py`、`test_k2t_fp8.py` | 权重打包、回读、采样、FP8 和编译引用释放 |
| `test_lora.py`、`test_lora_models.py` | 配置、校验、会话复用、PEFT 和强度更新 |
| `test_pipeline.py`、`test_vram.py` | 卸载、编译、管线生命周期、归档和显存准入 |
| `test_k2t_vae.py` | 解码预算、缩批上限、异常传播和缓存清理 |
