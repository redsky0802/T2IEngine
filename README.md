# T2IEngine

T2IEngine 支持 Z-Image-Turbo（ZIT）和 Krea-2-Turbo（K2T）。先准备
[运行环境](env/README.md) 和 [模型权重](models/README.md)，再从仓库根目录启动。

| 模型 | 样例 | 批处理命令 |
| --- | --- | --- |
| ZIT | [zit.toml](zit.toml) | `python3 -B src/main.py -c zit.toml` |
| K2T 原版或 scaled-v2 | [k2t.toml](k2t.toml) | `python3 -B src/main.py -c k2t.toml` |

先核对样例里的 `model_id`。K2T 样例启用 BF16 和 native 注意力，文件内附有
scaled-v2 的 BF16 a32 和 FP8 aw64 切换说明。

运行 `python3 -B src/main.py` 进入交互模式。启动时未选择模型，输入 TOML 路径即可运行。
输入 `r` 重新读取并运行上一次选择的文件，`q` 退出。

- [配置文件、命令行覆盖与归档](docs/configuration.md)
- [ROCm 环境与缓存管理](env/README.md)
- [模型准备与推理配置](models/README.md)
- [回归测试与实卡长测](tests/README.md)
