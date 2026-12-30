"""用 CPU 张量执行调度逻辑，模拟设备迁移和显存检查。"""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tests.engine import ModelType, PipelineConfig, load_config, pipeline


def _on_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
    """测试期间仅模拟设备拷贝，使用真实的张量拼接、反归一化和 PNG 保存。"""
    return tensor.clone()


class ConfigCase(unittest.TestCase):
    """每个用例使用独立输出目录和可回读的本地模型标识。"""

    def setUp(self) -> None:
        self.cfg = PipelineConfig(
            model_id="local",
            outdir=Path(self.enterContext(TemporaryDirectory())),
            prompts={"a": "one", "b": "two"},
            count=2,
            seeds=[73, 42],
        )

    def k2t_config(self) -> PipelineConfig:
        return replace(self.cfg, model_type=ModelType.K2T, prefix="k2t")

    def read_archive(self, cfg: PipelineConfig) -> PipelineConfig:
        """通过 CLI 使用的文件入口回读，确保归档可复跑。"""
        path = cfg.outdir / f"{cfg.prefix}.toml"
        saved, ok = load_config(str(path))
        self.assertTrue(ok, path)
        self.assertEqual((saved.model_type, saved.model_id), (cfg.model_type, cfg.model_id))
        return saved


class PipelineCase(ConfigCase):
    """限制设备模拟的作用范围，配置解析和会话测试不修改张量行为。"""

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.object(pipeline, "vacuum_memory"))
        self.enterContext(patch.object(pipeline, "check_vram", return_value=None))
        self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.enterContext(patch.object(torch.Tensor, "to", new=_on_cpu))
