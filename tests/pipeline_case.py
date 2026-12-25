"""用 CPU 张量执行调度逻辑，模拟设备迁移和显存检查。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from tests.engine import PipelineConfig, pipeline


def _on_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
    """测试期间仅模拟设备拷贝，使用真实的张量拼接、反归一化和 PNG 保存。"""
    return tensor.clone()


class PipelineCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = PipelineConfig(
            outdir=Path(tmp.name),
            prompts={"a": "one", "b": "two"},
            count=2,
            seeds=[73, 42],
        )
        self.enterContext(patch.object(pipeline, "vacuum_memory"))
        self.enterContext(patch.object(pipeline, "check_vram", return_value=None))
        self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.enterContext(patch.object(torch.Tensor, "to", new=_on_cpu))
