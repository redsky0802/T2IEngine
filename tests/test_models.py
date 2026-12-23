"""离线验证 Z-Image-Turbo 目录的制作、回读和输出保护。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from safetensors.torch import load_file
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from models import pack_zit
from models.common import staging


def tokenizer() -> AutoTokenizer:
    # Pipeline 的形参标注为 AutoTokenizer，其工厂实际返回具体 tokenizer。
    return cast(AutoTokenizer, Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}, merges=[]))


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        self.out = Path(tmp.name) / "result"

    def test_zit_bf16_on_disk(self) -> None:
        pipe = ZImagePipeline(
            scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
            tokenizer=tokenizer(),
            text_encoder=Qwen3Model(
                Qwen3Config(
                    vocab_size=8,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    pad_token_id=0,
                )
            ),
            vae=AutoencoderKL(
                block_out_channels=(8,), latent_channels=4, norm_num_groups=4, shift_factor=0.0
            ),
            transformer=ZImageTransformer2DModel(
                in_channels=4,
                dim=16,
                n_layers=1,
                n_refiner_layers=1,
                n_heads=2,
                n_kv_heads=2,
                cap_feat_dim=16,
                axes_dims=[2, 2, 4],
                axes_lens=[128, 64, 64],
            ),
        )
        pipe.save_pretrained(str(self.root), safe_serialization=True, max_shard_size="1MB")
        pack_zit.pack(self.root, self.out, write=False)
        self.assertFalse(self.out.exists())
        pack_zit.pack(self.root, self.out, write=True)
        for name in ("transformer", "vae", "text_encoder"):
            ref = getattr(pipe, name).state_dict()
            got = load_file(next((self.out / name).glob("*.safetensors")))
            self.assertEqual(got.keys(), ref.keys())
            for key, t in got.items():
                self.assertEqual(t.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(t, ref[key].bfloat16()))

    def test_staging(self) -> None:
        self.root.mkdir()
        with self.assertRaises(ValueError), staging(self.root, self.root / "nested", 0):
            self.fail("不应写入原版目录")
        with (
            self.assertRaisesRegex(RuntimeError, "回读失败"),
            staging(self.root, self.out, 0) as dest,
        ):
            (dest / "partial").touch()
            raise RuntimeError("回读失败")
        self.assertFalse(self.out.exists())
        self.assertFalse(dest.exists())
        self.out.mkdir()
        with self.assertRaises(FileExistsError), staging(self.root, self.out, 0):
            self.fail("不应覆盖目标目录")
