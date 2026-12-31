"""离线验证两类 Diffusers 目录的制作、回读和输出保护。"""

import json
import unittest
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.utils.constants import DIFFUSERS_DISABLE_REMOTE_CODE
from safetensors.torch import load_file, save_file
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

from models import pack_k2t, pack_zit
from models.common import staging
from models.k2t_local import load_k2t_pipeline, load_scaled_pipeline
from models.k2t_scaled import FORMAT, FP8, PROJECTOR, STEM, K2TScaledTransformer, layout
from tests.tiny_models import tiny_k2t, tokenizer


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

    def test_k2t_directory(self) -> None:
        tiny_k2t(self.root)
        pack_k2t.pack(self.root, self.out, None, write=False, stats=False)
        self.assertFalse(self.out.exists())
        pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
        folder = self.out / "transformer"
        dit = K2TScaledTransformer.from_pretrained(folder)
        self.assertEqual(sum(t.dtype == FP8 for t in dit.parameters()), 8)
        self.assertEqual(dit.get_parameter(PROJECTOR).dtype, torch.bfloat16)
        self.assertEqual(
            dit.get_parameter("transformer_blocks.0.norm1.weight").dtype, torch.float32
        )
        self.assertEqual(
            dit.get_parameter("transformer_blocks.0.attn.norm_q.weight").dtype, torch.float32
        )
        self.assertEqual(sum(k.endswith(".weight_scale") for k, _ in dit.named_buffers()), 8)
        with self.assertRaises(ValueError):
            dit.bfloat16()
        repacked = self.out.with_name("repacked")
        pack_k2t.pack(self.root, repacked, folder / STEM, write=True, stats=False)
        self.assertEqual(
            (repacked / "transformer" / STEM).read_bytes(), (folder / STEM).read_bytes()
        )
        self.root.rename(self.root.with_name("moved"))
        pack_k2t.check(self.out)
        # check 仍验证独立分发所需的代码，校验失败时不加载权重。
        next(folder.glob("*.py")).write_text("# changed\n", encoding="utf-8")
        with patch.object(pack_k2t, "load_scaled_pipeline") as loader:
            with self.assertRaises(ValueError):
                pack_k2t.check(self.out)
            loader.assert_not_called()

    def test_k2t_upgrade_v1(self) -> None:
        dit = tiny_k2t(self.root)
        types = layout(dit)
        old = self.root.parent / "v1.safetensors"
        reference = self.root.parent / "v2.safetensors"
        pack_k2t.convert(pack_k2t.inspect_source(self.root, dit), types, reference, False)
        state = load_file(reference)
        changed = [
            PROJECTOR,
            "transformer_blocks.0.scale_shift_table",
            "final_layer.scale_shift_table",
        ]
        for key in changed:
            state[key] = torch.randn_like(state[key], dtype=torch.float32)
        save_file(state, old, metadata={"recipe": pack_k2t.V1})
        original = old.read_bytes()
        pack_k2t.pack(self.root, self.out, old, write=False, stats=False)
        self.assertFalse(self.out.exists())
        pack_k2t.pack(self.root, self.out, old, write=True, stats=False)
        self.assertEqual(old.read_bytes(), original)
        folder = self.out / "transformer"
        upgraded = load_file(folder / STEM)
        self.assertEqual(upgraded.keys(), state.keys())
        for key, t in state.items():
            expected = t.bfloat16() if key in changed else t
            self.assertEqual(upgraded[key].dtype, expected.dtype, key)
            self.assertTrue(
                torch.equal(
                    upgraded[key].reshape(-1).view(torch.uint8),
                    expected.reshape(-1).view(torch.uint8),
                ),
                key,
            )
        config = json.loads((folder / "config.json").read_text())
        self.assertEqual(config["_k2t_recipe"], FORMAT)
        config["_k2t_recipe"] = pack_k2t.V1
        (folder / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "v2"):
            load_scaled_pipeline(self.out)
        state[PROJECTOR] = state[PROJECTOR].bfloat16()
        save_file(state, old, metadata={"recipe": pack_k2t.V1})
        with self.assertRaisesRegex(ValueError, PROJECTOR):
            pack_k2t.pack(self.root, self.out.with_name("bad"), old, write=True, stats=False)

    def test_k2t_model_index(self) -> None:
        tiny_k2t(self.root)
        path = self.root / "model_index.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        original["_name_or_path"] = "private-source"
        original["unused"] = ["external", "IgnoreMe"]
        original["text_encoder_select_layers"] = list(range(1, 36, 3))
        path.write_text(json.dumps(original), encoding="utf-8")
        pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)
        index = json.loads((self.out / "model_index.json").read_text(encoding="utf-8"))
        self.assertEqual(
            index,
            {
                "_class_name": "Krea2Pipeline",
                "is_distilled": True,
                "patch_size": 2,
                "text_encoder_select_layers": original["text_encoder_select_layers"],
                "scheduler": original["scheduler"],
                "tokenizer": original["tokenizer"],
                "text_encoder": original["text_encoder"],
                "vae": original["vae"],
                "transformer": ["models.k2t_scaled", "K2TScaledTransformer"],
            },
        )
        self.assertTrue((self.out / "transformer/models.k2t_scaled.py").is_file())
        pipe = load_scaled_pipeline(self.out)
        self.assertEqual(
            pipe.text_encoder_select_layers, tuple(original["text_encoder_select_layers"])
        )

    def test_k2t_reject_wrong_index(self) -> None:
        tiny_k2t(self.root)
        with self.assertRaises(ValueError):
            load_scaled_pipeline(self.root)
        pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
        path = self.out / "model_index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        for key, value in (
            ("transformer", ["other", "K2TScaledTransformer"]),
            ("transformer", ["models.k2t_scaled", "OtherTransformer"]),
            ("transformer", ["diffusers", "Krea2Transformer2DModel"]),
            ("is_distilled", False),
            ("patch_size", 4),
        ):
            with self.subTest(key=key, value=value):
                path.write_text(json.dumps({**index, key: value}), encoding="utf-8")
                with (
                    patch.object(K2TScaledTransformer, "from_pretrained") as load_dit,
                    patch.object(Krea2Pipeline, "from_pretrained") as load_pipe,
                ):
                    for loader in (load_scaled_pipeline, load_k2t_pipeline):
                        with self.assertRaises(ValueError):
                            loader(self.out)
                    load_dit.assert_not_called()
                    load_pipe.assert_not_called()

    def test_k2t_reject_invalid_transformer_config(self) -> None:
        tiny_k2t(self.root)
        path = self.root / "transformer/config.json"
        for raw in ("null", "[]", '"Krea2Transformer2DModel"', '{"_class_name": 1}'):
            with self.subTest(raw=raw):
                path.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "原版 Diffusers 目录"):
                    load_k2t_pipeline(self.root)
                with self.assertRaisesRegex(ValueError, "原版 Diffusers 目录"):
                    pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
                self.assertFalse(self.out.exists())

    def test_k2t_repository_loader(self) -> None:
        tiny_k2t(self.root)
        with patch(
            "diffusers.pipelines.pipeline_loading_utils.get_class_from_dynamic_module",
            side_effect=AssertionError("不应尝试动态加载"),
        ):
            pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
            source = next((self.out / "transformer").glob("*.py"))
            source.write_text("raise AssertionError('不应执行目录代码')", encoding="utf-8")
            index = self.out / "model_index.json"
            before = index.read_bytes()
            with patch.object(
                Krea2Pipeline, "from_pretrained", wraps=Krea2Pipeline.from_pretrained
            ) as load:
                pipe = load_scaled_pipeline(self.out)
            self.assertIs(load.call_args.kwargs["transformer"], pipe.transformer)
            self.assertIs(load.call_args.kwargs["trust_remote_code"], False)
            self.assertIs(type(pipe.transformer), K2TScaledTransformer)
            self.assertIs(pipe.components["transformer"], pipe.transformer)
            self.assertEqual(pipe.config["transformer"][0], "models.k2t_scaled")
            self.assertEqual(index.read_bytes(), before)
            self.assertTrue(pipe.config["is_distilled"])
            self.assertEqual(sum(t.dtype == FP8 for t in pipe.transformer.parameters()), 8)

    @unittest.skipIf(DIFFUSERS_DISABLE_REMOTE_CODE, "已禁用独立目录的动态代码")
    def test_k2t_standalone(self) -> None:
        tiny_k2t(self.root)
        pack_k2t.pack(self.root, self.out, None, write=True, stats=False)
        local = load_scaled_pipeline(self.out)
        # 只给本测试在临时目录内生成的独立模型授权。
        load: Callable[..., object] = DiffusionPipeline.from_pretrained
        portable = load(
            str(self.out),
            dtype=torch.bfloat16,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=True,
        )
        if not isinstance(portable, Krea2Pipeline):
            self.fail("独立加载没有返回 Krea2Pipeline")
        self.assertIsNot(type(portable.transformer), type(local.transformer))
        self.assertTrue(portable.config["is_distilled"])
        self.assertEqual(portable.text_encoder_select_layers, local.text_encoder_select_layers)
        self.assertEqual(portable.patch_size, local.patch_size)
        args = (
            torch.ones(1, 4, 64, dtype=torch.bfloat16),
            torch.ones(1, 2, 12, 16, dtype=torch.bfloat16),
            torch.tensor([0.5]),
            torch.zeros(6, 3),
        )
        with torch.inference_mode():
            a = local.transformer(*args, return_dict=False)[0]
            b = portable.transformer(*args, return_dict=False)[0]
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.equal(a, b))

    def test_scaled_fp8(self) -> None:
        # 直接转 FP8 时 2**-12 会归零。该矩阵的峰值为 1，缩放后可精确还原。
        x = torch.tensor([[1.0, 2.0**-12], [-0.5, 0.0]], dtype=torch.bfloat16)
        q, scale = pack_k2t.quantize(x, "weight")
        self.assertEqual(q.dtype, FP8)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale.item(), 2.0**-8)
        self.assertTrue(torch.equal(q.bfloat16() * scale.bfloat16(), x))
        with self.assertRaises(ValueError):
            pack_k2t.quantize(torch.tensor([float("nan")]), "weight")

    def test_k2t_bad_scale(self) -> None:
        dit = tiny_k2t(self.root)
        valid = self.root.parent / "valid.safetensors"
        invalid = self.root.parent / "invalid.safetensors"
        pack_k2t.convert(pack_k2t.inspect_source(self.root, dit), layout(dit), valid, False)
        state = load_file(valid)
        key = "transformer_blocks.0.attn.to_q.weight_scale"
        for value in (torch.tensor(0.0), torch.tensor([1.0]), torch.tensor(1.25), None):
            with self.subTest(value=value):
                if value is None:
                    del state[key]
                else:
                    state[key] = value
                save_file(state, invalid, metadata={"recipe": FORMAT})
                with self.assertRaisesRegex(ValueError, "scale"):
                    pack_k2t.pack(self.root, self.out, invalid, write=True, stats=False)
                self.assertFalse(self.out.exists())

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
