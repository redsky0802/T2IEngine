"""用本地微型模型对照 Krea2Pipeline 直出和 ASYM 解码。"""

import gc
import json
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

import torch
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.pipelines.krea2.pipeline_output import Krea2PipelineOutput
from PIL import Image

from models import pack_k2t
from models.k2t_scaled import FP8, K2TScaledTransformer
from tests.engine import (
    CompileMode,
    K2TPipeline,
    OffloadStrategy,
    PipelineConfig,
)
from tests.tiny_models import disable_progress, tiny_k2t


class K2TTests(unittest.TestCase):
    @torch.inference_mode()
    def test_vae_batch_across_tile_boundary(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(17)
        root = Path(tmp.name) / "model"
        tiny_k2t(root)
        engine = K2TPipeline()
        with patch("pipeline.check_vram"):
            engine.init_pipeline(str(root), OffloadStrategy.ASYM, CompileMode.NONE)
        self.enterContext(patch("pipeline.vacuum_memory"))
        self.addCleanup(engine.close)
        vae = engine.pipe.vae
        self.assertFalse(vae.use_slicing)
        self.assertFalse(vae.use_tiling)
        self.assertEqual((vae.tile_sample_min_height, vae.tile_sample_min_width), (512, 512))
        self.assertEqual((vae.tile_sample_stride_height, vae.tile_sample_stride_width), (384, 384))
        cfg = PipelineConfig(width=527, height=63)
        z = torch.randn(2, 33 * 4, 64, dtype=vae.dtype)
        for tiled in (True, False):
            with self.subTest(tiled=tiled):
                if tiled:
                    vae.enable_tiling()
                else:
                    vae.disable_tiling()
                batch = engine._decode_latents(z, cfg)
                singles = torch.cat([
                    engine._decode_latents(z[i : i + 1], cfg) for i in range(z.shape[0])
                ])
                self.assertEqual(batch.shape, (2, 3, 64, 528))
                self.assertLess((batch - singles).abs().float().mean().item(), 0.01)

    def test_close_releases_compiled_scaled_blocks(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, out = Path(tmp.name) / "a", Path(tmp.name) / "b"
        tiny_k2t(root)
        pack_k2t.pack(root, out, None, write=True, stats=False)
        engine = K2TPipeline()
        with patch("pipeline.check_vram"), patch.object(K2TScaledTransformer, "compile"):
            engine.init_pipeline(str(out), OffloadStrategy.ASYM, CompileMode.DEFAULT)

        # 模拟 FX 元数据持有各层的类。调制表应为普通参数，类不能持有模块。
        dit = engine.pipe.transformer
        blocks = [*dit.transformer_blocks, dit.final_layer]
        for block in blocks:
            self.assertIsInstance(block.scale_shift_table, torch.nn.Parameter)
            self.assertEqual(block.scale_shift_table.dtype, torch.bfloat16)
        classes = [type(block) for block in blocks]
        refs = [weakref.ref(block) for block in blocks]
        weights = [weakref.ref(p) for block in blocks for p in block.parameters()]
        self.assertTrue(any(p.dtype == FP8 for p in dit.parameters()))
        del dit, blocks, block

        engine.close()
        engine.close()
        gc.collect()
        for cls, ref in zip(classes, refs, strict=True):
            self.assertIsNone(ref(), cls.__name__)
        self.assertTrue(all(ref() is None for ref in weights))

    @torch.no_grad()
    def test_native_and_scaled(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.default_generator.manual_seed(17)
        root, out = Path(tmp.name) / "a", Path(tmp.name) / "b"
        tiny_k2t(root)
        path = root / "model_index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        # 微型 Qwen 只有一层。原版索引缺省蒸馏标志时仍使用 Turbo 调度。
        index["text_encoder_select_layers"] = [1] * 12
        del index["is_distilled"]
        path.write_text(json.dumps(index), encoding="utf-8")
        pack_k2t.pack(root, out, None, write=True, stats=False)
        self.enterContext(patch("pipeline.check_vram"))
        self.enterContext(patch("pipeline.vacuum_memory"))
        for folder, cls in ((root, Krea2Transformer2DModel), (out, K2TScaledTransformer)):
            with self.subTest(folder=folder):
                cfg = PipelineConfig.from_toml_dict(
                    {
                        "model": {"model_type": "k2t", "model_id": str(folder)},
                        "generation": {"width": 95, "height": 63},
                    }
                )
                self.assertEqual((cfg.steps, cfg.prefix), (8, "k2t"))
                engine = K2TPipeline()
                engine.init_pipeline(cfg.model_id, OffloadStrategy.ASYM, CompileMode.NONE)
                pipe = engine.pipe
                disable_progress(pipe)
                self.assertIs(type(pipe.transformer), cls)
                self.assertTrue(pipe.config["is_distilled"])
                text = "a" * 40
                prompt = engine._encode_prompt(text)
                self.assertEqual(prompt[1].dtype, torch.bool)
                self.assertTrue((~prompt[1][:, :-1] & prompt[1][:, 1:]).any())

                expected = cast(
                    Krea2PipelineOutput,
                    pipe(
                        prompt=text,
                        width=cfg.width,
                        height=cfg.height,
                        num_inference_steps=8,
                        guidance_scale=0.0,
                        generator=torch.Generator().manual_seed(42),
                    ),
                )
                image = cast(Image.Image, expected.images[0])
                z = engine._sample(cfg, prompt, torch.Generator().manual_seed(42), latent=True)
                assert isinstance(z, torch.Tensor)
                self.assertEqual(z.shape, (1, 24, 64))
                pixels = engine._decode_latents(z, cfg)
                self.assertEqual(pixels.shape, (1, 3, 64, 96))
                images = cast(list[Image.Image], pipe.image_processor.postprocess(pixels))
                self.assertEqual(images[0].tobytes(), image.tobytes())
                if folder == out:
                    self.assertEqual(sum(p.dtype == FP8 for p in pipe.transformer.parameters()), 8)
                engine.close()
