"""K2T VAE 预算、尾批和失败重试，不分配 GPU 显存。"""

from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from tests.engine import (
    CompileMode,
    K2TPipeline,
    ModelType,
    OffloadStrategy,
    VaeDecodeOptions,
    pipeline,
)
from tests.pipeline_case import PipelineCase


class K2TVaeTests(PipelineCase):
    def k2t_model(self) -> tuple[K2TPipeline, MagicMock]:
        self.cfg.model_type, self.cfg.prefix = ModelType.K2T, "k2t"
        engine, pipe = K2TPipeline(), MagicMock()
        pipe.vae_scale_factor, pipe.patch_size = 8, 2
        pipe.vae.dtype = torch.bfloat16
        with patch("k2t.load_k2t_pipeline", return_value=pipe):
            engine.init_pipeline("local", OffloadStrategy.ASYM, CompileMode.NONE)
        self.addCleanup(engine.close)
        return engine, pipe

    def test_k2t_batch_budget(self) -> None:
        engine, _ = self.k2t_model()
        self.enterContext(patch.object(torch.version, "hip", None))
        self.enterContext(patch("utils.vram_reserve_bytes", return_value=1 << 30))
        mem = self.enterContext(patch.object(torch.cuda, "mem_get_info"))
        # 可用量已扣除余量。1023² 对齐至 1024²，分片时另计全图拼接。
        for h, w, tiled, usable_mib, expected in (
            (1023, 1023, False, 13200, 3),
            (1023, 1023, False, 13199, 2),
            (768, 1024, False, 13200, 4),
            (1024, 1024, False, -1, 1),
            (512, 512, True, 2200, 2),
            (256, 1024, True, 1112, 2),
            (1024, 1024, True, 2247, 1),
            (1024, 1024, True, 13200, 8),
        ):
            with self.subTest(h=h, w=w, tiled=tiled, usable_mib=usable_mib):
                self.cfg.height, self.cfg.width = h, w
                mem.return_value = ((1024 + usable_mib) << 20, 16 << 30)
                sample = torch.empty(1, ((h + 15) // 16) * ((w + 15) // 16), 64)
                self.assertEqual(engine._vae_batch_size(10, sample, self.cfg, tiled), expected)

    def test_k2t_rocm_batch_budget(self) -> None:
        engine, _ = self.k2t_model()
        self.enterContext(patch.object(torch.version, "hip", "7.17"))
        self.enterContext(patch("utils.vram_reserve_bytes", return_value=1 << 30))
        mem = self.enterContext(patch.object(torch.cuda, "mem_get_info"))
        for h, w, tiled, usable_mib, expected in (
            (768, 1024, False, 15 * 1024, 3),
            (1024, 1024, False, 15 * 1024, 2),
            (1024, 768, False, 12374, 2),
            (1024, 768, False, 12375, 3),
            (1024, 1024, True, 8992, 8),
            (512, 512, True, 2200, 1),  # 尺寸未超过阈值，仍是整图解码。
        ):
            with self.subTest(h=h, w=w, tiled=tiled, usable_mib=usable_mib):
                self.cfg.height, self.cfg.width = h, w
                mem.return_value = ((1024 + usable_mib) << 20, 16 << 30)
                sample = torch.empty(1, h * w // 256, 64)
                self.assertEqual(engine._vae_batch_size(10, sample, self.cfg, tiled), expected)

    def k2t_decoder(self) -> tuple[K2TPipeline, MagicMock]:
        engine, pipe = self.k2t_model()
        pipe.vae.config.z_dim = 1
        pipe.vae.config.latents_mean, pipe.vae.config.latents_std = [0.0], [1.0]
        pipe._unpack_latents.side_effect = lambda z, h, w: z.view(-1, 1, 1, 1, 1)
        pipe.image_processor.postprocess.side_effect = lambda z, **kw: [
            Image.new("L", (1, 1), int(v.item())) for v in z
        ]
        return engine, pipe

    def test_k2t_decode_oom(self) -> None:
        engine, pipe = self.k2t_decoder()
        seeds = [9, 8, 7, 6, 5, 4, 3]
        items = [(seed, "a", torch.tensor([float(seed)])) for seed in seeds]

        # 首批成功，尾批 3 张失败，从第 5 张开始按 2+1 重试。
        def decode(z: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor]:
            if len(z) == 3:
                raise torch.cuda.OutOfMemoryError
            return (z,)

        pipe.vae.decode.side_effect = decode
        with (
            patch.object(engine, "_vae_batch_size", return_value=4) as budget,
            patch.object(pipeline, "save_image_task", wraps=pipeline.save_image_task) as save,
            self.assertLogs("pipeline", "WARNING"),
        ):
            engine._decode_and_save(self.cfg, VaeDecodeOptions(), items)
        budget.assert_called_once()
        self.assertEqual([len(c.args[0]) for c in pipe.vae.decode.call_args_list], [4, 3, 2, 1])
        self.assertEqual(save.call_count, len(seeds))
        self.assertEqual(self.cfg._executed_seeds, seeds)
        for seed in seeds:
            with Image.open(self.cfg.outdir / f"k2t-{seed}-a.png") as image:
                self.assertEqual(image.getpixel((0, 0)), seed)
        pipe.vae.clear_cache.assert_called_once()
        pipe.vae.decode.side_effect = torch.cuda.OutOfMemoryError("single")
        with (
            patch.object(torch.cuda, "mem_get_info") as mem,
            self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "single"),
        ):
            engine._decode_and_save(self.cfg, VaeDecodeOptions(parallel=False), items)
        mem.assert_not_called()
        self.assertEqual(pipe.vae.clear_cache.call_count, 2)

    def test_k2t_miopen_retry(self) -> None:
        engine, pipe = self.k2t_decoder()
        items = [(n, "a", torch.tensor([float(n)])) for n in range(4)]
        self.enterContext(patch.object(torch.version, "hip", "7.17"))
        self.enterContext(patch.object(engine, "_vae_batch_size", return_value=4))
        for status, expected in (
            ("miopenStatusUnknownError", [4, 2, 2]),
            ("miopenStatusAllocFailed", [4, 3, 1]),
        ):
            with self.subTest(status=status):
                pipe.vae.reset_mock()

                def decode(
                    z: torch.Tensor, *, error: str = status, **kwargs: object
                ) -> tuple[torch.Tensor]:
                    if len(z) == 4:
                        raise RuntimeError(error)
                    return (z,)

                pipe.vae.decode.side_effect = decode
                with self.assertLogs("pipeline", "WARNING") as messages:
                    engine._decode_and_save(self.cfg, VaeDecodeOptions(), items)
                self.assertIn(status, messages.output[0])
                self.assertEqual([len(c.args[0]) for c in pipe.vae.decode.call_args_list], expected)
                pipe.vae.clear_cache.assert_called_once()

    def test_k2t_miopen_retry_limits(self) -> None:
        engine, pipe = self.k2t_decoder()
        items = [(n, "a", torch.tensor([float(n)])) for n in range(4)]
        self.enterContext(patch.object(engine, "_vae_batch_size", return_value=4))
        unknown = "miopenStatusUnknownError"
        for hip, count, status, attempts in (
            ("7.17", 4, unknown, 2),
            ("7.17", 1, unknown, 1),
            (None, 4, unknown, 1),
            ("7.17", 4, "miopenStatusInternalError", 1),
            ("7.17", 4, "HIP error: an illegal memory access was encountered", 1),
        ):
            with self.subTest(hip=hip, count=count, status=status):
                pipe.vae.reset_mock()
                pipe.vae.decode.side_effect = RuntimeError(status)
                with (
                    patch.object(torch.version, "hip", hip),
                    self.assertRaisesRegex(RuntimeError, status),
                ):
                    engine._decode_and_save(self.cfg, VaeDecodeOptions(), items[:count])
                self.assertEqual(pipe.vae.decode.call_count, attempts)
                self.assertEqual(pipe.vae.clear_cache.call_count, attempts)
                self.assertFalse(self.cfg._executed_seeds)
