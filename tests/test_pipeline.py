"""无需显卡或下载权重，验证调度顺序、采样参数和管线生命周期。"""

import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch
from PIL import Image

from tests.engine import (
    BasePipeline,
    CompileMode,
    K2TPipeline,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    RuntimeOptions,
    VaeDecodeOptions,
    ZitPipeline,
    pipeline,
)
from tests.pipeline_case import PipelineCase


class PipelineTests(PipelineCase):
    def model(self, strategy: OffloadStrategy) -> tuple[ZitPipeline, MagicMock]:
        engine = BasePipeline.create(ModelType.ZIT)
        assert isinstance(engine, ZitPipeline)
        pipe = MagicMock()
        pipe.vae_scale_factor, pipe.vae.tile_latent_min_size = 8, 64
        pipe._encode_prompt.return_value = [torch.zeros(1)]
        pipe.transformer.dtype = pipe.vae.dtype = torch.bfloat16
        pipe.vae.config.scaling_factor = 2.0
        pipe.vae.config.shift_factor = 1.0
        pipe.vae.decode.side_effect = lambda z, **kw: (z,)
        pipe.image_processor.postprocess.side_effect = lambda z, **kw: [
            Image.new("L", (1, 1), int(value.item())) for value in z
        ]

        def sample(
            *, output_type: str, generator: torch.Generator | None, **kw: object
        ) -> SimpleNamespace:
            seed = 0 if generator is None else generator.initial_seed()
            if output_type == "latent":
                return SimpleNamespace(images=torch.full((1, 1, 1, 1), float(seed)))
            return SimpleNamespace(images=[Image.new("L", (1, 1), seed)])

        pipe.side_effect = sample
        with patch.object(engine, "_load_pipeline", return_value=pipe):
            engine.init_pipeline("local", strategy, CompileMode.NONE)
        self.addCleanup(engine.close)
        return engine, pipe

    def test_sampling_and_archive(self) -> None:
        for strategy in OffloadStrategy:
            with self.subTest(strategy=strategy):
                engine, pipe = self.model(strategy)
                asym = strategy == OffloadStrategy.ASYM
                with (
                    patch.object(engine, "_prepare_rope_cache") as rope,
                    patch.object(engine, "_vae_batch_size", return_value=3) as budget,
                ):
                    engine.dispatch_pipeline(self.cfg, VaeDecodeOptions(parallel=True, tiling=True))
                self.assertEqual(pipe._encode_prompt.call_count, 2)
                self.assertEqual(rope.call_count, 2)
                pipe.vae.enable_tiling.assert_called_once()
                args = [item.kwargs for item in pipe.call_args_list]
                self.assertEqual([x["num_inference_steps"] for x in args], [1, 1, 8, 8, 8, 8])
                self.assertTrue(all(x["guidance_scale"] == 0.0 for x in args))
                self.assertEqual(
                    [x["output_type"] for x in args],
                    ["latent"] * 2 + ["latent" if asym else "pil"] * 4,
                )
                self.assertEqual(budget.call_count, int(asym))
                if asym:
                    self.assertEqual(
                        [c.args[0].shape[0] for c in pipe.vae.decode.call_args_list], [3, 1]
                    )
                for seed in self.cfg.seeds:
                    for key in self.cfg.prompts:
                        path = self.cfg.outdir / f"zit-{seed}-{key}.png"
                        with Image.open(path) as image:
                            self.assertEqual(
                                image.getpixel((0, 0)), int(seed / 2 + 1) if asym else seed
                            )
                        path.unlink()
                saved = self.read_archive(self.cfg)
                self.assertEqual(saved.runtime.offload, strategy)
                self.assertEqual(saved.runtime.mode, CompileMode.NONE)
                self.assertEqual(saved.runtime.vae, VaeDecodeOptions(parallel=asym, tiling=True))
                self.assertEqual(saved.seeds, self.cfg.seeds)
                self.assertEqual(saved.steps, 8)
                engine.close()
                engine.close()
                self.assertEqual(
                    pipe.remove_all_hooks.call_count,
                    int(strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ)),
                )
                with self.assertRaises(RuntimeError):
                    _ = engine.pipe

    def test_k2t_sampling(self) -> None:
        self.cfg = self.k2t_config()
        self.cfg.width, self.cfg.height = 95, 63
        self.cfg.steps = 6
        self.cfg.prompts = {"a": "one"}
        mask = torch.tensor([[True, False, False, True]])
        embeds = torch.randn(1, 4, 12, 16, dtype=torch.bfloat16)
        for strategy in OffloadStrategy:
            with self.subTest(strategy=strategy):
                managed = strategy in (OffloadStrategy.SEQ, OffloadStrategy.MODULE)
                self.cfg.precompute_text = managed
                engine = BasePipeline.create(ModelType.K2T)
                assert isinstance(engine, K2TPipeline)
                pipe = MagicMock()
                pipe._execution_device = torch.device("cpu")
                pipe.encode_prompt.return_value = embeds, mask
                pipe.vae_scale_factor, pipe.patch_size = 8, 2
                pipe.vae.dtype = torch.bfloat16
                z = torch.ones(1, 24, 64)
                image = Image.new("RGB", (96, 64))
                asym = strategy == OffloadStrategy.ASYM
                pipe.side_effect = [
                    SimpleNamespace(images=z),
                    SimpleNamespace(images=z if asym else [image]),
                    SimpleNamespace(images=z if asym else [image]),
                ]
                pipe.image_processor.postprocess.return_value = [image, image.copy()]
                with (
                    patch("k2t.load_k2t_pipeline", return_value=pipe),
                    patch.object(
                        torch.cuda, "mem_get_info", return_value=(15 << 30, 16 << 30)
                    ) as mem,
                    patch.object(engine, "_decode_latents", side_effect=lambda x, cfg: x) as decode,
                ):
                    engine.init_pipeline("local", strategy, CompileMode.NONE)
                    engine.dispatch_pipeline(self.cfg, VaeDecodeOptions(tiling=True))
                    engine.close()
                archived = self.read_archive(self.cfg)
                self.assertFalse(archived.precompute_text)
                self.assertEqual(archived.runtime.offload, strategy)
                self.assertEqual(archived.runtime.mode, CompileMode.NONE)
                self.assertEqual(archived.runtime.vae, VaeDecodeOptions(parallel=asym, tiling=True))
                self.assertEqual((archived.seeds, archived.steps), (self.cfg.seeds, 6))
                self.assertEqual(self.cfg.precompute_text, managed)
                pipe.transformer.set_attention_backend.assert_called_once_with("native")
                pipe.vae.enable_tiling.assert_called_once()
                pipe.encode_prompt.assert_called_once_with(prompt="one")
                args = [c.kwargs for c in pipe.call_args_list]
                self.assertEqual([x["num_inference_steps"] for x in args], [1, 6, 6])
                self.assertEqual(
                    [x["output_type"] for x in args],
                    ["latent"] + ["latent" if asym else "pil"] * 2,
                )
                for params in args:
                    self.assertEqual(params["guidance_scale"], 0.0)
                    self.assertEqual(params["prompt_embeds_mask"].dtype, torch.bool)
                    self.assertTrue(torch.equal(params["prompt_embeds_mask"], mask))
                    self.assertTrue(torch.equal(params["prompt_embeds"], embeds))
                sizes = [c.args[0].shape[0] for c in decode.call_args_list]
                self.assertEqual(sizes, [2] if asym else [])
                self.assertEqual(mem.call_count, int(asym))

    def test_interrupt_during_manual_offload(self) -> None:
        for strategy in (OffloadStrategy.TEXT, OffloadStrategy.ASYM):
            with self.subTest(strategy=strategy):
                engine, pipe = self.model(strategy)
                pipe._encode_prompt.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    engine.dispatch_pipeline(self.cfg)
                self.assertEqual(pipe.text_encoder.to.call_args_list, [call("cuda"), call("cpu")])
                pipe._encode_prompt.side_effect = None
                pipe.side_effect = KeyboardInterrupt
                with self.assertRaises(KeyboardInterrupt):
                    engine.dispatch_pipeline(self.cfg)
                self.assertEqual(pipe.transformer.to.call_args_list, [call("cuda"), call("cpu")])
                if strategy == OffloadStrategy.TEXT:
                    self.assertEqual(pipe.vae.to.call_args_list, [call("cuda"), call("cpu")])
                else:
                    pipe.vae.to.assert_not_called()

    def test_partial_archive_and_custom_steps(self) -> None:
        engine, pipe = self.model(OffloadStrategy.TEXT)
        self.cfg.steps = 4
        self.cfg.seeds = []
        # 两次预热，第一张成功，第二张中断。归档应回填实际使用的时间戳种子。
        result = SimpleNamespace(images=[Image.new("L", (1, 1))])
        pipe.side_effect = [result, result, result, KeyboardInterrupt]
        with (
            patch.object(engine, "_prepare_rope_cache"),
            patch.object(pipeline, "time", SimpleNamespace(time=lambda: 0.073)),
            self.assertRaises(KeyboardInterrupt),
        ):
            engine.dispatch_pipeline(self.cfg)
        steps = [c.kwargs["num_inference_steps"] for c in pipe.call_args_list]
        self.assertEqual(steps, [1, 1, 4, 4])
        self.assertTrue((self.cfg.outdir / "zit-73-a.png").is_file())
        self.assertFalse((self.cfg.outdir / "zit-73-b.png").exists())
        saved = self.read_archive(self.cfg)
        self.assertEqual(saved.seeds, [73])
        self.assertEqual(saved.steps, 4)

    def test_asym_decode_failure_unloads_vae(self) -> None:
        engine, pipe = self.model(OffloadStrategy.ASYM)
        pipe.vae.decode.side_effect = RuntimeError("decode failed")
        with (
            patch.object(engine, "_prepare_rope_cache"),
            self.assertRaisesRegex(RuntimeError, "decode failed"),
        ):
            engine.dispatch_pipeline(self.cfg, VaeDecodeOptions(parallel=False))
        for module in (pipe.text_encoder, pipe.transformer, pipe.vae):
            self.assertEqual(module.to.call_args_list, [call("cuda"), call("cpu")])
        self.assertFalse(self.cfg._executed_seeds)

    def test_zit_vae_estimate(self) -> None:
        engine, _ = self.model(OffloadStrategy.ASYM)
        estimate = engine._vae_estimate(self.cfg)
        self.assertEqual((estimate.whole, estimate.tiled), (4356 << 20, 1089 << 20))
        self.cfg.width, self.cfg.height = 256, 1024
        estimate = engine._vae_estimate(self.cfg)
        self.assertEqual(estimate.tiled, 2178 * 256 * 512 * 2)
        sample = torch.empty(1, 16, 128, 32)
        self.assertEqual(engine._vae_estimate(self.cfg, sample), estimate)
        # 选批以实际 latent 为准，并在 VAE 就位后读取空闲量。
        self.cfg.width = 1024
        with (
            patch("utils.vram_reserve_bytes", return_value=0),
            patch.object(torch.cuda, "mem_get_info", return_value=(estimate.tiled * 3, 16 << 30)),
        ):
            self.assertEqual(engine._vae_batch_size(8, sample, self.cfg, True), 3)

    def test_early_and_interrupted_archive(self) -> None:
        engine = ZitPipeline()
        self.addCleanup(engine.close)
        path = self.cfg.outdir / "zit.toml"
        self.cfg.runtime = RuntimeOptions(vae=VaeDecodeOptions(tiling=True))
        expected = {
            "offload": "text", "compile": {"mode": "default", "scope": "full"},
            "vae": {"parallel": False, "tiling": True},
        }

        def interrupt(job: PipelineConfig, options: VaeDecodeOptions) -> None:
            self.assertEqual(options, VaeDecodeOptions(False, True))
            self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8"))["runtime"], expected)
            job.format_filename(73, "a")
            raise KeyboardInterrupt

        with (
            patch.object(engine, "_load_pipeline") as load,
            patch.object(engine, "_run", interrupt),
        ):
            engine.init_pipeline("~/model", OffloadStrategy.TEXT, CompileMode.DEFAULT)
            load.assert_called_once_with(str(Path.home() / "model"))
            with self.assertRaises(KeyboardInterrupt):
                engine.dispatch_pipeline(self.cfg)
        saved = self.read_archive(self.cfg)
        self.assertEqual(saved.runtime.to_dict(), expected)
        self.assertEqual(saved.seeds, [73])
        self.assertEqual(self.cfg.runtime.offload, OffloadStrategy.ASYM)
        self.assertTrue(self.cfg.runtime.vae.parallel)
