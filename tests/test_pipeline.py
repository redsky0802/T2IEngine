"""无需显卡或下载权重，验证调度顺序、采样参数和管线生命周期。"""

import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import pipeline
    from base import BasePipeline
    from config import (
        CompileMode,
        ModelType,
        OffloadStrategy,
        PipelineConfig,
        VaeDecodeOptions,
    )
    from k2t import K2TPipeline
    from main import PipelineSession
    from zit import ZitPipeline
finally:
    sys.path.pop(0)


def _on_cpu(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
    """测试期间仅模拟设备拷贝，使用真实的张量拼接、反归一化和 PNG 保存。"""
    return tensor.clone()


class PipelineTests(unittest.TestCase):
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
        self.enterContext(patch.object(pipeline, "check_vram"))
        self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.enterContext(patch.object(torch.Tensor, "to", new=_on_cpu))

    def model(self, strategy: OffloadStrategy) -> tuple[ZitPipeline, MagicMock]:
        engine = BasePipeline.create(ModelType.ZIT)
        assert isinstance(engine, ZitPipeline)
        pipe = MagicMock()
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
                with (self.cfg.outdir / "zit.toml").open("rb") as file:
                    generation = tomllib.load(file)["generation"]
                self.assertEqual(generation["seeds"], self.cfg.seeds)
                self.assertEqual(generation["steps"], 8)
                engine.close()
                engine.close()
                self.assertEqual(
                    pipe.remove_all_hooks.call_count,
                    int(strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ)),
                )
                with self.assertRaises(RuntimeError):
                    _ = engine.pipe

    def test_k2t_sampling(self) -> None:
        self.cfg.model_type = ModelType.K2T
        self.cfg.width, self.cfg.height = 95, 63
        self.cfg.steps = 6
        self.cfg.prompts = {"a": "one"}
        mask = torch.tensor([[True, False, False, True]])
        embeds = torch.randn(1, 4, 12, 16, dtype=torch.bfloat16)
        for strategy in OffloadStrategy:
            with self.subTest(strategy=strategy):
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
        with (self.cfg.outdir / "zit.toml").open("rb") as file:
            generation = tomllib.load(file)["generation"]
        self.assertEqual(generation["seeds"], [73])
        self.assertEqual(generation["steps"], 4)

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

    def test_compile_in_place_after_device_setup(self) -> None:
        setup = {
            OffloadStrategy.NONE: call.to("cuda"),
            OffloadStrategy.MODULE: call.enable_model_cpu_offload(),
            OffloadStrategy.SEQ: call.enable_sequential_cpu_offload(),
            OffloadStrategy.TEXT: call.to("cpu"),
            OffloadStrategy.ASYM: call.to("cpu"),
        }
        compilation = {
            CompileMode.NONE: (),
            CompileMode.DEFAULT: (
                call.transformer.compile(mode="default", fullgraph=False, dynamic=True),
            ),
            CompileMode.EXTREME: (
                call.transformer.compile(mode="reduce-overhead", fullgraph=False),
            ),
        }
        for strategy in OffloadStrategy:
            for mode in CompileMode:
                with self.subTest(strategy=strategy, mode=mode):
                    engine, pipe = ZitPipeline(), MagicMock()
                    transformer = pipe.transformer
                    with (
                        patch.object(engine, "_load_pipeline", return_value=pipe),
                        patch.object(torch, "compile") as wrap,
                    ):
                        engine.init_pipeline("local", strategy, mode)
                    wrap.assert_not_called()
                    self.assertIs(pipe.transformer, transformer)
                    self.assertEqual(pipe.method_calls, [setup[strategy], *compilation[mode]])
                    engine.close()

    def test_compile_failure_removes_offload_hooks(self) -> None:
        for strategy in (OffloadStrategy.MODULE, OffloadStrategy.SEQ):
            with self.subTest(strategy=strategy):
                engine, pipe = ZitPipeline(), MagicMock()
                pipe.transformer.compile.side_effect = RuntimeError("compile failed")
                with (
                    patch.object(engine, "_load_pipeline", return_value=pipe),
                    self.assertRaisesRegex(RuntimeError, "compile failed"),
                ):
                    engine.init_pipeline("local", strategy, CompileMode.DEFAULT)
                engine.close()
                pipe.remove_all_hooks.assert_called_once_with()
                with self.assertRaises(RuntimeError):
                    _ = engine.pipe

    def test_preflight_before_compile_or_transfer(self) -> None:
        engine = ZitPipeline()
        pipe = MagicMock()
        with (
            patch.object(engine, "_load_pipeline", return_value=pipe),
            patch.object(pipeline, "check_vram", side_effect=MemoryError),
            patch.object(torch, "compile") as compile_model,
            self.assertRaises(MemoryError),
        ):
            engine.init_pipeline("local", OffloadStrategy.ASYM, CompileMode.DEFAULT)
        compile_model.assert_not_called()
        pipe.transformer.compile.assert_not_called()
        pipe.to.assert_not_called()
        with self.assertRaises(RuntimeError):
            _ = engine.pipe

    def test_session_reuse_change_and_failure(self) -> None:
        session = PipelineSession()
        first, failed, last = MagicMock(), MagicMock(), MagicMock()
        failed.init_pipeline.side_effect = MemoryError
        args = (OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
        with patch.object(BasePipeline, "create", side_effect=[first, failed, last]) as create:
            session.run(self.cfg, *args)
            self.cfg.width = 768
            session.run(self.cfg, *args)
            self.assertEqual(first.dispatch_pipeline.call_count, 2)
            first.close.assert_not_called()
            self.cfg.model_id = "other"
            with self.assertRaises(MemoryError):
                session.run(self.cfg, *args)
            first.close.assert_called_once()
            failed.close.assert_called_once()
            self.cfg.model_id = PipelineConfig().model_id
            session.run(self.cfg, *args)
            self.assertEqual(create.call_count, 3)
            last.dispatch_pipeline.assert_called_once()
            session.close()
            session.close()
            last.close.assert_called_once()

    def test_fp8_gemm_config_and_session(self) -> None:
        for model in ({"fp8_gemm": True}, {"model_type": "k2t", "fp8_gemm": "false"}):
            with self.assertRaisesRegex(ValueError, "fp8_gemm"):
                PipelineConfig.from_toml_dict({"model": model})
        cfg = PipelineConfig.from_toml_dict({"model": {"model_type": "k2t"}})
        self.assertFalse(cfg.fp8_gemm)
        cfg.outdir = self.cfg.outdir
        session = PipelineSession()
        self.addCleanup(session.close)
        first, second = MagicMock(), MagicMock()
        args = (OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
        with patch.object(BasePipeline, "create", side_effect=[first, second]):
            session.run(cfg, *args)
            cfg.fp8_gemm = True
            session.run(cfg, *args)
            session.run(cfg, *args)
        first.close.assert_called_once()
        self.assertTrue(second.init_pipeline.call_args.kwargs["fp8_gemm"])
        self.assertEqual(second.dispatch_pipeline.call_count, 2)
        path = cfg.dump_toml()
        assert path is not None
        saved = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(PipelineConfig.from_toml_dict(saved).fp8_gemm)
