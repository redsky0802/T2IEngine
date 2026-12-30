"""无需显卡或下载权重，验证调度顺序、采样参数和管线生命周期。"""

import tomllib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch
from PIL import Image

from tests.engine import (
    BasePipeline,
    CompileMode,
    CompileScope,
    K2TPipeline,
    ModelType,
    OffloadStrategy,
    PipelineConfig,
    PipelineSession,
    RuntimeOverrides,
    VaeDecodeOptions,
    ZitPipeline,
    main,
    pipeline,
    vram,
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
                archived = tomllib.loads((self.cfg.outdir / f"{self.cfg.prefix}.toml").read_text())
                self.assertFalse(archived["model"]["k2t"]["precompute_text"])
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

    def test_k2t_default_compile_shapes(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        for fp8, layout in ((False, "a32"), (True, "aw64")):
            for attention, scope, block in (
                ("native", CompileScope.AUTO, False),
                ("native", CompileScope.BLOCK, True),
                ("compact-gqa", CompileScope.AUTO, True),
                ("compact-gqa", CompileScope.FULL, False),
            ):
                kernels = replace(self.cfg.k2t, attention=attention, down_layout=layout)
                reduction = {
                    "test_configs.force_filter_reduction_configs": True,
                    "dynamic_scale_rblock": False,
                }
                with (
                    self.subTest(fp8=fp8, attention=attention, scope=scope),
                    patch("torch._inductor.list_options", return_value=list(reduction)),
                    patch.object(engine, "_load_pipeline") as load,
                ):
                    engine.init_pipeline(
                        "local", OffloadStrategy.ASYM, CompileMode.DEFAULT,
                        compile_scope=scope, fp8_gemm=fp8, precompute_text=True, k2t=kernels,
                    )
                    dit = load.return_value.transformer
                    selected = dit.compile_repeated_blocks if block else dit.compile
                    unused = dit.compile if block else dit.compile_repeated_blocks
                    unused.assert_not_called()
                    if attention == "compact-gqa":
                        selected.assert_called_once_with(
                            fullgraph=False, dynamic=True, options=reduction
                        )
                    else:
                        selected.assert_called_once_with(
                            mode="default", fullgraph=False, dynamic=False
                        )

    def test_compact_missing_reduction_option(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        with (
            patch.object(engine, "_load_pipeline") as load,
            patch("torch._inductor.list_options", return_value=["dynamic_scale_rblock"]),
            self.assertLogs("k2t", level="WARNING") as logs,
        ):
            engine.init_pipeline(
                "local", OffloadStrategy.ASYM, CompileMode.DEFAULT, precompute_text=True,
                k2t=replace(self.cfg.k2t, attention="compact-gqa"),
            )
        self.assertIn("force_filter_reduction_configs", logs.output[0])
        load.return_value.transformer.compile_repeated_blocks.assert_called_once_with(
            mode="default", fullgraph=False, dynamic=True
        )

    def test_compact_nondefault_compile_modes(self) -> None:
        engine = K2TPipeline()
        self.addCleanup(engine.close)
        kernels = replace(self.cfg.k2t, attention="compact-gqa")
        for mode in (CompileMode.NONE, CompileMode.EXTREME):
            with self.subTest(mode=mode), patch.object(engine, "_load_pipeline") as load:
                engine.init_pipeline(
                    "local", OffloadStrategy.ASYM, mode, precompute_text=True, k2t=kernels
                )
                dit = load.return_value.transformer
                dit.compile_repeated_blocks.assert_not_called()
                if mode == CompileMode.NONE:
                    dit.compile.assert_not_called()
                else:
                    dit.compile.assert_called_once_with(mode="reduce-overhead", fullgraph=False)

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

    def test_text_precompute_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "precompute_text"):
            PipelineConfig.from_toml_dict({"model": {"model_type": "zit", "precompute_text": True}})
        with self.assertRaisesRegex(TypeError, "precompute_text"):
            PipelineConfig.from_toml_dict(
                {"model": {"model_type": "k2t", "precompute_text": "true"}}
            )
        cfg = PipelineConfig.from_toml_dict({"model": {"model_type": "k2t"}})
        self.assertFalse(cfg.precompute_text)
        cfg.precompute_text = True
        self.assertTrue(PipelineConfig.from_toml_dict(cfg.to_toml_dict()).precompute_text)
        self.assertNotIn("precompute_text", PipelineConfig().to_toml_dict()["model"])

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

    def test_resolution_and_tiling_recheck(self) -> None:
        cfg = replace(self.cfg, model_type=ModelType.K2T, count=1, seeds=[42])
        dit, vae = torch.nn.Linear(2, 2, bias=False), torch.nn.Identity()
        pipe = MagicMock(transformer=dit, text_encoder=torch.nn.Identity(), vae=vae)
        pipe.vae_scale_factor, pipe.patch_size = 8, 2
        pipe.vae.tile_sample_min_height = pipe.vae.tile_sample_min_width = 512
        pipe.vae.dtype = torch.bfloat16
        pipe.vae.enable_tiling, pipe.vae.disable_tiling = MagicMock(), MagicMock()
        session = PipelineSession()
        self.addCleanup(session.close)
        with (
            patch.object(K2TPipeline, "_load_pipeline", return_value=pipe) as load,
            patch.object(dit, "compile") as compile_dit,
            patch.object(K2TPipeline, "_run") as run,
            patch.object(pipeline, "check_vram", new=vram.check_vram),
            patch.object(torch.version, "hip", "7.17"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "mem_get_info", return_value=(5000 << 20, 16 << 30)) as mem,
        ):
            args = OffloadStrategy.TEXT, CompileMode.DEFAULT
            cases = (
                (1024, 1024, False, "1024x1024 整图 | 额外 5500.0"),
                (1024, 1024, True, "1024x1024 分片 | 额外 1124.0"),
                (767, 1024, True, "768x1024 分片 | 额外 1118.0"),
                (767, 1024, False, "768x1024 整图 | 额外 4125.0"),
                (767, 511, False, "768x512 整图 | 额外 2062.5"),
                (767, 511, True, "768x512 分片 | 额外 1109.0"),
                (512, 511, True, "512x512 整图（未超过分片阈值） | 额外 1375.0"),
                (512, 511, False, "512x512 整图 | 额外 1375.0"),
            )
            for width, height, tiling, expected in cases:
                cfg.width, cfg.height = width, height
                with self.assertLogs("vram", "INFO") as logs:
                    session.run(cfg, *args, VaeDecodeOptions(tiling=tiling))
                self.assertIn(expected, "\n".join(logs.output))
                # 只有第一轮超出预算，仍按原设置运行。
                self.assertEqual(
                    any(x.startswith("WARNING") for x in logs.output), width == 1024 and not tiling
                )
            cfg.count, cfg.seeds = 2, [73, 42]
            with self.assertNoLogs("vram", "INFO"):
                session.run(cfg, *args, VaeDecodeOptions(parallel=False))
            self.assertEqual(mem.call_count, len(cases))
            self.assertEqual(run.call_count, len(cases) + 1)
            self.assertEqual(pipe.vae.enable_tiling.call_count, 4)
            self.assertEqual(pipe.vae.disable_tiling.call_count, 5)
            saved = (cfg.outdir / f"{cfg.prefix}.toml").read_bytes()
            cfg.width = 1024
            mem.return_value = (15, 64)
            with self.assertRaises(vram.VramPreflightError):
                session.run(cfg, *args, VaeDecodeOptions())
            self.assertEqual(run.call_count, len(cases) + 1)
            self.assertEqual((cfg.outdir / f"{cfg.prefix}.toml").read_bytes(), saved)
            cfg.width = 512
            mem.return_value = (5000 << 20, 16 << 30)
            session.run(cfg, *args, VaeDecodeOptions())
            self.assertEqual(mem.call_count, len(cases) + 2)
            self.assertEqual(run.call_count, len(cases) + 2)
            load.assert_called_once()
            compile_dit.assert_called_once()

    def test_precompute_switch_rechecks_before_dispatch(self) -> None:
        # 同一管线中，开启后只需 16 字节主干，关闭后还需 8 + 4 字节文本权重。
        on = replace(self.cfg, model_type=ModelType.K2T, precompute_text=True)
        off = replace(on, precompute_text=False)
        dit = torch.nn.Linear(2, 2, bias=False)
        dit.add_module("text_fusion", torch.nn.Linear(2, 1, bias=False))
        dit.add_module("txt_in", torch.nn.Linear(1, 1, bias=False))
        pipe = MagicMock(transformer=dit, text_encoder=torch.nn.Identity(), vae=torch.nn.Identity())
        pipe.vae.disable_tiling = MagicMock()
        pipe.vae_scale_factor, pipe.patch_size = 8, 2
        pipe.vae.tile_sample_min_height = pipe.vae.tile_sample_min_width = 512
        pipe.vae.dtype = torch.bfloat16
        session = PipelineSession()
        self.addCleanup(session.close)
        for strategy in (OffloadStrategy.ASYM, OffloadStrategy.TEXT):
            args = strategy, CompileMode.DEFAULT, VaeDecodeOptions()
            with (
                self.subTest(strategy=strategy),
                patch.object(K2TPipeline, "_load_pipeline", return_value=pipe) as load,
                patch.object(dit, "compile") as compile_dit,
                patch.object(K2TPipeline, "_run") as run,
                patch.object(pipeline, "check_vram", new=vram.check_vram),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "mem_get_info", return_value=(16, 64)) as mem,
                self.assertLogs("vram", "INFO") as logs,
            ):
                session.run(on, *args)
                session.run(on, *args)
                self.assertEqual(mem.call_count, 1)
                archive = on.outdir / f"{on.prefix}.toml"
                saved = archive.read_bytes()
                with self.assertRaises(vram.VramPreflightError):
                    session.run(off, *args)
                self.assertEqual(archive.read_bytes(), saved)
                self.assertEqual(run.call_count, 2)
                session.run(on, *args)
                mem.return_value = (28, 64)
                session.run(off, *args)
                session.run(off, *args)
                mem.return_value = (16, 64)
                session.run(on, *args)
                self.assertEqual(mem.call_count, 5)
                self.assertEqual(sum("VAE 单张预检" in x for x in logs.output), 4)
                self.assertEqual(run.call_count, 6)
                load.assert_called_once()
                compile_dit.assert_called_once()
                session.close()

    def test_precompute_switch_resident_and_managed(self) -> None:
        cfg = replace(self.cfg, model_type=ModelType.K2T, precompute_text=True)
        for strategy in (OffloadStrategy.NONE, OffloadStrategy.SEQ, OffloadStrategy.MODULE):
            with (
                self.subTest(strategy=strategy),
                patch.object(K2TPipeline, "_load_pipeline", return_value=MagicMock()),
                patch.object(K2TPipeline, "_run") as run,
                patch.object(pipeline, "check_vram", return_value=None) as check,
            ):
                session = PipelineSession()
                args = strategy, CompileMode.NONE, VaeDecodeOptions()
                session.run(cfg, *args)
                session.run(replace(cfg, precompute_text=False), *args)
                session.close()
                check.assert_called_once()
                self.assertEqual(
                    run.call_args_list[0].args[0].precompute_text, strategy == OffloadStrategy.NONE
                )
                self.assertTrue(cfg.precompute_text)

    def test_interactive_preflight_failure(self) -> None:
        self.cfg.model_id = "test"
        overrides = RuntimeOverrides(mode=CompileMode.NONE)
        error = vram.VramPreflightError("显存不足")
        with (
            patch("main.setup_pipeline_logger"),
            patch("main.lock_glibc_allocator"),
            patch("builtins.print"),
            patch("builtins.input", side_effect=["a.toml", "b.toml", "q"]),
            patch("main.load_config", return_value=(self.cfg, True)),
            patch("main.init_config", return_value=(None, overrides)) as init,
            patch.object(PipelineSession, "run", side_effect=[error, None, error]) as run,
            self.assertLogs("main", "ERROR"),
        ):
            main()
            self.assertEqual(run.call_count, 2)
            init.return_value = ("a.toml", overrides)
            with self.assertRaises(SystemExit) as batch:
                main()
            self.assertEqual(batch.exception.code, 1)

    def test_fp8_gemm_config_and_session(self) -> None:
        for model in (
            {"model_type": "zit", "fp8_gemm": True},
            {"model_type": "k2t", "fp8_gemm": "false"},
        ):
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

    def test_bf16_compact_gqa_config(self) -> None:
        options = {"gemm": "bf16", "attention": "compact-gqa", "precompute_text": True}
        model = {"model_type": "k2t", "k2t": options}
        cfg = PipelineConfig.from_toml_dict({"model": model})
        self.assertFalse(cfg.fp8_gemm)
        self.assertEqual(cfg.k2t.down_layout, "native")
        saved = cfg.to_toml_dict()
        self.assertEqual(saved["model"]["k2t"], options)
        self.assertEqual(PipelineConfig.from_toml_dict(saved), cfg)
        invalid_options: tuple[dict[str, object], ...] = (
            {"precompute_text": False},
            {"fp8": {}},
            {"fp8": {"down_layout": "aw64"}},
            {"bf16": {"down_layout": "aw64"}},
        )
        for invalid in invalid_options:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": {**model, "k2t": {**options, **invalid}}})

        args = ("unused", OffloadStrategy.ASYM, CompileMode.NONE)
        with self.assertRaisesRegex(ValueError, "K2T"):
            ZitPipeline().init_pipeline(*args, precompute_text=True, k2t=cfg.k2t)
        with self.assertRaisesRegex(ValueError, "aw64"):
            K2TPipeline().init_pipeline(
                *args, precompute_text=True, k2t=replace(cfg.k2t, down_layout="aw64")
            )

    def test_compact_gqa_config_and_session(self) -> None:
        options = {"gemm": "fp8", "attention": "compact-gqa", "precompute_text": True}
        model = {"model_type": "k2t", "k2t": options}
        cfg = PipelineConfig.from_toml_dict({"model": model})
        self.assertEqual(PipelineConfig.from_toml_dict(cfg.to_toml_dict()), cfg)
        for invalid in (
            {"model_type": "zit", "k2t": options},
            {**model, "fp8_gemm": True},
            {**model, "k2t": {**options, "precompute_text": False}},
            {**model, "k2t": {**options, "attention": "compact"}},
            {**model, "k2t": {**options, "gemm": "fp16"}},
            {**model, "k2t": {**options, "attn": "native"}},
        ):
            with self.subTest(model=invalid), self.assertRaises(ValueError):
                PipelineConfig.from_toml_dict({"model": invalid})
        for fp8 in (False, True):
            for strategy in (OffloadStrategy.SEQ, OffloadStrategy.MODULE):
                with self.assertRaisesRegex(ValueError, "compact-gqa"):
                    K2TPipeline().init_pipeline(
                        "unused", strategy, CompileMode.NONE,
                        fp8_gemm=fp8, precompute_text=True, k2t=cfg.k2t,
                    )
        first, second = MagicMock(), MagicMock()
        session = PipelineSession()
        self.addCleanup(session.close)
        args = (OffloadStrategy.ASYM, CompileMode.NONE, VaeDecodeOptions())
        with patch.object(BasePipeline, "create", side_effect=[first, second]):
            session.run(replace(cfg, k2t=replace(cfg.k2t, attention="native")), *args)
            session.run(cfg, *args)
            session.run(replace(cfg, width=768), *args)
        first.close.assert_called_once()
        self.assertEqual(second.init_pipeline.call_args.kwargs["k2t"], cfg.k2t)
        self.assertEqual(second.dispatch_pipeline.call_count, 2)
