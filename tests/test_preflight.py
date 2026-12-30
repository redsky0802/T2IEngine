"""管线初始化和复用时的显存准入。预算公式单独在 test_vram 中验证。"""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import torch

from tests.engine import (
    CompileMode,
    CompileScope,
    K2TPipeline,
    OffloadStrategy,
    PipelineSession,
    VaeDecodeOptions,
    ZitPipeline,
    pipeline,
    vram,
)
from tests.pipeline_case import PipelineCase


class PreflightTests(PipelineCase):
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

    def test_resolution_and_tiling_recheck(self) -> None:
        cfg = replace(self.k2t_config(), count=1, seeds=[42])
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
                saved_cfg = self.read_archive(cfg)
                self.assertEqual((saved_cfg.width, saved_cfg.height), (width, height))
                self.assertEqual(saved_cfg.runtime.vae, VaeDecodeOptions(False, tiling))
                self.assertEqual(saved_cfg.runtime.scope, CompileScope.FULL)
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
        on = replace(self.k2t_config(), precompute_text=True)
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
                self.assertTrue(self.read_archive(on).precompute_text)
                saved = archive.read_bytes()
                with self.assertRaises(vram.VramPreflightError):
                    session.run(off, *args)
                self.assertEqual(archive.read_bytes(), saved)
                self.assertEqual(run.call_count, 2)
                session.run(on, *args)
                mem.return_value = (28, 64)
                session.run(off, *args)
                session.run(off, *args)
                self.assertFalse(self.read_archive(off).precompute_text)
                mem.return_value = (16, 64)
                session.run(on, *args)
                self.assertEqual(mem.call_count, 5)
                self.assertEqual(sum("VAE 单张预检" in x for x in logs.output), 4)
                self.assertEqual(run.call_count, 6)
                load.assert_called_once()
                compile_dit.assert_called_once()
                session.close()

    def test_precompute_switch_resident_and_managed(self) -> None:
        cfg = replace(self.k2t_config(), precompute_text=True)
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
