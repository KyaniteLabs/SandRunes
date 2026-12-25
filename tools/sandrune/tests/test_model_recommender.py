#!/usr/bin/env python3
"""Unit, invariant, and Roast-Committee regression tests for SandRunes Model Recommender."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_recommender as mr  # noqa: E402
import ui_server  # noqa: E402


def _write_minimal_gguf(path: Path, arch: str = "llama", extra_kv: dict[str, object] | None = None, size_pad: int = 0) -> None:
    """Write a syntactically valid minimal GGUF v3 header for testing."""
    kv = {"general.architecture": arch}
    if extra_kv:
        kv.update(extra_kv)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(kv))
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
        elif isinstance(v, int):
            buf += struct.pack("<II", 4, v)
    if size_pad > len(buf):
        buf += b"\x00" * (size_pad - len(buf))
    path.write_bytes(bytes(buf))


class TestModelRecommender(unittest.TestCase):
    def test_sku_boundary_and_vendor_bandwidth_matching(self) -> None:
        bw_m4_max, src_max = mr.lookup_gpu_bandwidth("Apple M4 Max (Honeykrisp)")
        bw_m4, src_m4 = mr.lookup_gpu_bandwidth("Apple M4 (Honeykrisp)")
        self.assertEqual(bw_m4_max, 464.0)
        self.assertEqual(bw_m4, 106.5)
        self.assertIn("M4 Max", src_max)
        self.assertIn("M4", src_m4)

        # Vendor/boundary collisions must NOT misfire
        self.assertEqual(mr.lookup_gpu_bandwidth("NVIDIA RTX A1000 Laptop GPU")[0], None)
        self.assertEqual(mr.lookup_gpu_bandwidth("NVIDIA Tesla M40")[0], None)
        self.assertEqual(mr.lookup_gpu_bandwidth("NVIDIA T400")[0], None)

        # Trademark-decorated Mesa/Intel names must match cleanly
        bw_arc, _ = mr.lookup_gpu_bandwidth("Intel(R) Arc(TM) B580 Graphics")
        self.assertEqual(bw_arc, 390.0)
        bw_xe, _ = mr.lookup_gpu_bandwidth("Intel(R) Iris(R) Xe Graphics")
        self.assertEqual(bw_xe, 55.0)

        bw_ti, _ = mr.lookup_gpu_bandwidth("NVIDIA GeForce RTX 4070 Ti SUPER")
        self.assertEqual(bw_ti, 570.0)
        bw_nano, _ = mr.lookup_gpu_bandwidth("NVIDIA Jetson Orin Nano")
        self.assertEqual(bw_nano, 58.0)
        bw_deck, _ = mr.lookup_gpu_bandwidth("AMD Custom GPU 0405 (RADV VANGOGH)")
        self.assertEqual(bw_deck, 88.0)

    def test_catalog_modern_model_policy(self) -> None:
        forbidden = ("qwen2", "qwen2.5", "qwen3-", "gemma2", "gemma-2", "gemma3", "gemma-3", "llama-2", "llama2")
        for m in mr.MODEL_CATALOG:
            self.assertGreaterEqual(m.release_year, 2026)
            low_name = m.name.lower()
            for bad in forbidden:
                self.assertNotIn(bad, low_name, f"Deprecated model family in catalog: {m.name}")
            self.assertGreater(len(m.quants), 0)

    def test_sph_kv_exact_bytes_and_head_dim_block_compatibility(self) -> None:
        self.assertAlmostEqual(mr.KV_BYTES_PER_ELEM["sph3_kv"], 50.0 / 128.0, places=9)
        self.assertAlmostEqual(mr.KV_BYTES_PER_ELEM["sph2_kv"], 34.0 / 128.0, places=9)
        self.assertFalse(mr.is_kv_type_compatible("sph2_kv", 64))
        self.assertFalse(mr.is_kv_type_compatible("sph3_kv", 64))
        self.assertTrue(mr.is_kv_type_compatible("sph2_kv", 128))
        self.assertTrue(mr.is_kv_type_compatible("sph2_kv", 256))

        # LFM3-1.7B (head_dim=64) must NEVER be selected when kv_type=sph2_kv
        hw = mr.build_hardware_profile(
            vk={"device": "Custom Target", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 2.0, "available": 2.0},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            mem_gib_override=2.0,
            bw_gbs_override=100.0,
        )
        res = mr.recommend_models(hw, task="edge", min_tps=15.0, ctx=8192, kv_type="sph2_kv", top=5)
        for rec in res["recommendations"]:
            self.assertNotEqual(rec["model_id"], "lfm3-1.7b")

    def test_live_free_memory_constrains_fit(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 2060", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 32.0, "available": 24.0},
            vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 0.25},
            platform_name="linux",
        )
        self.assertTrue(hw.live_constrained)
        self.assertEqual(hw.safe_budget_gib, 0.0)
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192)
        self.assertIsNone(res["best"])
        self.assertEqual(res["recommendations"], [])
        self.assertIsNotNone(res["constraints"]["no_fit_reason"])

    def test_hybrid_laptop_amd_igpu_ignores_nvidia_vram(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "AMD Radeon 780M", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 32.0, "available": 28.0},
            vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 5.5},
            platform_name="linux",
        )
        self.assertEqual(hw.backend, "amd_vk")
        self.assertNotEqual(hw.memory_kind, "nvidia_vram")
        self.assertGreater(hw.safe_budget_gib, 16.0)

    def test_auto_kv_considers_compressed_kv_to_meet_speed_floor(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "CPU", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 16.0, "available": 16.0},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            mem_gib_override=16.0,
            bw_gbs_override=50.0,
            cpu_only=True,
        )
        res = mr.recommend_models(hw, task="coding", min_tps=15.0, ctx=65536, kv_type="auto", top=3)
        self.assertIsNotNone(res["best"])
        self.assertTrue(res["best"]["meets_speed_floor"])
        self.assertGreaterEqual(res["best"]["est_tg_tps"], 15.0)
        self.assertIn("--device", res["best"]["flags"])
        self.assertIn("CPU", res["best"]["flags"])

    def test_no_fit_respects_task_constraint(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "CPU", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 0.5, "available": 0.5},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            mem_gib_override=0.5,
            bw_gbs_override=100.0,
            cpu_only=True,
        )
        res = mr.recommend_models(hw, task="vision", min_tps=15.0, ctx=8192)
        self.assertIsNone(res["best"])
        self.assertEqual(res["recommendations"], [])
        self.assertIn("vision", res["constraints"]["no_fit_reason"])

    def test_steam_deck_rdna2_recommendation(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 15.6, "available": 13.5},
            vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 13.0, "gtt_free_gib": 12.0},
            platform_name="linux",
        )
        self.assertEqual(hw.backend, "amd_vk")
        self.assertEqual(hw.peak_bw_gbs, 88.0)
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        best = res["best"]
        self.assertIsNotNone(best)
        self.assertEqual(best["model_id"], "minicpm5-15b-a2.5b")
        self.assertGreaterEqual(best["est_tg_tps"], 25.0)
        self.assertLessEqual(best["total_footprint_gib"], hw.safe_budget_gib)
        self.assertTrue(best["meets_speed_floor"])

    def test_apple_m4_max_64gb_recommendation(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "Apple M4 Max (Honeykrisp)", "driver": "Mesa 27.0", "coopmat": True, "int_dot": True},
            mem={"total": 64.0, "available": 58.0},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            coopmat_icd_ready=True,
        )
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        best = res["best"]
        self.assertEqual(best["model_id"], "qwen4-35b-a3b")
        self.assertEqual(best["quant"], "Q8_0")
        self.assertIn("--coopmat", best["flags"])
        self.assertGreaterEqual(best["est_tg_tps"], 70.0)

    def test_rtx_2060_6gb_recommendation(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 2060", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 32.0, "available": 24.0},
            vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 5.6},
            platform_name="linux",
        )
        self.assertEqual(hw.memory_kind, "nvidia_vram")
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        best = res["best"]
        self.assertIsNotNone(best)
        self.assertLessEqual(best["total_footprint_gib"], hw.safe_budget_gib)
        self.assertGreaterEqual(best["est_tg_tps"], 25.0)

    def test_vision_task_filtering(self) -> None:
        hw = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 4090", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 64.0, "available": 56.0},
            vram_guard={"backend": "nvidia_vram", "total_gib": 24.0, "free_gib": 23.5},
            platform_name="linux",
        )
        res = mr.recommend_models(hw, task="vision", min_tps=15.0, ctx=8192, top=3)
        self.assertGreater(len(res["recommendations"]), 0)
        for rec in res["recommendations"]:
            self.assertIn("vision", rec["tasks"])
        self.assertEqual(res["best"]["family"], "Gemma4")

    def test_local_ranking_prioritizes_speed_floor_and_sanitizes(self) -> None:
        hw = mr.HardwareProfile(
            device_name="NVIDIA GeForce RTX 2060", backend="nvidia_vk", memory_kind="nvidia_vram",
            total_mem_gib=6.0, safe_budget_gib=5.2, live_free_gib=5.5,
            peak_bw_gbs=264.0, eff_factor=0.65, bw_source="table:RTX 2060",
        )
        entries = [
            {"path": "/m/big.gguf", "name": "big-dense-Q4_K_M.gguf", "size_gib": 4.4, "n_layers": 32, "n_kv_heads": 4, "head_dim": 128, "n_experts": 0, "k_used": 0},
            {"path": "/m/fast\x1b[31m.gguf", "name": "fast-Q8_0\n.gguf", "size_gib": 1.2, "n_layers": 24, "n_kv_heads": 2, "head_dim": 128, "n_experts": 0, "k_used": 0},
        ]
        # At min_tps=50, 4.4 GiB dense (~35 t/s) misses the floor while 1.2 GiB (~120 t/s) meets it.
        best_local = mr.rank_local_models(entries, hw, min_tps=50.0, ctx=8192, kv_type="q8_0")
        self.assertIsNotNone(best_local)
        self.assertTrue(best_local["meets_speed_floor"])
        self.assertEqual(best_local["quant"], "Q8_0")
        self.assertNotIn("\x1b", best_local["path"])
        self.assertNotIn("\n", best_local["name"])

    def test_nonfinite_and_bounds_validation(self) -> None:
        hw = mr.HardwareProfile(
            device_name="GPU", backend="amd_vk", memory_kind="uma",
            total_mem_gib=16.0, safe_budget_gib=12.0, live_free_gib=12.0,
            peak_bw_gbs=88.0, eff_factor=0.65, bw_source="override",
        )
        for bad_tps in (float("nan"), float("inf"), -1.0, 0.0):
            with self.assertRaises(ValueError):
                mr.recommend_models(hw, min_tps=bad_tps)
        with self.assertRaises(ValueError):
            mr.recommend_models(hw, ctx=10**9)

    def test_ui_server_get_recommend_uses_vulkan_status_not_cpu(self) -> None:
        prov = ui_server.LiveProbeProvider(ui_meta={})
        fake_status = {
            "vulkan": {
                "device": "NVIDIA GeForce RTX 2060",
                "driver": "NVIDIA 570.124",
                "coopmat_live": True,
                "int_dot": True,
                "selected_id": "Vulkan0",
            },
            "memory": {
                "total_gib": 32.0,
                "available_gib": 24.0,
                "vram_backend": "nvidia_vram",
                "vram_total_gib": 6.0,
                "vram_free_gib": 5.6,
            },
        }
        with mock.patch.object(prov, "get_status", return_value=fake_status):
            rec = prov.get_recommend(task="general", min_tps=15.0, ctx=8192, top=2)
        self.assertEqual(rec["hardware"]["backend"], "nvidia_vk")
        self.assertEqual(rec["hardware"]["peak_bw_gbs"], 264.0)
        self.assertIsNotNone(rec["best"])
        with self.assertRaises(ValueError):
            with mock.patch.object(prov, "get_status", return_value=fake_status):
                prov.get_recommend(task="general", min_tps=float("nan"), ctx=8192, top=2)

    def test_shard_canonicalization_and_malformed_gguf_resilience(self) -> None:
        cli_path = TOOLS_DIR / "sandrune"
        spec = importlib.util.spec_from_loader(
            "_sandrune_shard_test",
            importlib.machinery.SourceFileLoader("_sandrune_shard_test", str(cli_path)),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Valid 2-shard model
            _write_minimal_gguf(root / "demo-00001-of-00002.gguf", arch="minicpm5_moe", extra_kv={"minicpm5_moe.block_count": 28, "minicpm5_moe.expert_count": 64, "minicpm5_moe.expert_used_count": 8})
            _write_minimal_gguf(root / "demo-00002-of-00002.gguf", arch="minicpm5_moe")
            # Malformed GGUF (non-numeric expert_count string) & corrupt file (bad magic)
            _write_minimal_gguf(root / "weird.gguf", arch="llama", extra_kv={"llama.expert_count": "unknown"})
            (root / "corrupt.gguf").write_bytes(b"NOT_GGUF_DATA")

            with mock.patch.dict(os.environ, {"SANDRUNE_MODELS_DIR": str(root)}):
                entries = mod._discover_local_model_entries()
            names = [e["name"] for e in entries]
            self.assertIn("demo-00001-of-00002.gguf", names)
            self.assertNotIn("demo-00002-of-00002.gguf", names)
            self.assertNotIn("corrupt.gguf", names)
            self.assertIn("weird.gguf", names)

    def test_hermetic_cli_and_packaged_script_isolation(self) -> None:
        cli = TOOLS_DIR / "sandrune"
        # Hermetic CLI recommend + advise (no host probe)
        for args in (
            ["recommend", "--mem-gib", "24", "--bw-gbs", "102", "--json"],
            ["advise", "--mem-gib", "24", "--bw-gbs", "102", "--json"],
        ):
            proc = subprocess.run(
                [sys.executable, str(cli), *args],
                capture_output=True, text=True, check=True, timeout=15,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data["catalog_year"], 2026)
            self.assertIsNotNone(data["best"])
            self.assertGreaterEqual(data["best"]["est_tg_tps"], 15.0)

        # NaN rejected cleanly by CLI
        bad = subprocess.run(
            [sys.executable, str(cli), "recommend", "--mem-gib", "16", "--bw-gbs", "88", "--min-tps", "nan"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(bad.returncode, 0)

        # Packaged Arch/Omarchy layout smoke test: script in /bin without sibling module, module in SANDRUNE_PYTHON_DIR
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "bin"
            py_dir = Path(td) / "py" / "tools" / "sandrune"
            bin_dir.mkdir(parents=True)
            py_dir.mkdir(parents=True)
            copied_cli = bin_dir / "sandrune"
            shutil.copy2(cli, copied_cli)
            shutil.copy2(TOOLS_DIR / "model_recommender.py", py_dir / "model_recommender.py")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["SANDRUNE_PYTHON_DIR"] = str(Path(td) / "py")
            proc = subprocess.run(
                [sys.executable, str(copied_cli), "recommend", "--mem-gib", "16", "--bw-gbs", "88", "--json"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            pkg_data = json.loads(proc.stdout)
            self.assertIsNotNone(pkg_data["best"])

    def test_official_manufacturer_sampling_profiles_and_16gb_qwen4(self) -> None:
        # Every catalog model must resolve to an official sampling profile with explicit --min-p 0.
        for model in mr.MODEL_CATALOG:
            spec = mr.lookup_sampling_profile(model.family)
            self.assertIsNotNone(spec, f"Missing sampling profile for {model.family}")
            flags = spec.to_cli_flags()
            self.assertIn("--min-p", flags)
            self.assertEqual(flags[flags.index("--min-p") + 1], "0")

        # Verify exact manufacturer values for key families
        q4_think = mr.lookup_sampling_profile("Qwen4", mode="thinking")
        self.assertEqual((q4_think.temp, q4_think.top_p, q4_think.top_k, q4_think.min_p), (1.0, 0.95, 20, 0.0))
        q4_inst = mr.lookup_sampling_profile("Qwen4", mode="instruct")
        self.assertEqual((q4_inst.temp, q4_inst.top_p, q4_inst.top_k, q4_inst.presence_penalty), (0.7, 0.80, 20, 1.5))

        q35_code = mr.lookup_sampling_profile("Qwen3.5", task="coding", mode="auto")
        self.assertEqual((q35_code.temp, q35_code.top_p, q35_code.top_k, q35_code.presence_penalty), (0.6, 0.95, 20, 0.0))

        g4 = mr.lookup_sampling_profile("Gemma4")
        self.assertEqual((g4.temp, g4.top_p, g4.top_k, g4.min_p), (1.0, 0.95, 64, 0.0))

        mc5 = mr.lookup_sampling_profile("MiniCPM5", mode="thinking")
        self.assertEqual((mc5.temp, mc5.top_p, mc5.top_k, mc5.min_p), (1.0, 0.95, 0, 0.0))

        bonsai = mr.lookup_sampling_profile("Bonsai-27B-Q1_0.gguf")
        self.assertEqual((bonsai.temp, bonsai.top_p, bonsai.top_k), (0.7, 0.95, 20))

        lfm3 = mr.lookup_sampling_profile("LFM3-1.7B-Q4_K_M.gguf")
        self.assertEqual((lfm3.temp, lfm3.top_k, lfm3.repeat_penalty), (0.1, 50, 1.1))

        c3_think = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf")
        self.assertEqual(
            (c3_think.temp, c3_think.top_p, c3_think.top_k, c3_think.min_p, c3_think.repeat_penalty, c3_think.reasoning),
            (1.0, 0.95, 64, 0.0, 1.0, "on"),
        )
        c3_official = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", mode="official")
        self.assertEqual(
            (c3_official.temp, c3_official.top_p, c3_official.top_k, c3_official.min_p, c3_official.repeat_penalty, c3_official.reasoning),
            (1.0, 0.95, 0, 0.0, 1.0, "on"),
        )
        c3_inst = mr.lookup_sampling_profile("Nemotron-Labs-Cascade-3-30B-A3B.gguf", mode="instruct")
        self.assertEqual(
            (c3_inst.temp, c3_inst.top_p, c3_inst.top_k, c3_inst.min_p, c3_inst.reasoning),
            (1.0, 0.95, 64, 0.0, "off"),
        )

        # 16 GiB UMA machine (Steam Deck) should include Qwen4-35B-A3B IQ2_XXS in top recommendations
        hw_16g = mr.build_hardware_profile(
            vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 15.6, "available": 13.5},
            vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 13.0, "gtt_free_gib": 12.0},
            platform_name="linux",
        )
        res = mr.recommend_models(hw_16g, task="coding", min_tps=15.0, ctx=4096, top=6)
        q4_recs = [r for r in res["recommendations"] if r["model_id"] == "qwen4-35b-a3b"]
        self.assertEqual(len(q4_recs), 1)
        self.assertEqual(q4_recs[0]["quant"], "IQ2_XXS")
        self.assertIn("Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF", q4_recs[0]["hf_hint"])
        self.assertIsNotNone(q4_recs[0]["sampling"])
        self.assertIn("--min-p", q4_recs[0]["sampling"]["flags"])

    def test_serve_dry_run_applies_official_sampling_flags(self) -> None:
        cli = TOOLS_DIR / "sandrune"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_srv = bin_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_srv.chmod(0o755)
            model_file = root / "Qwen4-35B-A3B-IQ2_XXS.gguf"
            _write_minimal_gguf(model_file, arch="qwen4", size_pad=1024)

            env = os.environ.copy()
            env["SANDRUNE_BIN_DIR"] = str(bin_dir)

            # Default (--sampling auto -> Qwen4 thinking)
            p_auto = subprocess.run(
                [sys.executable, str(cli), "serve", str(model_file), "--alias", "q4", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertIn('"--temp" "1"', p_auto.stdout)
            self.assertIn('"--top-p" "0.95"', p_auto.stdout)
            self.assertIn('"--top-k" "20"', p_auto.stdout)
            self.assertIn('"--min-p" "0"', p_auto.stdout)
            self.assertIn('"--presence-penalty" "0"', p_auto.stdout)
            self.assertIn('"--reasoning" "on"', p_auto.stdout)

            # Instruct mode (--sampling instruct -> presence-penalty 1.5 and --reasoning off)
            p_inst = subprocess.run(
                [sys.executable, str(cli), "serve", str(model_file), "--alias", "q4", "--sampling", "instruct", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertIn('"--temp" "0.7"', p_inst.stdout)
            self.assertIn('"--presence-penalty" "1.5"', p_inst.stdout)
            self.assertIn('"--reasoning" "off"', p_inst.stdout)

            # Off mode emits no sampling flags
            p_off = subprocess.run(
                [sys.executable, str(cli), "serve", str(model_file), "--alias", "q4", "--sampling", "off", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertNotIn('"--temp"', p_off.stdout)

            # Filename takes precedence over GGUF architecture (e.g. Bonsai-27B on qwen35 arch)
            bonsai_file = root / "Bonsai-27B-Q1_0.gguf"
            _write_minimal_gguf(bonsai_file, arch="qwen35", size_pad=1024)
            p_bonsai = subprocess.run(
                [sys.executable, str(cli), "serve", str(bonsai_file), "--alias", "bon", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertIn('"--temp" "0.7"', p_bonsai.stdout)
            self.assertIn('"--top-p" "0.95"', p_bonsai.stdout)
            self.assertIn('"--presence-penalty" "0"', p_bonsai.stdout)
            self.assertNotIn('"--reasoning"', p_bonsai.stdout)

            # Unsupported explicit mode on a family fails cleanly
            p_bad = subprocess.run(
                [sys.executable, str(cli), "serve", str(bonsai_file), "--alias", "bon", "--sampling", "coding", "--dry-run"],
                env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(p_bad.returncode, 0)

            # Cascade-3 dry-run applies fleet-verified thinking sampling (top_k=64 CPU-sort guard);
            # explicit --sampling official restores raw NVIDIA top_k=0.
            c3_file = root / "Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf"
            _write_minimal_gguf(c3_file, arch="nemotron_h_moe", size_pad=1024)
            p_c3 = subprocess.run(
                [sys.executable, str(cli), "serve", str(c3_file), "--alias", "c3", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertIn('"--temp" "1"', p_c3.stdout)
            self.assertIn('"--top-p" "0.95"', p_c3.stdout)
            self.assertIn('"--top-k" "64"', p_c3.stdout)
            self.assertIn('"--min-p" "0"', p_c3.stdout)
            self.assertIn('"--repeat-penalty" "1"', p_c3.stdout)
            self.assertIn('"--reasoning" "on"', p_c3.stdout)

            p_c3_off = subprocess.run(
                [sys.executable, str(cli), "serve", str(c3_file), "--alias", "c3", "--sampling", "official", "--dry-run"],
                env=env, capture_output=True, text=True, check=True, timeout=15,
            )
            self.assertIn('"--top-k" "0"', p_c3_off.stdout)

    def test_sampling_normalization_modes_and_iq2_budget_edges(self) -> None:
        # Normalization handles underscores, dashes, dots, and mixed case
        self.assertEqual(mr.detect_sampling_family("Qwopus3_5-4B-Coder-MTP.gguf"), "Qwen3.5")
        self.assertEqual(mr.detect_sampling_family("Qwen-4-35B-A3B.gguf"), "Qwen4")
        self.assertEqual(mr.detect_sampling_family("MiniCPM-5-15B.gguf"), "MiniCPM5")
        self.assertEqual(mr.detect_sampling_family("Gemma_4_E4B.gguf"), "Gemma4")
        self.assertEqual(mr.detect_sampling_family("LFM-3-1.7B.gguf"), "LFM3")
        self.assertEqual(mr.detect_sampling_family("Bonsai-27B.gguf"), "Bonsai")
        self.assertEqual(mr.detect_sampling_family("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf"), "Cascade3")
        self.assertEqual(mr.detect_sampling_family("Nemotron-Labs-Cascade-3-30B-A3B.gguf"), "Cascade3")

        # mode="off" returns None; invalid mode raises ValueError; strict_mode rejects missing preset
        self.assertIsNone(mr.lookup_sampling_profile("Qwen4", mode="off"))
        with self.assertRaises(ValueError):
            mr.lookup_sampling_profile("Qwen4", mode="bogus")
        with self.assertRaises(ValueError):
            mr.lookup_sampling_profile("Bonsai", mode="coding", strict_mode=True)

        # Budget edges: zero free memory returns clean no-fit
        hw_zero = mr.build_hardware_profile(
            vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 16.0, "available": 0.0},
            vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 0.0, "gtt_free_gib": 0.0},
            platform_name="linux",
        )
        res_zero = mr.recommend_models(hw_zero, task="coding", min_tps=15.0, ctx=4096, top=3)
        self.assertIsNone(res_zero["best"])
        self.assertTrue(res_zero["constraints"]["no_fit_reason"])

        # rank_local_models validates kv_type rather than silently downgrading
        with self.assertRaises(ValueError):
            mr.rank_local_models([], hw_zero, kv_type="invalid_kv")

    def test_muse_glimmer_15_catalog_sampling_and_fit(self) -> None:
        self.assertEqual(mr.detect_sampling_family("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "MuseGlimmer")
        self.assertEqual(mr.detect_sampling_family("muse_glimmer_1_5_iq3_xs.gguf"), "MuseGlimmer")
        spec = mr.lookup_sampling_profile("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", task="coding", mode="auto")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.temp, 1.0)
        self.assertEqual(spec.top_p, 0.95)
        self.assertEqual(spec.top_k, 64)
        self.assertEqual(spec.min_p, 0.0)

        # 24 GiB Apple M4 fits official Meta INT4-Q4_K (14.61 GiB) with tiny 3:1 SWA KV
        hw_24g = mr.build_hardware_profile(
            vk={"device": "Apple M4", "driver": "Metal", "coopmat": False, "int_dot": True},
            mem={"total": 24.0, "available": 20.5},
            vram_guard={"backend": "darwin_metal", "total_gib": 24.0, "free_gib": 20.5},
            platform_name="darwin",
        )
        res_24g = mr.recommend_models(hw_24g, task="coding", min_tps=4.0, ctx=16384, top=20)
        glimmer_24g = [r for r in res_24g["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"]
        self.assertTrue(glimmer_24g, "Expected Muse-Glimmer-1.5-30B to fit on 24 GiB M4")
        self.assertEqual(glimmer_24g[0]["quant"], "UD-Q4_K_XL")

        # 16 GiB macOS Metal (12.0 GiB safe working-set budget) honestly rejects full-offload IQ3_S (12.52 GiB total)
        hw_16g_mac = mr.build_hardware_profile(
            vk={"device": "Apple M4", "driver": "Metal", "coopmat": False, "int_dot": True},
            mem={"total": 16.0, "available": 14.5},
            vram_guard={"backend": "darwin_metal", "total_gib": 16.0, "free_gib": 14.5},
            platform_name="darwin",
        )
        res_16g_mac = mr.recommend_models(hw_16g_mac, task="coding", min_tps=5.0, ctx=8192, top=20)
        glimmer_16g_mac = [r for r in res_16g_mac["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"]
        self.assertEqual(glimmer_16g_mac, [], "IQ3_S (12.52 GiB) exceeds 16 GiB macOS Metal working-set budget")

        # 16 GiB dedicated VRAM GPU fits compact IQ3_S (11.82 GiB, single-pass from Q8_0) cleanly
        hw_16g_vram = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 4080", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 32.0, "available": 28.0},
            vram_guard={"backend": "nvidia_vram", "total_gib": 16.0, "free_gib": 15.2},
            platform_name="linux",
        )
        res_16g_vram = mr.recommend_models(hw_16g_vram, task="coding", min_tps=15.0, ctx=8192, top=20)
        glimmer_16g_vram = [r for r in res_16g_vram["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"]
        self.assertTrue(glimmer_16g_vram, "Expected Muse-Glimmer-1.5-30B IQ3_S to fit on 16 GiB dedicated VRAM")
        self.assertEqual(glimmer_16g_vram[0]["quant"], "IQ3_S")

        # Interleaved SWA KV math must include both global + padded SWA layers (llama-kv-cache-iswa.cpp:73)
        kv_2k = mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 2048, "q8_0", swa_window=2048)
        kv_8k = mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 8192, "q8_0", swa_window=2048)
        kv_global_only_2k = mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 2048, "q8_0")
        self.assertAlmostEqual(kv_2k, 4.0 * kv_global_only_2k, places=6)
        self.assertAlmostEqual(kv_2k, 0.053955, places=4)
        self.assertAlmostEqual(kv_8k, 0.104538, places=4)

    def test_serve_dry_run_draft_model_and_dflash_addon_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = tmp / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            draft = tmp / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            model.write_bytes(b"GGUF" + b"\x00" * 64)
            draft.write_bytes(b"GGUF" + b"\x00" * 64)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            srv_bin = fake_bin / "llama-server"
            srv_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            srv_bin.chmod(0o755)
            env = {**os.environ, "SANDRUNE_BIN_DIR": str(fake_bin), "SANDRUNE_MODELS_DIR": str(tmp)}
            cli_path = Path(__file__).resolve().parents[1] / "sandrune"
            p = subprocess.run(
                [sys.executable, str(cli_path), "serve", str(model),
                 "--draft-model", str(draft), "--alias", "glimmer", "--dry-run"],
                capture_output=True, text=True, env=env, timeout=20,
            )
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            self.assertIn("--model-draft", p.stdout)
            self.assertIn("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", p.stdout)
            self.assertIn('"-ngld" "999"', p.stdout)
            self.assertIn('"--temp" "1"', p.stdout)
            self.assertIn('"--top-k" "64"', p.stdout)
            # Invalid --spec-type fails closed
            p_bad = subprocess.run(
                [sys.executable, str(cli_path), "serve", str(model),
                 "--draft-model", str(draft), "--spec-type", "bad;cmd", "--alias", "glimmer", "--dry-run"],
                capture_output=True, text=True, env=env, timeout=20,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            # --spec-type dflash / draft-simple without --draft-model fails fast
            p_missing_draft = subprocess.run(
                [sys.executable, str(cli_path), "serve", str(model),
                 "--spec-type", "dflash", "--alias", "glimmer", "--dry-run"],
                capture_output=True, text=True, env=env, timeout=20,
            )
            self.assertNotEqual(p_missing_draft.returncode, 0)
            # Non-draft spec-type (e.g. ngram-mod) still works without --draft-model
            p_ngram = subprocess.run(
                [sys.executable, str(cli_path), "serve", str(model),
                 "--spec-type", "ngram-mod", "--alias", "glimmer", "--dry-run"],
                capture_output=True, text=True, env=env, timeout=20,
            )
            self.assertEqual(p_ngram.returncode, 0, p_ngram.stderr + p_ngram.stdout)
            # Token-bounded dflash addon filter: catches dflash-*, ignores goldflash-*
            loader = importlib.machinery.SourceFileLoader("_sr_cli_addon", str(cli_path))
            spec = importlib.util.spec_from_loader("_sr_cli_addon", loader)
            assert spec is not None and spec.loader is not None
            cli_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cli_mod)
            self.assertTrue(cli_mod._is_addon_model(draft))
            self.assertTrue(cli_mod._is_addon_model(tmp / "Muse-dflash2.gguf"))
            self.assertFalse(cli_mod._is_addon_model(tmp / "goldflash-7b-Q4_K_M.gguf"))


class ReasoningBudgetMessageTests(unittest.TestCase):
    def test_to_cli_flags_emits_budget_message_only_when_set(self) -> None:
        bare = mr.SamplingSpec("thinking", 1.0, 0.95, 0, 0.0, 0.0, 1.0, "test")
        self.assertNotIn("--reasoning-budget-message", bare.to_cli_flags())
        set_msg = mr.SamplingSpec("thinking", 1.0, 0.95, 0, 0.0, 0.0, 1.0, "test",
            reasoning_budget_message="test-message")
        flags = set_msg.to_cli_flags()
        self.assertIn("--reasoning-budget-message", flags)
        self.assertIn("test-message", flags)

    def test_cascade3_thinking_profile_has_budget_message(self) -> None:
        mc = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf")
        self.assertEqual(mc.reasoning_budget_message, "I will now respond with the required tool call or final answer.")
        flags = mc.to_cli_flags()
        self.assertIn("--reasoning-budget-message", flags)
        self.assertIn("I will now respond with the required tool call or final answer.", flags)

    def test_cascade3_sampling_params_remain_official(self) -> None:
        mc = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf")
        self.assertEqual((mc.temp, mc.top_p, mc.top_k, mc.min_p), (1.0, 0.95, 64, 0.0))
        self.assertEqual((mc.presence_penalty, mc.repeat_penalty), (0.0, 1.0))
        mc_off = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", mode="official")
        self.assertEqual((mc_off.temp, mc_off.top_p, mc_off.top_k, mc_off.min_p), (1.0, 0.95, 0, 0.0))


class LatestCatalogTests(unittest.TestCase):
    def _deck_hw(self):
        return mr.build_hardware_profile(
            vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 15.6, "available": 13.5},
            vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 13.0, "gtt_free_gib": 12.0},
            platform_name="linux",
        )

    def test_json_catalog_matches_embedded_metadata(self) -> None:
        doc = mr.load_catalog_json()
        self.assertIsNotNone(doc)
        assert doc is not None
        self.assertEqual(doc["schema_version"], 1)
        self.assertIn("as_of", doc)
        by_id = {m["id"]: m for m in doc["models"]}
        self.assertEqual(set(by_id), {m.id for m in mr.MODEL_CATALOG})
        for model in mr.MODEL_CATALOG:
            entry = by_id[model.id]
            self.assertIn("release_date", entry)
            self.assertRegex(entry["release_date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertIn(entry["evidence"], ("measured", "estimated"))
            self.assertEqual(entry["evidence"], model.evidence)
            self.assertIn("min_free_mem_gib", entry)
            self.assertIn("expected_decode_tps", entry)
            self.assertGreater(len(entry["expected_decode_tps"]), 0)
            for qv in model.quants:
                self.assertIn(qv.quant, entry["min_free_mem_gib"])

    def test_new_catalog_families_and_sampling_detection(self) -> None:
        ids = {m.id for m in mr.MODEL_CATALOG}
        for expected in ("cascade-3-30b-a3b", "qwen4-8b", "inkling-2-mini", "lfm2-moe-24b-a2b"):
            self.assertIn(expected, ids)
        self.assertEqual(mr.detect_sampling_family("LFM2-MoE-24B-A2B-Q4_K_M.gguf"), "LFM2")
        self.assertEqual(mr.detect_sampling_family("Inkling-2-Mini-Q4_K_M.gguf"), "Inkling2")
        for fam in ("LFM2", "Inkling2"):
            self.assertIsNotNone(mr.lookup_sampling_profile(f"{fam}-test.gguf"))

    def test_latest_picks_newest_first_and_fitting(self) -> None:
        hw = self._deck_hw()
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        picks = res["latest_picks"]
        self.assertEqual(len(picks), 3)
        dates = [p["release_date"] for p in picks]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual([p["latest_rank"] for p in picks], [1, 2, 3])
        for p in picks:
            self.assertLessEqual(p["total_footprint_gib"], hw.safe_budget_gib)
            self.assertTrue(p["meets_speed_floor"])
            self.assertIn("hf download ", p["download_hint"])
            self.assertTrue(p["reason"])

    def test_text_output_includes_latest_picks_and_hints(self) -> None:
        hw = self._deck_hw()
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        txt = mr.format_recommendations_text(res)
        self.assertIn("=== LATEST PICKS", txt)
        self.assertIn("Download:", txt)
        self.assertIn("Serve   :", txt)

    def test_accelerator_classification(self) -> None:
        self.assertEqual(mr.classify_accelerator(self._deck_hw()), "amd_rdna2_steam_deck")
        m1 = mr.build_hardware_profile(
            vk={"device": "Apple M1 Pro (Honeykrisp)", "driver": "Mesa 27.0", "coopmat": True, "int_dot": True},
            mem={"total": 16.0, "available": 12.0},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            coopmat_icd_ready=True,
        )
        self.assertEqual(mr.classify_accelerator(m1), "apple_agx_m1")

    def test_compact_quant_tags_without_underscore(self) -> None:
        self.assertEqual(mr.infer_quant_tag("MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS-Q8Spine-8.0G.gguf"), "IQ4_XS")
        self.assertEqual(mr.infer_quant_tag("Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF"), "IQ2_XXS")
        self.assertEqual(mr.infer_quant_tag("model-Q4KM.gguf"), "Q4_K_M")
        self.assertEqual(mr.infer_quant_tag("model-Q80.gguf"), "Q8_0")
        self.assertEqual(mr.infer_quant_tag("model-IQ1M.gguf"), "Q1_0")

    def test_local_discovery_prefers_attention_key_length_for_head_dim(self) -> None:
        import importlib.machinery
        import importlib.util

        loader = importlib.machinery.SourceFileLoader("sr_cli_kd", str(TOOLS_DIR / "sandrune"))
        spec = importlib.util.spec_from_loader("sr_cli_kd", loader)
        assert spec is not None and spec.loader is not None
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)

        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "MiniCPM5-Test-IQ4XS.gguf"
            _write_minimal_gguf(model_file, arch="minicpm5_moe", size_pad=1024)
            fake_meta = {
                "_version": 3,
                "general.architecture": "minicpm5_moe",
                "minicpm5_moe.block_count": 28,
                "minicpm5_moe.embedding_length": 2048,
                "minicpm5_moe.attention.head_count": 32,
                "minicpm5_moe.attention.head_count_kv": 2,
                "minicpm5_moe.attention.key_length": 128,
                "minicpm5_moe.expert_count": 160,
                "minicpm5_moe.expert_used_count": 16,
            }
            with mock.patch.object(cli_mod, "read_gguf_metadata", return_value=fake_meta):
                entries = cli_mod._discover_local_model_entries(models_dir=td)
            matched = [e for e in entries if e["name"] == "MiniCPM5-Test-IQ4XS.gguf"]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["head_dim"], 128)
            self.assertEqual(mr.infer_quant_tag(matched[0]["name"]), "IQ4_XS")

if __name__ == "__main__":
    unittest.main()
