#!/usr/bin/env python3
"""Unit, invariant, and regression tests for SandRunes Model Recommender."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

TOOLS_DIR = _ts.SANDRUNE_DIR
import model_recommender as mr  # noqa: E402
import ui_server  # noqa: E402


def _gguf(path: Path, arch: str = "llama", extra_kv: dict | None = None, size_pad: int = 0) -> None:
    meta: dict = {"general.architecture": arch}
    if extra_kv:
        meta.update(extra_kv)
    _ts.write_synthetic_gguf(path, metadata=meta, alignment=1)
    if size_pad > path.stat().st_size:
        data = path.read_bytes()
        path.write_bytes(data + b"\x00" * (size_pad - len(data)))


def _deck_hw():
    return mr.build_hardware_profile(
        vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
        mem={"total": 15.6, "available": 13.5},
        vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 13.0, "gtt_free_gib": 12.0},
        platform_name="linux",
    )


class TestModelRecommender(unittest.TestCase):
    def test_sku_boundary_and_vendor_bandwidth_matching(self) -> None:
        bw_max, src_max = mr.lookup_gpu_bandwidth("Apple M4 Max (Honeykrisp)")
        bw_m4, src_m4 = mr.lookup_gpu_bandwidth("Apple M4 (Honeykrisp)")
        self.assertEqual((bw_max, bw_m4), (464.0, 106.5))
        self.assertTrue("M4 Max" in src_max and "M4" in src_m4)
        for name, exp in (
            ("NVIDIA RTX A1000 Laptop GPU", None), ("NVIDIA Tesla M40", None), ("NVIDIA T400", None),
            ("Intel(R) Arc(TM) B580 Graphics", 390.0), ("Intel(R) Iris(R) Xe Graphics", 55.0),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", 570.0), ("NVIDIA Jetson Orin Nano", 58.0),
            ("AMD Custom GPU 0405 (RADV VANGOGH)", 88.0),
        ):
            self.assertEqual(mr.lookup_gpu_bandwidth(name)[0], exp, name)

    def test_catalog_modern_model_policy(self) -> None:
        forbidden = ("qwen2", "qwen2.5", "qwen3-", "gemma2", "gemma-2", "gemma3", "gemma-3", "llama-2", "llama2")
        for m in mr.MODEL_CATALOG:
            self.assertTrue(m.release_year >= 2026 and len(m.quants) > 0, m.name)
            for bad in forbidden:
                self.assertNotIn(bad, m.name.lower(), m.name)

    def test_sph_kv_exact_bytes_and_head_dim_block_compatibility(self) -> None:
        self.assertAlmostEqual(mr.KV_BYTES_PER_ELEM["sph3_kv"], 50.0 / 128.0, places=9)
        self.assertAlmostEqual(mr.KV_BYTES_PER_ELEM["sph2_kv"], 34.0 / 128.0, places=9)
        for kv, hd, ok in (("sph2_kv", 64, False), ("sph3_kv", 64, False), ("sph2_kv", 128, True), ("sph2_kv", 256, True)):
            self.assertIs(mr.is_kv_type_compatible(kv, hd), ok)
        hw = mr.build_hardware_profile(
            vk={"device": "Custom Target", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 2.0, "available": 2.0}, vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux", mem_gib_override=2.0, bw_gbs_override=100.0,
        )
        for rec in mr.recommend_models(hw, task="edge", min_tps=15.0, ctx=8192, kv_type="sph2_kv", top=5)["recommendations"]:
            self.assertNotEqual(rec["model_id"], "lfm3-1.7b")

    def test_live_memory_hybrid_auto_kv_and_no_fit(self) -> None:
        hw_o = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 2060", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 32.0, "available": 24.0}, vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 0.25},
            platform_name="linux",
        )
        self.assertEqual((hw_o.live_constrained, hw_o.safe_budget_gib), (True, 0.0))
        res_o = mr.recommend_models(hw_o, task="general", min_tps=15.0, ctx=8192)
        self.assertTrue(res_o["best"] is None and res_o["recommendations"] == [] and res_o["constraints"]["no_fit_reason"])

        hw_hy = mr.build_hardware_profile(
            vk={"device": "AMD Radeon 780M", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 32.0, "available": 28.0}, vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 5.5},
            platform_name="linux",
        )
        self.assertTrue(hw_hy.backend == "amd_vk" and hw_hy.memory_kind != "nvidia_vram" and hw_hy.safe_budget_gib > 16.0)

        hw_cpu = mr.build_hardware_profile(
            vk={"device": "CPU", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 16.0, "available": 16.0}, vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux", mem_gib_override=16.0, bw_gbs_override=50.0, cpu_only=True,
        )
        best = mr.recommend_models(hw_cpu, task="coding", min_tps=15.0, ctx=65536, kv_type="auto", top=3)["best"]
        self.assertTrue(best is not None and best["meets_speed_floor"] and best["est_tg_tps"] >= 15.0 and "--device" in best["flags"] and "CPU" in best["flags"])

        hw_tiny = mr.build_hardware_profile(
            vk={"device": "CPU", "driver": "override", "coopmat": False, "int_dot": True},
            mem={"total": 0.5, "available": 0.5}, vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux", mem_gib_override=0.5, bw_gbs_override=100.0, cpu_only=True,
        )
        res_v = mr.recommend_models(hw_tiny, task="vision", min_tps=15.0, ctx=8192)
        self.assertTrue(res_v["best"] is None and res_v["recommendations"] == [] and "vision" in res_v["constraints"]["no_fit_reason"])

    def test_device_recommendations_and_vision(self) -> None:
        deck = _deck_hw()
        self.assertEqual((deck.backend, deck.peak_bw_gbs), ("amd_vk", 88.0))
        bd = mr.recommend_models(deck, task="general", min_tps=15.0, ctx=8192, top=3)["best"]
        self.assertTrue(bd["model_id"] == "minicpm5-15b-a2.5b" and bd["est_tg_tps"] >= 25.0 and bd["total_footprint_gib"] <= deck.safe_budget_gib and bd["meets_speed_floor"])

        m4 = mr.build_hardware_profile(
            vk={"device": "Apple M4 Max (Honeykrisp)", "driver": "Mesa 27.0", "coopmat": True, "int_dot": True},
            mem={"total": 64.0, "available": 58.0}, vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux", coopmat_icd_ready=True,
        )
        bm = mr.recommend_models(m4, task="general", min_tps=15.0, ctx=8192, top=3)["best"]
        self.assertTrue(bm["model_id"] == "qwen4-35b-a3b" and bm["quant"] == "Q8_0" and "--coopmat" in bm["flags"] and bm["est_tg_tps"] >= 70.0)

        rtx = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 2060", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 32.0, "available": 24.0}, vram_guard={"backend": "nvidia_vram", "total_gib": 6.0, "free_gib": 5.6},
            platform_name="linux",
        )
        br = mr.recommend_models(rtx, task="general", min_tps=15.0, ctx=8192, top=3)["best"]
        self.assertTrue(rtx.memory_kind == "nvidia_vram" and br["total_footprint_gib"] <= rtx.safe_budget_gib and br["est_tg_tps"] >= 25.0)

        r4090 = mr.build_hardware_profile(
            vk={"device": "NVIDIA GeForce RTX 4090", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True},
            mem={"total": 64.0, "available": 56.0}, vram_guard={"backend": "nvidia_vram", "total_gib": 24.0, "free_gib": 23.5},
            platform_name="linux",
        )
        rv = mr.recommend_models(r4090, task="vision", min_tps=15.0, ctx=8192, top=3)
        self.assertTrue(rv["recommendations"] and all("vision" in r["tasks"] for r in rv["recommendations"]) and rv["best"]["family"] == "Gemma4")

    def test_local_ranking_validation_and_ui_provider(self) -> None:
        hw = mr.HardwareProfile("NVIDIA GeForce RTX 2060", "nvidia_vk", "nvidia_vram", 6.0, 5.2, 5.5, 264.0, 0.65, "table:RTX 2060")
        entries = [
            {"path": "/m/big.gguf", "name": "big-dense-Q4_K_M.gguf", "size_gib": 4.4, "n_layers": 32, "n_kv_heads": 4, "head_dim": 128, "n_experts": 0, "k_used": 0},
            {"path": "/m/fast\x1b[31m.gguf", "name": "fast-Q8_0\n.gguf", "size_gib": 1.2, "n_layers": 24, "n_kv_heads": 2, "head_dim": 128, "n_experts": 0, "k_used": 0},
        ]
        bl = mr.rank_local_models(entries, hw, min_tps=50.0, ctx=8192, kv_type="q8_0")
        self.assertTrue(bl["meets_speed_floor"] and bl["quant"] == "Q8_0" and "\x1b" not in bl["path"] and "\n" not in bl["name"])
        for bad_tps in (float("nan"), float("inf"), -1.0, 0.0):
            with self.assertRaises(ValueError):
                mr.recommend_models(hw, min_tps=bad_tps)
        with self.assertRaises(ValueError):
            mr.recommend_models(hw, ctx=10**9)

        prov = ui_server.LiveProbeProvider(ui_meta={})
        fake_st = {
            "vulkan": {"device": "NVIDIA GeForce RTX 2060", "driver": "NVIDIA 570.124", "coopmat_live": True, "int_dot": True, "selected_id": "Vulkan0"},
            "memory": {"total_gib": 32.0, "available_gib": 24.0, "vram_backend": "nvidia_vram", "vram_total_gib": 6.0, "vram_free_gib": 5.6},
        }
        with mock.patch.object(prov, "get_status", return_value=fake_st):
            rec = prov.get_recommend(task="general", min_tps=15.0, ctx=8192, top=2)
            self.assertEqual((rec["hardware"]["backend"], rec["hardware"]["peak_bw_gbs"]), ("nvidia_vk", 264.0))
            self.assertIsNotNone(rec["best"])
            with self.assertRaises(ValueError):
                prov.get_recommend(task="general", min_tps=float("nan"), ctx=8192, top=2)

    def test_shard_canonicalization_and_hermetic_cli(self) -> None:
        mod = _ts.load_cli_module("_sandrune_shard_test", "sandrune")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _gguf(root / "demo-00001-of-00002.gguf", arch="minicpm5_moe", extra_kv={"minicpm5_moe.block_count": 28, "minicpm5_moe.expert_count": 64, "minicpm5_moe.expert_used_count": 8})
            _gguf(root / "demo-00002-of-00002.gguf", arch="minicpm5_moe")
            _gguf(root / "weird.gguf", arch="llama", extra_kv={"llama.expert_count": "unknown"})
            (root / "corrupt.gguf").write_bytes(b"NOT_GGUF_DATA")
            with mock.patch.dict(os.environ, {"SANDRUNE_MODELS_DIR": str(root)}):
                names = [e["name"] for e in mod._discover_local_model_entries()]
            self.assertTrue("demo-00001-of-00002.gguf" in names and "weird.gguf" in names and "demo-00002-of-00002.gguf" not in names and "corrupt.gguf" not in names)

        for args in (["recommend", "--mem-gib", "24", "--bw-gbs", "102", "--json"], ["advise", "--mem-gib", "24", "--bw-gbs", "102", "--json"]):
            proc = _ts.run_cli(args, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            d = json.loads(proc.stdout)
            self.assertTrue(d["catalog_year"] == 2026 and d["best"] and d["best"]["est_tg_tps"] >= 15.0)
        self.assertNotEqual(_ts.run_cli(["recommend", "--mem-gib", "16", "--bw-gbs", "88", "--min-tps", "nan"], timeout=15).returncode, 0)

        with tempfile.TemporaryDirectory() as td:
            bin_dir, py_dir = Path(td) / "bin", Path(td) / "py" / "tools" / "sandrune"
            bin_dir.mkdir(parents=True)
            py_dir.mkdir(parents=True)
            shutil.copy2(TOOLS_DIR / "sandrune", bin_dir / "sandrune")
            shutil.copy2(TOOLS_DIR / "model_recommender.py", py_dir / "model_recommender.py")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["SANDRUNE_PYTHON_DIR"] = str(Path(td) / "py")
            proc = subprocess.run([sys.executable, str(bin_dir / "sandrune"), "recommend", "--mem-gib", "16", "--bw-gbs", "88", "--json"], env=env, capture_output=True, text=True, check=True, timeout=15)
            self.assertIsNotNone(json.loads(proc.stdout)["best"])

    def test_official_sampling_profiles_and_16gb_qwen4(self) -> None:
        for model in mr.MODEL_CATALOG:
            flags = mr.lookup_sampling_profile(model.family).to_cli_flags()
            self.assertEqual(flags[flags.index("--min-p") + 1], "0")
        for fam, kw, attrs, expected in (
            ("Qwen4", {"mode": "thinking"}, ("temp", "top_p", "top_k", "min_p"), (1.0, 0.95, 20, 0.0)),
            ("Qwen4", {"mode": "instruct"}, ("temp", "top_p", "top_k", "presence_penalty"), (0.7, 0.80, 20, 1.5)),
            ("Qwen3.5", {"task": "coding", "mode": "auto"}, ("temp", "top_p", "top_k", "presence_penalty"), (0.6, 0.95, 20, 0.0)),
            ("Gemma4", {}, ("temp", "top_p", "top_k", "min_p"), (1.0, 0.95, 64, 0.0)),
            ("MiniCPM5", {"mode": "thinking"}, ("temp", "top_p", "top_k", "min_p"), (1.0, 0.95, 0, 0.0)),
            ("Bonsai-27B-Q1_0.gguf", {}, ("temp", "top_p", "top_k"), (0.7, 0.95, 20)),
            ("LFM3-1.7B-Q4_K_M.gguf", {}, ("temp", "top_k", "repeat_penalty"), (0.1, 50, 1.1)),
            ("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", {}, ("temp", "top_p", "top_k", "min_p", "repeat_penalty", "reasoning"), (1.0, 0.95, 64, 0.0, 1.0, "on")),
            ("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", {"mode": "official"}, ("temp", "top_p", "top_k", "min_p", "repeat_penalty", "reasoning"), (1.0, 0.95, 0, 0.0, 1.0, "on")),
            ("Nemotron-Labs-Cascade-3-30B-A3B.gguf", {"mode": "instruct"}, ("temp", "top_p", "top_k", "min_p", "reasoning"), (1.0, 0.95, 64, 0.0, "off")),
            ("Inkling-2-Mini-Q2_K.gguf", {}, ("temp", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"), (1.0, 1.0, 0, 0.0, 0.0, 1.0)),
            ("Inkling-2-Mini-Q2_K.gguf", {"mode": "thinking"}, ("temp", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty", "reasoning"), (1.0, 1.0, 0, 0.0, 0.0, 1.0, "on")),
        ):
            sp = mr.lookup_sampling_profile(fam, **kw)
            self.assertEqual(tuple(getattr(sp, a) for a in attrs), expected, (fam, kw))
        q4 = [r for r in mr.recommend_models(_deck_hw(), task="coding", min_tps=15.0, ctx=4096, top=6)["recommendations"] if r["model_id"] == "qwen4-35b-a3b"]
        self.assertTrue(len(q4) == 1 and q4[0]["quant"] == "IQ2_XXS" and "Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF" in q4[0]["hf_hint"] and "--min-p" in q4[0]["sampling"]["flags"])

    def test_serve_dry_run_sampling_and_dflash_addon_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            srv_bin = bin_dir / "llama-server"
            srv_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            srv_bin.chmod(0o755)
            env = {**os.environ, "SANDRUNE_BIN_DIR": str(bin_dir), "SANDRUNE_MODELS_DIR": str(root)}
            q4 = root / "Qwen4-35B-A3B-IQ2_XXS.gguf"
            bon = root / "Bonsai-27B-Q1_0.gguf"
            c3 = root / "Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf"
            gl = root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            dr = root / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            for p, arch in ((q4, "qwen4"), (bon, "qwen35"), (c3, "nemotron_h_moe"), (gl, "llama"), (dr, "llama")):
                _gguf(p, arch=arch, size_pad=1024)
            for args, must, must_not in (
                (["serve", str(q4), "--alias", "q4", "--dry-run"], ['"--temp" "1"', '"--top-p" "0.95"', '"--top-k" "20"', '"--min-p" "0"', '"--presence-penalty" "0"', '"--reasoning" "on"'], []),
                (["serve", str(q4), "--alias", "q4", "--sampling", "instruct", "--dry-run"], ['"--temp" "0.7"', '"--presence-penalty" "1.5"', '"--reasoning" "off"'], []),
                (["serve", str(q4), "--alias", "q4", "--sampling", "off", "--dry-run"], [], ['"--temp"']),
                (["serve", str(bon), "--alias", "bon", "--dry-run"], ['"--temp" "0.7"', '"--top-p" "0.95"', '"--presence-penalty" "0"'], ['"--reasoning"']),
                (["serve", str(c3), "--alias", "c3", "--dry-run"], ['"--temp" "1"', '"--top-p" "0.95"', '"--top-k" "64"', '"--min-p" "0"', '"--repeat-penalty" "1"', '"--reasoning" "on"'], []),
                (["serve", str(c3), "--alias", "c3", "--sampling", "official", "--dry-run"], ['"--top-k" "0"'], []),
                (["serve", str(gl), "--draft-model", str(dr), "--alias", "glimmer", "--dry-run"], ["--model-draft", dr.name, '"-ngld" "999"', '"--temp" "1"', '"--top-k" "64"'], []),
                (["serve", str(gl), "--spec-type", "ngram-mod", "--alias", "glimmer", "--dry-run"], [], []),
            ):
                p = _ts.run_cli(args, env=env, timeout=20)
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                for tok in must:
                    self.assertIn(tok, p.stdout)
                for tok in must_not:
                    self.assertNotIn(tok, p.stdout)
            for bad_args in (
                ["serve", str(bon), "--alias", "bon", "--sampling", "coding", "--dry-run"],
                ["serve", str(gl), "--draft-model", str(dr), "--spec-type", "bad;cmd", "--alias", "glimmer", "--dry-run"],
                ["serve", str(gl), "--spec-type", "dflash", "--alias", "glimmer", "--dry-run"],
            ):
                self.assertNotEqual(_ts.run_cli(bad_args, env=env, timeout=20).returncode, 0)
            cli_mod = _ts.load_cli_module("_sr_cli_addon", "sandrune")
            self.assertTrue(cli_mod._is_addon_model(dr) and cli_mod._is_addon_model(root / "Muse-dflash2.gguf"))
            self.assertFalse(cli_mod._is_addon_model(root / "goldflash-7b-Q4_K_M.gguf"))

    def test_sampling_normalization_and_muse_glimmer_fit(self) -> None:
        for fn, fam in (
            ("Qwopus3_5-4B-Coder-MTP.gguf", "Qwen3.5"), ("Qwen-4-35B-A3B.gguf", "Qwen4"),
            ("MiniCPM-5-15B.gguf", "MiniCPM5"), ("Gemma_4_E4B.gguf", "Gemma4"),
            ("LFM-3-1.7B.gguf", "LFM3"), ("Bonsai-27B.gguf", "Bonsai"),
            ("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", "Cascade3"), ("Nemotron-Labs-Cascade-3-30B-A3B.gguf", "Cascade3"),
            ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "MuseGlimmer"), ("muse_glimmer_1_5_iq3_xs.gguf", "MuseGlimmer"),
        ):
            self.assertEqual(mr.detect_sampling_family(fn), fam)
        self.assertIsNone(mr.lookup_sampling_profile("Qwen4", mode="off"))
        with self.assertRaises(ValueError):
            mr.lookup_sampling_profile("Qwen4", mode="bogus")
        with self.assertRaises(ValueError):
            mr.lookup_sampling_profile("Bonsai", mode="coding", strict_mode=True)
        hw_zero = mr.build_hardware_profile(
            vk={"device": "AMD Custom GPU 0405 (RADV VANGOGH)", "driver": "Mesa RADV", "coopmat": False, "int_dot": True},
            mem={"total": 16.0, "available": 0.0}, vram_guard={"backend": "amdgpu_ttm", "total_gib": 14.8, "free_gib": 0.0, "gtt_free_gib": 0.0}, platform_name="linux",
        )
        rz = mr.recommend_models(hw_zero, task="coding", min_tps=15.0, ctx=4096, top=3)
        self.assertTrue(rz["best"] is None and bool(rz["constraints"]["no_fit_reason"]))
        with self.assertRaises(ValueError):
            mr.rank_local_models([], hw_zero, kv_type="invalid_kv")
        sp = mr.lookup_sampling_profile("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", task="coding", mode="auto")
        self.assertEqual((sp.temp, sp.top_p, sp.top_k, sp.min_p), (1.0, 0.95, 64, 0.0))
        hw24 = mr.build_hardware_profile(vk={"device": "Apple M4", "driver": "Metal", "coopmat": False, "int_dot": True}, mem={"total": 24.0, "available": 20.5}, vram_guard={"backend": "darwin_metal", "total_gib": 24.0, "free_gib": 20.5}, platform_name="darwin")
        self.assertEqual([r["quant"] for r in mr.recommend_models(hw24, task="coding", min_tps=4.0, ctx=16384, top=20)["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"][0], "UD-Q4_K_XL")
        hw16m = mr.build_hardware_profile(vk={"device": "Apple M4", "driver": "Metal", "coopmat": False, "int_dot": True}, mem={"total": 16.0, "available": 14.5}, vram_guard={"backend": "darwin_metal", "total_gib": 16.0, "free_gib": 14.5}, platform_name="darwin")
        self.assertEqual([(r["quant"], r["fit"]) for r in mr.recommend_models(hw16m, task="coding", min_tps=5.0, ctx=8192, top=20)["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"], [("UD-IQ2_XS", "TIGHT_FIT")])
        hw16v = mr.build_hardware_profile(vk={"device": "NVIDIA GeForce RTX 4080", "driver": "NVIDIA 570", "coopmat": True, "int_dot": True}, mem={"total": 32.0, "available": 28.0}, vram_guard={"backend": "nvidia_vram", "total_gib": 16.0, "free_gib": 15.2}, platform_name="linux")
        self.assertEqual([r["quant"] for r in mr.recommend_models(hw16v, task="coding", min_tps=15.0, ctx=8192, top=20)["recommendations"] if r["model_id"] == "muse-glimmer-1.5-30b"][0], "UD-Q3_K_XL")
        kv2 = mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 2048, "q8_0", swa_window=2048)
        self.assertAlmostEqual(kv2, 4.0 * mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 2048, "q8_0"), places=6)
        self.assertAlmostEqual(kv2, 0.053955, places=4)
        self.assertAlmostEqual(mr.estimate_kv_cache_gib(52, 0.25, 2, 128, 8192, "q8_0", swa_window=2048), 0.104538, places=4)


class ReasoningBudgetMessageTests(unittest.TestCase):
    def test_budget_message_and_cascade3_profile(self) -> None:
        self.assertNotIn("--reasoning-budget-message", mr.SamplingSpec("thinking", 1.0, 0.95, 0, 0.0, 0.0, 1.0, "test").to_cli_flags())
        flags = mr.SamplingSpec("thinking", 1.0, 0.95, 0, 0.0, 0.0, 1.0, "test", reasoning_budget_message="test-message").to_cli_flags()
        self.assertTrue("--reasoning-budget-message" in flags and "test-message" in flags)
        mc = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf")
        self.assertEqual(mc.reasoning_budget_message, "I will now respond with the required tool call or final answer.")
        self.assertTrue("--reasoning-budget-message" in mc.to_cli_flags() and mc.reasoning_budget_message in mc.to_cli_flags())
        self.assertEqual((mc.temp, mc.top_p, mc.top_k, mc.min_p, mc.presence_penalty, mc.repeat_penalty), (1.0, 0.95, 64, 0.0, 0.0, 1.0))
        mo = mr.lookup_sampling_profile("Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS.gguf", mode="official")
        self.assertEqual((mo.temp, mo.top_p, mo.top_k, mo.min_p), (1.0, 0.95, 0, 0.0))


class LatestCatalogTests(unittest.TestCase):
    def test_catalog_json_latest_picks_text_and_tags(self) -> None:
        doc = mr.load_catalog_json()
        self.assertTrue(doc and doc["schema_version"] == 1 and "as_of" in doc)
        by_id = {m["id"]: m for m in doc["models"]}
        self.assertEqual(set(by_id), {m.id for m in mr.MODEL_CATALOG})
        for m in mr.MODEL_CATALOG:
            e = by_id[m.id]
            self.assertRegex(e["release_date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertTrue(e["evidence"] in ("measured", "estimated") and e["evidence"] == m.evidence and e["expected_decode_tps"])
            for qv in m.quants:
                self.assertIn(qv.quant, e["min_free_mem_gib"])
        for exp in ("cascade-3-30b-a3b", "qwen38-27b", "inkling-2-mini", "lfm2-moe-24b-a2b"):
            self.assertIn(exp, by_id)
        for fn, fam in (("LFM2-MoE-24B-A2B-Q4_K_M.gguf", "LFM2"), ("Inkling-2-Mini-Q4_K_M.gguf", "Inkling2")):
            self.assertEqual(mr.detect_sampling_family(fn), fam)
            self.assertIsNotNone(mr.lookup_sampling_profile(f"{fam}-test.gguf"))
        hw = _deck_hw()
        res = mr.recommend_models(hw, task="general", min_tps=15.0, ctx=8192, top=3)
        picks = res["latest_picks"]
        self.assertEqual((len(picks), [p["latest_rank"] for p in picks]), (3, [1, 2, 3]))
        dates = [p["release_date"] for p in picks]
        self.assertEqual(dates, sorted(dates, reverse=True))
        for p in picks:
            self.assertTrue(p["total_footprint_gib"] <= hw.safe_budget_gib and p["meets_speed_floor"] and "hf download " in p["download_hint"] and p["reason"])
        txt = mr.format_recommendations_text(res)
        for tok in ("=== LATEST PICKS", "Download:", "Serve   :"):
            self.assertIn(tok, txt)
        self.assertEqual(mr.classify_accelerator(hw), "amd_rdna2_steam_deck")
        m1 = mr.build_hardware_profile(vk={"device": "Apple M1 Pro (Honeykrisp)", "driver": "Mesa 27.0", "coopmat": True, "int_dot": True}, mem={"total": 16.0, "available": 12.0}, vram_guard={"backend": "uma", "total_gib": None, "free_gib": None}, platform_name="linux", coopmat_icd_ready=True)
        self.assertEqual(mr.classify_accelerator(m1), "apple_agx_m1")
        for s, exp in (
            ("MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS-Q8Spine-8.0G.gguf", "IQ4_XS"), ("Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF", "IQ2_XXS"),
            ("model-Q4KM.gguf", "Q4_K_M"), ("model-Q80.gguf", "Q8_0"), ("model-IQ1M.gguf", "Q1_0"),
        ):
            self.assertEqual(mr.infer_quant_tag(s), exp)

    def test_local_discovery_prefers_attention_key_length_for_head_dim(self) -> None:
        cli_mod = _ts.load_cli_module("sr_cli_kd", "sandrune")
        with tempfile.TemporaryDirectory() as td:
            _gguf(Path(td) / "MiniCPM5-Test-IQ4XS.gguf", arch="minicpm5_moe", size_pad=1024)
            fake_meta = {"_version": 3, "general.architecture": "minicpm5_moe", "minicpm5_moe.block_count": 28, "minicpm5_moe.embedding_length": 2048,
                         "minicpm5_moe.attention.head_count": 32, "minicpm5_moe.attention.head_count_kv": 2, "minicpm5_moe.attention.key_length": 128,
                         "minicpm5_moe.expert_count": 160, "minicpm5_moe.expert_used_count": 16}
            with mock.patch.object(cli_mod, "read_gguf_metadata", return_value=fake_meta):
                matched = [e for e in cli_mod._discover_local_model_entries(models_dir=td) if e["name"] == "MiniCPM5-Test-IQ4XS.gguf"]
            self.assertEqual((len(matched), matched[0]["head_dim"], mr.infer_quant_tag(matched[0]["name"])), (1, 128, "IQ4_XS"))

    def test_dec2026_catalog_selfforge_and_minicpmo55(self) -> None:
        doc = mr.load_catalog_json()
        self.assertEqual(doc["as_of"], "2026-12-29")
        by_id = {m["id"]: m for m in doc["models"]}
        cat_by_id = {m.id: m for m in mr.MODEL_CATALOG}

        sf12 = by_id["selfforge-12b-dense"]
        self.assertEqual(
            (
                sf12["name"], sf12["family"], sf12["arch"], sf12["total_params_b"], sf12["active_params_b"],
                sf12["n_layers"], sf12["full_attn_frac"], sf12["swa_window"], sf12["n_kv_heads"],
                sf12["head_dim"], sf12["vocab"], sf12["release_date"], sf12["hf_hint"],
            ),
            (
                "SelfForge-12B-Dense-Gen8.2", "Gemma4", "dense", 12.2, 12.2,
                48, 0.1667, 1024, 8,
                256, 262144, "2026-12-29", "unsloth/gemma-4-12B-it-GGUF",
            ),
        )
        self.assertEqual(sf12["tasks"], ["coding", "reasoning", "general"])
        self.assertEqual(
            {q["quant"]: q["size_gib"] for q in sf12["quants"]},
            {
                "Q8_0": 11.81, "UD-Q6_K_XL": 9.96, "UD-Q5_K_XL": 8.02, "UD-Q4_K_XL": 6.87,
                "Q4_K_M": 6.64, "IQ4_XS": 5.95, "UD-Q3_K_XL": 5.62, "UD-IQ3_XXS": 4.33, "UD-IQ2_M": 3.93,
            },
        )
        self.assertEqual(
            sf12["min_free_mem_gib"],
            {
                "Q8_0": 13.81, "UD-Q6_K_XL": 11.96, "UD-Q5_K_XL": 10.02, "UD-Q4_K_XL": 8.87,
                "Q4_K_M": 8.64, "IQ4_XS": 7.95, "UD-Q3_K_XL": 7.62, "UD-IQ3_XXS": 6.33, "UD-IQ2_M": 5.93,
            },
        )
        self.assertIn("--lora SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf", sf12["summary"])
        self.assertIn("MTP/mtp-gemma-4-12b-it-Q8_0.gguf", sf12["summary"])

        mcpm = by_id["minicpm-o-5.5"]
        self.assertEqual(
            (
                mcpm["name"], mcpm["family"], mcpm["arch"], mcpm["total_params_b"], mcpm["active_params_b"],
                mcpm["n_layers"], mcpm["full_attn_frac"], mcpm["n_kv_heads"], mcpm["head_dim"],
                mcpm["vocab"], mcpm["max_ctx"], mcpm["release_date"], mcpm["hf_hint"],
            ),
            (
                "MiniCPM-o-5.5", "MiniCPM", "moe", 35.0, 3.0,
                40, 0.25, 2, 256,
                248168, 262144, "2026-12-29", "openbmb/MiniCPM-o-5_5-gguf",
            ),
        )
        self.assertEqual(mcpm["tasks"], ["general", "vision", "coding", "reasoning"])
        self.assertEqual({q["quant"]: q["size_gib"] for q in mcpm["quants"]}, {"Q8_0": 34.37, "Q4_K_M": 19.71, "IQ3_XXS": 13.6, "IQ2_XXS": 10.3})
        self.assertEqual(mcpm["min_free_mem_gib"], {"Q8_0": 36.37, "Q4_K_M": 21.71, "IQ3_XXS": 15.6, "IQ2_XXS": 12.3})

        sf35 = by_id["selfforge-35b-gen8.1"]
        self.assertEqual(
            (sf35["name"], sf35["release_date"], sf35["evidence"], sf35["expected_decode_tps"]["apple_agx_m1"]),
            ("SelfForge-35B-Gen8.2", "2026-12-29", "measured", 17.0),
        )
        self.assertEqual(cat_by_id["selfforge-35b-gen8.1"].evidence, "measured")
        self.assertEqual({q["quant"]: q["size_gib"] for q in sf35["quants"]}, {"Q4_K_M": 33.59, "IQ2_XXS": 10.3, "UD-IQ1_S": 10.28})
        self.assertEqual(sf35["min_free_mem_gib"], {"Q4_K_M": 36.5, "IQ2_XXS": 12.3, "UD-IQ1_S": 12.28})
        self.assertIn("16.98 tok/s", sf35["summary"])

        sf30 = by_id["selfforge-30b-dense"]
        self.assertEqual(
            (sf30["name"], sf30["family"], sf30["arch"], sf30["release_date"], {q["quant"]: q["size_gib"] for q in sf30["quants"]}, sf30["min_free_mem_gib"]),
            ("SelfForge-30B-Dense-Gen8.2", "MuseGlimmer", "dense", "2026-12-29", {"Q4_K_M": 15.77, "IQ3_XXS": 10.38}, {"Q4_K_M": 17.77, "IQ3_XXS": 12.38}),
        )

        for fn, fam in (
            ("SelfForge-12B-Dense-Gen8.2-UD-Q4_K_XL.gguf", "Gemma4"),
            ("SelfForge-30B-Dense-Gen8.2-IQ3_XXS.gguf", "MuseGlimmer"),
            ("SelfForge-35B-Gen8.2-IQ2_XXS.gguf", "Qwen4"),
            ("MiniCPM-o-5_5-Q4_K_M.gguf", "MiniCPM"),
            ("MiniCPM-5-15B-A2.5B-Q4_K_M.gguf", "MiniCPM5"),
        ):
            self.assertEqual(mr.detect_sampling_family(fn), fam)
            self.assertIsNotNone(mr.lookup_sampling_profile(fn))

        m1_16 = mr.build_hardware_profile(
            vk={"device": "Apple M1 Pro (Honeykrisp)", "driver": "Mesa 27.0", "coopmat": True, "int_dot": True},
            mem={"total": 16.0, "available": 14.0},
            vram_guard={"backend": "uma", "total_gib": None, "free_gib": None},
            platform_name="linux",
            coopmat_icd_ready=True,
        )
        rec_code = {r["model_id"]: r for r in mr.recommend_models(m1_16, task="coding", min_tps=5.0, ctx=8192, top=25)["recommendations"]}
        for mid in ("selfforge-12b-dense", "minicpm-o-5.5", "selfforge-35b-gen8.1", "selfforge-30b-dense"):
            self.assertIn(mid, rec_code)
        self.assertIn(rec_code["selfforge-12b-dense"]["quant"], ("UD-Q5_K_XL", "UD-Q4_K_XL", "Q8_0", "UD-Q6_K_XL"))
        self.assertEqual(rec_code["minicpm-o-5.5"]["quant"], "IQ2_XXS")


if __name__ == "__main__":
    unittest.main()
