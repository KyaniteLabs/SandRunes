#!/usr/bin/env python3
"""Tests for universal autotune discovery, CLI autoconfig/autotune/receipt, and Vulkan DB hooks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
from tests import _test_support as _ts  # noqa: E402
import silicon_receipt  # noqa: E402


def _write_test_gguf(path: Path, *, arch: str, layers: int = 8, vocab: int = 152064, tensor_name: str = "token_embd.weight") -> None:
    meta = {
        "general.architecture": arch, f"{arch}.block_count": layers,
        f"{arch}.attention.head_count": 16, f"{arch}.attention.head_count_kv": 4,
        f"{arch}.embedding_length": 2048, f"{arch}.attention.key_length": 128,
        f"{arch}.attention.value_length": 128,
    }
    _ts.write_synthetic_gguf(path, metadata=meta, tensors=[(tensor_name, (2048, vocab), 0, 4096)])


class TestUniversalAutotuneAndReceipts(unittest.TestCase):
    def test_autotune_db_path_resolution(self) -> None:
        cases = (
            ({"XDG_CACHE_HOME": "/tmp/xc", "HOME": "/tmp/h"}, "linux", "/tmp/xc/sandrune/autotune_db.json"),
            ({"HOME": "/tmp/h"}, "darwin", "/tmp/h/.cache/sandrune/autotune_db.json"),
            ({"LOCALAPPDATA": "C:/AppData"}, "win32", os.path.join("C:/AppData", "sandrune", "autotune_db.json")),
            ({}, "linux", None),
        )
        for env, plat, expected in cases:
            with self.subTest(plat=plat, env=env):
                self.assertEqual(silicon_receipt.autotune_db_path(env, platform_name=plat), expected)

    def test_receipt_sanitizer_blocks_leaks(self) -> None:
        for bad in ({"x": "/Users/alice/models"}, {"x": "/home/bob/cache"}, {"x": "192.168.1.50"}, {"x": "aa:bb:cc:dd:ee:ff"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                silicon_receipt.sanitize_and_validate_receipt(bad)

    def test_live_silicon_receipt_is_sanitized(self) -> None:
        receipt = silicon_receipt.make_receipt()
        self.assertEqual(receipt["schema"], "sandrune.silicon_receipt.v1")
        for key in ("os", "arch"):
            self.assertIn(key, receipt)
        self.assertIsInstance(receipt["simd_features"], list)
        self.assertIsInstance(receipt["gpu_backend"], list)
        self.assertEqual(receipt["autotune_db_path"], "sandrune/autotune_db.json")
        blob = json.dumps(receipt, sort_keys=True)
        for leaked in ("/Users/", "/home/"):
            self.assertNotIn(leaked, blob)

    def test_cli_receipt_and_autotune_dry_run(self) -> None:
        r1 = _ts.run_cli(["receipt", "--json"])
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(json.loads(r1.stdout)["schema"], "sandrune.silicon_receipt.v1")
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "receipt.json"
            rp = _ts.run_cli(["silicon-receipt", "--json", "--out", str(out_file)])
            self.assertEqual(rp.returncode, 0, rp.stderr)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["schema"], "sandrune.silicon_receipt.v1")
        r2 = _ts.run_cli(["autotune", "--profile", "apple_agx_m1", "--dry-run", "--json"])
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d2 = json.loads(r2.stdout)
        self.assertEqual((d2["schema"], d2["dry_run"]), ("sandrune.autotune_preview.v1", True))
        self.assertGreater(d2["candidate_count"], 0)
        for cand in d2["candidates"]:
            self.assertEqual((cand["status"], cand["verdict"]), ("CANDIDATE_UNVERIFIED", "INCONCLUSIVE"))

    def test_vulkan_default_autotune_db_discovery_and_optout_markers(self) -> None:
        vk_src = (_ts.REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
        for tok in ("SANDRUNE_DISABLE_AUTOTUNE_DB", "XDG_CACHE_HOME", "/sandrune/autotune_db.json", "is_regular_file"):
            self.assertIn(tok, vk_src)

    def test_cli_serve_executes_autoconfig_ple_and_sidecar_drafter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for exe in ("llama-server", "llama-bench"):
                p = bin_dir / exe
                p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)
            model_p = root / "Qwen4-35B-A3B-Q4_K_M.gguf"
            ple_p = root / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
            _write_test_gguf(model_p, arch="qwen4exp", layers=40, vocab=248320)
            _write_test_gguf(ple_p, arch="qwen4exp", layers=40, vocab=248320, tensor_name="per_layer_token_embd.weight")
            _write_test_gguf(root / "dflash2-Qwen4-35B-A3B-Q8_0.gguf", arch="dflash2", layers=4, vocab=248320)
            env = {"SANDRUNE_BIN_DIR": str(bin_dir)}
            proc = _ts.run_cli(["serve", str(model_p), "--alias", "q4test", "--dry-run"], env=env, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("SV-13 universal autoconfig", proc.stderr)
            self.assertNotIn("SV-13 universal autoconfig skipped", proc.stderr)
            for needle in ('"--ple"', ple_p.name, '"--model-draft"', "dflash2-Qwen4-35B-A3B-Q8_0.gguf", '"--spec-type" "draft-dflash2"', "SANDRUNE_PIPELINE_CACHE="):
                self.assertIn(needle, proc.stdout)
            for bad in ("SANDRUNE_DRAFT_VOCAB_LIMIT=", "SANDRUNE_TARGET_VOCAB_LIMIT="):
                self.assertNotIn(bad, proc.stdout)
            pruned_p = root / "Qwen4-35B-A3B-REAP-E176-Healed-16GB.gguf"
            _write_test_gguf(pruned_p, arch="qwen4exp", layers=40, vocab=248320)
            p2 = _ts.run_cli(["serve", str(pruned_p), "--alias", "q4pruned", "--dry-run"], env=env, timeout=15)
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertNotIn('"--model-draft"', p2.stdout)
            self.assertIn('"--ple"', p2.stdout)

    def test_dflash2_non_reap_192e_and_dspark_bw_gate(self) -> None:
        import autoconfig_serve as ac
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q4 = root / "Qwen4-35B-A3B-12GB-IQ2XXS-192E-Multi-00001-of-00002.gguf"
            _write_test_gguf(q4, arch="qwen4exp", layers=40, vocab=248320)
            _write_test_gguf(root / "dflash2-Qwen4-35B-A3B-Q8_0.gguf", arch="dflash", layers=5, vocab=248320)
            res = ac.plan_sidecar_drafter({"arch": "qwen4exp", "vocab": 248320, "is_moe": True, "model_gib": 9.8, "expert_gib": 6.0}, q4, safe_budget_gib=14.0, kv_gib=0.5, host_mem_bw_gbs=102.0)
            self.assertTrue(res["detected"])
            self.assertEqual(res["spec_type"], "draft-dflash2")
            for tok in ("--spec-draft-n-max", "3", "--spec-draft-p-min", "0.55"):
                self.assertIn(tok, res["flags"])
            ink = root / "Inkling-2-Mini-UD-Q2_K_XL.gguf"
            _write_test_gguf(ink, arch="inkling2_loop", layers=16, vocab=201024)
            _write_test_gguf(root / "dspark-Inkling-2-Mini-Q8_0.gguf", arch="dflash", layers=3, vocab=201024)
            geom = {"arch": "inkling2_loop", "vocab": 201024, "is_moe": True, "model_gib": 8.5, "expert_gib": 5.0}
            self.assertFalse(ac.plan_sidecar_drafter(geom, ink, safe_budget_gib=12.0, kv_gib=0.5, host_mem_bw_gbs=60.0)["detected"])
            fast = ac.plan_sidecar_drafter(geom, ink, safe_budget_gib=12.0, kv_gib=0.5, host_mem_bw_gbs=168.7)
            self.assertTrue(fast["detected"])
            self.assertEqual(fast["spec_type"], "draft-dspark")

    def test_bench_refuses_competing_inference_process_by_default(self) -> None:
        cli_mod = _ts.load_cli_module("sandrune_cli_excl_test")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fb = bin_dir / "llama-bench"
            fb.write_text("#!/bin/sh\necho '| model | t/s |'\n", encoding="utf-8")
            fb.chmod(0o755)
            model_p = root / "dummy.gguf"
            model_p.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
            ns = argparse.Namespace(
                model=str(model_p), device="auto", pp="16", tg=8, reps=1, timeout=30,
                compare_stock=False, ablate=None, baseline_bin=None, ab_pairs=1,
                abba=False, max_regression_pct=3.0, no_lock=True, allow_contended=False,
                seed=42, no_cache=False, coopmat=False, extra=[],
            )
            fake_procs = [{"pid": 99999, "kind": "llama-server", "cmd": "llama-server -m other.gguf"}]
            with mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": str(bin_dir)}), \
                 mock.patch.object(cli_mod, "_list_active_inference_processes", return_value=fake_procs), \
                 mock.patch.object(cli_mod, "get_vulkan_summary", return_value={"device": "Apple M4", "driver": "Metal", "all_devices": [], "selected_id": None, "coopmat": False}), \
                 mock.patch.object(cli_mod, "get_live_vram_guard_gib", return_value={"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": [99999]}), \
                 self.assertRaises(SystemExit) as cm:
                cli_mod.cmd_bench(ns)
            self.assertIn("refusing to benchmark", str(cm.exception))
            self.assertIn("llama-server(pid=99999)", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
