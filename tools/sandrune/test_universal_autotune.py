#!/usr/bin/env python3
"""Tests for universal autotune discovery, CLI autoconfig/autotune/receipt, and Vulkan DB hooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO / "tools" / "sandrune"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import silicon_receipt  # noqa: E402


def _write_test_gguf(path: Path, *, arch: str, layers: int = 8, vocab: int = 152064, tensor_name: bytes = b"token_embd.weight") -> None:
    import struct

    def _pack_kv_str(k: str, v: str) -> bytes:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb

    def _pack_kv_u32(k: str, v: int) -> bytes:
        kb = k.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 4) + struct.pack("<I", v)

    kvs = [
        _pack_kv_str("general.architecture", arch),
        _pack_kv_u32(f"{arch}.block_count", layers),
        _pack_kv_u32(f"{arch}.attention.head_count", 16),
        _pack_kv_u32(f"{arch}.attention.head_count_kv", 4),
        _pack_kv_u32(f"{arch}.embedding_length", 2048),
        _pack_kv_u32(f"{arch}.attention.key_length", 128),
        _pack_kv_u32(f"{arch}.attention.value_length", 128),
    ]
    tinfo = (
        struct.pack("<Q", len(tensor_name))
        + tensor_name
        + struct.pack("<I", 2)
        + struct.pack("<QQ", 2048, vocab)
        + struct.pack("<II", 0, 0)  # F32, offset 0
    )
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kvs)) + b"".join(kvs) + tinfo
    path.write_bytes(header + b"\x00" * 4096)


class TestUniversalAutotuneAndReceipts(unittest.TestCase):
    def test_autotune_db_path_resolution(self) -> None:
        self.assertEqual(
            silicon_receipt.autotune_db_path({"XDG_CACHE_HOME": "/tmp/xc", "HOME": "/tmp/h"}, platform_name="linux"),
            "/tmp/xc/sandrune/autotune_db.json",
        )
        self.assertEqual(
            silicon_receipt.autotune_db_path({"HOME": "/tmp/h"}, platform_name="darwin"),
            "/tmp/h/.cache/sandrune/autotune_db.json",
        )
        self.assertEqual(
            silicon_receipt.autotune_db_path({"LOCALAPPDATA": "C:/AppData"}, platform_name="win32"),
            os.path.join("C:/AppData", "sandrune", "autotune_db.json"),
        )
        self.assertIsNone(silicon_receipt.autotune_db_path({}, platform_name="linux"))

    def test_receipt_sanitizer_blocks_leaks(self) -> None:
        for bad in (
            {"x": "/Users/alice/models"},
            {"x": "/home/bob/cache"},
            {"x": "192.168.1.50"},
            {"x": "aa:bb:cc:dd:ee:ff"},
        ):
            with self.assertRaises(ValueError):
                silicon_receipt.sanitize_and_validate_receipt(bad)

    def test_live_silicon_receipt_is_sanitized(self) -> None:
        receipt = silicon_receipt.make_receipt()
        self.assertEqual(receipt["schema"], "sandrune.silicon_receipt.v1")
        self.assertIn("os", receipt)
        self.assertIn("arch", receipt)
        self.assertIsInstance(receipt["simd_features"], list)
        self.assertIsInstance(receipt["gpu_backend"], list)
        self.assertEqual(receipt["autotune_db_path"], "sandrune/autotune_db.json")
        # Must never contain current username or home path.
        blob = json.dumps(receipt, sort_keys=True)
        self.assertNotIn("/Users/", blob)
        self.assertNotIn("/home/", blob)

    def test_cli_receipt_and_autotune_dry_run(self) -> None:
        cli = str(TOOLS_DIR / "sandrune")
        r1 = subprocess.run([sys.executable, cli, "receipt", "--json"], capture_output=True, text=True, check=True)
        data1 = json.loads(r1.stdout)
        self.assertEqual(data1["schema"], "sandrune.silicon_receipt.v1")

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "receipt.json"
            subprocess.run([sys.executable, cli, "silicon-receipt", "--json", "--out", str(out_file)], check=True)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8"))["schema"], "sandrune.silicon_receipt.v1")

        r2 = subprocess.run(
            [sys.executable, cli, "autotune", "--profile", "apple_agx_m1", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data2 = json.loads(r2.stdout)
        self.assertEqual(data2["schema"], "sandrune.autotune_preview.v1")
        self.assertTrue(data2["dry_run"])
        self.assertGreater(data2["candidate_count"], 0)
        for cand in data2["candidates"]:
            self.assertEqual(cand["status"], "CANDIDATE_UNVERIFIED")
            self.assertEqual(cand["verdict"], "INCONCLUSIVE")

    def test_vulkan_default_autotune_db_discovery_and_optout_markers(self) -> None:
        vk_src = (REPO / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").read_text(encoding="utf-8")
        self.assertIn("SANDRUNE_DISABLE_AUTOTUNE_DB", vk_src)
        self.assertIn("XDG_CACHE_HOME", vk_src)
        self.assertIn("/sandrune/autotune_db.json", vk_src)
        self.assertIn("is_regular_file", vk_src)

    def test_cli_serve_executes_autoconfig_ple_and_sidecar_drafter(self) -> None:
        """Executable integration test proving default `sandrune serve` actually runs autoconfig_serve."""
        _write_gguf = _write_test_gguf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_srv = bin_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_srv.chmod(0o755)
            fake_bench = bin_dir / "llama-bench"
            fake_bench.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bench.chmod(0o755)

            model_p = root / "Qwen4-35B-A3B-Q4_K_M.gguf"
            _write_gguf(model_p, arch="qwen4exp", layers=40, vocab=248320)
            ple_p = root / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
            _write_gguf(ple_p, arch="qwen4exp", layers=40, vocab=248320, tensor_name=b"per_layer_token_embd.weight")
            draft_p = root / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
            _write_gguf(draft_p, arch="dflash2", layers=4, vocab=248320)

            env = dict(os.environ)
            env["SANDRUNE_BIN_DIR"] = str(bin_dir)
            cli = str(TOOLS_DIR / "sandrune")
            proc = subprocess.run(
                [sys.executable, cli, "serve", str(model_p), "--alias", "q4test", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Must actually invoke SV-13 autoconfig (previously silently skipped because --recipe defaulted to "off").
            self.assertIn("SV-13 universal autoconfig", proc.stderr)
            self.assertNotIn("SV-13 universal autoconfig skipped", proc.stderr)
            # Must auto-attach sibling PLE and matching DFlash-2 drafter without truncating BPE vocab by default.
            self.assertIn('"--ple"', proc.stdout)
            self.assertIn(ple_p.name, proc.stdout)
            self.assertIn('"--model-draft"', proc.stdout)
            self.assertIn(draft_p.name, proc.stdout)
            self.assertIn('"--spec-type" "draft-dflash2"', proc.stdout)
            self.assertNotIn("SANDRUNE_DRAFT_VOCAB_LIMIT=", proc.stdout)
            self.assertNotIn("SANDRUNE_TARGET_VOCAB_LIMIT=", proc.stdout)
            self.assertIn("SANDRUNE_PIPELINE_CACHE=", proc.stdout)

            # Pruned-expert target must NOT auto-attach an unpruned sibling DFlash-2 drafter.
            pruned_p = root / "Qwen4-35B-A3B-REAP-E176-Healed-16GB.gguf"
            _write_gguf(pruned_p, arch="qwen4exp", layers=40, vocab=248320)
            proc_pruned = subprocess.run(
                [sys.executable, cli, "serve", str(pruned_p), "--alias", "q4pruned", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc_pruned.returncode, 0, proc_pruned.stderr)
            self.assertNotIn('"--model-draft"', proc_pruned.stdout)
            self.assertIn('"--ple"', proc_pruned.stdout)

    def test_dflash2_non_reap_192e_and_dspark_bw_gate(self) -> None:
        import autoconfig_serve as ac
        _write_gguf = _write_test_gguf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q4_192 = root / "Qwen4-35B-A3B-12GB-IQ2XXS-192E-Multi-00001-of-00002.gguf"
            _write_gguf(q4_192, arch="qwen4exp", layers=40, vocab=248320)
            q4_draft = root / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
            _write_gguf(q4_draft, arch="dflash", layers=5, vocab=248320)
            geom_q4 = {
                "arch": "qwen4exp", "vocab": 248320, "is_moe": True,
                "model_gib": 9.8, "expert_gib": 6.0,
            }
            res_q4 = ac.plan_sidecar_drafter(
                geom_q4, q4_192, safe_budget_gib=14.0, kv_gib=0.5, host_mem_bw_gbs=102.0
            )
            self.assertTrue(res_q4["detected"])
            self.assertEqual(res_q4["spec_type"], "draft-dflash2")
            self.assertIn("--spec-draft-n-max", res_q4["flags"])
            self.assertIn("3", res_q4["flags"])
            self.assertIn("--spec-draft-p-min", res_q4["flags"])
            self.assertIn("0.55", res_q4["flags"])

            # Verify Inkling-2-Mini (inkling2_loop) skips DSpark below 100 GB/s (Steam Deck)
            # and attaches on >= 100 GB/s hosts.
            ink = root / "Inkling-2-Mini-UD-Q2_K_XL.gguf"
            _write_gguf(ink, arch="inkling2_loop", layers=16, vocab=201024)
            ink_draft = root / "dspark-Inkling-2-Mini-Q8_0.gguf"
            _write_gguf(ink_draft, arch="dflash", layers=3, vocab=201024)
            geom_ink = {
                "arch": "inkling2_loop", "vocab": 201024, "is_moe": True,
                "model_gib": 8.5, "expert_gib": 5.0,
            }
            res_deck = ac.plan_sidecar_drafter(
                geom_ink, ink, safe_budget_gib=12.0, kv_gib=0.5, host_mem_bw_gbs=60.0
            )
            self.assertFalse(res_deck["detected"])
            res_fast = ac.plan_sidecar_drafter(
                geom_ink, ink, safe_budget_gib=12.0, kv_gib=0.5, host_mem_bw_gbs=168.7
            )
            self.assertTrue(res_fast["detected"])
            self.assertEqual(res_fast["spec_type"], "draft-dspark")

    def test_bench_refuses_competing_inference_process_by_default(self) -> None:
        """Executable test proving `sandrune bench` fails closed when another LLM is running."""
        import importlib.machinery
        import importlib.util
        from unittest import mock

        cli_path = TOOLS_DIR / "sandrune"
        loader = importlib.machinery.SourceFileLoader("sandrune_cli_excl_test", str(cli_path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        cli_mod = importlib.util.module_from_spec(spec)
        loader.exec_module(cli_mod)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_bench = bin_dir / "llama-bench"
            fake_bench.write_text("#!/bin/sh\necho '| model | t/s |'\n", encoding="utf-8")
            fake_bench.chmod(0o755)
            model_p = root / "dummy.gguf"
            model_p.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)

            import argparse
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
                 mock.patch.object(cli_mod, "get_live_vram_guard_gib", return_value={"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": [99999]}):
                with self.assertRaises(SystemExit) as cm:
                    cli_mod.cmd_bench(ns)
            self.assertIn("refusing to benchmark", str(cm.exception))
            self.assertIn("llama-server(pid=99999)", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
