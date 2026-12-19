#!/usr/bin/env python3
"""Unit tests for v0.9.1 inference-optimisation levers in SandRunes."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_recommender as mr  # noqa: E402
import roofline_ceiling as rc  # noqa: E402

CLI_PATH = TOOLS_DIR / "sandrune"


def _load_cli():
    loader = importlib.machinery.SourceFileLoader("sandrune_cli_levers_test", str(CLI_PATH))
    spec = importlib.util.spec_from_loader("sandrune_cli_levers_test", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    meta: list[tuple[str, int, object]],
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> None:
    """Write a valid minimal GGUF v3 file with exact header + tensor descriptors."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, vtype, val in meta:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            buf += _pack_gguf_str(str(val))
        elif vtype == 4:
            buf += struct.pack("<I", int(val))
        elif vtype == 10:
            buf += struct.pack("<Q", int(val))
        else:
            raise ValueError(f"unsupported vtype {vtype}")
    offset = 0
    for name, dims, gtype in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, offset)
        offset += rc._tensor_nbytes(dims, gtype)
    path.write_bytes(bytes(buf))


class TestInferenceOptimisationLevers(unittest.TestCase):
    def test_exact_gguf_tensor_ceiling_dense_and_moe_and_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_p = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
            draft_p = root / "Muse-Glimmer-1.5-DFlash2.gguf"

            # Muse-Glimmer-like SWA dense model with 52 layers, 4096 embd, 256k vocab
            _write_synthetic_gguf(
                model_p,
                meta=[
                    ("general.architecture", 8, "muse_glimmer"),
                    ("muse_glimmer.block_count", 4, 52),
                    ("muse_glimmer.embedding_length", 4, 6656),
                    ("muse_glimmer.attention.head_count", 4, 52),
                    ("muse_glimmer.attention.head_count_kv", 4, 4),
                    ("muse_glimmer.attention.key_length", 4, 128),
                    ("muse_glimmer.attention.value_length", 4, 128),
                    ("muse_glimmer.attention.sliding_window", 4, 1024),
                    ("muse_glimmer.full_attention_interval", 4, 4),
                ],
                tensors=[
                    # dense body (Q4_K: 256 el -> 144 B): 4096 * 4096 = 16,777,216 el -> 9,437,184 B
                    ("blk.0.attn_q.weight", (4096, 4096), 12),
                    # lm_head (Q6_K: 256 el -> 210 B): 4096 * 131072 = 536,870,912 el -> 440,401,920 B
                    ("output.weight", (4096, 131072), 14),
                    # vision encoder excluded from text decode
                    ("v.blk.0.attn.weight", (1024, 1024), 1),
                ],
            )
            # DFlash-2 draft shares target lm_head (no output.weight)
            _write_synthetic_gguf(
                draft_p,
                meta=[("general.architecture", 8, "dflash")],
                tensors=[
                    ("blk.0.attn_q.weight", (4096, 4096), 1),  # 33,554,432 B
                ],
            )

            res = rc.compute_gguf_ceiling(
                model_p,
                bw_gbs=120.0,
                ctx=8192,
                kv_type="auto",
                draft_path=draft_p,
                accept_len=4.0,
            )
            self.assertEqual(res["arch"], "muse_glimmer")
            self.assertEqual(res["n_vocab"], 131072)
            # Tiny SWA KV (<= 0.60 GiB) -> auto picks lossless f16
            self.assertEqual(res["kv_type"], "f16")
            self.assertLess(res["kv_full_gib"], 0.35)
            # Vision tensor excluded from bytes_per_token
            self.assertGreater(res["vision_gb"], 0.0)
            self.assertIsNotNone(res["decode_ceiling_tps"])
            self.assertIsNotNone(res["speculative"])
            self.assertTrue(res["speculative"]["shared_lm_head"])

            # Now prune draft vocab to 32768 (4x smaller shared lm_head in draft step)
            res_pruned = rc.compute_gguf_ceiling(
                model_p,
                bw_gbs=120.0,
                ctx=8192,
                kv_type="auto",
                draft_path=draft_p,
                accept_len=4.0,
                draft_vocab_limit=32768,
            )
            self.assertLess(
                res_pruned["speculative"]["draft_step_gb"],
                res["speculative"]["draft_step_gb"],
            )
            self.assertGreater(
                res_pruned["speculative"]["spec_ceiling_tps"],
                res["speculative"]["spec_ceiling_tps"],
            )

    def test_tiny_kv_auto_f16_vs_large_kv_q8_0(self) -> None:
        muse_meta = {
            "general.architecture": "muse_glimmer",
            "muse_glimmer.block_count": 52,
            "muse_glimmer.embedding_length": 6656,
            "muse_glimmer.attention.head_count": 52,
            "muse_glimmer.attention.head_count_kv": 4,
            "muse_glimmer.attention.key_length": 128,
            "muse_glimmer.attention.value_length": 128,
            "muse_glimmer.attention.sliding_window": 1024,
            "muse_glimmer.full_attention_interval": 4,
        }
        kv, kv_gib, reason = rc.recommend_serve_kv_type(muse_meta, 11.82, 16384, 18.0, requested_kv="auto")
        self.assertEqual(kv, "f16")
        self.assertEqual(reason, "auto_tiny_kv_f16")
        self.assertLess(kv_gib, 0.60)

        # Standard 64-layer full-attention dense model at 32K ctx has large KV -> stays q8_0
        large_meta = {
            "general.architecture": "llama",
            "llama.block_count": 64,
            "llama.embedding_length": 8192,
            "llama.attention.head_count": 64,
            "llama.attention.head_count_kv": 8,
            "llama.attention.key_length": 128,
            "llama.attention.value_length": 128,
        }
        kv2, kv2_gib, reason2 = rc.recommend_serve_kv_type(large_meta, 20.0, 32768, 48.0, requested_kv="auto")
        self.assertEqual(kv2, "q8_0")
        self.assertEqual(reason2, "auto_q8_0")
        self.assertGreater(kv2_gib, 0.50)

        # Recommender auto prefers f16 KV on Muse-Glimmer-1.5 when it fits cleanly on 24 GiB M4
        hw = mr.build_hardware_profile(
            vk={"device": "Apple M4", "driver": "Metal", "coopmat": True},
            mem={"total": 24.0, "available": 20.0},
            vram_guard={"backend": "none", "free_gib": None, "total_gib": None},
            platform_name="darwin",
        )
        res = mr.recommend_models(hw, task="coding", min_tps=5.0, ctx=8192, kv_type="auto", top=10)
        muse_picks = [c for c in res["recommendations"] if c.get("model_id") == "muse-glimmer-1.5-30b" or "muse-glimmer-1.5" in str(c.get("name", "")).lower()]
        self.assertTrue(muse_picks, "Muse-Glimmer-1.5 should fit on 24 GiB M4")
        self.assertEqual(muse_picks[0]["kv_type"], "f16")

    def test_abba_dominance_gate_strict_rules(self) -> None:
        # Clear win: B beats both A1 and A2 on tg64, neutral on pp512
        win = rc.evaluate_abba_dominance(
            {"pp512": 100.0, "tg64": 20.0},
            {"pp512": 100.5, "tg64": 23.0},
            {"pp512": 99.8, "tg64": 23.4},
            {"pp512": 100.2, "tg64": 20.4},
        )
        self.assertEqual(win["verdict"], "PASS_WIN")
        self.assertEqual(win["metrics"]["tg64"]["status"], "WIN")
        self.assertTrue(win["metrics"]["tg64"]["beats_both_controls"])

        # Thermal drift false positive: B beats mean(A1, A2) but NOT max(A1, A2) -> HOLD
        hold = rc.evaluate_abba_dominance(
            {"tg64": 24.0},
            {"tg64": 23.0},
            {"tg64": 23.2},
            {"tg64": 20.0},
        )
        self.assertEqual(hold["verdict"], "HOLD_NO_DOMINANCE")
        self.assertFalse(hold["metrics"]["tg64"]["beats_both_controls"])

        # Regression > 3% on pp512 fails even if tg64 wins
        fail = rc.evaluate_abba_dominance(
            {"pp512": 100.0, "tg64": 20.0},
            {"pp512": 94.0, "tg64": 22.0},
            {"pp512": 95.0, "tg64": 22.5},
            {"pp512": 100.0, "tg64": 20.1},
        )
        self.assertEqual(fail["verdict"], "FAIL_REGRESSION")
        self.assertEqual(fail["metrics"]["pp512"]["status"], "REGRESSION")

    def test_macos_iogpu_wired_limit_helper(self) -> None:
        with mock.patch.object(rc.sys, "platform", "darwin"):
            fake_proc = mock.MagicMock(returncode=0, stdout="0\n")
            with mock.patch.object(rc.subprocess, "run", return_value=fake_proc):
                info = rc.get_macos_iogpu_wired_limit(16.0)
            assert info is not None
            self.assertEqual(info["configured_mb"], 0)
            self.assertTrue(info["is_default"])
            self.assertEqual(info["effective_gib"], 12.0)
            self.assertEqual(info["recommended_max_mb"], 14336)

            fake_proc2 = mock.MagicMock(returncode=0, stdout="14336\n")
            with mock.patch.object(rc.subprocess, "run", return_value=fake_proc2):
                info2 = rc.get_macos_iogpu_wired_limit(16.0)
            assert info2 is not None
            self.assertFalse(info2["is_default"])
            self.assertEqual(info2["effective_gib"], 14.0)

        with mock.patch.object(rc.sys, "platform", "linux"):
            self.assertIsNone(rc.get_macos_iogpu_wired_limit(16.0))

    def test_cli_ceiling_and_serve_draft_vocab_limit_and_auto_kv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_p = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
            draft_p = root / "Muse-DFlash2.gguf"
            _write_synthetic_gguf(
                model_p,
                meta=[
                    ("general.architecture", 8, "muse_glimmer"),
                    ("muse_glimmer.block_count", 4, 52),
                    ("muse_glimmer.embedding_length", 4, 6656),
                    ("muse_glimmer.attention.head_count", 4, 52),
                    ("muse_glimmer.attention.head_count_kv", 4, 4),
                    ("muse_glimmer.attention.key_length", 4, 128),
                    ("muse_glimmer.attention.value_length", 4, 128),
                    ("muse_glimmer.attention.sliding_window", 4, 1024),
                    ("muse_glimmer.full_attention_interval", 4, 4),
                ],
                tensors=[
                    ("blk.0.attn_q.weight", (4096, 4096), 12),
                    ("output.weight", (4096, 65536), 14),
                ],
            )
            _write_synthetic_gguf(
                draft_p,
                meta=[("general.architecture", 8, "dflash")],
                tensors=[("blk.0.attn_q.weight", (4096, 4096), 1)],
            )

            # 1. `sandrune ceiling --json`
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "ceiling",
                    str(model_p),
                    "--draft-model",
                    str(draft_p),
                    "--draft-vocab-limit",
                    "16384",
                    "--bw-gbs",
                    "120",
                    "--json",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["kv_type"], "f16")
            self.assertEqual(payload["speculative"]["draft_vocab_limit"], 16384)

            # 2. `sandrune serve --draft-vocab-limit` without `--draft-model` must fail closed
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "serve",
                    str(model_p),
                    "--alias",
                    "muse-test",
                    "--draft-vocab-limit",
                    "32768",
                    "--dry-run",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertIn("--draft-vocab-limit requires --draft-model", proc_bad.stderr)

            # 3. `sandrune serve --draft-model ... --draft-vocab-limit 32768 --dry-run` emits env + auto f16 KV
            bin_dir = root / "bin"
            bin_dir.mkdir()
            fake_srv = bin_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_srv.chmod(0o755)
            env = dict(**{k: v for k, v in dict(__import__("os").environ).items()}, SANDRUNE_BIN_DIR=str(bin_dir))
            proc_ok = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "serve",
                    str(model_p),
                    "--alias",
                    "muse-test",
                    "--draft-model",
                    str(draft_p),
                    "--draft-vocab-limit",
                    "32768",
                    "--dry-run",
                ],
                text=True,
                capture_output=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
            self.assertIn("SANDRUNE_DRAFT_VOCAB_LIMIT=32768", proc_ok.stdout)
            self.assertIn('"-ctk" "f16" "-ctv" "f16"', proc_ok.stdout)


if __name__ == "__main__":
    unittest.main()
