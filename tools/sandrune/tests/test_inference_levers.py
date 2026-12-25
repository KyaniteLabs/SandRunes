#!/usr/bin/env python3
"""Unit tests for v0.9.1 inference-optimisation levers in SandRunes."""

from __future__ import annotations

import argparse
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_recommender as mr  # noqa: E402
import roofline_ceiling as rc  # noqa: E402
import serve_recipes as sr  # noqa: E402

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

    def test_ple_embedding_tables_excluded_from_dense_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_p = Path(td) / "qwen4-ple.gguf"
            draft_p = Path(td) / "dflash.gguf"
            _write_synthetic_gguf(
                model_p,
                meta=[
                    ("general.architecture", 8, "qwen4"),
                    ("qwen4.block_count", 4, 4),
                    ("qwen4.embedding_length", 4, 2048),
                    ("qwen4.attention.head_count", 4, 16),
                    ("qwen4.attention.head_count_kv", 4, 4),
                    ("qwen4.attention.key_length", 4, 128),
                    ("qwen4.attention.value_length", 4, 128),
                    ("qwen4.expert_count", 4, 8),
                    ("qwen4.expert_used_count", 4, 2),
                ],
                tensors=[
                    # dense body (Q4_K: 256 el -> 144 B): 4096 * 4096 -> 9,437,184 B
                    ("blk.0.attn_q.weight", (4096, 4096), 12),
                    # dense norm/proj tensors containing token_embd must stay in dense_bytes
                    ("token_embd_norm.weight", (2048,), 0),
                    ("token_embd_proj.weight", (2048, 256), 1),
                    # routed MoE experts
                    ("blk.0.ffn_gate_exps.weight", (2048, 512, 8), 12),
                    # lm_head (Q6_K: 256 el -> 210 B)
                    ("output.weight", (2048, 131072), 14),
                    # standard input embedding table (excluded from dense_bytes)
                    ("token_embd.weight", (2048, 131072), 12),
                    # huge PLE / auxiliary lookup tables (must be tracked in ple_embd_gb, NOT dense_bytes)
                    ("per_layer_token_embd.weight", (4096, 262144), 1),  # 2,147,483,648 B
                    ("blk.0.per_layer_token_embd.weight", (1024, 131072), 1),  # 268,435,456 B
                    ("aux.token_embd.weight", (512, 131072), 1),  # 134,217,728 B
                ],
            )
            _write_synthetic_gguf(
                draft_p,
                meta=[("general.architecture", 8, "dflash")],
                tensors=[("blk.0.attn_q.weight", (2048, 2048), 1)],
            )

            res = rc.compute_gguf_ceiling(
                model_p,
                bw_gbs=120.0,
                ctx=8192,
                kv_type="q8_0",
                draft_path=draft_p,
                accept_len=3.0,
            )
            # Expected dense bytes: blk.0.attn_q (9,437,184) + token_embd_norm (8,192) + token_embd_proj (1,048,576)
            expected_dense_bytes = 9_437_184 + 8_192 + 1_048_576
            expected_ple_bytes = 2_147_483_648 + 268_435_456 + 134_217_728
            self.assertEqual(res["dense_gb"], round(expected_dense_bytes / 1e9, 3))
            self.assertEqual(res["ple_embd_gb"], round(expected_ple_bytes / 1e9, 3))
            self.assertLess(res["bytes_per_token_gb"], 0.5)
            self.assertGreater(res["decode_ceiling_tps"], 200.0)
            self.assertLess(res["speculative"]["bytes_per_emitted_token_gb"], 0.5)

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

            # 4. SP-09: the cap is drafter-wide, so a non-DFlash spec type still exports the env
            proc_eagle = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "serve",
                    str(model_p),
                    "--alias",
                    "muse-test",
                    "--draft-model",
                    str(draft_p),
                    "--spec-type",
                    "draft-eagle3",
                    "--draft-vocab-limit",
                    "16384",
                    "--dry-run",
                ],
                text=True,
                capture_output=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc_eagle.returncode, 0, proc_eagle.stderr)
            self.assertIn("SANDRUNE_DRAFT_VOCAB_LIMIT=16384", proc_eagle.stdout)
            self.assertIn('"--spec-type" "draft-eagle3"', proc_eagle.stdout)


MUSE_SERVE_META = [
    ("general.architecture", 8, "muse_glimmer"),
    ("muse_glimmer.block_count", 4, 52),
    ("muse_glimmer.embedding_length", 4, 6656),
    ("muse_glimmer.attention.head_count", 4, 52),
    ("muse_glimmer.attention.head_count_kv", 4, 4),
    ("muse_glimmer.attention.key_length", 4, 128),
    ("muse_glimmer.attention.value_length", 4, 128),
    ("muse_glimmer.attention.sliding_window", 4, 1024),
    ("muse_glimmer.full_attention_interval", 4, 4),
]


class TestServePlanners(unittest.TestCase):
    """Pure-function tests for the SV-01 serve lever planners (no host access)."""

    def test_parallel_bounds_and_total_ctx_split(self) -> None:
        self.assertEqual(rc.plan_serve_parallel(16384, 1), 1)
        self.assertEqual(rc.plan_serve_parallel(16384, 16), 16)
        for bad in (0, -1, 17):
            with self.assertRaises(ValueError):
                rc.plan_serve_parallel(16384, bad)
        # --ctx is the total: 1024 / 8 = 128 tokens per slot is refused
        with self.assertRaises(ValueError) as cm:
            rc.plan_serve_parallel(1024, 8)
        self.assertIn("per slot", str(cm.exception))
        self.assertEqual(rc.plan_serve_parallel(2048, 8), 8)

    def test_cache_ram_auto_is_bounded_and_turns_off_without_headroom(self) -> None:
        # Large headroom: capped at 2048 MiB (never unbounded)
        mib, why = rc.plan_serve_cache_ram(40.0, "auto")
        self.assertEqual((mib, why), (2048, "auto_bounded"))
        # Moderate headroom: half of it, 64 MiB aligned
        mib, why = rc.plan_serve_cache_ram(1.5, "auto")
        self.assertEqual(why, "auto_bounded")
        self.assertEqual(mib, 768)
        self.assertEqual(mib % 64, 0)
        # Less than 2x the 256 MiB floor -> prompt cache stays off (the old hardcoded 0 only when it must be)
        self.assertEqual(rc.plan_serve_cache_ram(0.4, "auto"), (0, "auto_off_no_headroom"))
        self.assertEqual(rc.plan_serve_cache_ram(-3.0, "auto"), (0, "auto_off_no_headroom"))
        self.assertEqual(rc.plan_serve_cache_ram(1.5, None)[1], "auto_bounded")

    def test_cache_ram_explicit_values_fail_closed(self) -> None:
        self.assertEqual(rc.plan_serve_cache_ram(0.0, 0), (0, "explicit_off"))
        self.assertEqual(rc.plan_serve_cache_ram(2.0, "512"), (512, "explicit"))
        with self.assertRaises(ValueError) as cm:
            rc.plan_serve_cache_ram(1.0, -1)
        self.assertIn("unbounded", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            rc.plan_serve_cache_ram(1.0, 2048)  # > 1024 MiB headroom
        self.assertIn("exceeds the safe headroom", str(cm.exception))
        with self.assertRaises(ValueError):
            rc.plan_serve_cache_ram(1.0, "lots")

    def test_headroom_accounts_for_weights_kv_and_overhead(self) -> None:
        h = rc.serve_headroom_gib(10.0, 0.5, 12.0)
        self.assertAlmostEqual(h, 12.0 - (10.0 + 0.5 + 0.5), places=6)  # overhead = 5% of weights
        self.assertLess(rc.serve_headroom_gib(12.0, 0.5, 12.0), 0.0)
        # discrete GPU: weights live in VRAM, only host overhead + 1 GiB are reserved
        self.assertAlmostEqual(rc.serve_headroom_gib(30.0, 5.0, 16.0, host_only_budget=True), 16.0 - 1.5 - 1.0, places=6)

    def test_kv_estimate_grows_with_slots_and_ubatch_only_in_swa_ring(self) -> None:
        meta = {k: v for k, _t, v in MUSE_SERVE_META}
        base = rc.estimate_gguf_kv_gib(meta, 16384, "f16")
        self.assertEqual(rc.estimate_gguf_kv_gib(meta, 16384, "f16", n_seq=1), base)
        multi = rc.estimate_gguf_kv_gib(meta, 16384, "f16", n_seq=4, ubatch=128)
        self.assertGreater(multi, base * 0.9)
        self.assertGreater(
            rc.estimate_gguf_kv_gib(meta, 16384, "f16", n_seq=8, ubatch=128),
            rc.estimate_gguf_kv_gib(meta, 16384, "f16", n_seq=2, ubatch=128),
        )
        # the SWA ring never exceeds the total context
        self.assertEqual(
            rc.estimate_gguf_kv_gib(meta, 2048, "f16", n_seq=16),
            rc.estimate_gguf_kv_gib(meta, 2048, "f16", n_seq=32),
        )
        k, g, why = rc.recommend_serve_kv_type(meta, 11.0, 16384, 18.0, requested_kv="auto", n_seq=16, ubatch=1024)
        self.assertEqual(k, "q8_0")  # many slots push the f16 estimate over the tiny-KV threshold


class TestServeLeversCli(unittest.TestCase):
    """`sandrune serve --dry-run` flag plumbing + fail-closed validation (SV-01)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name).resolve()
        cls.model = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
        cls.moe_model = root / "moe.gguf"
        cls.draft = root / "draft.gguf"
        cls.policy = root / "kv.skvp"
        tensors = [("blk.0.attn_q.weight", (4096, 4096), 12), ("output.weight", (4096, 65536), 14)]
        _write_synthetic_gguf(cls.model, meta=MUSE_SERVE_META, tensors=tensors)
        _write_synthetic_gguf(cls.moe_model, meta=MUSE_SERVE_META + [("muse_glimmer.expert_count", 4, 64)], tensors=tensors)
        _write_synthetic_gguf(cls.draft, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (4096, 4096), 1)])
        cls.policy.write_bytes(b"SKVP")
        bin_dir = root / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "llama-server"
        fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake.chmod(0o755)
        cls.env = dict(os.environ, SANDRUNE_BIN_DIR=str(bin_dir))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _serve(
        self, *extra: str, model: Path | None = None, env_override: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess:
        env = dict(self.env, **env_override) if env_override else self.env
        return subprocess.run(
            [sys.executable, str(CLI_PATH), "serve", str(model or self.model), "--alias", "t", "--dry-run", *extra],
            text=True, capture_output=True, env=env, check=False,
        )

    @staticmethod
    def _argv(proc: subprocess.CompletedProcess) -> list[str]:
        line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("ExecStart="))
        return [tok.strip('"') for tok in line[len("ExecStart="):].split(" ")]

    def test_defaults_keep_every_uma_invariant_and_bound_the_cache(self) -> None:
        proc = self._serve()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        exp_load = "mmap" if sys.platform == "darwin" else "dio"
        for flag, val in (("-np", "1"), ("-ub", "128"), ("-fa", "on"), ("--load-mode", exp_load)):
            self.assertEqual(argv[argv.index(flag) + 1], val, flag)
        for flag in ("--jinja", "--no-ui", "--no-context-shift"):
            self.assertIn(flag, argv)
        self.assertNotIn("--context-shift", argv)
        cache = int(argv[argv.index("--cache-ram") + 1])
        self.assertTrue(0 <= cache <= rc.SERVE_CACHE_RAM_AUTO_CAP_MIB, cache)  # bounded, never -1
        self.assertIn(f"INFO: prompt cache --cache-ram {cache} MiB", proc.stderr)
        self.assertIn("slots=1", proc.stderr)

    def test_every_new_flag_is_passed_through(self) -> None:
        proc = self._serve(
            "--parallel", "4", "--ctx", "16384", "--batch-size", "1024", "--ubatch-size", "256",
            "--cache-ram", "64", "--cache-reuse", "256", "--cache-idle-slots", "--ctx-checkpoints", "8",
            "--ctx-overflow", "shift", "--kv-policy", str(self.policy),
            "--draft-model", str(self.draft), "--spec-draft-n-max", "15", "--spec-draft-n-min", "2",
            "--spec-draft-p-min", "0.5", "--spec-draft-ubatch", "64", "--spec-draft-threads", "4",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        pairs = {
            "-np": "4", "-b": "1024", "-ub": "256", "--cache-ram": "64", "--cache-reuse": "256",
            "--ctx-checkpoints": "8", "--spec-draft-n-max": "15", "--spec-draft-n-min": "2",
            "--spec-draft-p-min": "0.5", "--spec-draft-n-ubatch": "64", "--spec-draft-threads": "4",
        }
        for flag, val in pairs.items():
            self.assertEqual(argv[argv.index(flag) + 1], val, flag)
        self.assertIn("--cache-idle-slots", argv)
        self.assertIn("--context-shift", argv)
        self.assertNotIn("--no-context-shift", argv)
        self.assertIn(f"SANDRUNE_KV_POLICY={self.policy}", proc.stdout)
        self.assertIn("ctx/slot=4096", proc.stderr)  # --ctx is the TOTAL, split across slots

    def test_kv16_auto_policy_env_swaps_the_auto_kv_dtype(self) -> None:
        # ctx 32768 pushes the SWA f16 KV estimate over the tiny-KV threshold: legacy auto = q8_0.
        legacy = self._serve("--ctx", "32768")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        argv = self._argv(legacy)
        self.assertEqual(argv[argv.index("-ctk") + 1], "q8_0")
        self.assertNotIn("KV policy plan:", legacy.stderr)
        off = self._serve("--ctx", "32768", env_override={"SANDRUNE_KV_AUTO_POLICY": "0"})
        self.assertEqual(self._argv(off)[self._argv(off).index("-ctk") + 1], "q8_0")
        self.assertNotIn("KV policy plan:", off.stderr)

        # Opt-in with a passing budget: the full planner picks a lossy dtype and prints the tradeoff.
        on = self._serve("--ctx", "32768", env_override={"SANDRUNE_KV_AUTO_POLICY": '{"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.97}'})
        self.assertEqual(on.returncode, 0, on.stderr)
        self.assertIn("KV policy plan: auto -> ", on.stderr)
        self.assertIn("quality gate: PASS", on.stderr)
        self.assertIn("INFO: KV-16 auto-policy (SANDRUNE_KV_AUTO_POLICY): q8_0 -> ", on.stderr)
        argv = self._argv(on)
        chosen = argv[argv.index("-ctk") + 1]
        exp_kvs = ("q8_0", "q4_0", "iq4_nl") if sys.platform == "darwin" else ("sph3_kv", "iq4_nl")
        self.assertIn(chosen, exp_kvs)  # vendor-dependent (Metal excludes SPH; AGX avoids uniform sph3_kv)
        self.assertEqual(argv[argv.index("-ctv") + 1], chosen)

        # A failing budget fails closed to lossless f16 (never silently lossy).
        fail = self._serve("--ctx", "32768", env_override={"SANDRUNE_KV_AUTO_POLICY": '{"kld": 0.90, "ppl_delta_pct": 0.2, "niah": 0.97}'})
        self.assertEqual(fail.returncode, 0, fail.stderr)
        self.assertIn("(auto_quality_gate_f16)", fail.stderr)
        argv = self._argv(fail)
        self.assertEqual(argv[argv.index("-ctk") + 1], "f16")

        # An explicit --kv-type is never overridden by the policy.
        explicit = self._serve("--ctx", "32768", "--kv-type", "q4_0", env_override={"SANDRUNE_KV_AUTO_POLICY": '{"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.97}'})
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertIn("WARN: explicit --kv-type q4_0 wins over SANDRUNE_KV_AUTO_POLICY", explicit.stderr)
        argv = self._argv(explicit)
        self.assertEqual(argv[argv.index("-ctk") + 1], "q4_0")

        # A budget-less switch is refused instead of silently failing closed.
        bad = self._serve("--ctx", "32768", env_override={"SANDRUNE_KV_AUTO_POLICY": "1"})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("ERROR: SANDRUNE_KV_AUTO_POLICY must be 0/off or a JSON quality budget", bad.stderr)

    def test_ctx_shift_alias_and_conflict(self) -> None:
        proc = self._serve("--ctx-shift")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--context-shift", self._argv(proc))
        bad = self._serve("--ctx-shift", "--ctx-overflow", "error")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("conflicts", bad.stderr)

    def test_no_cache_idle_slots_and_moe_cache_passthrough(self) -> None:
        proc = self._serve("--cache-ram", "64", "--no-cache-idle-slots", "--moe-cache-mib", "512",
                           "--moe-cache-cpu-share", "0.25", model=self.moe_model)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        self.assertIn("--no-cache-idle-slots", argv)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "512")
        self.assertEqual(argv[argv.index("--moe-cache-cpu-share") + 1], "0.25")

    def test_invalid_inputs_fail_closed(self) -> None:
        cases = [
            (("--cache-ram", "-1"), "unbounded"),
            (("--cache-ram", "lots"), "invalid --cache-ram"),
            (("--cache-ram", "999999999"), "exceeds the safe headroom"),
            (("--parallel", "0"), "invalid --parallel"),
            (("--parallel", "17"), "invalid --parallel"),
            (("--parallel", "4", "--ctx", "512"), "per slot"),
            (("--batch-size", "0"), "invalid --batch-size"),
            (("--ubatch-size", "1024", "--batch-size", "512"), "must be <="),
            (("--cache-reuse", "-5"), "invalid --cache-reuse"),
            (("--ctx-checkpoints", "65"), "invalid --ctx-checkpoints"),
            (("--cache-ram", "0", "--cache-idle-slots"), "requires a prompt cache"),
            (("--spec-draft-n-max", "8"), "require --draft-model"),
            (("--spec-draft-n-min", "9", "--spec-draft-n-max", "8", "--draft-model", str(self.draft)), "must be <="),
            (("--spec-draft-p-min", "1.5", "--draft-model", str(self.draft)), "invalid --spec-draft-p-min"),
            (("--moe-cache-mib", "64"), "requires a MoE GGUF"),
            (("--moe-cache-cpu-share", "2.0", "--moe-cache-mib", "1"), "invalid --moe-cache-cpu-share"),
            (("--kv-policy", "/nonexistent/policy.skvp"), "ERROR"),
        ]
        for extra, needle in cases:
            with self.subTest(extra=extra):
                proc = self._serve(*extra)
                self.assertNotEqual(proc.returncode, 0, f"{extra} unexpectedly succeeded")
                self.assertIn(needle, proc.stderr)

    def _run_in_process(self, *, total_gib: float, **over) -> tuple[str, str]:
        cli = _load_cli()
        ns = argparse.Namespace(
            model=str(self.model), alias="t", device="auto", host="127.0.0.1", port=8080, ctx=16384, kv_type="auto",
            mmproj=None, draft_model=None, draft_vocab_limit=None, spec_type=None, moe_k=None, moe_k_schedule=None,
            loop=None, loop_plan=None, loop_passes=None, loop_repulsion_beta=None, engram=None, sampling="off",
            profile="ac", coopmat=False, force=False, dry_run=True, start=False, foreground=False, share=False,
            share_scope="tailnet", share_token=None, share_name=None,
            parallel=1, batch_size=None, ubatch_size=None, cache_ram="auto", cache_reuse=None, cache_idle_slots=None,
            ctx_checkpoints=None, ctx_overflow=None, ctx_shift=False, kv_policy=None, moe_cache_mib=None,
            moe_cache_cpu_share=None, spec_draft_n_max=None, spec_draft_n_min=None, spec_draft_p_min=None,
            spec_draft_ubatch=None, spec_draft_threads=None,
        )
        for k, v in over.items():
            setattr(ns, k, v)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": self.env["SANDRUNE_BIN_DIR"]}), \
             mock.patch.object(cli, "get_mem_info_gib", return_value={"total": total_gib, "available": total_gib, "swap_total": 0.0, "swap_free": 0.0}), \
             mock.patch.object(cli, "get_vulkan_summary", return_value={"device": "Apple M1 Pro", "driver": "test", "all_devices": [], "selected_id": None, "coopmat": False}), \
             mock.patch.object(cli, "get_live_vram_guard_gib", return_value={"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": []}), \
             mock.patch.object(cli, "get_macsmc_telemetry", return_value={"ac_online": True, "system_w": None, "heatpipe_w": None, "fan_rpms": [], "source": "none"}), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.cmd_serve(ns)
        return out.getvalue(), err.getvalue()

    def test_16gib_uma_fit_guard_and_cache_sizing(self) -> None:
        # 16 GiB host -> MemoryHigh 12 GiB. The tiny synthetic model leaves ample headroom: cache auto-sizes at the cap.
        out, _err = self._run_in_process(total_gib=16.0)
        self.assertIn('"--cache-ram" "2048"', out)
        # 4 GiB host -> MemoryHigh 3 GiB. Auto still bounded by half the remaining headroom, never more.
        out, _err = self._run_in_process(total_gib=4.0)
        cache = int(out.split('"--cache-ram" "')[1].split('"')[0])
        self.assertLess(cache, 2048)
        self.assertEqual(cache % 64, 0)
        # An explicit cache bigger than the 4 GiB host headroom is refused, not clamped.
        with self.assertRaises(SystemExit) as cm:
            self._run_in_process(total_gib=4.0, cache_ram="4096")
        self.assertIn("exceeds the safe headroom", str(cm.exception))

    def test_worst_case_ctx_times_slots_is_refused_on_small_uma(self) -> None:
        # 3 GiB host (MemoryHigh 2): a 1M-token context split across 16 slots cannot fit weights + KV + overhead.
        with self.assertRaises(SystemExit) as cm:
            self._run_in_process(total_gib=4.0, ctx=1048576, parallel=16, kv_type="f16")
        self.assertIn("safe budget", str(cm.exception))
        # an explicit larger micro-batch is fit-checked the same way
        with self.assertRaises(SystemExit):
            self._run_in_process(total_gib=4.0, ctx=1048576, ubatch_size=4096, kv_type="f16")

    def test_slot_isolation_total_ctx_is_split_not_multiplied(self) -> None:
        out, err = self._run_in_process(total_gib=16.0, parallel=4, ctx=8192)
        self.assertIn('"-np" "4"', out)
        self.assertIn('"-c" "8192"', out)  # total context is unchanged: llama-server divides it by -np
        self.assertIn("ctx/slot=2048", err)

    def test_default_loopback_serve_pins_cors_origins_localhost(self) -> None:
        # F-1: a loopback bind must not leave llama-server at cors_origins="*" (which disables
        # the DNS-rebinding and CSRF guards); the launcher pins "localhost" by default.
        proc = self._serve()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        self.assertEqual(argv[argv.index("--cors-origins") + 1], "localhost")

    def test_all_loopback_hosts_pin_localhost_cors(self) -> None:
        for host in ("127.0.0.1", "127.0.0.2", "::1", "localhost"):
            with self.subTest(host=host):
                proc = self._serve("--host", host)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                argv = self._argv(proc)
                self.assertEqual(argv[argv.index("--cors-origins") + 1], "localhost")

    def test_explicit_cors_origins_passthrough(self) -> None:
        proc = self._serve("--cors-origins", "https://a.example,https://b.example")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        self.assertEqual(argv[argv.index("--cors-origins") + 1], "https://a.example,https://b.example")

    def test_non_loopback_serve_keeps_upstream_default_cors(self) -> None:
        # Non-loopback binds (e.g. the --share-token flows) must not be rewritten to localhost.
        proc = self._serve("--host", "0.0.0.0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("--cors-origins", self._argv(proc))

    def test_cors_origins_control_chars_fail_closed(self) -> None:
        proc = self._serve("--cors-origins", "bad\x1bcors")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("control characters", proc.stderr)

    def test_cors_origins_empty_fails_closed(self) -> None:
        proc = self._serve("--cors-origins", "   ")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--cors-origins must not be empty", proc.stderr)


class TestMacosMetalChildEnv(unittest.TestCase):
    """P3-4: the launcher exports AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 on the child env (macOS Metal)."""

    def _child_env(self, platform: str, extra: dict) -> dict:
        cli = _load_cli()
        fake_sys = types.SimpleNamespace(platform=platform)
        with mock.patch.object(cli, "sys", fake_sys), \
             mock.patch.object(cli, "_configure_vulkan_driver_env", side_effect=lambda env, **kw: env), \
             mock.patch.object(cli, "_append_darwin_vulkan_lib_dirs", lambda env: None), \
             mock.patch.dict(os.environ, {}, clear=True):
            return cli.sandrune_env(TOOLS_DIR, extra=extra, coopmat=False, allow_env_coopmat=True)

    def test_macos_sets_agx_relax_without_overriding_explicit(self) -> None:
        env = self._child_env("darwin", {})
        self.assertEqual(env.get("AGX_RELAX_CDM_CTXSTORE_TIMEOUT"), "1")
        # An explicit caller value (e.g. disabling the relax) is preserved, not overridden.
        env0 = self._child_env("darwin", {"AGX_RELAX_CDM_CTXSTORE_TIMEOUT": "0"})
        self.assertEqual(env0.get("AGX_RELAX_CDM_CTXSTORE_TIMEOUT"), "0")

    def test_non_macos_does_not_set_agx_relax(self) -> None:
        env = self._child_env("linux", {})
        self.assertNotIn("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", env)


def _spec_cfg(**over) -> dict:
    cfg = {
        "ctx": 8192,
        "kv_type": "f16",
        "w_scale": 1.0,
        "spec": {
            "n_draft": 4,
            "acceptance": 0.65,
            "draft_body_gib": 1.60,
            "draft_head_gib": 0.70,
            "draft_vocab": 32768,
            "draft_params_b": 0.8,
            "draft_sync_ms": 0.5,
            "draft_kv_mb": 24.0,
        },
    }
    cfg.update(over)
    return cfg


class TestCoupledRoofModel(unittest.TestCase):
    """TP-04 coupled W/K/A roof equations, no double counting, deterministic output."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.anchor = rc.load_device_anchors()["m1pro_hk_0x6f"]
        cls.model = rc.load_model_catalog()["muse_glimmer_1p5_30b_iq3_s"]

    def test_decode_overlap_roof_never_below_serial_floor(self) -> None:
        res = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16"})
        self.assertEqual(res["mode"], "decode")
        self.assertGreaterEqual(res["coupled_roof_tps"], res["serial_floor_tps"])
        self.assertLessEqual(res["step_ms"], res["serial_step_ms"])
        # The serial floor is the sum of every charged component (no term dropped).
        self.assertAlmostEqual(
            sum(res["component_ms"].values()), res["serial_step_ms"], places=2
        )

    def test_no_double_counting_w_and_k_track_weight_scale(self) -> None:
        base = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16", "w_scale": 1.0})
        half = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16", "w_scale": 0.5})
        # W is charged once and scales; K and A are untouched by weight scaling.
        self.assertAlmostEqual(half["component_ms"]["W"], base["component_ms"]["W"] / 2.0, places=3)
        self.assertAlmostEqual(half["component_ms"]["K"], base["component_ms"]["K"], places=6)
        self.assertAlmostEqual(half["component_ms"]["A"], base["component_ms"]["A"], places=6)

    def test_spec_verify_token_cost_and_draft_disjoint(self) -> None:
        decode = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16"})
        spec = rc.evaluate_roof(self.anchor, self.model, _spec_cfg())
        self.assertEqual(spec["mode"], "speculate")
        # Verify pass charges verify_tokens worth of KV traffic, not a single token.
        self.assertEqual(spec["verify_tokens"], 1 + 4)
        ratio = spec["component_ms"]["K"] / decode["component_ms"]["K"]
        self.assertAlmostEqual(ratio, float(spec["verify_tokens"]), places=2)
        # Draft bytes are a separate pool from target verify bytes (never summed into one metric).
        self.assertGreater(spec["draft_bytes_per_emitted_gb"], 0.0)
        self.assertGreater(spec["target_bytes_per_emitted_gb"], 0.0)
        # accept_len is capped at the number of verified tokens.
        self.assertLessEqual(spec["accept_len"], float(spec["verify_tokens"]))

    def test_draft_cost_independent_of_target_weight_scale(self) -> None:
        s1 = rc.evaluate_roof(self.anchor, self.model, _spec_cfg(w_scale=1.0))
        s2 = rc.evaluate_roof(self.anchor, self.model, _spec_cfg(w_scale=0.5))
        # Draft body/sync do not depend on the target model's weight scaling.
        self.assertAlmostEqual(s2["component_ms"]["draft"], s1["component_ms"]["draft"], places=6)
        self.assertAlmostEqual(s2["component_ms"]["W"], s1["component_ms"]["W"] / 2.0, places=3)

    def test_prefix_cache_shrinks_prefill_only(self) -> None:
        cfg0 = _spec_cfg(prompt_tokens=8192, gen_tokens=256, prefix_hit=0.0)
        cfg1 = _spec_cfg(prompt_tokens=8192, gen_tokens=256, prefix_hit=0.75)
        r0 = rc.evaluate_roof(self.anchor, self.model, cfg0)
        r1 = rc.evaluate_roof(self.anchor, self.model, cfg1)
        # Decode cost is unchanged by prefix caching; prefill and total turn time shrink.
        self.assertEqual(r1["agent_decode_ms"], r0["agent_decode_ms"])
        self.assertLess(r1["agent_prefill_ms"], r0["agent_prefill_ms"])
        self.assertAlmostEqual(r1["agent_prefill_ms"], r0["agent_prefill_ms"] * 0.25, places=2)
        self.assertLess(r1["agent_turn_ms"], r0["agent_turn_ms"])

    def test_kv_bytes_unknown_type_fails_closed(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.kv_bytes_per_token(self.model, 8192, "no_such_kv")

    def test_tracks_are_reported_side_by_side_not_summed(self) -> None:
        lossless = {"ctx": 8192, "kv_type": "f16"}
        gated = {"ctx": 8192, "kv_type": "sph3_kv", "w_scale": 0.85}
        tracks = rc.evaluate_tracks(self.anchor, self.model, lossless, gated)
        self.assertEqual(tracks["lossless"]["track"], "lossless")
        self.assertEqual(tracks["kld_gated"]["track"], "kld_gated")
        # The gated track is an independent measurement, not an addition to the lossless roof.
        self.assertNotAlmostEqual(
            tracks["kld_gated"]["coupled_roof_tps"],
            tracks["lossless"]["coupled_roof_tps"] + tracks["kld_gated"]["coupled_roof_tps"],
        )
        self.assertAlmostEqual(
            tracks["kld_gated_speedup_vs_lossless"],
            tracks["kld_gated"]["coupled_roof_tps"] / tracks["lossless"]["coupled_roof_tps"],
            places=3,
        )

    def test_report_and_evaluation_are_deterministic(self) -> None:
        a = rc.evaluate_roof(self.anchor, self.model, _spec_cfg())
        b = rc.evaluate_roof(self.anchor, self.model, _spec_cfg())
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        r1 = rc.run_roof_report("m1pro_hk_0x6f", "muse_glimmer_1p5_30b_iq3_s")
        r2 = rc.run_roof_report("m1pro_hk_0x6f", "muse_glimmer_1p5_30b_iq3_s")
        self.assertEqual(r1, r2)
        self.assertIn("lossless spec roof", r1)

    def test_tradeoff_print_is_deterministic_and_ascii(self) -> None:
        txt = rc.format_kv_quant_tradeoff(self.anchor, self.model, ctxs=(4096,), kv_types=("f16", "q4_0"))
        self.assertEqual(txt, rc.format_kv_quant_tradeoff(self.anchor, self.model, ctxs=(4096,), kv_types=("f16", "q4_0")))
        self.assertTrue(all(ord(ch) < 128 for ch in txt))
        self.assertIn("speedup_vs_f16", txt)


class TestAnchorLoadingFailsClosed(unittest.TestCase):
    """Model spec and device anchor loading must fail clearly when metadata is missing."""

    def test_missing_anchor_file_raises(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.load_device_anchors("/nonexistent/anchors.json")

    def test_anchor_missing_required_field_raises(self) -> None:
        with self.assertRaises(rc.RoofModelError) as cm:
            rc.parse_device_anchor({"id": "x", "label": "X", "bw_source": "s"})
        self.assertIn("bw_gbs", str(cm.exception))

    def test_anchor_compute_requires_source(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.parse_device_anchor(
                {"id": "x", "label": "X", "bw_gbs": 10.0, "bw_source": "s", "compute_tflops": 1.0}
            )

    def test_required_device_id_missing_raises(self) -> None:
        with self.assertRaises(rc.RoofModelError) as cm:
            rc.load_device_anchors(required_ids=("no_such_device",))
        self.assertIn("no_such_device", str(cm.exception))

    def test_model_spec_missing_field_raises(self) -> None:
        with self.assertRaises(rc.RoofModelError) as cm:
            rc.parse_model_spec({"id": "m", "name": "M", "arch": "dense"})
        self.assertIn("n_layers", str(cm.exception))

    def test_model_catalog_required_id_missing_raises(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.load_model_catalog(required_ids=("no_such_model",))

    def test_model_spec_from_gguf_missing_metadata_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # A GGUF with an architecture but no block_count/embedding_length.
            bare = root / "bare.gguf"
            _write_synthetic_gguf(
                bare,
                meta=[("general.architecture", 8, "llama")],
                tensors=[("token_embd.weight", (4096, 4096), 12)],
            )
            with self.assertRaises(rc.RoofModelError):
                rc.load_model_spec_from_gguf(bare, active_params_b=4.0)

            # A complete-enough GGUF yields a spec; passing active_params_b=None is refused.
            full = root / "full.gguf"
            _write_synthetic_gguf(
                full,
                meta=[
                    ("general.architecture", 8, "llama"),
                    ("llama.block_count", 4, 32),
                    ("llama.embedding_length", 4, 4096),
                    ("llama.attention.head_count", 4, 32),
                    ("llama.attention.head_count_kv", 4, 8),
                    ("llama.attention.key_length", 4, 128),
                ],
                tensors=[("token_embd.weight", (4096, 131072), 12)],
            )
            spec = rc.load_model_spec_from_gguf(full, active_params_b=4.0)
            self.assertEqual(spec.n_layers, 32)
            self.assertEqual(spec.n_kv_heads, 8)
            self.assertEqual(spec.vocab, 131072)
            with self.assertRaises(rc.RoofModelError):
                rc.load_model_spec_from_gguf(full, active_params_b=None)


class TestQualityGates(unittest.TestCase):
    """TP-01 pre-registered KLD/PPL/NIAH gates that fail closed."""

    def test_pass_and_per_metric_failures(self) -> None:
        ok = rc.evaluate_quality_gate("default", kld=0.01, ppl_delta_pct=0.2, niah=0.97)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertEqual(ok["failures"], [])
        for metric, kwargs in (
            ("kld", {"kld": 0.9, "ppl_delta_pct": 0.2, "niah": 0.97}),
            ("ppl", {"kld": 0.01, "ppl_delta_pct": 9.0, "niah": 0.97}),
            ("niah", {"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.1}),
        ):
            with self.subTest(metric=metric):
                res = rc.evaluate_quality_gate("default", **kwargs)
                self.assertEqual(res["verdict"], "FAIL")
                self.assertIn(metric, res["failures"])

    def test_missing_metric_fails_closed(self) -> None:
        res = rc.evaluate_quality_gate("default", kld=0.01, ppl_delta_pct=None, niah=0.97)
        self.assertEqual(res["verdict"], "FAIL_MISSING_METRIC")
        self.assertIn("ppl_delta_pct", res["missing"])

    def test_nan_fails_closed(self) -> None:
        res = rc.evaluate_quality_gate("default", kld=float("nan"), ppl_delta_pct=0.1, niah=0.95)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("kld", res["failures"])

    def test_unknown_track_is_refused(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.evaluate_quality_gate("no_such_track", kld=0.0, ppl_delta_pct=0.0, niah=1.0)

    def test_registry_is_pre_registered_and_ordered(self) -> None:
        for name, th in rc.QUALITY_GATE_REGISTRY.items():
            with self.subTest(track=name):
                self.assertGreater(th.kld_max, 0.0)
                self.assertGreater(th.ppl_delta_pct_max, 0.0)
                self.assertTrue(0.0 < th.niah_min <= 1.0)
        self.assertTrue(rc.QUALITY_GATE_REGISTRY_VERSION)


class TestAbbaLedger(unittest.TestCase):
    """TP-02 persistent ABBA receipt schema validation, verdicts, and stacking."""

    def _receipt(self, **over) -> dict:
        base = dict(
            receipt_id="r1",
            baseline_commit="620cb52|clean",
            device="m1pro_hk_0x6f",
            driver="Honeykrisp 27.0",
            model="muse_glimmer_1p5_30b_iq3_s",
            quant="IQ3_S",
            context=8192,
            kv_policy="f16",
            draft_config={"n_draft": 4, "acceptance": 0.65},
            delta_tps=3.4,
            delta_kld=0.002,
            delta_ram_gib=0.0,
            delta_spills=0,
            stacking_interaction="independent",
            config={"lever": "dflash2"},
            receipt_path="receipts/roof_model_receipt.md",
        )
        base.update(over)
        return rc.build_abba_receipt(**base)

    def test_valid_receipt_roundtrip_and_missing_fields(self) -> None:
        receipt = self._receipt()
        self.assertEqual(rc.validate_abba_receipt(receipt), [])
        for field in rc.ABBA_RECEIPT_FIELDS:
            broken = dict(receipt)
            broken.pop(field)
            with self.subTest(field=field):
                self.assertTrue(rc.validate_abba_receipt(broken))
        # An invalid enum for the stacking field is refused by the builder.
        with self.assertRaises(rc.RoofModelError):
            self._receipt(stacking_interaction="guessed")

    def test_verdicts(self) -> None:
        win = self._receipt(delta_tps=5.0)
        self.assertEqual(rc.abba_receipt_verdict(win), "PASS_WIN")
        hold = self._receipt(delta_tps=0.0)
        self.assertEqual(rc.abba_receipt_verdict(hold), "HOLD_NO_DOMINANCE")
        regress = self._receipt(delta_tps=-9.0)
        self.assertEqual(rc.abba_receipt_verdict(regress), "FAIL_REGRESSION")
        blocked = self._receipt(delta_tps=5.0, quality_gate={"verdict": "FAIL", "failures": ["kld"]})
        self.assertEqual(rc.abba_receipt_verdict(blocked), "BLOCKED_QUALITY")

    def test_ledger_persistence_and_duplicate_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "abba_ledger.jsonl"
            self.assertEqual(rc.load_abba_ledger(ledger), [])
            rc.append_abba_receipt(ledger, self._receipt())
            rows = rc.load_abba_ledger(ledger)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["id"], "r1")
            # Same id refused without replace=True, then overwritten with replace=True.
            with self.assertRaises(rc.RoofModelError):
                rc.append_abba_receipt(ledger, self._receipt(delta_tps=1.0))
            rc.append_abba_receipt(ledger, self._receipt(delta_tps=1.0), replace=True)
            rows2 = rc.load_abba_ledger(ledger)
            self.assertEqual(len(rows2), 1)
            self.assertEqual(rows2[0]["delta_tps"], 1.0)

    def test_invalid_receipt_is_not_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "abba_ledger.jsonl"
            bad = self._receipt()
            bad.pop("receipt_path")
            with self.assertRaises(rc.RoofModelError):
                rc.append_abba_receipt(ledger, bad)
            self.assertFalse(ledger.exists())

    def test_stacking_multiplier_skips_subsumed_and_refuses_unknown(self) -> None:
        entries = [
            {"id": "a", "tps_multiplier": 1.5, "stacking_interaction": "independent"},
            {"id": "b", "tps_multiplier": 2.0, "stacking_interaction": "independent"},
            {"id": "c", "tps_multiplier": 9.9, "stacking_interaction": "subsumed"},
        ]
        res = rc.stack_multiplier(entries)
        self.assertAlmostEqual(res["stacked_multiplier"], 3.0, places=6)
        self.assertEqual(res["counted"], ["a", "b"])
        self.assertEqual(res["subsumed"], ["c"])
        with self.assertRaises(rc.RoofModelError):
            rc.stack_multiplier([{"id": "d", "tps_multiplier": 1.1, "stacking_interaction": "interacting"}])


class TestServeKvPolicyPlanner(unittest.TestCase):
    """KV-02 / KV-16 serve-level KV dtype auto-policy planner (per-layer, fail-closed)."""

    TINY_SWA_META = {k: v for k, _t, v in MUSE_SERVE_META}
    LARGE_META = {
        "general.architecture": "llama",
        "llama.block_count": 64,
        "llama.embedding_length": 8192,
        "llama.attention.head_count": 64,
        "llama.attention.head_count_kv": 8,
        "llama.attention.key_length": 128,
        "llama.attention.value_length": 128,
    }
    PASS_Q = {"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.97}
    FAIL_Q = {"kld": 0.90, "ppl_delta_pct": 0.2, "niah": 0.97}

    def test_tiny_kv_swa_keeps_lossless_f16(self) -> None:
        plan = rc.plan_serve_kv_policy(self.TINY_SWA_META, 11.82, 16384, 18.0, requested_kv="auto")
        self.assertEqual(plan["kv_type"], "f16")
        self.assertEqual(plan["reason"], "auto_tiny_kv_f16")
        self.assertLess(plan["kv_gib"], 0.60)

    def test_kv16_auto_policy_env_is_opt_in_and_validated(self) -> None:
        self.assertIsNone(rc.parse_kv_auto_policy_env(None))
        self.assertIsNone(rc.parse_kv_auto_policy_env(""))
        self.assertIsNone(rc.parse_kv_auto_policy_env("0"))
        self.assertIsNone(rc.parse_kv_auto_policy_env("off"))
        self.assertEqual(
            rc.parse_kv_auto_policy_env('{"kld": 0.02, "ppl_delta_pct": 0.5, "niah": 0.95}'),
            {"kld": 0.02, "ppl_delta_pct": 0.5, "niah": 0.95},
        )
        for bad in ("1", "true", "[0.02]", "{not json", '{"kld": 0.02, "kld_v": 1.0}'):
            with self.assertRaises(rc.RoofModelError, msg=bad):
                rc.parse_kv_auto_policy_env(bad)
        self.assertEqual(rc.KV_AUTO_POLICY_ENV, "SANDRUNE_KV_AUTO_POLICY")
        self.assertIn(rc.KV_AUTO_POLICY_ENV, _load_cli().SANDRUNE_OVERRIDE_VARS)

    def test_serve_kv_type_from_plan_maps_skvp_to_sph3_base(self) -> None:
        plan = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, quality=self.PASS_Q)
        self.assertEqual(plan["kv_type"], "sph3_kv")
        self.assertEqual(rc.serve_kv_type_from_plan(plan), ("sph3_kv", plan["kv_gib"]))
        skvp = dict(plan, kv_type=rc.SKVP_POLICY_ID, kv_gib=1.5)
        self.assertEqual(rc.serve_kv_type_from_plan(skvp), ("sph3_kv", 1.5))
        with self.assertRaises(rc.RoofModelError):
            rc.serve_kv_type_from_plan(dict(plan, kv_type="not_a_type"))
        self.assertFalse(plan["selective"])

    def test_lossy_default_requires_passing_quality_budget(self) -> None:
        # No budget -> fail closed to lossless f16.
        no_budget = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0)
        self.assertEqual(no_budget["kv_type"], "f16")
        self.assertEqual(no_budget["reason"], "auto_no_quality_budget_f16")
        self.assertIsNone(no_budget["quality_gate"])
        # Failing budget -> fail closed to lossless f16.
        fail = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, quality=self.FAIL_Q)
        self.assertEqual(fail["kv_type"], "f16")
        self.assertEqual(fail["reason"], "auto_quality_gate_f16")
        self.assertEqual(fail["quality_gate"]["verdict"], "FAIL")
        # Passing budget -> a lossy default with a measured KV reduction.
        ok = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, quality=self.PASS_Q)
        self.assertIn(ok["kv_type"], ("sph3_kv", "sph2_kv", "iq4_nl"))
        self.assertEqual(ok["reason"], f"auto_kld_{ok['kv_type']}")
        self.assertGreater(ok["savings_vs_f16_pct"], 50.0)
        self.assertEqual(ok["quality_gate"]["verdict"], "PASS")

    def test_missing_quality_metric_fails_closed(self) -> None:
        # A budget with a missing metric is never a silent pass.
        plan = rc.plan_serve_kv_policy(
            self.LARGE_META, 20.0, 32768, 48.0,
            quality={"kld": 0.01, "niah": 0.97},
        )
        self.assertEqual(plan["quality_gate"]["verdict"], "FAIL_MISSING_METRIC")
        self.assertEqual(plan["kv_type"], "f16")

    def test_metal_guard_refuses_sph(self) -> None:
        # Auto on Metal stays lossless without a budget.
        auto = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, is_metal=True)
        self.assertEqual(auto["kv_type"], "f16")
        self.assertEqual(auto["reason"], "auto_metal_lossless_f16")
        # Auto on Metal with a passing budget uses a Metal-capable lossy type (q8_0), never SPH.
        kld = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, vendor="metal", quality=self.PASS_Q)
        self.assertEqual(kld["kv_type"], "q8_0")
        # Explicit SPH on Metal is refused (no SPH kernel path).
        for sph in ("sph3_kv", "sph2_kv"):
            with self.subTest(sph=sph):
                with self.assertRaises(rc.RoofModelError):
                    rc.plan_serve_kv_policy(
                        self.LARGE_META, 20.0, 32768, 48.0, is_metal=True, requested_kv=sph,
                    )

    def test_agx_prefers_selective_policy_over_uniform_sph3(self) -> None:
        # Without an artifact, AGX avoids uniform sph3_kv (the -11.05% decode tax) for iq4_nl.
        no_art = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, vendor="agx", quality=self.PASS_Q)
        self.assertEqual(no_art["kv_type"], "iq4_nl")
        self.assertEqual(no_art["reason"], "auto_agx_no_uniform_sph3")
        # With generation enabled, AGX emits a non-uniform selective SKVP artifact.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "kv.skvp"
            plan = rc.plan_serve_kv_policy(
                self.LARGE_META, 20.0, 32768, 48.0,
                vendor="agx", quality=self.PASS_Q, skv_generate=True, skv_out=out,
            )
            self.assertEqual(plan["kv_type"], "skvp")
            self.assertEqual(plan["reason"], "auto_agx_selective_35b")
            self.assertTrue(plan["selective"])
            self.assertTrue(plan["artifact_verified"])
            self.assertEqual(len(set(plan["per_layer_types"].values())), 2)
            self.assertIn("sph3_kv", set(plan["per_layer_types"].values()))
            self.assertEqual(plan["env"]["SANDRUNE_KV_POLICY"], str(out))

    def test_skv_artifact_roundtrip_sha_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "kv.skvp"
            rc.plan_serve_kv_policy(
                self.LARGE_META, 20.0, 32768, 48.0,
                vendor="agx", quality=self.PASS_Q, skv_generate=True, skv_out=out,
            )
            info = rc.verify_skv_artifact(out, self.LARGE_META)
            self.assertTrue(info["verified"])
            self.assertEqual(info["n_layer"], 64)
            self.assertTrue(Path(str(info["sidecar"])).is_file())
            # Tampering the artifact bytes trips the SHA-256 sidecar check.
            raw = bytearray(out.read_bytes())
            raw[-1] ^= 0xFF
            out.write_bytes(bytes(raw))
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(out, self.LARGE_META)
            # A clean artifact for a different model geometry is refused by the fingerprint.
            rc.plan_serve_kv_policy(
                self.LARGE_META, 20.0, 32768, 48.0,
                vendor="agx", quality=self.PASS_Q, skv_generate=True, skv_out=out,
            )
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(out, self.TINY_SWA_META)
            # A policy file with no sidecar is reported unverified but flows through unless required.
            bare = Path(td) / "bare.skvp"
            bare.write_bytes(b"SKVP")
            self.assertFalse(rc.verify_skv_artifact(bare, self.LARGE_META)["verified"])
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(bare, self.LARGE_META, require_sidecar=True)

    def test_explicit_skvp_requires_artifact(self) -> None:
        with self.assertRaises(rc.RoofModelError):
            rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, requested_kv="skvp")

    def test_explicit_lossy_blocked_by_quality_gate(self) -> None:
        plan = rc.plan_serve_kv_policy(
            self.LARGE_META, 20.0, 32768, 48.0, requested_kv="sph3_kv", quality=self.FAIL_Q,
        )
        self.assertEqual(plan["kv_type"], "f16")
        self.assertEqual(plan["reason"], "explicit_quality_blocked_f16")

    def test_uniform_policy_estimate_matches_existing_estimator(self) -> None:
        uniform = {il: "f16" for il in range(52)}
        self.assertAlmostEqual(
            rc.estimate_policy_kv_gib(self.TINY_SWA_META, 16384, uniform),
            rc.estimate_gguf_kv_gib(self.TINY_SWA_META, 16384, "f16"),
            places=9,
        )

    def test_recommend_serve_kv_type_extended_backward_compatible(self) -> None:
        # Legacy calls keep the exact prior behavior.
        kv, _g, reason = rc.recommend_serve_kv_type(self.TINY_SWA_META, 11.82, 16384, 18.0, requested_kv="auto")
        self.assertEqual((kv, reason), ("f16", "auto_tiny_kv_f16"))
        kv2, _g2, reason2 = rc.recommend_serve_kv_type(self.LARGE_META, 20.0, 32768, 48.0, requested_kv="auto")
        self.assertEqual((kv2, reason2), ("q8_0", "auto_q8_0"))
        # Extended: a lossy policy is chosen only behind a passing quality budget.
        kv3, _g3, reason3 = rc.recommend_serve_kv_type(
            self.LARGE_META, 20.0, 32768, 48.0, requested_kv="auto",
            lossy_policy="sph3_kv", quality=self.PASS_Q,
        )
        self.assertEqual((kv3, reason3), ("sph3_kv", "auto_kld_sph3_kv"))
        kv4, _g4, reason4 = rc.recommend_serve_kv_type(
            self.LARGE_META, 20.0, 32768, 48.0, requested_kv="auto",
            lossy_policy="sph3_kv", quality=self.FAIL_Q,
        )
        self.assertEqual((kv4, reason4), ("f16", "auto_quality_gate_f16"))
        # Metal never selects an SPH lossy policy.
        kv5, _g5, reason5 = rc.recommend_serve_kv_type(
            self.LARGE_META, 20.0, 32768, 48.0, requested_kv="auto",
            lossy_policy="sph3_kv", quality=self.PASS_Q, is_metal=True,
        )
        self.assertEqual((kv5, reason5), ("f16", "auto_metal_no_sph_f16"))

    def test_vendor_deduction(self) -> None:
        self.assertEqual(rc.deduce_kv_vendor("Apple M1 Pro ... Honeykrisp 0x6f"), rc.KV_VENDOR_AGX)
        self.assertEqual(rc.deduce_kv_vendor("Apple M4 24 GiB Metal/MoltenVK"), rc.KV_VENDOR_METAL)
        self.assertEqual(rc.deduce_kv_vendor("MTL0"), rc.KV_VENDOR_METAL)
        self.assertEqual(rc.deduce_kv_vendor("NVIDIA RTX 2060"), rc.KV_VENDOR_VULKAN)
        self.assertEqual(rc.deduce_kv_vendor("CPU"), rc.KV_VENDOR_CPU)
        self.assertTrue(rc.kv_has_sph(rc.KV_VENDOR_AGX))
        self.assertFalse(rc.kv_has_sph(rc.KV_VENDOR_METAL))

    def test_plan_format_is_ascii_and_deterministic(self) -> None:
        plan = rc.plan_serve_kv_policy(self.LARGE_META, 20.0, 32768, 48.0, quality=self.PASS_Q)
        first = rc.format_serve_kv_policy_plan(plan)
        second = rc.format_serve_kv_policy_plan(plan)
        self.assertEqual(first, second)
        self.assertTrue(all(ord(ch) < 128 for ch in first))
        self.assertIn("predicted KV", first)
        self.assertIn("quality gate", first)


class TestServeRecipes(unittest.TestCase):
    """TP-05 / SV-13 receipt-backed per-model/per-device serve recipes."""

    QWEN3_FILE = "Qwen3-4B-Instruct-Q4_K_M.gguf"
    LFM3_FILE = "LFM3-1.7B-Q4_K_M.gguf"
    TINY_META = {k: v for k, _t, v in MUSE_SERVE_META}
    LARGE_META = {
        "general.architecture": "llama",
        "llama.block_count": 64,
        "llama.embedding_length": 8192,
        "llama.attention.head_count": 64,
        "llama.attention.head_count_kv": 8,
        "llama.attention.key_length": 128,
        "llama.attention.value_length": 128,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = sr.load_recipe_registry()

    def test_registry_covers_every_target_device_with_explicit_labels(self) -> None:
        devices = {r.device for r in self.registry.values()}
        self.assertEqual(devices, set(sr.RECIPE_DEVICE_IDS))
        self.assertEqual(
            set(sr.RECIPE_DEVICE_IDS),
            {"m1pro_hk_0x6f", "m4_metal", "steamdeck_rdna2", "rtx2060_maxq", "intel_gen9"},
        )
        for device_id, backend in sr.RECIPE_DEVICE_BACKENDS.items():
            self.assertEqual(sr.detect_recipe_device(backend), device_id)
        self.assertIsNone(sr.detect_recipe_device("cpu"))
        for recipe in self.registry.values():
            with self.subTest(recipe=recipe.id):
                self.assertIn(recipe.label, sr.RECIPE_LABELS)
                self.assertEqual(set(recipe.receipt_status), set(sr.LEVER_ORDER))
                for status in recipe.receipt_status.values():
                    self.assertIn(status.split(":", 1)[0].strip(), sr.RECEIPT_STATUSES)
                # a lossless recipe never carries a lossy KV arm, and vice versa
                if recipe.label == "lossless":
                    self.assertIn(recipe.kv_type, ("auto", "f16"))
                    self.assertIsNone(recipe.quality)
                else:
                    self.assertNotIn(recipe.kv_type, ("auto", "f16"))

    def test_lookup_returns_the_receipt_backed_recipe_for_each_device(self) -> None:
        cases = (
            (self.QWEN3_FILE, "m1pro_hk_0x6f", "m1pro-qwen3-4b-q4km-0x6f-f16", "receipted"),
            ("MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS-Q8Spine-8.0G.gguf", "m4_metal", "m4-minicpm5-15b-iq4xs-f16", "receipted"),
            ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf", "m4_metal", "m4-qwen4-35b-a3b-iq3xxs-f16", "receipted"),
            ("Qwen4-35B-A3B-IQ2_XXS-192E.gguf", "steamdeck_rdna2", "steamdeck-qwen4-35b-a3b-iq2xxs-f16", "receipted"),
            (self.LFM3_FILE, "intel_gen9", "intel-gen9-lfm3-1p7b-q4km-f16", "receipted"),
            # kernel-receipted GPU with no end-to-end model run: never labelled "receipted"
            (self.LFM3_FILE, "rtx2060_maxq", "rtx2060-lfm3-1p7b-q4km-f16", "policy"),
        )
        for fname, device, recipe_id, status in cases:
            with self.subTest(fname=fname, device=device):
                sel = sr.select_recipe(fname, device, registry=self.registry)
                self.assertIsNotNone(sel.recipe)
                self.assertEqual(sel.recipe.id, recipe_id)
                self.assertEqual(sel.status, status)
                self.assertEqual(sel.recipe.device, device)
                self.assertEqual(sel.device_id, device)
                self.assertTrue(sr.recipe_matches_filename(sel.recipe, fname))
        self.assertEqual(sr.recipe_selection_status(self.registry["rtx2060-lfm3-1p7b-q4km-f16"]), "policy")
        self.assertEqual(sr.recipe_selection_status(self.registry["m1pro-qwen3-4b-q4km-0x6f-f16"]), "receipted")
        self.assertEqual(set(sr.SELECTION_STATUSES), {"receipted", "policy", "fallback"})

    def test_unknown_model_or_device_falls_back_to_sv01_defaults(self) -> None:
        sel = sr.select_recipe("Totally-Unknown-9B-Q8_0.gguf", "m1pro_hk_0x6f", registry=self.registry)
        self.assertIsNone(sel.recipe)
        self.assertEqual(sel.status, "fallback")
        self.assertIn("SV-01", sel.reason)
        no_device = sr.select_recipe(self.QWEN3_FILE, None, registry=self.registry)
        self.assertIsNone(no_device.recipe)
        self.assertEqual(no_device.status, "fallback")
        plan = sr.plan_serve_recipe(
            sel, self.LARGE_META, 4.0,
            ctx=8192, parallel=1, kv_type="auto", budget_gib=16.0, ctx_fixed=True,
            model_filename="Totally-Unknown-9B-Q8_0.gguf",
        )
        self.assertEqual(plan["status"], "fallback")
        self.assertEqual(plan["label"], "lossless")
        self.assertFalse(plan["promotable"])
        self.assertTrue(all(row["status"].startswith("fallback:") for row in plan["levers"]))
        self.assertIsNone(plan["predicted"]["receipted_tg64_tps"])
        self.assertIsNone(plan["predicted"]["receipted_pp512_tps"])

    def test_kld_gated_recipes_fail_closed(self) -> None:
        gated = [r for r in self.registry.values() if r.label == "kld_gated"]
        self.assertTrue(gated)
        for recipe in gated:
            with self.subTest(recipe=recipe.id):
                gate = sr.evaluate_recipe_gate(recipe)
                self.assertIsNotNone(gate)
                self.assertNotEqual(gate["verdict"], "PASS")
                self.assertFalse(sr.recipe_is_promotable(recipe))
                with self.assertRaises(sr.RecipeError) as cm:
                    sr.select_recipe(
                        "model.gguf", recipe.device, mode="explicit", recipe_id=recipe.id,
                        registry=self.registry,
                    )
                self.assertIn("kld_gated", str(cm.exception))
        # auto never promotes one either: a registry holding only the gated arm falls back
        only_gated = {r.id: r for r in gated if r.device == "m1pro_hk_0x6f"}
        sel = sr.select_recipe(self.LFM3_FILE, "m1pro_hk_0x6f", registry=only_gated)
        self.assertIsNone(sel.recipe)
        self.assertEqual(sel.status, "fallback")
        self.assertIsNotNone(sel.gate)
        self.assertNotEqual(sel.gate["verdict"], "PASS")

    def test_kld_gated_recipe_promotes_only_behind_a_passing_gate(self) -> None:
        base = self.registry["m1pro-lfm3-1p7b-q4km-0x6f-iq4nl-kld"]
        passing = sr.ServeRecipe(**{
            **vars(base),
            "quality": sr.QualityReceipt(
                track="default", kld=0.01, ppl_delta_pct=0.2, niah=0.97, source="unit-test receipt",
            ),
        })
        self.assertEqual(sr.evaluate_recipe_gate(passing)["verdict"], "PASS")
        self.assertTrue(sr.recipe_is_promotable(passing))
        sel = sr.select_recipe(self.LFM3_FILE, "m1pro_hk_0x6f", registry={passing.id: passing})
        self.assertIsNotNone(sel.recipe)
        self.assertEqual(sel.recipe.id, passing.id)
        self.assertEqual(sel.status, "receipted")
        # a failing metric on the same receipt is enough to keep it unpromotable
        failing = sr.ServeRecipe(**{
            **vars(base),
            "quality": sr.QualityReceipt(
                track="default", kld=0.01, ppl_delta_pct=9.0, niah=0.97, source="unit-test receipt",
            ),
        })
        self.assertEqual(sr.evaluate_recipe_gate(failing)["verdict"], "FAIL")
        self.assertFalse(sr.recipe_is_promotable(failing))

    def test_explicit_selection_rejects_unknown_id_and_wrong_device(self) -> None:
        with self.assertRaises(sr.RecipeError):
            sr.select_recipe("m.gguf", "m1pro_hk_0x6f", mode="explicit", recipe_id="nope", registry=self.registry)
        with self.assertRaises(sr.RecipeError) as cm:
            sr.select_recipe(
                "m.gguf", "m4_metal", mode="explicit",
                recipe_id="m1pro-qwen3-4b-q4km-0x6f-f16", registry=self.registry,
            )
        self.assertIn("targets device", str(cm.exception))
        with self.assertRaises(sr.RecipeError):
            sr.select_recipe("m.gguf", "m1pro_hk_0x6f", mode="explicit", registry=self.registry)
        with self.assertRaises(sr.RecipeError):
            sr.select_recipe("m.gguf", "m1pro_hk_0x6f", mode="sideways", registry=self.registry)

    def test_registry_validation_fails_closed_on_a_mislabelled_recipe(self) -> None:
        base = self.registry["m1pro-qwen3-4b-q4km-0x6f-f16"]
        mislabelled = sr.ServeRecipe(**{**vars(base), "kv_type": "q8_0"})
        with self.assertRaises(sr.RecipeError) as cm:
            sr.load_recipe_registry([mislabelled])
        self.assertIn("lossless recipes may only use lossless KV", str(cm.exception))
        unknown_device = sr.ServeRecipe(**{**vars(base), "id": "bogus-device", "device": "no_such_device"})
        with self.assertRaises(sr.RecipeError):
            sr.load_recipe_registry([unknown_device])
        with self.assertRaises(sr.RecipeError):
            sr.load_recipe_registry([base, base])  # duplicate id

    def test_worst_case_ctx_x_slots_guard_refuses_oom(self) -> None:
        # 64-layer dense model: 0.25 MiB of f16 KV per token, so slots x ctx is what OOMs.
        one = sr.plan_recipe_memory(self.LARGE_META, 4.0, ctx=16384, parallel=1, kv_type="f16", budget_gib=16.0)
        self.assertEqual(one["worst_ctx"], 16384)
        self.assertTrue(one["fits"])
        four = sr.plan_recipe_memory(self.LARGE_META, 4.0, ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0)
        self.assertEqual(four["worst_ctx"], 16384 * 4)
        self.assertGreater(four["kv_worst_gib"], one["kv_worst_gib"])
        self.assertFalse(four["fits"])
        self.assertLess(four["headroom_gib"], 0.0)

        sel = sr.select_recipe(self.QWEN3_FILE, "m1pro_hk_0x6f", registry=self.registry)
        with self.assertRaises(sr.RecipeError) as cm:
            sr.plan_serve_recipe(
                sel, self.LARGE_META, 4.0,
                ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0, ctx_fixed=True,
            )
        self.assertIn("worst-case ctx x slots", str(cm.exception))
        # a recipe ctx is stepped down the ladder until the worst case fits
        plan = sr.plan_serve_recipe(
            sel, self.LARGE_META, 4.0,
            ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0, ctx_fixed=False,
        )
        self.assertEqual(plan["ctx"], 8192)
        self.assertEqual(plan["ctx_reason"], "stepped_down_from_16384")
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["memory"]["worst_ctx"], 8192 * 4)
        # the guard is judged on the final (ctx, KV) pair, not the pre-step plan
        self.assertAlmostEqual(
            plan["memory"]["kv_worst_gib"],
            rc.estimate_gguf_kv_gib(self.LARGE_META, 8192 * 4, plan["kv_type"], ubatch=128, n_seq=4),
            places=3,
        )

    def test_explicit_kv_type_flag_wins_over_the_policy_planner(self) -> None:
        gated = self.registry["m1pro-lfm3-1p7b-q4km-0x6f-iq4nl-kld"]
        sel = sr.RecipeSelection(gated, "receipted", "unit test", "m1pro_hk_0x6f", sr.evaluate_recipe_gate(gated))
        common = dict(ctx=16384, parallel=1, budget_gib=16.0, ctx_fixed=True)
        # default: the planner blocks the lossy arm and falls back to lossless f16
        blocked = sr.plan_serve_recipe(sel, self.TINY_META, 1.0, kv_type="iq4_nl", **common)
        self.assertEqual(blocked["kv_type"], "f16")
        self.assertIsNotNone(blocked["kv_plan"])
        # explicit user flag: kept as requested, with the planner's proposal recorded
        kept = sr.plan_serve_recipe(sel, self.TINY_META, 1.0, kv_type="iq4_nl", kv_fixed=True, **common)
        self.assertEqual(kept["kv_type"], "iq4_nl")
        self.assertIsNone(kept["kv_plan"])
        self.assertIn("kept", kept["kv_reason"])
        # explicit SPH on Metal: the planner refuses, an explicit flag is not a promotion
        with self.assertRaises(rc.RoofModelError):
            sr.plan_serve_recipe(sel, self.TINY_META, 1.0, kv_type="sph3_kv", is_metal=True, **common)
        metal = sr.plan_serve_recipe(
            sel, self.TINY_META, 1.0, kv_type="sph3_kv", is_metal=True, kv_fixed=True, **common,
        )
        self.assertEqual(metal["kv_type"], "sph3_kv")

    def test_plan_and_registry_output_is_deterministic_and_ascii(self) -> None:
        sel = sr.select_recipe(self.QWEN3_FILE, "m1pro_hk_0x6f", registry=self.registry)
        kwargs = dict(
            ctx=32768, parallel=1, kv_type="f16", budget_gib=16.0, ctx_fixed=True,
            model_filename=self.QWEN3_FILE,
        )
        first = sr.format_recipe_plan(sr.plan_serve_recipe(sel, self.TINY_META, 2.3, **kwargs))
        second = sr.format_recipe_plan(sr.plan_serve_recipe(sel, self.TINY_META, 2.3, **kwargs))
        self.assertEqual(first, second)
        self.assertTrue(all(ord(ch) < 128 for ch in first))
        self.assertIn("Recipe plan: m1pro-qwen3-4b-q4km-0x6f-f16", first)
        self.assertIn("predicted: receipted tg64", first)
        self.assertIn("RAM budget (worst-case ctx x slots", first)
        self.assertIn("quality gate: none (lossless recipe)", first)
        self.assertEqual(sr.format_recipe_catalog(self.registry), sr.format_recipe_catalog(sr.load_recipe_registry()))
        self.assertEqual(
            json.dumps(sr.registry_to_dict(self.registry), sort_keys=True),
            json.dumps(sr.registry_to_dict(), sort_keys=True),
        )


class TestServeRecipesCli(unittest.TestCase):
    """`sandrune serve --recipe` wiring: recipe levers reach the launcher, explicit flags win."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name).resolve()
        cls.model = root / "Qwen3-4B-Instruct-Q4_K_M.gguf"
        _write_synthetic_gguf(
            cls.model,
            meta=MUSE_SERVE_META,
            tensors=[("blk.0.attn_q.weight", (4096, 4096), 12)],
        )
        cls.bin_dir = root / "bin"
        cls.bin_dir.mkdir()
        fake = cls.bin_dir / "llama-server"
        fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake.chmod(0o755)
        cls.cli = _load_cli()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _serve(self, *extra: str) -> tuple[list[str], str]:
        argv = ["sandrune", "serve", str(self.model), "--alias", "t", "--foreground", "--dry-run", *extra]
        rec_stub = mock.Mock()
        rec_stub.VALID_TASKS = tuple(getattr(self.cli._model_rec, "VALID_TASKS", ("chat", "code")))
        rec_stub.build_hardware_profile = mock.Mock(return_value=argparse.Namespace(backend="apple_linux_vk"))
        rec_stub.lookup_sampling_profile = mock.Mock(return_value=None)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "argv", argv))
            stack.enter_context(mock.patch.object(self.cli, "_model_rec", rec_stub))
            stack.enter_context(mock.patch.object(self.cli, "find_sandrune_bin", return_value=self.bin_dir))
            stack.enter_context(mock.patch.object(
                self.cli, "get_vulkan_summary",
                return_value={"device": "Apple M1 Pro", "driver": "Honeykrisp 0x6f", "all_devices": [], "selected_id": None},
            ))
            stack.enter_context(mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": 16.0, "available": 12.0}))
            stack.enter_context(mock.patch.object(
                self.cli, "get_live_vram_guard_gib",
                return_value={"backend": "none", "total_gib": None, "free_gib": None, "active_llm_units": [], "active_llm_pids": []},
            ))
            stack.enter_context(mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}))
            stack.enter_context(mock.patch.object(
                self.cli, "read_gguf_metadata", return_value={k: v for k, _t, v in MUSE_SERVE_META},
            ))
            stack.enter_context(mock.patch.object(self.cli, "find_default_coopmat_icd", return_value=None))
            stack.enter_context(mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None))
            stack.enter_context(mock.patch.object(self.cli, "_device_is_metal", return_value=False))
            stack.enter_context(mock.patch.dict(os.environ, {"SANDRUNE_COOPMAT_ICD": ""}))
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            self.cli.main()
        tokens = [tok.strip('"') for tok in out.getvalue().strip().split(" ")]
        return tokens, err.getvalue()

    def test_recipe_is_opt_in_and_defaults_are_untouched(self) -> None:
        tokens, err = self._serve()
        self.assertNotIn("Recipe plan:", err)
        self.assertEqual(tokens[tokens.index("-c") + 1], "16384")  # parser default
        self.assertEqual(tokens[tokens.index("-np") + 1], "1")
        self.assertEqual(tokens[tokens.index("-ub") + 1], "128")

    def test_recipe_levers_reach_the_launcher(self) -> None:
        tokens, err = self._serve("--recipe", "auto")
        self.assertIn("Recipe plan: m1pro-qwen3-4b-q4km-0x6f-f16", err)
        self.assertIn("status=receipted", err)
        self.assertIn("RAM budget (worst-case ctx x slots", err)
        # the recipe's ctx and lossless KV arm land on the exec args, not just the plan text
        self.assertEqual(tokens[tokens.index("-c") + 1], "32768")
        self.assertEqual(tokens[tokens.index("-ctk") + 1], "f16")
        self.assertEqual(tokens[tokens.index("-ctv") + 1], "f16")
        self.assertEqual(tokens[tokens.index("-np") + 1], "1")

    def test_explicit_flags_win_over_the_recipe(self) -> None:
        tokens, _err = self._serve("--recipe", "auto", "--ctx", "8192", "--kv-type", "q8_0")
        self.assertEqual(tokens[tokens.index("-c") + 1], "8192")
        self.assertEqual(tokens[tokens.index("-ctk") + 1], "q8_0")

    def test_unknown_recipe_id_fails_closed(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            self._serve("--recipe", "no-such-recipe")
        self.assertIn("unknown recipe", str(cm.exception))

    def test_reasoning_and_chat_template_flags_and_sidecar_autodiscovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            tpl = root / "minicpm5_official_chat_template.jinja"
            tpl.write_text("{{ messages }}", encoding="utf-8")
            mc5 = root / "MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS.gguf"
            mc5.write_bytes(self.model.read_bytes())

            # Explicit flags land verbatim.
            tokens, _err = self._serve(
                "--chat-template-file", str(tpl),
                "--reasoning-format", "deepseek",
                "--reasoning-budget", "1024",
            )
            self.assertEqual(tokens[tokens.index("--chat-template-file") + 1], str(tpl))
            self.assertEqual(tokens[tokens.index("--reasoning-format") + 1], "deepseek")
            self.assertEqual(tokens[tokens.index("--reasoning-budget") + 1], "1024")

            # Invalid reasoning budget fails closed.
            with self.assertRaises(SystemExit) as cm:
                self._serve("--reasoning-budget", "-2")
            self.assertIn("invalid --reasoning-budget", str(cm.exception))

            # Sidecar auto-discovery attaches minicpm5_official_chat_template.jinja.
            argv = [
                "sandrune", "serve", str(mc5), "--alias", "mc5",
                "--foreground", "--dry-run", "--reasoning-budget", "768",
            ]
            rec_stub = mock.Mock()
            rec_stub.VALID_TASKS = tuple(getattr(self.cli._model_rec, "VALID_TASKS", ("chat", "code")))
            rec_stub.build_hardware_profile = mock.Mock(return_value=argparse.Namespace(backend="apple_metal"))
            rec_stub.lookup_sampling_profile = mock.Mock(return_value=None)
            out, err = io.StringIO(), io.StringIO()
            mc5_meta = [
                ("general.architecture", "str", "minicpm5_moe"),
                ("minicpm5_moe.block_count", "u32", 28),
                ("minicpm5_moe.attention.head_count_kv", "u32", 2),
                ("minicpm5_moe.attention.key_length", "u32", 128),
            ]
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(sys, "argv", argv))
                stack.enter_context(mock.patch.object(self.cli, "_model_rec", rec_stub))
                stack.enter_context(mock.patch.object(self.cli, "find_sandrune_bin", return_value=self.bin_dir))
                stack.enter_context(mock.patch.object(
                    self.cli, "get_vulkan_summary",
                    return_value={"device": "Apple M4", "driver": "Metal", "all_devices": [], "selected_id": None},
                ))
                stack.enter_context(mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": 24.0, "available": 18.0}))
                stack.enter_context(mock.patch.object(
                    self.cli, "get_live_vram_guard_gib",
                    return_value={"backend": "none", "total_gib": None, "free_gib": None, "active_llm_units": [], "active_llm_pids": []},
                ))
                stack.enter_context(mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}))
                stack.enter_context(mock.patch.object(
                    self.cli, "read_gguf_metadata", return_value={k: v for k, _t, v in mc5_meta},
                ))
                stack.enter_context(mock.patch.object(self.cli, "find_default_coopmat_icd", return_value=None))
                stack.enter_context(mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None))
                stack.enter_context(mock.patch.object(self.cli, "_device_is_metal", return_value=True))
                stack.enter_context(contextlib.redirect_stdout(out))
                stack.enter_context(contextlib.redirect_stderr(err))
                self.cli.main()
            mc5_tokens = [tok.strip('"') for tok in out.getvalue().strip().split(" ")]
            self.assertEqual(mc5_tokens[mc5_tokens.index("--chat-template-file") + 1], str(tpl))
            self.assertEqual(mc5_tokens[mc5_tokens.index("--reasoning-budget") + 1], "768")
            self.assertIn("auto-attaching sidecar chat template", err.getvalue())

    def test_recipes_subcommand_lists_filters_and_emits_json(self) -> None:
        table = subprocess.run(
            [sys.executable, str(CLI_PATH), "recipes", "--device", "m4_metal"],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(table.returncode, 0, table.stderr)
        self.assertIn("m4-qwen4-35b-a3b-iq3xxs-f16", table.stdout)
        self.assertNotIn("steamdeck", table.stdout)
        payload = subprocess.run(
            [sys.executable, str(CLI_PATH), "recipes", "--json"],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(payload.returncode, 0, payload.stderr)
        doc = json.loads(payload.stdout)
        self.assertEqual(doc["schema"], sr.RECIPE_SCHEMA_VERSION)
        self.assertEqual(len(doc["recipes"]), len(sr.SERVE_RECIPES))
        bad = subprocess.run(
            [sys.executable, str(CLI_PATH), "recipes", "--device", "nope"],
            text=True, capture_output=True, check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("unknown --device", bad.stderr)


FAKE_QT_SCRIPT = r'''
import os, sys
from pathlib import Path
role, argv = sys.argv[1], sys.argv[2:]
with open(os.environ["FAKE_QT_LOG"], "a", encoding="utf-8") as fh:
    fh.write(role + " " + " ".join(argv) + "\n")
pos, i = [], 0
while i < len(argv):
    a = argv[i]
    if a in ("--imatrix", "-o", "-m", "-f", "-t", "-c", "--save-all-logits", "--kl-divergence-base"):
        if a == "-o":
            Path(argv[i + 1]).write_bytes(b"imatrix")
        if a == "--save-all-logits":
            Path(argv[i + 1]).write_bytes(b"logits")
        i += 2
        continue
    if a.startswith("-"):
        i += 1
        continue
    pos.append(a)
    i += 1
if role == "llama-quantize":
    src = Path(pos[0]).read_bytes()
    Path(pos[1]).write_bytes(src[: max(1, len(src) // 2)])
elif role == "llama-perplexity":
    if "--kl-divergence-base" in argv:
        print("Mean    KLD: %10.6f ± 0.000100" % float(os.environ.get("FAKE_QT_KLD", "0.5")), file=sys.stderr)
        print("Final estimate: PPL = 10.0500 +/- 0.0100", file=sys.stderr)
    else:
        print("Final estimate: PPL = 10.0000 +/- 0.0100", file=sys.stderr)
'''


class TestQt02QuantizeCli(unittest.TestCase):
    """QT-02 opt-in `sandrune quantize`: imatrix calibration, size budget, fail-closed KLD gate."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name).resolve()
        cls.root = root
        cls.model = root / "base.f16.gguf"
        _write_synthetic_gguf(cls.model, meta=MUSE_SERVE_META, tensors=[("blk.0.attn_q.weight", (4096, 4096), 12)])
        cls.data = root / "calib.txt"
        cls.data.write_text("sand runes on honeykrisp\n" * 64, encoding="utf-8")
        cls.log = root / "argv.log"
        bin_dir = root / "bin"
        bin_dir.mkdir()
        fake_py = root / "fake_llama.py"
        fake_py.write_text(FAKE_QT_SCRIPT, encoding="utf-8")
        for exe in ("llama-quantize", "llama-imatrix", "llama-perplexity"):
            fake = bin_dir / exe
            fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_py}" {exe} "$@"\n', encoding="utf-8")
            fake.chmod(0o755)
        cls.env = dict(os.environ, SANDRUNE_BIN_DIR=str(bin_dir), FAKE_QT_LOG=str(cls.log))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _quantize(self, name: str, *extra: str, kld: float | None = None) -> tuple[subprocess.CompletedProcess, Path]:
        out = self.root / f"{name}.Q4_K_M.gguf"
        self.log.write_text("", encoding="utf-8")
        env = dict(self.env)
        if kld is not None:
            env["FAKE_QT_KLD"] = str(kld)
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "quantize", str(self.model), str(out), *extra],
            text=True, capture_output=True, env=env, check=False,
        )
        return proc, out

    def _receipt(self, out: Path) -> dict:
        return json.loads(Path(str(out) + ".qt02.json").read_text(encoding="utf-8"))

    def _log(self, role: str) -> list[str]:
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith(role + " ")]

    def test_plain_quantize_has_no_gate_and_no_perplexity(self) -> None:
        proc, out = self._quantize("plain")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(out.is_file())
        self.assertIn("no gate", proc.stdout)
        self.assertEqual(self._log("llama-perplexity"), [])
        rec = self._receipt(out)
        self.assertTrue(rec["accepted"])
        self.assertIsNone(rec["quality_gate"])
        self.assertIsNone(rec["track"])

    def test_imatrix_calibration_runs_llama_imatrix(self) -> None:
        proc, out = self._quantize("calib", "--imatrix-from", str(self.data), "--pure")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(Path(str(out) + ".imatrix").is_file())
        self.assertEqual(len(self._log("llama-imatrix")), 1)
        self.assertIn(f"--imatrix {out}.imatrix --pure", self._log("llama-quantize")[0])
        self.assertEqual(self._receipt(out)["type"], "Q4_K_M")

    def test_kld_gate_measures_base_and_quant_then_passes(self) -> None:
        ledger = self.root / "ledger.jsonl"
        proc, out = self._quantize("pass", "--kld-gate", "--eval-data", str(self.data), "--niah", "0.95",
                                   "--ledger", str(ledger), "--track", "default", kld=0.01)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(out.is_file())
        self.assertIn("gate PASS", proc.stdout)
        ppl_runs = self._log("llama-perplexity")
        self.assertEqual(len(ppl_runs), 2)
        self.assertIn("--save-all-logits", ppl_runs[0])
        self.assertIn("--kl-divergence-base", ppl_runs[1])
        self.assertFalse(Path(str(out) + ".base.logits").exists())
        rec = self._receipt(out)
        gate = rec["quality_gate"]
        self.assertEqual(gate["verdict"], "PASS")
        self.assertEqual(gate["kld"], 0.01)
        self.assertAlmostEqual(rec["measured"]["ppl_base"], 10.0)
        self.assertAlmostEqual(gate["ppl_delta_pct"], 0.5)
        self.assertEqual(gate["registry_version"], rc.QUALITY_GATE_REGISTRY_VERSION)
        self.assertTrue(rec["accepted"])
        rows = rc.load_abba_ledger(ledger)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["quant"], "Q4_K_M")
        self.assertEqual(rows[0]["quality_gate"]["verdict"], "PASS")
        self.assertEqual(rows[0]["model"], self.model.name)

    def test_kld_gate_rejects_above_threshold_and_deletes_output(self) -> None:
        proc, out = self._quantize("fail", "--kld-gate", "--eval-data", str(self.data), "--niah", "0.95", kld=0.5)
        self.assertEqual(proc.returncode, 3)
        self.assertFalse(out.exists())
        self.assertIn("REJECTED (FAIL)", proc.stderr)
        rec = self._receipt(out)
        self.assertFalse(rec["accepted"])
        self.assertEqual(rec["rejected"], "FAIL")
        self.assertEqual(rec["quality_gate"]["failures"], ["kld"])

    def test_kld_gate_keep_on_fail_retains_rejected_output(self) -> None:
        proc, out = self._quantize("keep", "--kld-gate", "--kld", "0.9", "--ppl-delta-pct", "0.1",
                                   "--niah", "0.95", "--keep-on-fail")
        self.assertEqual(proc.returncode, 3)
        self.assertTrue(out.is_file())
        self.assertFalse(self._receipt(out)["accepted"])

    def test_kld_gate_missing_niah_fails_closed(self) -> None:
        proc, out = self._quantize("missing", "--kld-gate", "--eval-data", str(self.data), kld=0.001)
        self.assertEqual(proc.returncode, 3)
        rec = self._receipt(out)
        self.assertEqual(rec["quality_gate"]["verdict"], "FAIL_MISSING_METRIC")
        self.assertEqual(rec["quality_gate"]["missing"], ["niah"])
        self.assertFalse(out.exists())

    def test_kld_gate_unknown_track_is_refused(self) -> None:
        proc, out = self._quantize("track", "--kld-gate", "--track", "no_such_track", "--kld", "0.01",
                                   "--ppl-delta-pct", "0.1", "--niah", "0.95")
        self.assertEqual(proc.returncode, 3)
        rec = self._receipt(out)
        self.assertEqual(rec["rejected"], "FAIL_UNKNOWN_TRACK")
        self.assertEqual(self._log("llama-perplexity"), [])

    def test_size_budget_rejects_oversized_output(self) -> None:
        proc, out = self._quantize("size", "--max-size-gib", "1e-12")
        self.assertEqual(proc.returncode, 3)
        self.assertFalse(out.exists())
        self.assertEqual(self._receipt(out)["rejected"], "FAIL_SIZE")

    def test_refuses_in_place_and_existing_output(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "quantize", str(self.model), str(self.model)],
            text=True, capture_output=True, env=self.env, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("must differ", proc.stderr)
        proc, out = self._quantize("exists")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc, _ = self._quantize("exists")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--overwrite", proc.stderr)


class TestCeilingAndCatalogP0Fixes(unittest.TestCase):
    def test_ggml_type_spec_matches_ggml_h(self) -> None:
        self.assertEqual(rc.GGML_TYPE_SPEC[19], (256, 50))  # IQ1_S
        self.assertEqual(rc.GGML_TYPE_SPEC[40], (64, 36))   # NVFP4
        self.assertEqual(rc.GGML_TYPE_SPEC[41], (128, 18))  # Q1_0
        self.assertEqual(rc.GGML_TYPE_SPEC[42], (64, 18))   # Q2_0
        self.assertEqual(rc.GGML_TYPE_SPEC[43], (1, 1))     # F8_E4M3
        self.assertEqual(rc.GGML_TYPE_SPEC[44], (128, 50))  # SPH3_KV
        self.assertEqual(rc.GGML_TYPE_SPEC[45], (128, 34))  # SPH2_KV

    def test_inkling2_loop_catalog_and_loop_kv_accounting(self) -> None:
        cat_path = Path(__file__).resolve().parents[1] / "model_catalog.json"
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        entries = [m for m in data["models"] if m["id"] == "inkling-2-mini"]
        self.assertEqual(len(entries), 1)
        m = entries[0]
        self.assertGreaterEqual(float(m["total_params_b"]), 25.0)
        self.assertEqual(int(m["n_layers"]), 48)
        self.assertLessEqual(float(m["expected_decode_tps"]["apple_agx_m4"]), 35.0)

        meta = {
            "general.architecture": "inkling2_loop",
            "inkling2_loop.block_count": 24,
            "inkling2_loop.loop.start": 6,
            "inkling2_loop.loop.end": 18,
            "inkling2_loop.loop.count": 3,
            "inkling2_loop.embedding_length": 2304,
            "inkling2_loop.attention.head_count": 16,
            "inkling2_loop.attention.head_count_kv": 8,
            "inkling2_loop.attention.key_length": 128,
            "inkling2_loop.attention.value_length": 128,
            "inkling2_loop.attention.sliding_window": 1024,
        }
        kv_gib = rc.estimate_gguf_kv_gib(meta, 16384, "q4_0")
        self.assertGreater(kv_gib, 0.20)
        self.assertLess(kv_gib, 0.35)

    def test_load_model_spec_from_gguf_uses_exact_active_bytes_for_mixed_precision_moe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_p = Path(td) / "Mixed-Spine-Q8-Exps-IQ4XS.gguf"
            # Q8_0 (type 8): 32 el -> 34 B; IQ4_XS (type 23): 256 el -> 136 B
            _write_synthetic_gguf(
                model_p,
                meta=[
                    ("general.architecture", 8, "minicpm5_moe"),
                    ("minicpm5_moe.block_count", 4, 28),
                    ("minicpm5_moe.embedding_length", 4, 2048),
                    ("minicpm5_moe.attention.head_count", 4, 32),
                    ("minicpm5_moe.attention.head_count_kv", 4, 2),
                    ("minicpm5_moe.attention.key_length", 4, 128),
                    ("minicpm5_moe.expert_count", 4, 160),
                    ("minicpm5_moe.expert_used_count", 4, 16),
                ],
                tensors=[
                    # High-precision spine (Q8_0) + lm_head (Q8_0)
                    ("blk.0.ffn_gate.weight", (2048, 8192), 8),
                    ("output.weight", (2048, 130560), 8),
                    # Low-precision routed experts (IQ4_XS)
                    ("blk.1.ffn_gate_exps.weight", (2048, 512, 160), 23),
                ],
            )
            ceil = rc.compute_gguf_ceiling(model_p, ctx=0)
            spec = rc.load_model_spec_from_gguf(model_p, active_params_b=2.5, total_params_b=15.0)
            expected_w = ceil["dense_gb"] + ceil["moe_active_gb"] + ceil["lm_head_gb"]
            self.assertIsNotNone(spec.active_weight_gb_exact)
            self.assertAlmostEqual(rc.active_weight_gb(spec), expected_w, places=6)
            self.assertGreater(spec.lm_head_gib_estimate, 0.2)
            # Uniform-bpw fallback would have severely undercounted the Q8_0 spine.
            uniform_w = (spec.active_params_b * 1e9 * rc.model_bits_per_weight(spec) / 8.0) / rc.GB
            self.assertGreater(rc.active_weight_gb(spec), uniform_w * 5.0)


if __name__ == "__main__":
    unittest.main()
