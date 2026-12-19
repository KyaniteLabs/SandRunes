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
        root = Path(cls._td.name)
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

    def _serve(self, *extra: str, model: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(CLI_PATH), "serve", str(model or self.model), "--alias", "t", "--dry-run", *extra],
            text=True, capture_output=True, env=self.env, check=False,
        )

    @staticmethod
    def _argv(proc: subprocess.CompletedProcess) -> list[str]:
        line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("ExecStart="))
        return [tok.strip('"') for tok in line[len("ExecStart="):].split(" ")]

    def test_defaults_keep_every_uma_invariant_and_bound_the_cache(self) -> None:
        proc = self._serve()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = self._argv(proc)
        for flag, val in (("-np", "1"), ("-ub", "128"), ("-fa", "on"), ("--load-mode", "dio")):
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


if __name__ == "__main__":
    unittest.main()
