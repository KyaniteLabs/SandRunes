#!/usr/bin/env python3
"""Wave 3 Lane 3B runtime tests for MO-13 diffusion_sched and SP-14 mtp_planner."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.sandrune import diffusion_sched as ds  # noqa: E402
from tools.sandrune import mtp_planner as mp  # noqa: E402

# GGUF v3 value type tags.
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8

# GGML tensor type IDs matching roofline_ceiling.GGML_TYPE_SPEC.
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_Q4_K = 12


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    meta: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, tuple[int, ...], int]],
    version: int = 3,
) -> Path:
    """Write a minimal valid GGUF v2/v3 header + tensor descriptors (no weight payload needed)."""
    parts: list[bytes] = [
        b"GGUF",
        struct.pack("<IQQ", version, len(tensors), len(meta)),
    ]
    for key, vtype, encoded in meta:
        parts.append(_gguf_str(key))
        parts.append(struct.pack("<I", vtype))
        parts.append(encoded)
    offset = 0
    for name, dims, gtype in tensors:
        parts.append(_gguf_str(name))
        parts.append(struct.pack("<I", len(dims)))
        for d in dims:
            parts.append(struct.pack("<Q", d))
        parts.append(struct.pack("<IQ", gtype, offset))
        offset += 64
    path.write_bytes(b"".join(parts))
    return path


def _kv_str(key: str, val: str) -> tuple[str, int, bytes]:
    return (key, _GGUF_TYPE_STRING, _gguf_str(val))


def _kv_u32(key: str, val: int) -> tuple[str, int, bytes]:
    return (key, _GGUF_TYPE_UINT32, struct.pack("<I", val))


class TestMtpGgufInspection(unittest.TestCase):
    def _qwen35_mtp_tensors(self, blk: int = 32, n_embd: int = 256, n_vocab: int = 1024):
        return [
            ("token_embd.weight", (n_embd, n_vocab), _GGML_Q4_K),
            ("output.weight", (n_embd, n_vocab), _GGML_Q4_K),
            ("output_norm.weight", (n_embd,), _GGML_F32),
            ("blk.0.attn_norm.weight", (n_embd,), _GGML_F32),
            ("blk.%d.attn_norm.weight" % blk, (n_embd,), _GGML_F32),
            ("blk.%d.nextn.eh_proj.weight" % blk, (2 * n_embd, n_embd), _GGML_F16),
            ("blk.%d.nextn.enorm.weight" % blk, (n_embd,), _GGML_F32),
            ("blk.%d.nextn.hnorm.weight" % blk, (n_embd,), _GGML_F32),
            ("blk.%d.nextn.shared_head_norm.weight" % blk, (n_embd,), _GGML_F32),
        ]

    def test_detects_qwen35_nextn_mtp_and_emits_runnable_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "Qwopus3.5-4B-Coder-MTP-Q4_K_M.gguf"
            _write_synthetic_gguf(
                gguf,
                meta=[
                    _kv_str("general.architecture", "qwen35"),
                    _kv_u32("qwen35.block_count", 32),
                    _kv_u32("qwen35.embedding_length", 256),
                    _kv_u32("qwen35.nextn_predict_layers", 1),
                ],
                tensors=self._qwen35_mtp_tensors(blk=32, n_embd=256, n_vocab=70000),
            )
            r = mp.inspect_gguf_mtp_tensors(gguf, vram_free_bytes=10**9)
            self.assertTrue(r["ok"])
            self.assertEqual(r["arch"], "qwen35")
            self.assertEqual(r["hidden_size"], 256)
            self.assertEqual(r["vocab_size"], 70000)
            self.assertEqual(r["n_mtp_layers"], 1)
            self.assertEqual(r["mtp_block_indices"], [32])
            self.assertEqual(r["mtp_tensor_count"], 4)
            self.assertGreater(r["bytes"]["extra_weight_bytes"], 0)
            self.assertEqual(r["bytes"]["extra_kv_bytes"], 0)
            self.assertGreaterEqual(r["bytes"]["vram_headroom_bytes"], 0)
            # Runnable llama-server flags (--spec-draft-n-max, not removed --draft-max).
            self.assertIn("--spec-type", r["serve_argv"])
            self.assertIn("draft-mtp", r["serve_argv"])
            self.assertIn("--spec-draft-n-max", r["serve_argv"])
            self.assertNotIn("--draft-max", r["serve_argv"])
            self.assertIn("--cors-origins", r["serve_argv"])
            self.assertIn("localhost", r["serve_argv"])
            self.assertEqual(r["download_hint_flags"], ["--mtp"])
            self.assertEqual(r["bench_argv"][0], "llama-bench")
            self.assertEqual(r["env_hints"]["SANDRUNE_DRAFT_VOCAB_LIMIT"], "65536")
            self.assertNotIn("QWEN4_MTP_VOCAB_LIMIT", r["env_hints"])
            self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_qwen4exp_hyper_connection_hnorm_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "qwen4exp-mtp.gguf"
            n_embd = 128
            hc = 4
            n_vocab = 80000
            _write_synthetic_gguf(
                gguf,
                meta=[
                    _kv_str("general.architecture", "qwen4exp"),
                    _kv_u32("qwen4exp.embedding_length", n_embd),
                    _kv_u32("qwen4exp.nextn_predict_layers", 1),
                    _kv_u32("qwen4exp.hyper_connection_count", hc),
                ],
                tensors=[
                    ("token_embd.weight", (n_embd, n_vocab), _GGML_Q4_K),
                    ("output.weight", (n_embd, n_vocab), _GGML_Q4_K),
                    ("blk.24.nextn.eh_proj.weight", (2 * n_embd, n_embd), _GGML_F16),
                    ("blk.24.nextn.enorm.weight", (n_embd,), _GGML_F32),
                    ("blk.24.nextn.hnorm.weight", (n_embd * hc,), _GGML_F32),
                ],
            )
            r = mp.inspect_gguf_mtp_tensors(gguf, draft_vocab_limit=32768)
            self.assertEqual(r["arch"], "qwen4exp")
            self.assertEqual(r["env_hints"]["SANDRUNE_DRAFT_VOCAB_LIMIT"], "32768")
            self.assertEqual(r["env_hints"]["QWEN4_MTP_VOCAB_LIMIT"], "32768")

    def test_deepseek2_shared_embed_and_head_savings(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "ds2-mtp.gguf"
            n_embd = 128
            n_vocab = 2048
            _write_synthetic_gguf(
                gguf,
                meta=[
                    _kv_str("general.architecture", "deepseek2"),
                    _kv_u32("deepseek2.embedding_length", n_embd),
                    _kv_u32("deepseek2.nextn_predict_layers", 1),
                ],
                tensors=[
                    ("token_embd.weight", (n_embd, n_vocab), _GGML_F16),
                    ("output.weight", (n_embd, n_vocab), _GGML_F16),
                    ("blk.60.nextn.eh_proj.weight", (2 * n_embd, n_embd), _GGML_F16),
                    ("blk.60.nextn.enorm.weight", (n_embd,), _GGML_F32),
                    ("blk.60.nextn.hnorm.weight", (n_embd,), _GGML_F32),
                    ("blk.60.nextn.embed_tokens.weight", (n_embd, n_vocab), _GGML_F16),
                    ("blk.60.nextn.shared_head_head.weight", (n_embd, n_vocab), _GGML_F16),
                ],
            )
            shared = mp.inspect_gguf_mtp_tensors(gguf, share_embed=True, share_lm_head=True)
            unshared = mp.inspect_gguf_mtp_tensors(gguf, share_embed=False, share_lm_head=False)
            self.assertTrue(shared["has_own_embed_tokens"])
            self.assertTrue(shared["has_own_shared_head"])
            self.assertGreater(shared["bytes"]["saved_embed_bytes"], 0)
            self.assertGreater(shared["bytes"]["saved_lm_head_bytes"], 0)
            self.assertLess(shared["bytes"]["extra_weight_bytes"], unshared["bytes"]["extra_weight_bytes"])

    def test_d2t_remapped_output_vocab_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "qwen35-d2t.gguf"
            n_embd = 128
            n_vocab = 4096
            n_vocab_draft = 1024
            _write_synthetic_gguf(
                gguf,
                meta=[
                    _kv_str("general.architecture", "qwen35"),
                    _kv_u32("qwen35.embedding_length", n_embd),
                    _kv_u32("qwen35.nextn_predict_layers", 1),
                ],
                tensors=[
                    ("token_embd.weight", (n_embd, n_vocab), _GGML_F16),
                    ("output.weight", (n_embd, n_vocab_draft), _GGML_F16),
                    ("d2t.weight", (n_vocab_draft,), _GGML_F32),
                    ("blk.32.nextn.eh_proj.weight", (2 * n_embd, n_embd), _GGML_F16),
                    ("blk.32.nextn.enorm.weight", (n_embd,), _GGML_F32),
                    ("blk.32.nextn.hnorm.weight", (n_embd,), _GGML_F32),
                    ("blk.32.nextn.shared_head_head.weight", (n_embd, n_vocab_draft), _GGML_F16),
                ],
            )
            r = mp.inspect_gguf_mtp_tensors(gguf)
            self.assertTrue(r["has_d2t"])
            self.assertEqual(r["vocab_size"], n_vocab)
            self.assertEqual(r["vocab_out_size"], n_vocab_draft)

    def test_non_mtp_gguf_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "plain-qwen3.gguf"
            _write_synthetic_gguf(
                gguf,
                meta=[
                    _kv_str("general.architecture", "qwen3"),
                    _kv_u32("qwen3.embedding_length", 128),
                ],
                tensors=[
                    ("token_embd.weight", (128, 1024), _GGML_Q4_K),
                    ("output.weight", (128, 1024), _GGML_Q4_K),
                    ("blk.0.attn_norm.weight", (128,), _GGML_F32),
                ],
            )
            with self.assertRaises(ValueError) as ctx:
                mp.inspect_gguf_mtp_tensors(gguf)
            self.assertIn("NO_MTP_TENSORS", str(ctx.exception))

    def test_missing_and_corrupt_gguf_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                mp.inspect_gguf_mtp_tensors(Path(tmp) / "missing.gguf")
            self.assertIn("MISSING_GGUF", str(ctx.exception))

            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(b"NOT_A_GGUF_FILE")
            with self.assertRaises(ValueError) as ctx2:
                mp.inspect_gguf_mtp_tensors(bad)
            self.assertIn("INVALID_GGUF", str(ctx2.exception))

    def test_vocab_mismatch_missing_glue_and_layer_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Vocab mismatch in shared_head_head.
            g_vocab = Path(tmp) / "vocab_bad.gguf"
            _write_synthetic_gguf(
                g_vocab,
                meta=[_kv_str("general.architecture", "qwen35"), _kv_u32("qwen35.embedding_length", 128)],
                tensors=[
                    ("token_embd.weight", (128, 1024), _GGML_F16),
                    ("output.weight", (128, 1024), _GGML_F16),
                    ("blk.16.nextn.eh_proj.weight", (256, 128), _GGML_F16),
                    ("blk.16.nextn.enorm.weight", (128,), _GGML_F32),
                    ("blk.16.nextn.hnorm.weight", (128,), _GGML_F32),
                    ("blk.16.nextn.shared_head_head.weight", (128, 512), _GGML_F16),
                ],
            )
            with self.assertRaises(ValueError) as ctx:
                mp.inspect_gguf_mtp_tensors(g_vocab)
            self.assertIn("MTP_VOCAB_MISMATCH", str(ctx.exception))

            # Missing hnorm glue tensor.
            g_glue = Path(tmp) / "glue_bad.gguf"
            _write_synthetic_gguf(
                g_glue,
                meta=[_kv_str("general.architecture", "qwen35"), _kv_u32("qwen35.embedding_length", 128)],
                tensors=[
                    ("token_embd.weight", (128, 1024), _GGML_F16),
                    ("output.weight", (128, 1024), _GGML_F16),
                    ("blk.16.nextn.eh_proj.weight", (256, 128), _GGML_F16),
                    ("blk.16.nextn.enorm.weight", (128,), _GGML_F32),
                ],
            )
            with self.assertRaises(ValueError) as ctx2:
                mp.inspect_gguf_mtp_tensors(g_glue)
            self.assertIn("hnorm", str(ctx2.exception))

            # Layer count mismatch.
            g_cnt = Path(tmp) / "cnt_bad.gguf"
            _write_synthetic_gguf(
                g_cnt,
                meta=[
                    _kv_str("general.architecture", "qwen35"),
                    _kv_u32("qwen35.embedding_length", 128),
                    _kv_u32("qwen35.nextn_predict_layers", 2),
                ],
                tensors=self._qwen35_mtp_tensors(blk=16, n_embd=128, n_vocab=1024),
            )
            with self.assertRaises(ValueError) as ctx3:
                mp.inspect_gguf_mtp_tensors(g_cnt)
            self.assertIn("MTP_LAYER_COUNT_MISMATCH", str(ctx3.exception))

    def test_infeasible_vram_and_bad_draft_vocab_limit_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "fit.gguf"
            _write_synthetic_gguf(
                gguf,
                meta=[_kv_str("general.architecture", "qwen35"), _kv_u32("qwen35.embedding_length", 128)],
                tensors=self._qwen35_mtp_tensors(blk=8, n_embd=128, n_vocab=1024),
            )
            with self.assertRaises(ValueError) as ctx:
                mp.inspect_gguf_mtp_tensors(gguf, vram_free_bytes=16)
            self.assertIn("INFEASIBLE_MTP_VRAM", str(ctx.exception))

            with self.assertRaises(ValueError):
                mp.inspect_gguf_mtp_tensors(gguf, draft_vocab_limit=128)
            with self.assertRaises(ValueError):
                mp.inspect_gguf_mtp_tensors(gguf, draft_vocab_limit=2048)

    def test_cli_inspect_subcommand_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.gguf"
            _write_synthetic_gguf(
                good,
                meta=[
                    _kv_str("general.architecture", "qwen35"),
                    _kv_u32("qwen35.embedding_length", 128),
                    _kv_u32("qwen35.nextn_predict_layers", 1),
                ],
                tensors=self._qwen35_mtp_tensors(blk=8, n_embd=128, n_vocab=1024),
            )
            plain = Path(tmp) / "plain.gguf"
            _write_synthetic_gguf(
                plain,
                meta=[_kv_str("general.architecture", "qwen3"), _kv_u32("qwen3.embedding_length", 128)],
                tensors=[("token_embd.weight", (128, 1024), _GGML_F16)],
            )
            p_ok = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mtp_planner", "inspect", "--gguf", str(good), "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            out = json.loads(p_ok.stdout)
            self.assertTrue(out["ok"])
            self.assertEqual(out["mtp_block_indices"], [8])

            p_fail = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mtp_planner", "inspect", "--gguf", str(plain)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_fail.returncode, 2)
            self.assertIn("NO_MTP_TENSORS", p_fail.stderr)


class TestDiffusionRuntime(unittest.TestCase):
    def test_parallel_unmask_progress_and_step_reduction(self):
        # Low-confidence block: min_unmask >= 1 guarantees forward progress every step.
        step = ds.plan_denoise_step([True] * 6, [0.1, 0.2, 0.3, 0.25, 0.15, 0.05], confidence_threshold=0.9, min_unmask=1)
        self.assertEqual(step["unmask_indices"], [2])
        self.assertEqual(step["remaining_masked"], 5)

        # High-confidence block: collapses denoise steps far below max_steps.
        sim = ds.simulate_diffusion_decode(
            8,
            [
                [0.95, 0.96, 0.92, 0.91, 0.10, 0.20, 0.30, 0.40],
                [0.00, 0.00, 0.00, 0.00, 0.99, 0.93, 0.90, 0.88],
            ],
            max_steps=16,
            confidence_threshold=0.85,
        )
        self.assertTrue(sim["all_unmasked"])
        self.assertEqual(sim["steps_run"], 2)
        self.assertAlmostEqual(sim["step_speedup"], 8.0)

    def test_env_parsing_defaults_off_and_fails_closed(self):
        off = ds.resolve_runtime_config_from_env({})
        self.assertFalse(off["enabled"])
        self.assertIsNone(off["confidence_threshold"])
        self.assertIsNone(off["min_unmask"])

        on = ds.resolve_runtime_config_from_env({
            ds.ENV_CONF_THRESH: "0.80",
            ds.ENV_MIN_UNMASK: "2",
            ds.ENV_MAX_UNMASK: "8",
        })
        self.assertTrue(on["enabled"])
        self.assertAlmostEqual(on["confidence_threshold"], 0.80)
        self.assertEqual(on["min_unmask"], 2)
        self.assertEqual(on["max_unmask"], 8)

        bad_envs = [
            {ds.ENV_CONF_THRESH: ""},
            {ds.ENV_CONF_THRESH: "nan"},
            {ds.ENV_CONF_THRESH: "inf"},
            {ds.ENV_CONF_THRESH: "1.5"},
            {ds.ENV_CONF_THRESH: "-0.1"},
            {ds.ENV_CONF_THRESH: "0.5\n"},
            {ds.ENV_MIN_UNMASK: "0"},
            {ds.ENV_MIN_UNMASK: "-2"},
            {ds.ENV_MIN_UNMASK: "1.5"},
            {ds.ENV_MIN_UNMASK: "abc"},
            {ds.ENV_MIN_UNMASK: "5", ds.ENV_MAX_UNMASK: "2"},
        ]
        for env in bad_envs:
            with self.subTest(env=env):
                with self.assertRaises(ValueError):
                    ds.resolve_runtime_config_from_env(env)

    def test_build_cli_and_serve_args_match_repo_flags(self):
        cli_ts = ds.build_diffusion_cli_args(
            "/models/d1-2B.gguf",
            prompt="Hi",
            steps=32,
            max_length=128,
            algorithm="confidence",
            eps=1e-3,
            confidence_threshold=0.82,
            min_unmask=2,
            max_unmask=8,
        )
        self.assertEqual(cli_ts["schedule"], "timestep")
        self.assertEqual(cli_ts["algorithm_id"], 4)
        self.assertIn("--diffusion-steps", cli_ts["argv"])
        self.assertIn("--diffusion-eps", cli_ts["argv"])
        self.assertEqual(cli_ts["env"][ds.ENV_CONF_THRESH], "0.82")
        self.assertEqual(cli_ts["env"][ds.ENV_MIN_UNMASK], "2")
        self.assertEqual(cli_ts["env"][ds.ENV_MAX_UNMASK], "8")

        cli_blk = ds.build_diffusion_cli_args(
            "/models/llada.gguf",
            steps=32,
            max_length=128,
            block_length=32,
        )
        self.assertEqual(cli_blk["schedule"], "block")
        self.assertIn("--diffusion-block-length", cli_blk["argv"])

        # eps and block_length are mutually exclusive per examples/diffusion/diffusion-cli.cpp.
        with self.assertRaises(ValueError):
            ds.build_diffusion_cli_args("/models/m.gguf", eps=1e-3, block_length=32)

        # llama-server argv must NOT include --diffusion-* flags and must lock CORS on loopback.
        srv = ds.build_diffusion_serve_args("/models/d1-2B.gguf", host="127.0.0.1", port=8090, steps=32)
        self.assertFalse(srv["server_supports_diffusion_flags"])
        self.assertFalse(any(a.startswith("--diffusion-") for a in srv["argv"]))
        self.assertIn("--cors-origins", srv["argv"])
        self.assertIn("localhost", srv["argv"])
        self.assertIn("--diffusion-steps", srv["cli_argv"])

    def test_parse_cli_metrics_and_run_benchmark_cli_mode(self):
        out_base = "diffusion step: 64/64 [===] 100%\ntotal time: 2000.00ms, time per step: 31.25ms, sampling time per step: 1.50ms\n"
        out_adap = "diffusion step: 32/32 [===] 100%\ntotal time: 950.00ms, time per step: 29.69ms, sampling time per step: 1.20ms\n"
        parsed = ds.parse_diffusion_cli_metrics(out_base)
        self.assertAlmostEqual(parsed["total_time_ms"], 2000.0)
        self.assertEqual(parsed["steps_seen"], 64)

        with self.assertRaises(ValueError):
            ds.parse_diffusion_cli_metrics("no timing line here")

        dry = ds.run_diffusion_benchmark(
            "llama-diffusion-cli",
            model_path="/models/d1-2B.gguf",
            baseline_steps=64,
            adaptive_steps=32,
            dry_run=True,
        )
        self.assertTrue(dry["dry_run"])
        self.assertAlmostEqual(dry["step_reduction_ratio"], 0.5)
        self.assertAlmostEqual(dry["step_speedup"], 2.0)

        calls = [out_base, out_adap]

        def fake_runner(argv, env, capture_output, text, timeout):
            stdout = calls.pop(0)
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

        live = ds.run_diffusion_benchmark(
            "llama-diffusion-cli",
            model_path="/models/d1-2B.gguf",
            baseline_steps=64,
            adaptive_steps=32,
            confidence_threshold=0.85,
            min_unmask=1,
            runner=fake_runner,
        )
        self.assertFalse(live["dry_run"])
        self.assertAlmostEqual(live["baseline_mean_ms"], 2000.0)
        self.assertAlmostEqual(live["adaptive_mean_ms"], 950.0)
        self.assertGreater(live["wall_speedup"], 2.0)

    def test_run_benchmark_http_mode_and_url_validation(self):
        dry = ds.run_diffusion_benchmark(
            "http://jetson.local:8080",
            baseline_steps=64,
            adaptive_steps=16,
            dry_run=True,
        )
        self.assertEqual(dry["mode"], "http")
        self.assertEqual(dry["url"], "http://jetson.local:8080/v1/chat/completions")
        self.assertEqual(dry["adaptive_request"]["diffusion_steps"], 16)
        self.assertEqual(dry["adaptive_request"]["diffusion_min_unmask"], 1)

        responses = [
            json.dumps({"usage": {"completion_tokens": 32}, "timings": {"predicted_per_second": 40.0}}).encode("utf-8"),
            json.dumps({"usage": {"completion_tokens": 32}, "timings": {"predicted_per_second": 80.0}}).encode("utf-8"),
        ]

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        def fake_opener(req, timeout):
            return FakeResp(responses.pop(0))

        live = ds.run_diffusion_benchmark(
            "http://jetson.local:8080",
            baseline_steps=64,
            adaptive_steps=32,
            opener=fake_opener,
        )
        self.assertFalse(live["dry_run"])
        self.assertEqual(live["baseline_runs"][0]["completion_tokens"], 32)
        self.assertEqual(live["adaptive_runs"][0]["tokens_per_second"], 80.0)

        for bad_url in (
            "http://user:pass@jetson.local:8080",
            "http://jetson.local:8080/v1 chat",
            "http://jetson.local:8080\n",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    ds.run_diffusion_benchmark(bad_url, dry_run=True)

    def test_cli_new_modes_and_fail_closed(self):
        env = dict(os.environ)
        env[ds.ENV_CONF_THRESH] = "bad"
        p_bad_env = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.diffusion_sched", "--check-env"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_bad_env.returncode, 2)
        self.assertIn("ERROR:", p_bad_env.stderr)

        p_dry = subprocess.run(
            [
                sys.executable, "-m", "tools.sandrune.diffusion_sched",
                "--bench", "--target", "http://127.0.0.1:8080",
                "--baseline-steps", "64", "--adaptive-steps", "32",
                "--dry-run", "--json",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_dry.returncode, 0, p_dry.stderr)
        data = json.loads(p_dry.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["mode"], "http")


if __name__ == "__main__":
    unittest.main()
