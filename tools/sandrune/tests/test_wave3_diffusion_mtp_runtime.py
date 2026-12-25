#!/usr/bin/env python3
"""Wave 3 Lane 3B runtime tests for MO-13 diffusion_sched and SP-14 mtp_planner."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import diffusion_sched as ds  # noqa: E402
from tools.sandrune import mtp_planner as mp  # noqa: E402

_F32, _F16, _Q4_K = 0, 1, 12


def _gguf(path: Path, meta: dict, tensors: list[tuple[str, tuple[int, ...], int]]) -> Path:
    return _ts.write_synthetic_gguf(path, metadata=meta, tensors=[(n, d, t, 0) for n, d, t in tensors], alignment=1)


def _q35_tensors(blk: int = 32, ne: int = 256, nv: int = 1024):
    return [
        ("token_embd.weight", (ne, nv), _Q4_K), ("output.weight", (ne, nv), _Q4_K), ("output_norm.weight", (ne,), _F32),
        ("blk.0.attn_norm.weight", (ne,), _F32), (f"blk.{blk}.attn_norm.weight", (ne,), _F32),
        (f"blk.{blk}.nextn.eh_proj.weight", (2 * ne, ne), _F16), (f"blk.{blk}.nextn.enorm.weight", (ne,), _F32),
        (f"blk.{blk}.nextn.hnorm.weight", (ne,), _F32), (f"blk.{blk}.nextn.shared_head_norm.weight", (ne,), _F32),
    ]


class TestMtpGgufInspection(unittest.TestCase):
    def test_detects_qwen35_qwen4exp_deepseek2_and_d2t(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            g = _gguf(t / "Qwopus3.5-4B-Coder-MTP-Q4_K_M.gguf", {"general.architecture": "qwen35", "qwen35.block_count": 32, "qwen35.embedding_length": 256, "qwen35.nextn_predict_layers": 1}, _q35_tensors(32, 256, 70000))
            r = mp.inspect_gguf_mtp_tensors(g, vram_free_bytes=10**9)
            self.assertEqual((r["ok"], r["arch"], r["hidden_size"], r["vocab_size"], r["n_mtp_layers"], r["mtp_block_indices"], r["mtp_tensor_count"]), (True, "qwen35", 256, 70000, 1, [32], 4))
            self.assertTrue(r["bytes"]["extra_weight_bytes"] > 0 and r["bytes"]["extra_kv_bytes"] == 0 and r["bytes"]["vram_headroom_bytes"] >= 0)
            self.assertTrue(all(x in r["serve_argv"] for x in ("--spec-type", "draft-mtp", "--spec-draft-n-max", "--cors-origins", "localhost")) and "--draft-max" not in r["serve_argv"])
            self.assertTrue(r["download_hint_flags"] == ["--mtp"] and r["bench_argv"][0] == "llama-bench" and r["env_hints"]["SANDRUNE_DRAFT_VOCAB_LIMIT"] == "65536" and "QWEN4_MTP_VOCAB_LIMIT" not in r["env_hints"])
            self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

            g4 = _gguf(t / "qwen4exp-mtp.gguf", {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 128, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.hyper_connection_count": 4},
                       [("token_embd.weight", (128, 80000), _Q4_K), ("output.weight", (128, 80000), _Q4_K), ("blk.24.nextn.eh_proj.weight", (256, 128), _F16), ("blk.24.nextn.enorm.weight", (128,), _F32), ("blk.24.nextn.hnorm.weight", (512,), _F32)])
            r4 = mp.inspect_gguf_mtp_tensors(g4, draft_vocab_limit=32768)
            self.assertEqual((r4["arch"], r4["env_hints"]["SANDRUNE_DRAFT_VOCAB_LIMIT"], r4["env_hints"]["QWEN4_MTP_VOCAB_LIMIT"]), ("qwen4exp", "32768", "32768"))

            gd = _gguf(t / "ds2-mtp.gguf", {"general.architecture": "deepseek2", "deepseek2.embedding_length": 128, "deepseek2.nextn_predict_layers": 1},
                       [("token_embd.weight", (128, 2048), _F16), ("output.weight", (128, 2048), _F16), ("blk.60.nextn.eh_proj.weight", (256, 128), _F16), ("blk.60.nextn.enorm.weight", (128,), _F32), ("blk.60.nextn.hnorm.weight", (128,), _F32), ("blk.60.nextn.embed_tokens.weight", (128, 2048), _F16), ("blk.60.nextn.shared_head_head.weight", (128, 2048), _F16)])
            sh, un = mp.inspect_gguf_mtp_tensors(gd, share_embed=True, share_lm_head=True), mp.inspect_gguf_mtp_tensors(gd, share_embed=False, share_lm_head=False)
            self.assertTrue(sh["has_own_embed_tokens"] and sh["has_own_shared_head"] and sh["bytes"]["saved_embed_bytes"] > 0 and sh["bytes"]["saved_lm_head_bytes"] > 0 and sh["bytes"]["extra_weight_bytes"] < un["bytes"]["extra_weight_bytes"])

            gdt = _gguf(t / "qwen35-d2t.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 128, "qwen35.nextn_predict_layers": 1},
                        [("token_embd.weight", (128, 4096), _F16), ("output.weight", (128, 1024), _F16), ("d2t.weight", (1024,), _F32), ("blk.32.nextn.eh_proj.weight", (256, 128), _F16), ("blk.32.nextn.enorm.weight", (128,), _F32), ("blk.32.nextn.hnorm.weight", (128,), _F32), ("blk.32.nextn.shared_head_head.weight", (128, 1024), _F16)])
            rdt = mp.inspect_gguf_mtp_tensors(gdt)
            self.assertEqual((rdt["has_d2t"], rdt["vocab_size"], rdt["vocab_out_size"]), (True, 4096, 1024))

    def test_fail_closed_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            plain = _gguf(t / "plain.gguf", {"general.architecture": "qwen3", "qwen3.embedding_length": 128}, [("token_embd.weight", (128, 1024), _Q4_K), ("output.weight", (128, 1024), _Q4_K), ("blk.0.attn_norm.weight", (128,), _F32)])
            bad = t / "bad.gguf"
            bad.write_bytes(b"NOT_A_GGUF_FILE")
            gv = _gguf(t / "vb.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 128}, [("token_embd.weight", (128, 1024), _F16), ("output.weight", (128, 1024), _F16), ("blk.16.nextn.eh_proj.weight", (256, 128), _F16), ("blk.16.nextn.enorm.weight", (128,), _F32), ("blk.16.nextn.hnorm.weight", (128,), _F32), ("blk.16.nextn.shared_head_head.weight", (128, 512), _F16)])
            gg = _gguf(t / "gb.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 128}, [("token_embd.weight", (128, 1024), _F16), ("output.weight", (128, 1024), _F16), ("blk.16.nextn.eh_proj.weight", (256, 128), _F16), ("blk.16.nextn.enorm.weight", (128,), _F32)])
            gc = _gguf(t / "cb.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 128, "qwen35.nextn_predict_layers": 2}, _q35_tensors(16, 128, 1024))
            gf = _gguf(t / "fit.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 128, "qwen35.nextn_predict_layers": 1}, _q35_tensors(8, 128, 1024))
            for path, kw, needle in (
                (plain, {}, "NO_MTP_TENSORS"), (t / "missing.gguf", {}, "MISSING_GGUF"), (bad, {}, "INVALID_GGUF"),
                (gv, {}, "MTP_VOCAB_MISMATCH"), (gg, {}, "hnorm"), (gc, {}, "MTP_LAYER_COUNT_MISMATCH"),
                (gf, {"vram_free_bytes": 16}, "INFEASIBLE_MTP_VRAM"), (gf, {"draft_vocab_limit": 128}, ""), (gf, {"draft_vocab_limit": 2048}, ""),
            ):
                with self.assertRaises(ValueError) as ctx:
                    mp.inspect_gguf_mtp_tensors(path, **kw)
                if needle:
                    self.assertIn(needle, str(ctx.exception))
            p_ok = subprocess.run([sys.executable, "-m", "tools.sandrune.mtp_planner", "inspect", "--gguf", str(gf), "--json"], cwd=_ts.REPO_ROOT, capture_output=True, text=True)
            p_fl = subprocess.run([sys.executable, "-m", "tools.sandrune.mtp_planner", "inspect", "--gguf", str(plain)], cwd=_ts.REPO_ROOT, capture_output=True, text=True)
            self.assertTrue((p_ok.returncode, json.loads(p_ok.stdout)["ok"], json.loads(p_ok.stdout)["mtp_block_indices"]) == (0, True, [8]) and p_fl.returncode == 2 and "NO_MTP_TENSORS" in p_fl.stderr)


class TestDiffusionRuntime(unittest.TestCase):
    def test_unmask_env_args_and_benchmarks(self) -> None:
        st = ds.plan_denoise_step([True] * 6, [0.1, 0.2, 0.3, 0.25, 0.15, 0.05], confidence_threshold=0.9, min_unmask=1)
        sim = ds.simulate_diffusion_decode(8, [[0.95, 0.96, 0.92, 0.91, 0.10, 0.20, 0.30, 0.40], [0.00, 0.00, 0.00, 0.00, 0.99, 0.93, 0.90, 0.88]], max_steps=16, confidence_threshold=0.85)
        self.assertEqual((st["unmask_indices"], st["remaining_masked"], sim["all_unmasked"], sim["steps_run"], sim["step_speedup"]), ([2], 5, True, 2, 8.0))
        off = ds.resolve_runtime_config_from_env({})
        on = ds.resolve_runtime_config_from_env({ds.ENV_CONF_THRESH: "0.80", ds.ENV_MIN_UNMASK: "2", ds.ENV_MAX_UNMASK: "8"})
        self.assertEqual((off["enabled"], off["confidence_threshold"], off["min_unmask"], on["enabled"], on["min_unmask"], on["max_unmask"]), (False, None, None, True, 2, 8))
        self.assertAlmostEqual(on["confidence_threshold"], 0.80)
        for env in ({ds.ENV_CONF_THRESH: ""}, {ds.ENV_CONF_THRESH: "nan"}, {ds.ENV_CONF_THRESH: "inf"}, {ds.ENV_CONF_THRESH: "1.5"}, {ds.ENV_CONF_THRESH: "-0.1"}, {ds.ENV_CONF_THRESH: "0.5\n"},
                    {ds.ENV_MIN_UNMASK: "0"}, {ds.ENV_MIN_UNMASK: "-2"}, {ds.ENV_MIN_UNMASK: "1.5"}, {ds.ENV_MIN_UNMASK: "abc"}, {ds.ENV_MIN_UNMASK: "5", ds.ENV_MAX_UNMASK: "2"}):
            with self.assertRaises(ValueError):
                ds.resolve_runtime_config_from_env(env)
        ct = ds.build_diffusion_cli_args("/models/d1-2B.gguf", prompt="Hi", steps=32, max_length=128, algorithm="confidence", eps=1e-3, confidence_threshold=0.82, min_unmask=2, max_unmask=8)
        cb = ds.build_diffusion_cli_args("/models/llada.gguf", steps=32, max_length=128, block_length=32)
        sr = ds.build_diffusion_serve_args("/models/d1-2B.gguf", host="127.0.0.1", port=8090, steps=32)
        self.assertTrue((ct["schedule"], ct["algorithm_id"], ct["env"][ds.ENV_CONF_THRESH], ct["env"][ds.ENV_MIN_UNMASK], ct["env"][ds.ENV_MAX_UNMASK]) == ("timestep", 4, "0.82", "2", "8") and "--diffusion-steps" in ct["argv"] and "--diffusion-eps" in ct["argv"])
        self.assertTrue(cb["schedule"] == "block" and "--diffusion-block-length" in cb["argv"])
        with self.assertRaises(ValueError):
            ds.build_diffusion_cli_args("/models/m.gguf", eps=1e-3, block_length=32)
        self.assertTrue((not sr["server_supports_diffusion_flags"]) and not any(a.startswith("--diffusion-") for a in sr["argv"]) and "--cors-origins" in sr["argv"] and "localhost" in sr["argv"] and "--diffusion-steps" in sr["cli_argv"])

        ob = "diffusion step: 64/64 [===] 100%\ntotal time: 2000.00ms, time per step: 31.25ms, sampling time per step: 1.50ms\n"
        oa = "diffusion step: 32/32 [===] 100%\ntotal time: 950.00ms, time per step: 29.69ms, sampling time per step: 1.20ms\n"
        pm = ds.parse_diffusion_cli_metrics(ob)
        self.assertEqual((pm["total_time_ms"], pm["steps_seen"]), (2000.0, 64))
        with self.assertRaises(ValueError):
            ds.parse_diffusion_cli_metrics("no timing line here")
        dry = ds.run_diffusion_benchmark("llama-diffusion-cli", model_path="/models/d1-2B.gguf", baseline_steps=64, adaptive_steps=32, dry_run=True)
        calls = [ob, oa]
        live = ds.run_diffusion_benchmark("llama-diffusion-cli", model_path="/models/d1-2B.gguf", baseline_steps=64, adaptive_steps=32, confidence_threshold=0.85, min_unmask=1, runner=lambda *a, **k: SimpleNamespace(returncode=0, stdout=calls.pop(0), stderr=""))
        self.assertTrue(dry["dry_run"] and dry["step_reduction_ratio"] == 0.5 and dry["step_speedup"] == 2.0 and not live["dry_run"] and live["baseline_mean_ms"] == 2000.0 and live["adaptive_mean_ms"] == 950.0 and live["wall_speedup"] > 2.0)

        hd = ds.run_diffusion_benchmark("http://jetson.local:8080", baseline_steps=64, adaptive_steps=16, dry_run=True)
        self.assertEqual((hd["mode"], hd["url"], hd["adaptive_request"]["diffusion_steps"], hd["adaptive_request"]["diffusion_min_unmask"]), ("http", "http://jetson.local:8080/v1/chat/completions", 16, 1))
        resps = [json.dumps({"usage": {"completion_tokens": 32}, "timings": {"predicted_per_second": v}}).encode() for v in (40.0, 80.0)]

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        hl = ds.run_diffusion_benchmark("http://jetson.local:8080", baseline_steps=64, adaptive_steps=32, opener=lambda r, timeout: FakeResp(resps.pop(0)))
        self.assertTrue((not hl["dry_run"]) and hl["baseline_runs"][0]["completion_tokens"] == 32 and hl["adaptive_runs"][0]["tokens_per_second"] == 80.0)
        for bad_url in ("http://user:pass@jetson.local:8080", "http://jetson.local:8080/v1 chat", "http://jetson.local:8080\n"):
            with self.assertRaises(ValueError):
                ds.run_diffusion_benchmark(bad_url, dry_run=True)

        p_bad = subprocess.run([sys.executable, "-m", "tools.sandrune.diffusion_sched", "--check-env"], cwd=_ts.REPO_ROOT, env={**os.environ, ds.ENV_CONF_THRESH: "bad"}, capture_output=True, text=True)
        p_dry = subprocess.run([sys.executable, "-m", "tools.sandrune.diffusion_sched", "--bench", "--target", "http://127.0.0.1:8080", "--baseline-steps", "64", "--adaptive-steps", "32", "--dry-run", "--json"], cwd=_ts.REPO_ROOT, capture_output=True, text=True)
        self.assertTrue(p_bad.returncode == 2 and "ERROR:" in p_bad.stderr and p_dry.returncode == 0 and json.loads(p_dry.stdout)["dry_run"] and json.loads(p_dry.stdout)["mode"] == "http")


if __name__ == "__main__":
    unittest.main()
