"""Unit tests for Wave 4 Lane 4B: KE-13, MO-12, and QT-06 upgrades."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Mapping

from tools.sandrune import act_sparsity as asp
from tools.sandrune import multimodal_planner as mp

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_gguf_string(buf: bytearray, text: str) -> None:
    raw = text.encode("utf-8")
    buf.extend(struct.pack("<Q", len(raw)))
    buf.extend(raw)


def _build_synthetic_gguf_v3(
    kvs: list[tuple[str, int, object]],
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> bytes:
    """Build a minimal valid GGUF v3 header + KV + tensor descriptor blob."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, vtype, val in kvs:
        _write_gguf_string(buf, key)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:  # STRING
            _write_gguf_string(buf, str(val))
        elif vtype == 4:  # UINT32
            buf.extend(struct.pack("<I", int(val)))
        elif vtype == 5:  # INT32
            buf.extend(struct.pack("<i", int(val)))
        else:
            raise ValueError(f"unsupported synthetic vtype: {vtype}")
    offset = 0
    for name, dims, gtype in tensors:
        _write_gguf_string(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, offset))
        elems = 1
        for d in dims:
            elems *= d
        offset += elems * (2 if gtype == 1 else 4)
    return bytes(buf)


class TestKE13MultimodalAB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.model = root / "model.gguf"
        self.mmproj = root / "mmproj.gguf"
        self.image = root / "img.png"
        self.model.write_bytes(b"stub-model")
        self.mmproj.write_bytes(b"stub-mmproj")
        self.image.write_bytes(b"stub-image")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_inputs_and_binary_fail_closed(self) -> None:
        res_m = mp.run_mtmd_ab(self.model.with_name("nope.gguf"), self.mmproj, self.image)
        self.assertEqual(res_m["status"], "MISSING_MODEL")
        self.assertIsNone(res_m["speedup"])

        res_p = mp.run_mtmd_ab(self.model, self.mmproj.with_name("nope.gguf"), self.image)
        self.assertEqual(res_p["status"], "MISSING_MMPROJ")

        res_i = mp.run_mtmd_ab(self.model, self.mmproj, self.image.with_name("nope.png"))
        self.assertEqual(res_i["status"], "MISSING_IMAGE")

        res_b = mp.run_mtmd_ab(
            self.model,
            self.mmproj,
            self.image,
            mtmd_bin="/nonexistent/llama-mtmd-cli-wave4",
        )
        self.assertEqual(res_b["status"], "MISSING_BINARY")

    def test_abba_schedule_env_isolation_and_speedup(self) -> None:
        seen_envs: list[str | None] = []
        seen_argvs: list[list[str]] = []

        def fake_runner(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
            seen_argvs.append(list(argv))
            stride_val = env.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE")
            seen_envs.append(stride_val)
            self.assertGreater(timeout_s, 0.0)
            if stride_val == "2":
                return 0, "ok", "prompt eval time = 50.0 ms\neval time = 100.0 ms\ntotal time = 150.0 ms\n"
            return 0, "ok", "prompt eval time = 120.0 ms\neval time = 180.0 ms\ntotal time = 300.0 ms\n"

        prior = os.environ.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE")
        res = mp.run_mtmd_ab(
            self.model,
            self.mmproj,
            self.image,
            stride=2,
            reps=2,
            base_env={"SANDRUNE_VIT_TOKEN_MERGE_STRIDE": "1"},
            runner=fake_runner,
        )
        self.assertEqual(os.environ.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE"), prior)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(seen_envs, [None, "2", "2", None, None, "2", "2", None])
        self.assertEqual(len(seen_argvs), 8)
        self.assertAlmostEqual(res["stock_ms"], 300.0, places=4)
        self.assertAlmostEqual(res["merge_ms"], 150.0, places=4)
        self.assertAlmostEqual(res["speedup"], 2.0, places=4)
        self.assertEqual(len(res["runs"]), 8)

    def test_run_failure_reports_failed_status(self) -> None:
        def failing_runner(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
            return (1, "", "boom") if env.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE") == "2" else (0, "ok", "total time = 100.0 ms")

        res = mp.run_mtmd_ab(self.model, self.mmproj, self.image, reps=1, runner=failing_runner)
        self.assertEqual(res["status"], "RUN_FAILED")
        self.assertIsNotNone(res["stock_ms"])
        self.assertIsNone(res["merge_ms"])
        self.assertIsNone(res["speedup"])

    def test_spawn_capture_real_execution_and_timeout(self) -> None:
        rc, out, err = mp._spawn_capture(
            [sys.executable, "-c", "import os, sys; print(os.environ.get('KE13_ECHO', ''))"],
            {"KE13_ECHO": "hello-ke13"},
            5.0,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.strip(), "hello-ke13")

        rc_t, _, err_t = mp._spawn_capture(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            {},
            0.15,
        )
        self.assertEqual(rc_t, 124)
        self.assertIn("TIMEOUT", err_t)

    def test_validation_rejects_bad_stride_and_reps(self) -> None:
        with self.assertRaises(ValueError):
            mp.run_mtmd_ab(self.model, self.mmproj, self.image, stride=3)
        with self.assertRaises(ValueError):
            mp.run_mtmd_ab(self.model, self.mmproj, self.image, stride=1)
        with self.assertRaises(ValueError):
            mp.run_mtmd_ab(self.model, self.mmproj, self.image, reps=0)

    def test_cli_ab_subcommand_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = mp.main([
                "ab",
                "--model", str(self.model),
                "--mmproj", str(self.mmproj),
                "--image", str(self.image),
                "--mtmd-bin", "/nonexistent/llama-mtmd-cli-wave4",
                "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "MISSING_BINARY")

    def test_multimodal_planner_strict_ascii_no_subprocess(self) -> None:
        path = REPO_ROOT / "tools/sandrune/multimodal_planner.py"
        raw = path.read_bytes()
        self.assertTrue(raw.isascii())
        tree = ast.parse(raw.decode("ascii"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "subprocess")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "subprocess")
            elif isinstance(node, ast.keyword) and node.arg == "shell":
                self.fail("shell= keyword is forbidden in multimodal_planner.py")

    def test_mtmd_graph_ke13_hook_contract(self) -> None:
        text = (REPO_ROOT / "tools/mtmd/mtmd-graph.cpp").read_text(encoding="ascii")
        self.assertIn("SANDRUNE_VIT_TOKEN_MERGE_STRIDE", text)
        self.assertIn("KE-13 ViT token-merge active: stride=%d", text)
        self.assertIn("ggml_pool_1d", text)
        self.assertIn("ggml_repeat_4d", text)
        self.assertNotIn("setenv(", text)
        self.assertNotIn("\nassert(", text)


class TestMO12ActSparsityUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_inspect_nemotron_h_and_moe_and_swiglu(self) -> None:
        # Dense nemotron_h (F16 tensors -> exact 16.0 bpw)
        p_dense = self.root / "nemotron_h.gguf"
        p_dense.write_bytes(_build_synthetic_gguf_v3(
            kvs=[
                ("general.architecture", 8, "nemotron_h"),
                ("general.name", 8, "Nemotron-H-8B"),
                ("nemotron_h.block_count", 4, 2),
                ("nemotron_h.embedding_length", 4, 256),
                ("nemotron_h.feed_forward_length", 4, 1024),
            ],
            tensors=[
                ("blk.0.ffn_up.weight", (256, 1024), 1),
                ("blk.0.ffn_down.weight", (1024, 256), 1),
                ("blk.1.ffn_up.weight", (256, 1024), 1),
                ("blk.1.ffn_down.weight", (1024, 256), 1),
            ],
        ))
        res_d = asp.inspect_gguf_sparsity_eligibility(p_dense)
        self.assertEqual(res_d["status"], "OK")
        self.assertTrue(res_d["eligible"])
        self.assertEqual(res_d["arch"], "nemotron_h")
        self.assertEqual(res_d["activation_kind"], "relu2")
        self.assertFalse(res_d["is_moe"])
        self.assertFalse(res_d["has_gate_proj"])
        self.assertEqual(res_d["n_layers"], 2)
        self.assertEqual(res_d["hidden_dim"], 256)
        self.assertEqual(res_d["ffn_dim"], 1024)
        self.assertAlmostEqual(res_d["quant_bpw"], 16.0, places=3)
        self.assertEqual(len(res_d["per_layer_geometry"]), 2)

        # MoE Cascade-3 / nemotron_h_moe
        p_moe = self.root / "cascade3.gguf"
        p_moe.write_bytes(_build_synthetic_gguf_v3(
            kvs=[
                ("general.architecture", 8, "nemotron_h_moe"),
                ("general.name", 8, "Cascade-3-30B-A3B"),
                ("nemotron_h_moe.block_count", 4, 1),
                ("nemotron_h_moe.embedding_length", 4, 128),
                ("nemotron_h_moe.expert_feed_forward_length", 4, 512),
                ("nemotron_h_moe.expert_count", 4, 8),
            ],
            tensors=[
                ("blk.0.ffn_up_exps.weight", (128, 512, 8), 1),
                ("blk.0.ffn_down_exps.weight", (512, 128, 8), 1),
            ],
        ))
        res_m = asp.inspect_gguf_sparsity_eligibility(p_moe)
        self.assertTrue(res_m["eligible"])
        self.assertTrue(res_m["is_moe"])
        self.assertEqual(res_m["activation_kind"], "relu2")
        self.assertEqual(res_m["n_expert"], 8)

        # Non-ReLU2 architecture must not be marked eligible
        p_llama = self.root / "llama.gguf"
        p_llama.write_bytes(_build_synthetic_gguf_v3(
            kvs=[
                ("general.architecture", 8, "llama"),
                ("llama.block_count", 4, 1),
                ("llama.embedding_length", 4, 128),
                ("llama.feed_forward_length", 4, 512),
            ],
            tensors=[
                ("blk.0.ffn_gate.weight", (128, 512), 1),
                ("blk.0.ffn_up.weight", (128, 512), 1),
                ("blk.0.ffn_down.weight", (512, 128), 1),
            ],
        ))
        res_l = asp.inspect_gguf_sparsity_eligibility(p_llama)
        self.assertFalse(res_l["eligible"])
        self.assertEqual(res_l["activation_kind"], "unknown")
        self.assertTrue(res_l["has_gate_proj"])

    def test_inspect_missing_and_invalid_gguf(self) -> None:
        self.assertEqual(
            asp.inspect_gguf_sparsity_eligibility(self.root / "missing.gguf")["status"],
            "MISSING_MODEL",
        )
        bad = self.root / "bad.gguf"
        bad.write_bytes(b"NOT_GGUF_DATA")
        res = asp.inspect_gguf_sparsity_eligibility(bad)
        self.assertEqual(res["status"], "INVALID_GGUF")
        self.assertFalse(res["eligible"])

    def test_calibrate_relu2_and_plan_integration(self) -> None:
        # 10 segments of 32 channels: 9 dead (negative pre-act), 1 active (positive pre-act) -> 90% sparse.
        layer0 = [-1.0] * (9 * 32) + [2.0] * 32
        layer1 = [-0.5] * (8 * 32) + [0.0] * 32 + [1.5] * 32
        cal = asp.calibrate_relu2_layer_sparsity([layer0, layer1], threshold=0.0, segment_size=32)
        self.assertEqual(cal["schema"], asp.SCHEMA)
        self.assertEqual(cal["activation_kind"], "relu2")
        self.assertAlmostEqual(cal["scalar_sparsity"], 0.90, places=6)
        self.assertAlmostEqual(cal["segment_sparsity"], 0.90, places=6)
        self.assertAlmostEqual(cal["active_channel_ratio"], 0.10, places=6)
        self.assertEqual(cal["segment_skip_schedule"][0]["dead_segment_bitmap"], [1] * 9 + [0])
        self.assertEqual(cal["segment_skip_schedule"][1]["dead_segment_bitmap"], [1] * 9 + [0])

        # Fail-closed plan without KLD
        plan_no_kld = asp.plan_sparse_ffn_dispatch(
            cal, hidden_dim=2048, ffn_dim=8192, quant_bpw=4.5, kld_measured=None
        )
        self.assertEqual(plan_no_kld["gate_status"], asp.GATE_UNVERIFIED_OPT_IN)
        self.assertEqual(plan_no_kld["enabled_layers"], 0)

        # Pass with valid KLD
        plan_ok = asp.plan_sparse_ffn_dispatch(
            cal, hidden_dim=2048, ffn_dim=8192, quant_bpw=4.5, kld_measured=0.005, kld_max=0.02
        )
        self.assertEqual(plan_ok["gate_status"], asp.GATE_PASS)
        self.assertEqual(plan_ok["enabled_layers"], 2)
        self.assertGreater(plan_ok["predicted_decode_ffn_speedup"], 5.0)

        # Reject non-finite pre-activations
        with self.assertRaises(ValueError):
            asp.calibrate_relu2_layer_sparsity([[float("nan"), 1.0]])

    def test_abba_bench_harness(self) -> None:
        model = self.root / "m.gguf"
        model.write_bytes(b"stub")
        seen_modes: list[str] = []

        def fake_bench(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
            is_sparse = env.get("SANDRUNE_SPARSE_FFN") == "1"
            seen_modes.append("sparse" if is_sparse else "dense")
            rows = [
                {"n_prompt": 512, "n_gen": 0, "avg_ts": 400.0 if is_sparse else 250.0},
                {"n_prompt": 0, "n_gen": 128, "avg_ts": 80.0 if is_sparse else 50.0},
            ]
            return 0, json.dumps(rows), ""

        res = asp.run_sparsity_bench_abba(
            model,
            pp=512,
            tg=128,
            reps=2,
            env_dense={"SANDRUNE_SPARSE_FFN": "0"},
            env_sparse={"SANDRUNE_SPARSE_FFN": "1"},
            runner=fake_bench,
        )
        self.assertEqual(res["status"], "OK")
        self.assertEqual(seen_modes, ["dense", "sparse", "sparse", "dense"] * 2)
        self.assertTrue(math.isclose(res["pp_speedup"], 1.6, rel_tol=1e-5))
        self.assertTrue(math.isclose(res["tg_speedup"], 1.6, rel_tol=1e-5))

        # Missing model fails closed
        miss = asp.run_sparsity_bench_abba(self.root / "missing.gguf", runner=fake_bench)
        self.assertEqual(miss["status"], "MISSING_MODEL")

    def test_cli_inspect_and_calibrate(self) -> None:
        p = self.root / "nh.gguf"
        p.write_bytes(_build_synthetic_gguf_v3(
            kvs=[("general.architecture", 8, "nemotron_h")],
            tensors=[("blk.0.ffn_up.weight", (64, 256), 1)],
        ))
        out = io.StringIO()
        with redirect_stdout(out):
            rc = asp.main(["inspect", "--model", str(p), "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out.getvalue())["eligible"])

        old_stdin = sys.stdin
        out2 = io.StringIO()
        try:
            sys.stdin = io.StringIO(json.dumps([[-1.0] * 32 + [1.0] * 32]))
            with redirect_stdout(out2):
                rc2 = asp.main(["calibrate", "--segment-size", "32", "--json"])
        finally:
            sys.stdin = old_stdin
        self.assertEqual(rc2, 0)
        self.assertAlmostEqual(json.loads(out2.getvalue())["segment_sparsity"], 0.5, places=6)

        err = io.StringIO()
        with redirect_stderr(err):
            rc3 = asp.main(["inspect", "--model", str(self.root / "missing.gguf"), "--json"])
        self.assertEqual(rc3, 0)


class TestQT06StaticContracts(unittest.TestCase):
    def test_fp8_header_and_runtime_test_contracts(self) -> None:
        header = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-fp8-guard.h").read_text(encoding="ascii")
        cpp = (REPO_ROOT / "tests/test-fp8-guard-runtime.cpp").read_text(encoding="ascii")
        self.assertIn("verify_fp8_mxfp8_roundtrip_emulation", header)
        self.assertIn("verify_fp8_mxfp8_roundtrip_emulation", cpp)
        for text in (header, cpp):
            self.assertNotIn("assert(", text)
            self.assertNotIn("setenv(", text)


if __name__ == "__main__":
    unittest.main()
