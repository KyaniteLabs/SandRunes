"""Unit tests for Wave 4 Lane 4B: KE-13, MO-12, and QT-06 upgrades."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Mapping

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import act_sparsity as asp
from tools.sandrune import multimodal_planner as mp

REPO_ROOT = _ts.REPO_ROOT


def _gguf(path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int]]) -> Path:
    meta = {k: (vt, v) for k, vt, v in kvs}
    tlist = [(name, dims, gtype, 0) for name, dims, gtype in tensors]
    return _ts.write_synthetic_gguf(path, metadata=meta, tensors=tlist)


class TestKE13MultimodalAB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.model, self.mmproj, self.image = root / "model.gguf", root / "mmproj.gguf", root / "img.png"
        for p, b in ((self.model, b"stub-model"), (self.mmproj, b"stub-mmproj"), (self.image, b"stub-image")):
            p.write_bytes(b)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_inputs_and_validation(self) -> None:
        self.assertEqual((mp.run_mtmd_ab(self.model.with_name("nope.gguf"), self.mmproj, self.image)["status"], mp.run_mtmd_ab(self.model.with_name("nope.gguf"), self.mmproj, self.image)["speedup"]), ("MISSING_MODEL", None))
        self.assertEqual(mp.run_mtmd_ab(self.model, self.mmproj.with_name("nope.gguf"), self.image)["status"], "MISSING_MMPROJ")
        self.assertEqual(mp.run_mtmd_ab(self.model, self.mmproj, self.image.with_name("nope.png"))["status"], "MISSING_IMAGE")
        self.assertEqual(mp.run_mtmd_ab(self.model, self.mmproj, self.image, mtmd_bin="/nonexistent/llama-mtmd-cli-wave4")["status"], "MISSING_BINARY")
        for kw in ({"stride": 3}, {"stride": 1}, {"reps": 0}):
            with self.assertRaises(ValueError):
                mp.run_mtmd_ab(self.model, self.mmproj, self.image, **kw)

    def test_abba_schedule_and_failures(self) -> None:
        seen_envs: list[str | None] = []
        seen_argvs: list[list[str]] = []

        def fake_runner(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
            seen_argvs.append(list(argv))
            sv = env.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE")
            seen_envs.append(sv)
            self.assertGreater(timeout_s, 0.0)
            if sv == "2":
                return 0, "ok", "prompt eval time = 50.0 ms\neval time = 100.0 ms\ntotal time = 150.0 ms\n"
            return 0, "ok", "prompt eval time = 120.0 ms\neval time = 180.0 ms\ntotal time = 300.0 ms\n"

        prior = os.environ.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE")
        res = mp.run_mtmd_ab(self.model, self.mmproj, self.image, stride=2, reps=2, base_env={"SANDRUNE_VIT_TOKEN_MERGE_STRIDE": "1"}, runner=fake_runner)
        self.assertEqual((os.environ.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE"), res["status"], seen_envs, len(seen_argvs), len(res["runs"])), (prior, "OK", [None, "2", "2", None, None, "2", "2", None], 8, 8))
        self.assertAlmostEqual(res["stock_ms"], 300.0, places=4)
        self.assertAlmostEqual(res["merge_ms"], 150.0, places=4)
        self.assertAlmostEqual(res["speedup"], 2.0, places=4)

        res_f = mp.run_mtmd_ab(self.model, self.mmproj, self.image, reps=1, runner=lambda a, e, t: (1, "", "boom") if e.get("SANDRUNE_VIT_TOKEN_MERGE_STRIDE") == "2" else (0, "ok", "total time = 100.0 ms"))
        self.assertEqual((res_f["status"], res_f["merge_ms"], res_f["speedup"]), ("RUN_FAILED", None, None))
        self.assertIsNotNone(res_f["stock_ms"])

    def test_spawn_cli_and_static_contracts(self) -> None:
        rc, out, err = mp._spawn_capture([sys.executable, "-c", "import os; print(os.environ.get('KE13_ECHO', ''))"], {"KE13_ECHO": "hello-ke13"}, 5.0)
        self.assertEqual((rc, out.strip()), (0, "hello-ke13"), err)
        rc_t, _, err_t = mp._spawn_capture([sys.executable, "-c", "import time; time.sleep(5)"], {}, 0.15)
        self.assertEqual(rc_t, 124)
        self.assertIn("TIMEOUT", err_t)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(mp.main(["ab", "--model", str(self.model), "--mmproj", str(self.mmproj), "--image", str(self.image), "--mtmd-bin", "/nonexistent/llama-mtmd-cli-wave4", "--json"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["status"], "MISSING_BINARY")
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
        text = (REPO_ROOT / "tools/mtmd/mtmd-graph.cpp").read_text(encoding="ascii")
        for s in ("SANDRUNE_VIT_TOKEN_MERGE_STRIDE", "KE-13 ViT token-merge active: stride=%d", "ggml_pool_1d", "ggml_repeat_4d"):
            self.assertIn(s, text)
        for s in ("setenv(", "\nassert("):
            self.assertNotIn(s, text)


class TestMO12ActSparsityUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_inspect_gguf_variants(self) -> None:
        p_dense = _gguf(self.root / "nemotron_h.gguf", [("general.architecture", 8, "nemotron_h"), ("general.name", 8, "Nemotron-H-8B"), ("nemotron_h.block_count", 4, 2), ("nemotron_h.embedding_length", 4, 256), ("nemotron_h.feed_forward_length", 4, 1024)], [("blk.0.ffn_up.weight", (256, 1024), 1), ("blk.0.ffn_down.weight", (1024, 256), 1), ("blk.1.ffn_up.weight", (256, 1024), 1), ("blk.1.ffn_down.weight", (1024, 256), 1)])
        rd = asp.inspect_gguf_sparsity_eligibility(p_dense)
        self.assertEqual((rd["status"], rd["eligible"], rd["arch"], rd["activation_kind"], rd["is_moe"], rd["has_gate_proj"], rd["n_layers"], rd["hidden_dim"], rd["ffn_dim"], len(rd["per_layer_geometry"])), ("OK", True, "nemotron_h", "relu2", False, False, 2, 256, 1024, 2))
        self.assertAlmostEqual(rd["quant_bpw"], 16.0, places=3)

        p_moe = _gguf(self.root / "cascade3.gguf", [("general.architecture", 8, "nemotron_h_moe"), ("general.name", 8, "Cascade-3-30B-A3B"), ("nemotron_h_moe.block_count", 4, 1), ("nemotron_h_moe.embedding_length", 4, 128), ("nemotron_h_moe.expert_feed_forward_length", 4, 512), ("nemotron_h_moe.expert_count", 4, 8)], [("blk.0.ffn_up_exps.weight", (128, 512, 8), 1), ("blk.0.ffn_down_exps.weight", (512, 128, 8), 1)])
        rm = asp.inspect_gguf_sparsity_eligibility(p_moe)
        self.assertEqual((rm["eligible"], rm["is_moe"], rm["activation_kind"], rm["n_expert"]), (True, True, "relu2", 8))

        p_llama = _gguf(self.root / "llama.gguf", [("general.architecture", 8, "llama"), ("llama.block_count", 4, 1), ("llama.embedding_length", 4, 128), ("llama.feed_forward_length", 4, 512)], [("blk.0.ffn_gate.weight", (128, 512), 1), ("blk.0.ffn_up.weight", (128, 512), 1), ("blk.0.ffn_down.weight", (512, 128), 1)])
        rl = asp.inspect_gguf_sparsity_eligibility(p_llama)
        self.assertEqual((rl["eligible"], rl["activation_kind"], rl["has_gate_proj"]), (False, "unknown", True))

        self.assertEqual(asp.inspect_gguf_sparsity_eligibility(self.root / "missing.gguf")["status"], "MISSING_MODEL")
        bad = self.root / "bad.gguf"
        bad.write_bytes(b"NOT_GGUF_DATA")
        rb = asp.inspect_gguf_sparsity_eligibility(bad)
        self.assertEqual((rb["status"], rb["eligible"]), ("INVALID_GGUF", False))

    def test_calibrate_plan_abba_and_cli(self) -> None:
        cal = asp.calibrate_relu2_layer_sparsity([[-1.0] * (9 * 32) + [2.0] * 32, [-0.5] * (8 * 32) + [0.0] * 32 + [1.5] * 32], threshold=0.0, segment_size=32)
        self.assertEqual((cal["schema"], cal["activation_kind"]), (asp.SCHEMA, "relu2"))
        for k, exp in (("scalar_sparsity", 0.90), ("segment_sparsity", 0.90), ("active_channel_ratio", 0.10)):
            self.assertAlmostEqual(cal[k], exp, places=6)
        self.assertEqual(cal["segment_skip_schedule"][0]["dead_segment_bitmap"], [1] * 9 + [0])
        self.assertEqual(cal["segment_skip_schedule"][1]["dead_segment_bitmap"], [1] * 9 + [0])
        p_no = asp.plan_sparse_ffn_dispatch(cal, hidden_dim=2048, ffn_dim=8192, quant_bpw=4.5, kld_measured=None)
        self.assertEqual((p_no["gate_status"], p_no["enabled_layers"]), (asp.GATE_UNVERIFIED_OPT_IN, 0))
        p_ok = asp.plan_sparse_ffn_dispatch(cal, hidden_dim=2048, ffn_dim=8192, quant_bpw=4.5, kld_measured=0.005, kld_max=0.02)
        self.assertEqual((p_ok["gate_status"], p_ok["enabled_layers"]), (asp.GATE_PASS, 2))
        self.assertGreater(p_ok["predicted_decode_ffn_speedup"], 5.0)
        with self.assertRaises(ValueError):
            asp.calibrate_relu2_layer_sparsity([[float("nan"), 1.0]])

        model = self.root / "m.gguf"
        model.write_bytes(b"stub")
        seen_modes: list[str] = []

        def fake_bench(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
            sp = env.get("SANDRUNE_SPARSE_FFN") == "1"
            seen_modes.append("sparse" if sp else "dense")
            return 0, json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 400.0 if sp else 250.0}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 80.0 if sp else 50.0}]), ""

        res = asp.run_sparsity_bench_abba(model, pp=512, tg=128, reps=2, env_dense={"SANDRUNE_SPARSE_FFN": "0"}, env_sparse={"SANDRUNE_SPARSE_FFN": "1"}, runner=fake_bench)
        self.assertEqual((res["status"], seen_modes), ("OK", ["dense", "sparse", "sparse", "dense"] * 2))
        self.assertTrue(math.isclose(res["pp_speedup"], 1.6, rel_tol=1e-5) and math.isclose(res["tg_speedup"], 1.6, rel_tol=1e-5))
        self.assertEqual(asp.run_sparsity_bench_abba(self.root / "missing.gguf", runner=fake_bench)["status"], "MISSING_MODEL")

        p = _gguf(self.root / "nh.gguf", [("general.architecture", 8, "nemotron_h")], [("blk.0.ffn_up.weight", (64, 256), 1)])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(asp.main(["inspect", "--model", str(p), "--json"]), 0)
        self.assertTrue(json.loads(out.getvalue())["eligible"])
        old_stdin, out2 = sys.stdin, io.StringIO()
        try:
            sys.stdin = io.StringIO(json.dumps([[-1.0] * 32 + [1.0] * 32]))
            with redirect_stdout(out2):
                self.assertEqual(asp.main(["calibrate", "--segment-size", "32", "--json"]), 0)
        finally:
            sys.stdin = old_stdin
        self.assertAlmostEqual(json.loads(out2.getvalue())["segment_sparsity"], 0.5, places=6)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(asp.main(["inspect", "--model", str(self.root / "missing.gguf"), "--json"]), 0)


class TestQT06StaticContracts(unittest.TestCase):
    def test_fp8_header_and_runtime_test_contracts(self) -> None:
        header = (REPO_ROOT / "ggml/src/ggml-vulkan/ggml-vulkan-fp8-guard.h").read_text(encoding="ascii")
        cpp = (REPO_ROOT / "tests/test-fp8-guard-runtime.cpp").read_text(encoding="ascii")
        for text in (header, cpp):
            self.assertIn("verify_fp8_mxfp8_roundtrip_emulation", text)
            self.assertNotIn("assert(", text)
            self.assertNotIn("setenv(", text)


if __name__ == "__main__":
    unittest.main()
