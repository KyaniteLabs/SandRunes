#!/usr/bin/env python3
"""Unit tests for FEED MoE router calibrator (arXiv:2612.29854) and loop weight-lock (arXiv:2612.35476)."""

from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import distill_recipes as dr  # noqa: E402
import feed_moe_calibrator as feed  # noqa: E402
import quant_planner as qp  # noqa: E402


def _encode_q8_0(vals: list[float]) -> bytes:
    out = bytearray()
    for off in range(0, len(vals), 32):
        chunk = vals[off : off + 32]
        amax = max(abs(v) for v in chunk)
        scale = amax / 127.0 if amax > 0.0 else 0.0
        scale_f16 = struct.unpack("<H", struct.pack("<e", scale))[0]
        scale_rt = struct.unpack("<e", struct.pack("<H", scale_f16))[0]
        out.extend(struct.pack("<H", scale_f16))
        for v in chunk:
            out.extend(struct.pack("<b", max(-127, min(127, int(round(v / scale_rt)) if scale_rt > 0.0 else 0))))
    return bytes(out)


def _write_synthetic_router_gguf(path: Path, routers: list[list[float]], norm_w: list[float], *, q8_router: bool = False) -> None:
    n_experts, d_model = len(routers), len(routers[0])
    flat = [v for row in routers for v in row]
    r_type, r_bytes = (8, _encode_q8_0(flat)) if q8_router else (0, struct.pack(f"<{len(flat)}f", *flat))
    n_bytes = struct.pack(f"<{len(norm_w)}f", *norm_w)
    _ts.write_synthetic_gguf(
        path,
        metadata={"general.alignment": (_ts.GGUF_TYPE_UINT32, 32)},
        tensors=[("blk.0.ffn_gate_inp.weight", [d_model, n_experts], r_type, r_bytes), ("blk.0.ffn_norm.weight", [d_model], 0, n_bytes)],
        alignment=32,
    )


class TestFeedAndLoopLock(unittest.TestCase):
    def test_skewed_router_gguf_cli_and_quant_sensitivity(self) -> None:
        rng = random.Random(261229854)
        d_model, n_experts = 32, 32
        router = [[rng.gauss(0.0, 0.02) + (3.5 if e < 16 else 0.75 if k == e else 0.0) if k == e else rng.gauss(0.0, 0.02) for k in range(d_model)] for e in range(n_experts)]
        gamma = [0.75 + 0.02 * k for k in range(d_model)]
        hits = [0] * n_experts
        for _ in range(256):
            raw = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
            rms = math.sqrt(sum(v * v for v in raw) / float(d_model))
            x = [g * v / rms for g, v in zip(gamma, raw)]
            scores = [sum(w * xv for w, xv in zip(row, x)) for row in router]
            for e in sorted(range(n_experts), key=lambda e: (-scores[e], e))[:2]:
                hits[e] += 1
        self.assertGreaterEqual(sum(1 for c in hits if c == 0), 8)

        res = feed.generate_feed_calibration(router, norm_weight=gamma, top_k=2, samples_per_expert=4)
        self.assertTrue(res["starved_experts"] == 0 and all(c >= 1 for c in res["per_expert_counts"]) and res["verified_fraction"] == 1.0)
        for sample in res["samples"]:
            self.assertAlmostEqual(math.sqrt(sum((s / g) ** 2 for s, g in zip(sample, gamma)) / float(d_model)), 1.0, places=4)

        rng2 = random.Random(42)
        r8 = [[rng2.gauss(0.0, 0.25) + (1.0 if k == e else 0.0) for k in range(32)] for e in range(8)]
        nw = [1.0 + 0.01 * k for k in range(32)]
        with tempfile.TemporaryDirectory() as td:
            for q8 in (False, True):
                gp = Path(td).resolve() / ("router_q8.gguf" if q8 else "router_f32.gguf")
                _write_synthetic_router_gguf(gp, r8, nw, q8_router=q8)
                proc = subprocess.run([sys.executable, "-m", "tools.sandrune.feed_moe_calibrator", "calibrate", "--gguf", str(gp), "--top-k", "2", "--json"], cwd=_ts.REPO_ROOT, capture_output=True, text=True, check=False)
                data = json.loads(proc.stdout)
                self.assertEqual((proc.returncode, data["n_layers"], data["starved_experts"], data["layers"]["0"]["n_experts"]), (0, 1, 0, 8), proc.stderr)

        crowded = [[1.0, 0.02, 0.0, 0.0], [1.0, -0.02, 0.0, 0.0], [0.99, 0.0, 0.02, 0.0], [0.99, 0.0, -0.02, 0.0]]
        ortho = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        raw_t = [{"name": f"blk.{i}.ffn_gate_exps.weight", "shape": [64, 64], "dtype": "q8_0"} for i in (0, 1)]
        updated = qp.apply_feed_layer_sensitivities(raw_t, {0: crowded, 1: ortho}, top_k=1)
        self.assertGreater(updated[0]["sensitivity"], updated[1]["sensitivity"])
        receipt = qp.plan_quant({"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "default", "device": None, "budget": {"target_bpw": 3.5}, "tensors": updated})
        by_name = {row["name"]: row for row in receipt["tensors"]}
        self.assertGreater(qp.DTYPE_BPW[by_name["blk.0.ffn_gate_exps.weight"]["to"]], qp.DTYPE_BPW[by_name["blk.1.ffn_gate_exps.weight"]["to"]])

    def test_loop_weight_lock_monotonicity_and_cli(self) -> None:
        tensors = [
            {"name": "blk.0.ffn_gate.weight", "n_params": 1000, "readability": 2.0},
            {"name": "blk.0.ffn_up.weight", "n_params": 1000, "readability": 0.4},
            {"name": "blk.0.ffn_down.weight", "n_params": 1000, "readability": 0.8},
            {"name": "blk.1.attn_q.weight", "n_params": 1000, "readability": 0.5},
        ]
        r2, r3, r4 = (dr.plan_loop_weight_lock(tensors, loop_passes=k, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle") for k in (2, 3, 4))
        self.assertTrue(r2["amplification_factor"] < r3["amplification_factor"] < r4["amplification_factor"] and r3["actual_lock_fraction"] <= 0.05)
        self.assertEqual(r3["coupled_swiglu_pairs"], [["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]])
        self.assertTrue({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"} <= {e["name"] for e in r3["locked_entries"]})
        self.assertEqual(r3["sha256"], dr.plan_loop_weight_lock(tensors, loop_passes=3, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle")["sha256"])

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td).resolve() / "tensors.json"
            in_p.write_text(json.dumps({"tensors": tensors}), encoding="utf-8")
            ok = subprocess.run([sys.executable, "-m", "tools.sandrune.distill_recipes", "lock", "--in-json", str(in_p), "--loop-passes", "3", "--lock-fraction", "0.05", "--mode", "lock_and_reinforce", "--json"], cwd=_ts.REPO_ROOT, capture_output=True, text=True, check=False)
            pl = json.loads(ok.stdout)
            self.assertTrue(ok.returncode == 0 and pl["schema"] == dr.LOOP_LOCK_SCHEMA and pl["actual_lock_fraction"] <= 0.05, ok.stderr)
            for extra in (("--lock-fraction", "0.9"), ("--loop-passes", "1")):
                bad = subprocess.run([sys.executable, "-m", "tools.sandrune.distill_recipes", "lock", "--in-json", str(in_p), *extra], cwd=_ts.REPO_ROOT, capture_output=True, text=True, check=False)
                self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
