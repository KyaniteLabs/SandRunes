#!/usr/bin/env python3
"""Unit tests for FEED MoE router calibrator (arXiv:2612.29854) and loop weight-lock (arXiv:2612.35476)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import distill_recipes as dr  # noqa: E402
import feed_moe_calibrator as feed  # noqa: E402
import quant_planner as qp  # noqa: E402


def _write_gguf_str(fh, text: str) -> None:
    enc = text.encode("utf-8")
    fh.write(struct.pack("<Q", len(enc)))
    fh.write(enc)


def _encode_q8_0(vals: list[float]) -> bytes:
    assert len(vals) % 32 == 0
    out = bytearray()
    for off in range(0, len(vals), 32):
        chunk = vals[off : off + 32]
        amax = max(abs(v) for v in chunk)
        scale = amax / 127.0 if amax > 0.0 else 0.0
        scale_f16 = struct.unpack("<H", struct.pack("<e", scale))[0]
        scale_rt = struct.unpack("<e", struct.pack("<H", scale_f16))[0]
        out.extend(struct.pack("<H", scale_f16))
        for v in chunk:
            q = int(round(v / scale_rt)) if scale_rt > 0.0 else 0
            q = max(-127, min(127, q))
            out.extend(struct.pack("<b", q))
    return bytes(out)


def _write_synthetic_router_gguf(path: Path, routers: list[list[float]], norm_w: list[float], *, q8_router: bool = False) -> None:
    n_experts = len(routers)
    d_model = len(routers[0])
    flat_router = [v for row in routers for v in row]
    if q8_router:
        r_type = 8  # Q8_0
        r_bytes = _encode_q8_0(flat_router)
    else:
        r_type = 0  # F32
        r_bytes = struct.pack(f"<{len(flat_router)}f", *flat_router)
    n_bytes = struct.pack(f"<{len(norm_w)}f", *norm_w)

    align = 32
    r_pad = (align - (len(r_bytes) % align)) % align

    with path.open("wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<IQQ", 3, 2, 1))
        _write_gguf_str(fh, "general.alignment")
        fh.write(struct.pack("<II", 4, align))

        # Tensor 0: blk.0.ffn_gate_inp.weight [d_model, n_experts]
        _write_gguf_str(fh, "blk.0.ffn_gate_inp.weight")
        fh.write(struct.pack("<IQQIQ", 2, d_model, n_experts, r_type, 0))

        # Tensor 1: blk.0.ffn_norm.weight [d_model]
        _write_gguf_str(fh, "blk.0.ffn_norm.weight")
        fh.write(struct.pack("<IQIQ", 1, d_model, 0, len(r_bytes) + r_pad))

        pos = fh.tell()
        rem = pos % align
        if rem:
            fh.write(b"\x00" * (align - rem))
        fh.write(r_bytes)
        fh.write(b"\x00" * r_pad)
        fh.write(n_bytes)


class TestFeedMoeCalibrator(unittest.TestCase):
    def test_skewed_32_expert_router_zero_starvation_and_rmsnorm(self) -> None:
        rng = random.Random(261229854)
        d_model = 32
        n_experts = 32
        # Build a realistic skewed router: 16 high-gain dominant experts and 16 lower-gain
        # specialist experts so RMS-normalized Gaussian draws starve >= 8 experts while FEED
        # reaches all 32/32.
        router: list[list[float]] = []
        for e in range(n_experts):
            row = [rng.gauss(0.0, 0.02) for _ in range(d_model)]
            row[e] += 3.5 if e < 16 else 0.75
            router.append(row)
        gamma = [0.75 + 0.02 * k for k in range(d_model)]

        # Verify RMS-normalized random Gaussian vectors actually starve >= 8 experts.
        hits_rand = [0] * n_experts
        for _ in range(256):
            raw = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
            rms = math.sqrt(sum(v * v for v in raw) / float(d_model))
            x = [g * v / rms for g, v in zip(gamma, raw)]
            scores = [sum(w * xv for w, xv in zip(row, x)) for row in router]
            top2 = sorted(range(n_experts), key=lambda e: (-scores[e], e))[:2]
            for e in top2:
                hits_rand[e] += 1
        starved_rand = sum(1 for c in hits_rand if c == 0)
        self.assertGreaterEqual(starved_rand, 8, f"expected >= 8 starved random experts, got {starved_rand}")

        res = feed.generate_feed_calibration(
            router,
            norm_weight=gamma,
            top_k=2,
            samples_per_expert=4,
        )
        self.assertEqual(res["starved_experts"], 0)
        self.assertTrue(all(c >= 1 for c in res["per_expert_counts"]))
        self.assertEqual(res["verified_fraction"], 1.0)
        for sample in res["samples"]:
            unscaled_rms = math.sqrt(sum((s / g) ** 2 for s, g in zip(sample, gamma)) / float(d_model))
            self.assertAlmostEqual(unscaled_rms, 1.0, places=4)

    def test_synthetic_gguf_f32_and_q8_0_cli(self) -> None:
        rng = random.Random(42)
        router = [[rng.gauss(0.0, 0.25) + (1.0 if k == e else 0.0) for k in range(32)] for e in range(8)]
        norm_w = [1.0 + 0.01 * k for k in range(32)]
        with tempfile.TemporaryDirectory() as td:
            for q8 in (False, True):
                gguf_path = Path(td).resolve() / ("router_q8.gguf" if q8 else "router_f32.gguf")
                _write_synthetic_router_gguf(gguf_path, router, norm_w, q8_router=q8)
                proc = subprocess.run(
                    [sys.executable, "-m", "tools.sandrune.feed_moe_calibrator", "calibrate", "--gguf", str(gguf_path), "--top-k", "2", "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                data = json.loads(proc.stdout)
                self.assertEqual(data["n_layers"], 1)
                self.assertEqual(data["starved_experts"], 0)
                self.assertEqual(data["layers"]["0"]["n_experts"], 8)

    def test_quant_planner_feed_sensitivity_prefers_crowded_layer(self) -> None:
        # Layer 0 has nearly collinear router rows (tight boundary margin -> high sensitivity).
        crowded_router = [
            [1.0, 0.02, 0.0, 0.0],
            [1.0, -0.02, 0.0, 0.0],
            [0.99, 0.0, 0.02, 0.0],
            [0.99, 0.0, -0.02, 0.0],
        ]
        # Layer 1 has orthogonal router rows (wide boundary margin -> low sensitivity).
        orthogonal_router = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        raw_tensors = [
            {"name": "blk.0.ffn_gate_exps.weight", "shape": [64, 64], "dtype": "q8_0"},
            {"name": "blk.1.ffn_gate_exps.weight", "shape": [64, 64], "dtype": "q8_0"},
        ]
        updated = qp.apply_feed_layer_sensitivities(raw_tensors, {0: crowded_router, 1: orthogonal_router}, top_k=1)
        self.assertGreater(updated[0]["sensitivity"], updated[1]["sensitivity"])

        spec = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "quality_track": "default",
            "device": None,
            "budget": {"target_bpw": 3.5},
            "tensors": updated,
        }
        receipt = qp.plan_quant(spec)
        by_name = {row["name"]: row for row in receipt["tensors"]}
        bpw0 = qp.DTYPE_BPW[by_name["blk.0.ffn_gate_exps.weight"]["to"]]
        bpw1 = qp.DTYPE_BPW[by_name["blk.1.ffn_gate_exps.weight"]["to"]]
        self.assertGreater(bpw0, bpw1)


class TestLoopWeightLock(unittest.TestCase):
    def _sample_tensors(self) -> list[dict[str, object]]:
        return [
            {"name": "blk.0.ffn_gate.weight", "n_params": 1000, "readability": 2.0},
            {"name": "blk.0.ffn_up.weight", "n_params": 1000, "readability": 0.4},
            {"name": "blk.0.ffn_down.weight", "n_params": 1000, "readability": 0.8},
            {"name": "blk.1.attn_q.weight", "n_params": 1000, "readability": 0.5},
        ]

    def test_monotonicity_and_swiglu_entanglement(self) -> None:
        tensors = self._sample_tensors()
        r2 = dr.plan_loop_weight_lock(tensors, loop_passes=2, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle")
        r3 = dr.plan_loop_weight_lock(tensors, loop_passes=3, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle")
        r4 = dr.plan_loop_weight_lock(tensors, loop_passes=4, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle")
        self.assertLess(r2["amplification_factor"], r3["amplification_factor"])
        self.assertLess(r3["amplification_factor"], r4["amplification_factor"])
        self.assertLessEqual(r3["actual_lock_fraction"], 0.05)
        self.assertEqual(r3["coupled_swiglu_pairs"], [["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]])
        names = {e["name"] for e in r3["locked_entries"]}
        self.assertIn("blk.0.ffn_gate.weight", names)
        self.assertIn("blk.0.ffn_up.weight", names)
        # Determinism check
        r3_repeat = dr.plan_loop_weight_lock(tensors, loop_passes=3, spectral_gain=1.15, lock_fraction=0.05, mode="lock_and_entangle")
        self.assertEqual(r3["sha256"], r3_repeat["sha256"])

    def test_cli_and_fail_closed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td).resolve() / "tensors.json"
            in_path.write_text(json.dumps({"tensors": self._sample_tensors()}), encoding="utf-8")
            ok_proc = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.distill_recipes", "lock", "--in-json", str(in_path), "--loop-passes", "3", "--lock-fraction", "0.05", "--mode", "lock_and_reinforce", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            payload = json.loads(ok_proc.stdout)
            self.assertEqual(payload["schema"], dr.LOOP_LOCK_SCHEMA)
            self.assertLessEqual(payload["actual_lock_fraction"], 0.05)

            bad_frac = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.distill_recipes", "lock", "--in-json", str(in_path), "--lock-fraction", "0.9"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_frac.returncode, 2)

            bad_passes = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.distill_recipes", "lock", "--in-json", str(in_path), "--loop-passes", "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_passes.returncode, 2)


if __name__ == "__main__":
    unittest.main()
