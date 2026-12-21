#!/usr/bin/env python3
"""Unit tests for tools/sandrune/rotation_quant.py (QT-03)."""

from __future__ import annotations

import io
import json
import math
import random
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from tools.sandrune import rotation_quant as rq

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestFWHTBlock64(unittest.TestCase):
    def test_hadamard_h64_orthogonality_and_symmetry(self) -> None:
        h = rq.build_hadamard_h64()
        self.assertEqual(len(h), 64)
        max_sym_err = 0.0
        max_orth_err = 0.0
        for i in range(64):
            self.assertEqual(len(h[i]), 64)
            for j in range(64):
                max_sym_err = max(max_sym_err, abs(h[i][j] - h[j][i]))
                dot = sum(h[i][k] * h[j][k] for k in range(64))
                expected = 1.0 if i == j else 0.0
                max_orth_err = max(max_orth_err, abs(dot - expected))
        self.assertLess(max_sym_err, 1e-12)
        self.assertLess(max_orth_err, 1e-12)

    def test_involution_and_norm_preservation_multi_block(self) -> None:
        rng = random.Random(42)
        for length in (64, 128, 256):
            vec = [rng.gauss(0.0, 3.0) for _ in range(length)]
            rot = rq.fwht_block64(vec)
            inv = rq.fwht_block64(rot)
            max_err = max(abs(a - b) for a, b in zip(vec, inv))
            self.assertLess(max_err, 1e-12)
            self.assertAlmostEqual(rq.l2_norm(vec), rq.l2_norm(rot), delta=1e-11)

    def test_rademacher_signed_fwht_orthogonal_and_invertible(self) -> None:
        rng = random.Random(7)
        vec = [rng.gauss(0.0, 2.0) for _ in range(128)]
        signs = [rng.choice((-1.0, 1.0)) for _ in range(128)]
        rot = rq.fwht_block64(vec, signs=signs)
        self.assertAlmostEqual(rq.l2_norm(vec), rq.l2_norm(rot), delta=1e-11)
        # Inverse of (H * D) is (D * H).
        inv = [s * v for s, v in zip(signs, rq.fwht_block64(rot))]
        max_err = max(abs(a - b) for a, b in zip(vec, inv))
        self.assertLess(max_err, 1e-12)

    def test_fwht_matrix_rows_involution(self) -> None:
        rng = random.Random(99)
        mat = [[rng.gauss(0.0, 1.5) for _ in range(128)] for _ in range(5)]
        rot = rq.fwht_matrix(mat)
        inv = rq.fwht_matrix(rot)
        for r in range(len(mat)):
            self.assertAlmostEqual(rq.l2_norm(mat[r]), rq.l2_norm(rot[r]), delta=1e-11)
            max_err = max(abs(a - b) for a, b in zip(mat[r], inv[r]))
            self.assertLess(max_err, 1e-12)

    def test_matches_direct_sylvester_formula(self) -> None:
        rng = random.Random(123)
        vec = [rng.uniform(-5.0, 5.0) for _ in range(64)]
        got = rq.fwht_block64(vec)
        scale = 1.0 / 8.0
        for i in range(64):
            ref = 0.0
            for j in range(64):
                parity = (i & j).bit_count() & 1
                ref += -vec[j] if parity else vec[j]
            ref *= scale
            self.assertLess(abs(got[i] - ref), 1e-12)

    def test_heavy_tailed_crest_factor_reduction_gt_2x(self) -> None:
        # Single spike per 64-block yields exact 8.0x reduction (crest 8.0 -> 1.0).
        spike = [0.0] * 64
        spike[17] = 100.0
        rot_spike = rq.fwht_block64(spike)
        self.assertAlmostEqual(rq.crest_factor(spike), 8.0, places=12)
        self.assertAlmostEqual(rq.crest_factor(rot_spike), 1.0, places=12)
        self.assertGreater(rq.crest_factor(spike) / rq.crest_factor(rot_spike), 2.0)

        # Heavy-tailed demo fixture also exceeds 2x block-64 crest reduction.
        weights, _ = rq.make_demo_fixture()
        rot_w = rq.fwht_matrix(weights)
        ratios = []
        for row_o, row_r in zip(weights, rot_w):
            for start in range(0, len(row_o), 64):
                cf_o = rq.crest_factor(row_o[start : start + 64])
                cf_r = rq.crest_factor(row_r[start : start + 64])
                ratios.append(cf_o / cf_r)
        self.assertGreater(sum(ratios) / len(ratios), 2.0)


class TestAWQAndQuant(unittest.TestCase):
    def test_awq_scales_formula_and_clipping(self) -> None:
        scales = rq.compute_awq_scales([4.0, 16.0, 0.0, 1e9], alpha=0.5, clip_min=1e-3, clip_max=1e3)
        self.assertAlmostEqual(scales[0], 2.0, places=12)
        self.assertAlmostEqual(scales[1], 4.0, places=12)
        self.assertAlmostEqual(scales[2], 1e-3, places=12)
        self.assertAlmostEqual(scales[3], 1e3, places=12)

        unit = rq.compute_awq_scales([0.0, 0.25, 100.0], alpha=0.0)
        self.assertEqual(unit, [1.0, 1.0, 1.0])

    def test_awq_inverse_exactness(self) -> None:
        rng = random.Random(314)
        weights = [[rng.gauss(0.0, 0.5) for _ in range(64)] for _ in range(8)]
        act_rms = [rng.uniform(0.05, 12.0) for _ in range(64)]
        scales = rq.compute_awq_scales(act_rms, alpha=0.5)
        scaled = rq.apply_awq_transform(weights, scales)
        restored = rq.invert_awq_transform(scaled, scales)
        max_err = max(
            abs(weights[r][c] - restored[r][c])
            for r in range(len(weights))
            for c in range(64)
        )
        self.assertLess(max_err, 1e-12)

    def test_awq_grid_search_improves_salient_channels(self) -> None:
        rng = random.Random(2026)
        weights = [[rng.gauss(0.0, 0.25) for _ in range(64)] for _ in range(8)]
        # Make channel 0 tiny in weight but huge in activation.
        for r in range(8):
            weights[r][0] = 0.03 if (r % 2 == 0) else -0.03
            weights[r][1] = 2.0
        activations = []
        for _ in range(20):
            row = [rng.gauss(0.0, 0.3) for _ in range(64)]
            row[0] = rng.gauss(0.0, 25.0)
            activations.append(row)
        receipt = rq.evaluate_rotation_awq(weights, activations, bits=4, group_size=32)
        awq = receipt["modes"]["awq"]
        self.assertGreater(awq["best_alpha"], 0.0)
        self.assertLess(awq["mse"], receipt["modes"]["baseline"]["mse"])
        self.assertTrue(awq["passed"])

    def test_symmetric_quant_dequant_properties(self) -> None:
        for bits, q_max in ((2, 1), (3, 3), (4, 7)):
            for group_size in (32, 64):
                vec = [math.sin(i * 0.37) * 3.0 for i in range(group_size * 2)]
                neg = [-v for v in vec]
                codes, scales = rq.quantize_symmetric_blockwise(vec, bits=bits, group_size=group_size)
                self.assertEqual(len(scales), 2)
                self.assertTrue(all(-q_max <= c <= q_max for c in codes))
                dq = rq.dequantize_symmetric_blockwise(codes, scales, group_size=group_size)
                dq_neg = rq.quant_dequant_blockwise(neg, bits=bits, group_size=group_size)
                for a, b in zip(dq, dq_neg):
                    self.assertAlmostEqual(a, -b, places=12)

        zeros = [0.0] * 64
        codes, scales = rq.quantize_symmetric_blockwise(zeros, bits=4, group_size=32)
        self.assertEqual(codes, [0] * 64)
        self.assertEqual(scales, [0.0, 0.0])
        self.assertEqual(rq.dequantize_symmetric_blockwise(codes, scales, group_size=32), zeros)

    def test_evaluate_rotation_awq_strict_mse_reduction_on_outliers(self) -> None:
        weights, activations = rq.make_demo_fixture()
        for bits in (4, 3):
            receipt = rq.evaluate_rotation_awq(weights, activations, bits=bits, group_size=32)
            self.assertEqual(receipt["schema"], "sandrune.rotation_quant_qt03.v1")
            self.assertGreater(receipt["weight_stats"]["crest_factor_reduction_mean"], 2.0)
            self.assertLess(receipt["fwht_diagnostics"]["involution_max_err"], 1e-12)
            self.assertLess(receipt["fwht_diagnostics"]["norm_max_rel_err"], 1e-12)
            base_mse = receipt["modes"]["baseline"]["mse"]
            self.assertLess(receipt["modes"]["fwht"]["mse"], base_mse)
            self.assertLess(receipt["modes"]["awq"]["mse"], base_mse)
            self.assertLess(receipt["modes"]["awq_fwht"]["mse"], base_mse)
            self.assertLess(receipt["modes"]["awq_fwht"]["mse"], receipt["modes"]["fwht"]["mse"])
            self.assertLess(receipt["modes"]["awq_fwht"]["mse"], receipt["modes"]["awq"]["mse"])
            self.assertTrue(receipt["gate"]["passed"])
            self.assertLess(receipt["gate"]["mse_ratio"], 1.0)

        # At 2-bit symmetric {-1, 0, +1}, raw FWHT alone can hurt MSE and must fail its gate,
        # while AWQ and AWQ+FWHT still beat baseline and pass.
        receipt2 = rq.evaluate_rotation_awq(weights, activations, bits=2, group_size=32)
        base_mse2 = receipt2["modes"]["baseline"]["mse"]
        self.assertFalse(receipt2["modes"]["fwht"]["passed"])
        self.assertGreater(receipt2["modes"]["fwht"]["mse_ratio"], 1.0)
        self.assertLess(receipt2["modes"]["awq"]["mse"], base_mse2)
        self.assertLess(receipt2["modes"]["awq_fwht"]["mse"], base_mse2)
        self.assertTrue(receipt2["gate"]["passed"])

    def test_fwht_gate_fails_closed_when_rotation_hurts_mse(self) -> None:
        # Construct W = H @ v where v has one large spike and many small entries.
        # In the original basis W is flat/incoherent (good for uniform quant);
        # applying H concentrates energy back into the spike v[0], blowing up MSE.
        v = [10.0] + [0.6 if (j % 2 == 1) else -0.6 for j in range(1, 64)]
        w_row = rq.fwht_block64(v)
        weights = [w_row[:] for _ in range(4)]
        activations = [[1.0 if (j == i % 64) else 0.1 for j in range(64)] for i in range(8)]
        receipt = rq.evaluate_rotation_awq(weights, activations, bits=4, group_size=32)
        fwht = receipt["modes"]["fwht"]
        self.assertGreater(fwht["mse_ratio"], 1.0)
        self.assertFalse(fwht["passed"])
        self.assertFalse(receipt["gate"]["modes_passed"]["fwht"])

    def test_all_zero_weights_baseline_edge_case(self) -> None:
        weights = [[0.0] * 64 for _ in range(2)]
        activations = [[1.0] * 64 for _ in range(4)]
        receipt = rq.evaluate_rotation_awq(weights, activations, bits=4, group_size=32)
        self.assertEqual(receipt["modes"]["baseline"]["mse"], 0.0)
        self.assertEqual(receipt["gate"]["mse_ratio"], 1.0)
        self.assertTrue(receipt["gate"]["passed"])


class TestFailClosedValidation(unittest.TestCase):
    def test_rejects_non_multiple_of_64(self) -> None:
        for bad_len in (0, 1, 32, 63, 65, 100):
            with self.assertRaises(ValueError):
                rq.fwht_block64([0.0] * bad_len)
        with self.assertRaises(ValueError):
            rq.fwht_matrix([[0.0] * 32])

    def test_rejects_nan_inf_bool(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), True, False):
            vec = [0.0] * 64
            vec[5] = bad
            with self.assertRaises(ValueError):
                rq.fwht_block64(vec)
            with self.assertRaises(ValueError):
                rq.quant_dequant_blockwise(vec, bits=4, group_size=32)
            with self.assertRaises(ValueError):
                rq.compute_awq_scales([1.0, bad])

    def test_rejects_invalid_bits_and_group_size(self) -> None:
        vec = [0.5] * 64
        for bad_bits in (0, 1, 5, 8, True, False):
            with self.assertRaises(ValueError):
                rq.quantize_symmetric_blockwise(vec, bits=bad_bits, group_size=32)
        for bad_group in (0, 16, 48, 128, True, False):
            with self.assertRaises(ValueError):
                rq.quantize_symmetric_blockwise(vec, bits=4, group_size=bad_group)

    def test_rejects_bad_shapes_and_domains(self) -> None:
        # Ragged matrix.
        with self.assertRaises(ValueError):
            rq.fwht_matrix([[0.0] * 64, [0.0] * 128])
        # Negative act_rms.
        with self.assertRaises(ValueError):
            rq.compute_awq_scales([1.0, -0.1])
        # Inverted clip bounds.
        with self.assertRaises(ValueError):
            rq.compute_awq_scales([1.0], clip_min=2.0, clip_max=1.0)
        # Non-positive or mismatched AWQ scales.
        with self.assertRaises(ValueError):
            rq.apply_awq_transform([[1.0] * 64], [1.0] * 32)
        with self.assertRaises(ValueError):
            rq.apply_awq_transform([[1.0] * 64], [0.0] + [1.0] * 63)
        # Mismatched activations width.
        with self.assertRaises(ValueError):
            rq.evaluate_rotation_awq([[1.0] * 64], [[1.0] * 128])
        # Invalid Rademacher sign.
        with self.assertRaises(ValueError):
            rq.fwht_block64([1.0] * 64, signs=[2.0] * 64)

    def test_subnormal_absmax_quantization_no_overflow(self) -> None:
        codes, scales = rq.quantize_symmetric_blockwise([5e-324] * 32, bits=4, group_size=32)
        self.assertEqual(codes, [7] * 32)
        self.assertEqual(scales, [0.0])

        mixed = [5e-324 if i % 2 == 0 else -5e-324 for i in range(32)]
        codes_m, scales_m = rq.quantize_symmetric_blockwise(mixed, bits=4, group_size=32)
        self.assertEqual(codes_m, [7 if i % 2 == 0 else -7 for i in range(32)])
        self.assertEqual(scales_m, [0.0])

        dq = rq.quant_dequant_blockwise([5e-324] * 32, bits=4, group_size=32)
        self.assertEqual(dq, [0.0] * 32)

    def test_awq_alpha_pow_overflow_clamps_to_clip_max(self) -> None:
        scales = rq.compute_awq_scales([2.0, 0.5, 1.0], alpha=2000.0, clip_min=1e-3, clip_max=1e3)
        self.assertEqual(scales, [1e3, 1e-3, 1.0])

    def test_huge_weights_receipt_strict_json_roundtrip(self) -> None:
        weights = [[math.sin(i * 0.37) * 1e200 for i in range(64)]]
        activations = [[1.0] * 64]
        receipt = rq.evaluate_rotation_awq(weights, activations, bits=4, group_size=32)
        encoded = json.dumps(receipt, allow_nan=False)
        decoded = json.loads(encoded)
        for mode in ("baseline", "fwht", "awq", "awq_fwht"):
            self.assertIsNone(decoded["modes"][mode]["mse"])
            self.assertIsNone(decoded["modes"][mode]["rmse"])
        for mode in ("awq", "awq_fwht"):
            for entry in decoded["modes"][mode]["alpha_sweep"]:
                self.assertIsNone(entry["mse"])
                self.assertIsNone(entry["rmse"])
        self.assertFalse(decoded["gate"]["passed"])
        summary = rq._format_summary(decoded)
        self.assertIn("mse=inf", summary)

    def test_compute_channel_rms_overflow_error_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "overflowed"):
            rq.compute_channel_rms([[1e200] * 64])

    def test_rejects_string_coercion_and_huge_int(self) -> None:
        for bad in ("1e5", "3.14", "0", b"1.0", 10**400):
            with self.assertRaises(ValueError):
                rq._as_finite_float(bad, "x")
            with self.assertRaises(ValueError):
                rq.compute_awq_scales([bad])
            vec = [0.0] * 64
            vec[0] = bad
            with self.assertRaises(ValueError):
                rq.fwht_block64(vec)


class TestCLI(unittest.TestCase):
    def test_cli_demo_json_roundtrip(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.rotation_quant", "--demo", "--bits", "4", "--json"],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], "sandrune.rotation_quant_qt03.v1")
        self.assertEqual(payload["config"]["bits"], 4)
        self.assertTrue(payload["gate"]["passed"])
        self.assertLess(payload["gate"]["mse_ratio"], 1.0)
        self.assertGreater(payload["weight_stats"]["crest_factor_reduction_mean"], 2.0)

    def test_cli_demo_text_and_invalid_args(self) -> None:
        ok_proc = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.rotation_quant", "--demo"],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        self.assertIn("sandrune.rotation_quant_qt03.v1", ok_proc.stdout)
        self.assertIn("Gate: PASS", ok_proc.stdout)

        bad_proc = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.rotation_quant", "--demo", "--bits", "5"],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)

    def test_cli_json_serialization_error_returns_2_without_traceback(self) -> None:
        stderr = io.StringIO()
        bad_receipt = {
            "modes": {},
            "gate": {"passed": False},
            "bad": float("inf"),
        }
        with (
            mock.patch.object(rq, "evaluate_rotation_awq", return_value=bad_receipt),
            redirect_stderr(stderr),
        ):
            rc = rq.main(["--demo", "--json"])
        self.assertEqual(rc, 2)
        err = stderr.getvalue()
        self.assertTrue(err.startswith("ERROR:"), msg=err)
        self.assertNotIn("Traceback", err)

    def test_cli_huge_activations_error_returns_2_without_traceback(self) -> None:
        stderr = io.StringIO()
        huge_fixture = ([[1.0] * 64], [[1e200] * 64])
        with (
            mock.patch.object(rq, "make_demo_fixture", return_value=huge_fixture),
            redirect_stderr(stderr),
        ):
            rc = rq.main(["--demo", "--json"])
        self.assertEqual(rc, 2)
        err = stderr.getvalue()
        self.assertTrue(err.startswith("ERROR:"), msg=err)
        self.assertIn("overflowed", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
