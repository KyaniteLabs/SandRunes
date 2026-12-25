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
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import rotation_quant as rq


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.rotation_quant", *args], cwd=_ts.REPO_ROOT, text=True, capture_output=True, check=False)


class TestFWHTBlock64(unittest.TestCase):
    def test_orthogonality_involution_signed_sylvester_and_crest(self) -> None:
        h = rq.build_hadamard_h64()
        self.assertEqual(len(h), 64)
        max_sym = max_orth = 0.0
        for i in range(64):
            self.assertEqual(len(h[i]), 64)
            for j in range(64):
                max_sym = max(max_sym, abs(h[i][j] - h[j][i]))
                max_orth = max(max_orth, abs(sum(h[i][k] * h[j][k] for k in range(64)) - (1.0 if i == j else 0.0)))
        self.assertTrue(max_sym < 1e-12 and max_orth < 1e-12)

        rng = random.Random(42)
        for length in (64, 128, 256):
            vec = [rng.gauss(0.0, 3.0) for _ in range(length)]
            rot = rq.fwht_block64(vec)
            self.assertLess(max(abs(a - b) for a, b in zip(vec, rq.fwht_block64(rot))), 1e-12)
            self.assertAlmostEqual(rq.l2_norm(vec), rq.l2_norm(rot), delta=1e-11)

        vec_s = [random.Random(7).gauss(0.0, 2.0) for _ in range(128)]
        signs = [random.Random(7).choice((-1.0, 1.0)) for _ in range(128)]
        rot_s = rq.fwht_block64(vec_s, signs=signs)
        self.assertAlmostEqual(rq.l2_norm(vec_s), rq.l2_norm(rot_s), delta=1e-11)
        self.assertLess(max(abs(a - s * v) for a, s, v in zip(vec_s, signs, rq.fwht_block64(rot_s))), 1e-12)

        rng_m = random.Random(99)
        mat = [[rng_m.gauss(0.0, 1.5) for _ in range(128)] for _ in range(5)]
        rm, im = rq.fwht_matrix(mat), rq.fwht_matrix(rq.fwht_matrix(mat))
        for r in range(len(mat)):
            self.assertAlmostEqual(rq.l2_norm(mat[r]), rq.l2_norm(rm[r]), delta=1e-11)
            self.assertLess(max(abs(a - b) for a, b in zip(mat[r], im[r])), 1e-12)

        vec_y = [random.Random(123).uniform(-5.0, 5.0) for _ in range(64)]
        got = rq.fwht_block64(vec_y)
        for i in range(64):
            ref = sum(-vec_y[j] if ((i & j).bit_count() & 1) else vec_y[j] for j in range(64)) / 8.0
            self.assertLess(abs(got[i] - ref), 1e-12)

        spike = [0.0] * 64
        spike[17] = 100.0
        self.assertAlmostEqual(rq.crest_factor(spike), 8.0, places=12)
        self.assertAlmostEqual(rq.crest_factor(rq.fwht_block64(spike)), 1.0, places=12)
        self.assertGreater(rq.crest_factor(spike) / rq.crest_factor(rq.fwht_block64(spike)), 2.0)

        w, _ = rq.make_demo_fixture()
        ratios = [rq.crest_factor(ro[s : s + 64]) / rq.crest_factor(rr[s : s + 64]) for ro, rr in zip(w, rq.fwht_matrix(w)) for s in range(0, len(ro), 64)]
        self.assertGreater(sum(ratios) / len(ratios), 2.0)


class TestAWQAndQuant(unittest.TestCase):
    def test_awq_quant_and_gates(self) -> None:
        sc = rq.compute_awq_scales([4.0, 16.0, 0.0, 1e9], alpha=0.5, clip_min=1e-3, clip_max=1e3)
        for got, exp in zip(sc, (2.0, 4.0, 1e-3, 1e3)):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertEqual(rq.compute_awq_scales([0.0, 0.25, 100.0], alpha=0.0), [1.0, 1.0, 1.0])

        rng = random.Random(314)
        w = [[rng.gauss(0.0, 0.5) for _ in range(64)] for _ in range(8)]
        s = rq.compute_awq_scales([rng.uniform(0.05, 12.0) for _ in range(64)], alpha=0.5)
        rest = rq.invert_awq_transform(rq.apply_awq_transform(w, s), s)
        self.assertLess(max(abs(w[r][c] - rest[r][c]) for r in range(8) for c in range(64)), 1e-12)

        rng2 = random.Random(2026)
        w2 = [[rng2.gauss(0.0, 0.25) for _ in range(64)] for _ in range(8)]
        for r in range(8):
            w2[r][0], w2[r][1] = (0.03 if r % 2 == 0 else -0.03), 2.0
        acts = [[rng2.gauss(0.0, 25.0) if c == 0 else rng2.gauss(0.0, 0.3) for c in range(64)] for _ in range(20)]
        rec_a = rq.evaluate_rotation_awq(w2, acts, bits=4, group_size=32)
        self.assertTrue(rec_a["modes"]["awq"]["best_alpha"] > 0.0 and rec_a["modes"]["awq"]["mse"] < rec_a["modes"]["baseline"]["mse"] and rec_a["modes"]["awq"]["passed"])

        for bits, qmax in ((2, 1), (3, 3), (4, 7)):
            for gs in (32, 64):
                vec = [math.sin(i * 0.37) * 3.0 for i in range(gs * 2)]
                codes, scales = rq.quantize_symmetric_blockwise(vec, bits=bits, group_size=gs)
                self.assertTrue(len(scales) == 2 and all(-qmax <= c <= qmax for c in codes))
                for a, b in zip(rq.dequantize_symmetric_blockwise(codes, scales, group_size=gs), rq.quant_dequant_blockwise([-v for v in vec], bits=bits, group_size=gs)):
                    self.assertAlmostEqual(a, -b, places=12)
        cz, sz = rq.quantize_symmetric_blockwise([0.0] * 64, bits=4, group_size=32)
        self.assertEqual((cz, sz, rq.dequantize_symmetric_blockwise(cz, sz, group_size=32)), ([0] * 64, [0.0, 0.0], [0.0] * 64))

        dw, da = rq.make_demo_fixture()
        for bits in (4, 3):
            rec = rq.evaluate_rotation_awq(dw, da, bits=bits, group_size=32)
            bm = rec["modes"]["baseline"]["mse"]
            self.assertEqual(rec["schema"], "sandrune.rotation_quant_qt03.v1")
            self.assertTrue(rec["weight_stats"]["crest_factor_reduction_mean"] > 2.0 and rec["fwht_diagnostics"]["involution_max_err"] < 1e-12 and rec["fwht_diagnostics"]["norm_max_rel_err"] < 1e-12 and rec["gate"]["passed"] and rec["gate"]["mse_ratio"] < 1.0)
            self.assertTrue(rec["modes"]["fwht"]["mse"] < bm and rec["modes"]["awq"]["mse"] < bm and rec["modes"]["awq_fwht"]["mse"] < min(bm, rec["modes"]["fwht"]["mse"], rec["modes"]["awq"]["mse"]))
        rec2 = rq.evaluate_rotation_awq(dw, da, bits=2, group_size=32)
        self.assertTrue(not rec2["modes"]["fwht"]["passed"] and rec2["modes"]["fwht"]["mse_ratio"] > 1.0 and rec2["modes"]["awq"]["mse"] < rec2["modes"]["baseline"]["mse"] and rec2["modes"]["awq_fwht"]["mse"] < rec2["modes"]["baseline"]["mse"] and rec2["gate"]["passed"])

        wr = rq.fwht_block64([10.0] + [0.6 if j % 2 else -0.6 for j in range(1, 64)])
        rf = rq.evaluate_rotation_awq([wr[:] for _ in range(4)], [[1.0 if j == i % 64 else 0.1 for j in range(64)] for i in range(8)], bits=4, group_size=32)
        self.assertTrue(rf["modes"]["fwht"]["mse_ratio"] > 1.0 and not rf["modes"]["fwht"]["passed"] and not rf["gate"]["modes_passed"]["fwht"])
        rz = rq.evaluate_rotation_awq([[0.0] * 64 for _ in range(2)], [[1.0] * 64 for _ in range(4)], bits=4, group_size=32)
        self.assertEqual((rz["modes"]["baseline"]["mse"], rz["gate"]["mse_ratio"], rz["gate"]["passed"]), (0.0, 1.0, True))


class TestValidationAndCLI(unittest.TestCase):
    def test_fail_closed_validation(self) -> None:
        for n in (0, 1, 32, 63, 65, 100):
            with self.assertRaises(ValueError):
                rq.fwht_block64([0.0] * n)
        for fn in (
            lambda: rq.fwht_matrix([[0.0] * 32]),
            lambda: rq.fwht_matrix([[0.0] * 64, [0.0] * 128]),
            lambda: rq.compute_awq_scales([1.0, -0.1]),
            lambda: rq.compute_awq_scales([1.0], clip_min=2.0, clip_max=1.0),
            lambda: rq.apply_awq_transform([[1.0] * 64], [1.0] * 32),
            lambda: rq.apply_awq_transform([[1.0] * 64], [0.0] + [1.0] * 63),
            lambda: rq.evaluate_rotation_awq([[1.0] * 64], [[1.0] * 128]),
            lambda: rq.fwht_block64([1.0] * 64, signs=[2.0] * 64),
        ):
            with self.assertRaises(ValueError):
                fn()
        for bad in (float("nan"), float("inf"), float("-inf"), True, False):
            v = [0.0] * 64
            v[5] = bad
            for fn in (lambda v=v: rq.fwht_block64(v), lambda v=v: rq.quant_dequant_blockwise(v, bits=4, group_size=32), lambda b=bad: rq.compute_awq_scales([1.0, b])):
                with self.assertRaises(ValueError):
                    fn()
        for bb in (0, 1, 5, 8, True, False):
            with self.assertRaises(ValueError):
                rq.quantize_symmetric_blockwise([0.5] * 64, bits=bb, group_size=32)
        for bg in (0, 16, 48, 128, True, False):
            with self.assertRaises(ValueError):
                rq.quantize_symmetric_blockwise([0.5] * 64, bits=4, group_size=bg)
        for bad in ("1e5", "3.14", "0", b"1.0", 10**400):
            v = [0.0] * 64
            v[0] = bad
            for fn in (lambda b=bad: rq._as_finite_float(b, "x"), lambda b=bad: rq.compute_awq_scales([b]), lambda v=v: rq.fwht_block64(v)):
                with self.assertRaises(ValueError):
                    fn()

        self.assertEqual(rq.quantize_symmetric_blockwise([5e-324] * 32, bits=4, group_size=32), ([7] * 32, [0.0]))
        self.assertEqual(rq.quantize_symmetric_blockwise([5e-324 if i % 2 == 0 else -5e-324 for i in range(32)], bits=4, group_size=32), ([7 if i % 2 == 0 else -7 for i in range(32)], [0.0]))
        self.assertEqual(rq.quant_dequant_blockwise([5e-324] * 32, bits=4, group_size=32), [0.0] * 32)
        self.assertEqual(rq.compute_awq_scales([2.0, 0.5, 1.0], alpha=2000.0, clip_min=1e-3, clip_max=1e3), [1e3, 1e-3, 1.0])

        decoded = json.loads(json.dumps(rq.evaluate_rotation_awq([[math.sin(i * 0.37) * 1e200 for i in range(64)]], [[1.0] * 64], bits=4, group_size=32), allow_nan=False))
        for mode in ("baseline", "fwht", "awq", "awq_fwht"):
            self.assertEqual((decoded["modes"][mode]["mse"], decoded["modes"][mode]["rmse"]), (None, None))
        for mode in ("awq", "awq_fwht"):
            self.assertTrue(all(e["mse"] is None and e["rmse"] is None for e in decoded["modes"][mode]["alpha_sweep"]))
        self.assertFalse(decoded["gate"]["passed"])
        self.assertIn("mse=inf", rq._format_summary(decoded))
        with self.assertRaisesRegex(ValueError, "overflowed"):
            rq.compute_channel_rms([[1e200] * 64])

    def test_cli(self) -> None:
        pj = _cli("--demo", "--bits", "4", "--json")
        self.assertEqual(pj.returncode, 0, msg=pj.stderr)
        p = json.loads(pj.stdout)
        self.assertTrue(p["schema"] == "sandrune.rotation_quant_qt03.v1" and p["config"]["bits"] == 4 and p["gate"]["passed"] and p["gate"]["mse_ratio"] < 1.0 and p["weight_stats"]["crest_factor_reduction_mean"] > 2.0)
        pt = _cli("--demo")
        self.assertEqual(pt.returncode, 0, msg=pt.stderr)
        self.assertTrue("sandrune.rotation_quant_qt03.v1" in pt.stdout and "Gate: PASS" in pt.stdout)
        self.assertNotEqual(_cli("--demo", "--bits", "5").returncode, 0)
        for target, val, needle in (("evaluate_rotation_awq", {"modes": {}, "gate": {"passed": False}, "bad": float("inf")}, None), ("make_demo_fixture", ([[1.0] * 64], [[1e200] * 64]), "overflowed")):
            stderr = io.StringIO()
            with mock.patch.object(rq, target, return_value=val), redirect_stderr(stderr):
                self.assertEqual(rq.main(["--demo", "--json"]), 2)
            err = stderr.getvalue()
            self.assertTrue(err.startswith("ERROR:") and "Traceback" not in err, msg=err)
            if needle:
                self.assertIn(needle, err)


if __name__ == "__main__":
    unittest.main()
