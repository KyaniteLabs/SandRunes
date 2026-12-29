#!/usr/bin/env python3
"""
Pure-Python stdlib unittest suite for tools/sandrune/design_space/.

Tests:
  1. Mathematical & conservation invariants across all 4 Wave 1 prototypes
  2. Adversarial / fail-closed rejection of NaN, Inf, bool, bad shapes, T<=0, k<0, non-unit vectors
  3. Exact byte-for-byte deterministic match against committed design_space_matrix.json
     and wave1_receipt.json, plus MECE 8-axis + PURE_MATH_NON_TRANSFERABLE invariants
  4. Zero bare assert statements and strict ASCII hygiene across all design_space modules

Run:
  python3 -m unittest tools/sandrune/design_space/test_design_space.py -v
  python3 -O -m unittest tools/sandrune/design_space/test_design_space.py -v
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.sandrune.design_space import (  # noqa: E402
    SCHEMA_VERSION,
    VALID_COMPOSITION_TAGS,
    VALID_VERDICTS,
    _common,
    dependent_rounding,
    discrepancy_quant,
    matrix,
    routing_topk_lab,
    stability_cert,
)


class TestCommonAndFailClosedValidation(unittest.TestCase):
    def test_rejects_non_finite_and_bool_scalars(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), True, False, "bad", None):
            with self.assertRaises(ValueError):
                _common.validate_finite_float(bad, "test")

        for bad_int in (True, False, 0, -1, 1.5, "3"):
            with self.assertRaises(ValueError):
                _common.validate_positive_int(bad_int, "test_int", minimum=1)

    def test_rejects_bad_vectors_and_matrices(self) -> None:
        with self.assertRaises(ValueError):
            _common.validate_finite_vector([], "empty")
        with self.assertRaises(ValueError):
            _common.validate_finite_vector([1.0, float("nan")], "nan_vec")
        with self.assertRaises(ValueError):
            _common.validate_finite_vector([1.0, float("inf")], "inf_vec")
        with self.assertRaises(ValueError):
            _common.cosine_similarity([0.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            _common.fwht_normalized([1.0, 2.0, 3.0])

        with self.assertRaises(ValueError):
            _common.validate_finite_matrix([], "empty_mat")
        with self.assertRaises(ValueError):
            _common.validate_finite_matrix([[1.0, 2.0], [3.0]], "ragged")
        with self.assertRaises(ValueError):
            _common.validate_finite_matrix([[1.0, 2.0, 3.0]], "non_square", square=True)

    def test_fwht_is_orthogonal_involution(self) -> None:
        rng = random.Random(42)
        x = [rng.gauss(0.0, 2.0) for _ in range(32)]
        hx = _common.fwht_normalized(x)
        hhx = _common.fwht_normalized(hx)
        self.assertAlmostEqual(_common.l2_norm(hx), _common.l2_norm(x), places=11)
        for a, b in zip(x, hhx):
            self.assertAlmostEqual(a, b, places=11)

    def test_overflow_safe_norm_and_cosine_p2_04(self) -> None:
        big = [1e200, 1e200]
        nrm = _common.safe_norm2(big)
        self.assertTrue(math.isfinite(nrm))
        self.assertAlmostEqual(nrm / 1e200, math.sqrt(2.0), places=12)
        self.assertAlmostEqual(_common.l2_norm(big) / 1e200, math.sqrt(2.0), places=12)

        cs = _common.cosine_similarity([1e200, 0.0], [1e200, 1e200])
        self.assertTrue(math.isfinite(cs))
        self.assertAlmostEqual(cs, 1.0 / math.sqrt(2.0), places=12)

        with self.assertRaises(ValueError):
            _common.safe_norm2([1e308, 1e308, 1e308, 1e308])


class TestDependentRounding125(unittest.TestCase):
    def test_constant_vector_and_grid_validation(self) -> None:
        res = dependent_rounding.round_pdr([3.5] * 8, bits=2, rng=random.Random(1))
        self.assertEqual(res.scale, 0.0)
        self.assertEqual(res.codes, [0] * 8)
        self.assertEqual(res.dequantized, [3.5] * 8)

        with self.assertRaises(ValueError):
            dependent_rounding.compute_affine_grid([1.0, 2.0, 3.0], bits=2)
        with self.assertRaises(ValueError):
            dependent_rounding.compute_affine_grid([1.0, 2.0], bits=0)
        with self.assertRaises(ValueError):
            dependent_rounding.round_rtn([1.0, float("nan")], bits=2)
        # P2-04: overflow span & subnormal/zero scale rejection
        with self.assertRaises(ValueError):
            dependent_rounding.compute_affine_grid([-1e308, 1e308], bits=2)
        with self.assertRaises(ValueError):
            dependent_rounding.compute_affine_grid([0.0, 5e-324], bits=2)
        with self.assertRaises(ValueError):
            dependent_rounding.compute_affine_grid([0.0, 1e-323], bits=2)

    def test_empty_grid_invalid_seed_and_paired_sources_p2_03_05_06_07(self) -> None:
        # P2-03: empty grids & invalid seeds fail closed
        with self.assertRaises(ValueError):
            dependent_rounding.run_benchmark(bits_list=[])
        for bad_seed in (True, False, 1.5, float("nan"), "125"):
            with self.assertRaises(ValueError):
                dependent_rounding.run_benchmark(seed=bad_seed)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                dependent_rounding.estimate_pairwise_error_covariance([0.1, 0.9], bits=2, seed=bad_seed)  # type: ignore[arg-type]

        # P2-05: dynamic summary changes with non-default parameters
        res_default = dependent_rounding.run_benchmark(n_vectors=8, n_probes=8)
        res_small = dependent_rounding.run_benchmark(dim=4, bits_list=[2], n_vectors=4, n_probes=4)
        self.assertNotEqual(res_small["summary"], res_default["summary"])
        self.assertIn("dim=4, n_vectors=4", res_small["summary"])
        self.assertEqual(len(res_small["runs"]), 2)

        # P2-07: paired multi-seed source and probe isolation between Raw and FWHT regimes
        raw_2b, fwht_2b = res_small["runs"]
        self.assertEqual(raw_2b["paired_block_seed_base"], fwht_2b["paired_block_seed_base"])
        self.assertEqual(raw_2b["paired_block_seed_count"], fwht_2b["paired_block_seed_count"])
        raw_blocks, raw_iso, raw_smooth = dependent_rounding.prepare_paired_regime_inputs(
            dim=16, n_vectors=8, n_probes=8, seed=125001, apply_fwht=False
        )
        fwht_blocks, fwht_iso, fwht_smooth = dependent_rounding.prepare_paired_regime_inputs(
            dim=16, n_vectors=8, n_probes=8, seed=125001, apply_fwht=True
        )
        self.assertEqual(len(raw_blocks), len(fwht_blocks))
        self.assertEqual(len(raw_iso), len(fwht_iso))
        self.assertEqual(len(raw_smooth), len(fwht_smooth))
        for blk_raw, blk_fwht in zip(raw_blocks, fwht_blocks):
            for a, b in zip(dependent_rounding.fwht_normalized(blk_raw), blk_fwht):
                self.assertAlmostEqual(a, b, places=12)
        for p_raw, p_fwht in zip(raw_iso, fwht_iso):
            for a, b in zip(dependent_rounding.fwht_normalized(p_raw), p_fwht):
                self.assertAlmostEqual(a, b, places=12)
        for p_raw, p_fwht in zip(raw_smooth, fwht_smooth):
            for a, b in zip(dependent_rounding.fwht_normalized(p_raw), p_fwht):
                self.assertAlmostEqual(a, b, places=12)

        # P2-06: full PASS gate requires >=5% on iso, smooth, AND cosine error vs BOTH RTN and ISR
        self.assertEqual(
            dependent_rounding.classify_pdr_regime_verdict(True, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06),
            "PASS",
        )
        # Missing cosine 5% vs RTN or ISR must NOT PASS
        self.assertEqual(
            dependent_rounding.classify_pdr_regime_verdict(True, 0.06, 0.06, 0.06, 0.06, 0.02, 0.06),
            "MIXED",
        )
        self.assertEqual(
            dependent_rounding.classify_pdr_regime_verdict(True, 0.06, 0.06, 0.06, 0.06, 0.06, 0.049),
            "MIXED",
        )
        # Missing iso vs ISR must NOT PASS
        self.assertEqual(
            dependent_rounding.classify_pdr_regime_verdict(True, 0.06, 0.04, 0.06, 0.06, 0.06, 0.06),
            "MIXED",
        )
        self.assertIn("pdr_cos_err_gain_vs_rtn_pct", raw_2b)
        self.assertIn("pdr_cos_err_gain_vs_isr_pct", raw_2b)
        for run in res_default["runs"]:
            if run["verdict"] == "PASS":
                self.assertGreaterEqual(run["pdr_iso_mse_gain_vs_rtn_pct"], 5.0)
                self.assertGreaterEqual(run["pdr_iso_mse_gain_vs_isr_pct"], 5.0)
                self.assertGreaterEqual(run["pdr_smooth_mse_gain_vs_rtn_pct"], 5.0)
                self.assertGreaterEqual(run["pdr_smooth_mse_gain_vs_isr_pct"], 5.0)
                self.assertGreaterEqual(run["pdr_cos_err_gain_vs_rtn_pct"], 5.0)
                self.assertGreaterEqual(run["pdr_cos_err_gain_vs_isr_pct"], 5.0)

    def test_conservation_and_pair_bounds(self) -> None:
        rng = random.Random(125)
        for bits in (2, 3):
            for _ in range(40):
                vec = [rng.gauss(0.0, 3.0) for _ in range(32)]
                res = dependent_rounding.round_pdr(vec, bits, rng)
                inv = dependent_rounding.check_conservation_invariant(vec, res)
                self.assertTrue(inv["codes_in_range"])
                self.assertTrue(inv["group_sum_conserved"])
                self.assertTrue(inv["pair_ulp_bounded"])

    def test_negative_pair_covariance_and_unbiasedness(self) -> None:
        vec = [0.4, 0.6, 1.3, 1.7, 2.5, 2.5, 0.8, 0.2]
        cov = dependent_rounding.estimate_pairwise_error_covariance(vec, bits=2, trials=400, seed=99)
        self.assertLess(cov["pdr_pair_cov"], 0.0)

        rng = random.Random(2026)
        trials = 400
        accum = [0.0] * len(vec)
        for _ in range(trials):
            r = dependent_rounding.round_pdr(vec, bits=2, rng=rng)
            for i, qv in enumerate(r.dequantized):
                accum[i] += qv
        means = [a / float(trials) for a in accum]
        for target, est in zip(vec, means):
            self.assertAlmostEqual(target, est, delta=0.12)

    def test_benchmark_honest_verdict(self) -> None:
        res = dependent_rounding.run_benchmark(n_vectors=16, n_probes=12)
        self.assertIn(res["overall_verdict"], VALID_VERDICTS)
        self.assertEqual(len(res["runs"]), 4)


class TestStabilityCert325AndCrouzeix(unittest.TestCase):
    def test_symmetric_eigen_and_spectral_norm(self) -> None:
        mat = [
            [4.0, 1.0, -2.0],
            [1.0, 3.0, 0.5],
            [-2.0, 0.5, 5.0],
        ]
        evals, evecs = stability_cert.symmetric_eigen(mat)
        self.assertEqual(len(evals), 3)
        self.assertGreaterEqual(evals[0], evals[1])
        self.assertGreaterEqual(evals[1], evals[2])
        # Verify M * v_k == lambda_k * v_k
        for k in range(3):
            vk = [evecs[r][k] for r in range(3)]
            mv = [sum(mat[r][c] * vk[c] for c in range(3)) for r in range(3)]
            for r in range(3):
                self.assertAlmostEqual(mv[r], evals[k] * vk[r], places=9)

        with self.assertRaises(ValueError):
            stability_cert.symmetric_eigen([[1.0, 2.0], [0.0, 1.0]])

    def test_solver_controls_and_nonconvergence_p2_01(self) -> None:
        dense_sym = [[4.0, 1.0, -2.0], [1.0, 3.0, 0.5], [-2.0, 0.5, 5.0]]
        dense_gen = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.2]]
        for bad_iters in (0, -1, False, True, 1.5):
            with self.assertRaises(ValueError):
                stability_cert.symmetric_eigen(dense_sym, max_sweeps=bad_iters)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                stability_cert.complex_eigenvalues(dense_gen, max_iters=bad_iters)  # type: ignore[arg-type]
        for bad_tol in (0.0, -1e-6, 1.0, 1.5, float("nan"), float("inf"), False, True):
            with self.assertRaises(ValueError):
                stability_cert.symmetric_eigen(dense_sym, tol=bad_tol)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                stability_cert.complex_eigenvalues(dense_gen, tol=bad_tol)  # type: ignore[arg-type]

        # Exceeding max_sweeps / max_iters must raise RuntimeError, never fabricate eigenvalues
        with self.assertRaises(RuntimeError):
            stability_cert.symmetric_eigen(dense_sym, tol=1e-13, max_sweeps=1)
        with self.assertRaises(RuntimeError):
            stability_cert.complex_eigenvalues(dense_gen, max_iters=1)

    def test_complex_eigenvalues_and_numerical_radius_bounds_2x2(self) -> None:
        # Pure 2D rotation by 60 degrees => eigenvalues cos(60) +- i sin(60), rho == 1
        c = math.cos(math.pi / 3.0)
        s = math.sin(math.pi / 3.0)
        rot = [[c, -s], [s, c]]
        self.assertAlmostEqual(stability_cert.spectral_radius(rot), 1.0, places=9)

        # Upper triangular 2x2 [[1, 2], [0, 1]]: W(A) is disk around 1 of radius |2|/2 = 1 => W(A) = 2
        jordan_2 = [[1.0, 2.0], [0.0, 1.0]]
        self.assertAlmostEqual(stability_cert.spectral_radius(jordan_2), 1.0, places=9)
        w_lo, w_hi = stability_cert.numerical_radius_bounds(jordan_2)
        self.assertAlmostEqual(w_lo, 2.0, places=6)
        self.assertGreaterEqual(w_hi, w_lo)

        # 3x3 rotation + scaling matrix
        mat3 = [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.8]]
        self.assertAlmostEqual(stability_cert.spectral_radius(mat3), 0.8, places=9)

    def test_gdn_damped_beta_gt2_and_boundary_p1_01(self) -> None:
        # Sufficient |g|<=1, beta in [0,2] is NOT necessary:
        # g=0.5, beta=2.5 -> ||G||_2 = 0.75 <= 1; beta=3.0 -> 1.0; beta=3.2 -> 1.1 > 1
        self.assertTrue(stability_cert.is_gdn_contractive(0.5, 2.5))
        self.assertTrue(stability_cert.is_gdn_contractive(0.5, 3.0))
        self.assertFalse(stability_cert.is_gdn_contractive(0.5, 3.2))

        k_unit = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
        self.assertAlmostEqual(
            stability_cert.spectral_norm(stability_cert.build_gdn_transition(0.5, 2.5, k_unit)),
            0.75,
            places=12,
        )
        self.assertAlmostEqual(
            stability_cert.spectral_norm(stability_cert.build_gdn_transition(0.5, 3.0, k_unit)),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            stability_cert.spectral_norm(stability_cert.build_gdn_transition(0.5, 3.2, k_unit)),
            1.1,
            places=12,
        )

    def test_astra_normal_and_non_normal_counterexamples_p1_02_03(self) -> None:
        # Direct assertion of exact Crouzeix-Palencia constant
        self.assertEqual(stability_cert.CROUZEIX_PALENCIA_CONST, 1.0 + math.sqrt(2.0))

        # P1-02 Astra normal counterexample: hidden peak near theta=0 despite f(pi)=1.0
        a_norm = [
            [-1.0, 0.0, 0.0],
            [0.0, 0.9999, -0.017],
            [0.0, 0.017, 0.9999],
        ]
        rho_expected = math.hypot(0.9999, 0.017)
        w_lo, w_hi = stability_cert.numerical_radius_bounds(a_norm, n_angles=180)
        self.assertAlmostEqual(rho_expected, 1.0000445, places=6)
        self.assertGreaterEqual(w_lo, rho_expected - 1e-12)
        self.assertGreaterEqual(w_hi, w_lo)
        self.assertGreater(w_lo, 1.0)
        self.assertGreater(w_hi, 1.0)

        cert_norm = stability_cert.certify_transition_stability(a_norm, n_angles=180)
        self.assertFalse(cert_norm["is_asymptotically_stable"])
        self.assertFalse(cert_norm["is_crouzeix_power_bounded"])
        self.assertFalse(cert_norm["is_norm_contractive"])

        # P1-03 Astra non-normal counterexample: A = [[0, 1.8], [0, 0]]
        a_shear = [[0.0, 1.8], [0.0, 0.0]]
        cert_shear = stability_cert.certify_transition_stability(a_shear, n_angles=180)
        self.assertAlmostEqual(cert_shear["rho"], 0.0, places=12)
        self.assertAlmostEqual(cert_shear["W_lower"], 0.9, places=9)
        self.assertLessEqual(cert_shear["W_upper"], 1.0)
        self.assertAlmostEqual(cert_shear["spectral_norm"], 1.8, places=9)
        self.assertLessEqual(
            cert_shear["spectral_norm"],
            (1.0 + math.sqrt(2.0)) * cert_shear["W_upper"],
        )
        self.assertTrue(cert_shear["is_asymptotically_stable"])
        self.assertTrue(cert_shear["is_crouzeix_power_bounded"])
        self.assertFalse(cert_shear["is_norm_contractive"])

        # Pass #2 P1-02: Jordan block with 9e-14 shear (must fail closed, no 1e-13 skip / 1e-9 slack)
        a_jordan_tiny = [[1.0, 9e-14], [0.0, 1.0]]
        cert_jordan = stability_cert.certify_transition_stability(a_jordan_tiny, n_angles=180)
        self.assertGreater(cert_jordan["w_upper"], 1.0)
        self.assertGreater(cert_jordan["spectral_norm_upper"], 1.0)
        self.assertFalse(cert_jordan["is_crouzeix_power_bounded"])
        self.assertFalse(cert_jordan["is_norm_contractive"])
        self.assertFalse(cert_jordan["is_asymptotically_stable"])

        # Pass #2 P1-03: cancellation-free 2x2 eigenvalues & conservative rho_upper
        a_sym_border = [[0.999999999, 5e-9], [5e-9, 0.999999999]]
        self.assertGreaterEqual(stability_cert.spectral_radius(a_sym_border), 1.000000004 - 1e-15)
        cert_sym_border = stability_cert.certify_transition_stability(a_sym_border, n_angles=180)
        self.assertGreaterEqual(cert_sym_border["rho"], 1.000000004 - 1e-15)
        self.assertFalse(cert_sym_border["is_asymptotically_stable"])

        a_diag_unit = [[1.0, 0.0], [0.0, 1.0 - (2.0 ** -28)]]
        cert_diag_unit = stability_cert.certify_transition_stability(a_diag_unit, n_angles=180)
        self.assertGreaterEqual(cert_diag_unit["rho_upper"], 1.0)
        self.assertFalse(cert_diag_unit["is_asymptotically_stable"])
        self.assertTrue(cert_diag_unit["uncertainty_straddles_threshold"])
        self.assertEqual(cert_diag_unit["certification_status"], "INDETERMINATE_FAIL_CLOSED")

        # Pass #3 P1-03: nonsymmetric 2x2 discriminant 2^-58 & 3x3 QR 1e-16 coupling regressions
        e = 2.0 ** -32
        t = 2.0 ** -28
        a1 = [
            [1.5 - e, 1.0 + t],
            [-(1.0 - t) / 4.0, 0.5 - e],
        ]
        self.assertGreater(stability_cert.spectral_radius(a1), 1.000000001)
        cert_a1 = stability_cert.certify_transition_stability(a1, n_angles=180)
        self.assertGreater(cert_a1["rho"], 1.000000001)
        self.assertGreater(cert_a1["rho_upper"], 1.0)
        self.assertFalse(cert_a1["is_asymptotically_stable"])

        a2 = [
            [0.999999999, 1.0, 0.0],
            [1e-16, 0.999999999, 0.0],
            [0.0, 0.0, 0.5],
        ]
        self.assertGreater(stability_cert.spectral_radius(a2), 1.000000008)
        cert_a2 = stability_cert.certify_transition_stability(a2, n_angles=180)
        self.assertGreater(cert_a2["rho"], 1.000000008)
        self.assertGreater(cert_a2["rho_upper"], 1.0)
        self.assertFalse(cert_a2["is_asymptotically_stable"])

    def test_pass4_embedded_2x2_and_cyclic_jordan_p2_13_14(self) -> None:
        # P2-13: Embedded / permuted / upper-triangular 2x2 A1 must preserve exact discriminant
        e = 2.0 ** -32
        t = 2.0 ** -28
        a1 = [
            [1.5 - e, 1.0 + t],
            [-(1.0 - t) / 4.0, 0.5 - e],
        ]
        rho_a1 = stability_cert.spectral_radius(a1)
        self.assertAlmostEqual(rho_a1, 1.0000000016298145, places=14)

        diag_emb_a = [
            [a1[0][0], a1[0][1], 0.0],
            [a1[1][0], a1[1][1], 0.0],
            [0.0, 0.0, 0.5],
        ]
        diag_emb_b = [
            [0.5, 0.0, 0.0],
            [0.0, a1[0][0], a1[0][1]],
            [0.0, a1[1][0], a1[1][1]],
        ]
        perm_emb = [
            [a1[0][0], 0.0, a1[0][1]],
            [0.0, 0.5, 0.0],
            [a1[1][0], 0.0, a1[1][1]],
        ]
        utri_emb = [
            [a1[0][0], a1[0][1], 3.0],
            [a1[1][0], a1[1][1], -2.0],
            [0.0, 0.0, 0.5],
        ]
        for emb in (diag_emb_a, diag_emb_b, perm_emb, utri_emb):
            self.assertAlmostEqual(stability_cert.spectral_radius(emb), rho_a1, places=14)
            cert_emb = stability_cert.certify_transition_stability(emb, n_angles=180)
            self.assertAlmostEqual(cert_emb["rho"], rho_a1, places=14)
            self.assertGreater(cert_emb["rho_upper"], 1.0)
            self.assertFalse(cert_emb["is_asymptotically_stable"])

        # Direct test of complex 2x2 cancellation-free solver with ill-conditioned discriminant
        eigs_c = stability_cert._eigenvalues_2x2_complex(
            complex(a1[0][0], 0.0),
            complex(a1[0][1], 0.0),
            complex(a1[1][0], 0.0),
            complex(a1[1][1], 0.0),
        )
        self.assertAlmostEqual(max(abs(z) for z in eigs_c), rho_a1, places=14)

        # P2-14: Cyclic permutations of 3x3 Jordan + tiny feedback and higher-order cycles
        d3 = 0.999999
        j3_exp = d3 + 1e-5
        j3_perms = [
            [[d3, 0.0, 1.0], [1.0, d3, 0.0], [0.0, 1e-15, d3]],
            [[d3, 1e-15, 0.0], [0.0, d3, 1.0], [1.0, 0.0, d3]],
            [[d3, 1.0, 0.0], [0.0, d3, 1.0], [1e-15, 0.0, d3]],
        ]
        for j3 in j3_perms:
            rho_j3 = stability_cert.spectral_radius(j3)
            self.assertAlmostEqual(rho_j3, j3_exp, places=11)
            cert_j3 = stability_cert.certify_transition_stability(j3, n_angles=180)
            self.assertAlmostEqual(cert_j3["rho"], j3_exp, places=11)
            self.assertGreater(cert_j3["rho_upper"], 1.0)
            self.assertFalse(cert_j3["is_asymptotically_stable"])

        # Coupled 4x4 cyclic Jordan (0.999^... with 1e-24 -> +1e-6) and 5x5 (1e-40 -> +1e-8)
        j4 = [
            [0.999, 0.0, 0.0, 1.0],
            [1.0, 0.999, 0.0, 0.0],
            [0.0, 1.0, 0.999, 0.0],
            [0.0, 0.0, 1e-24, 0.999],
        ]
        self.assertAlmostEqual(stability_cert.spectral_radius(j4), 0.999 + 1e-6, places=7)

        j5 = [
            [0.99, 0.0, 0.0, 0.0, 1.0],
            [1.0, 0.99, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.99, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.99, 0.0],
            [0.0, 0.0, 0.0, 1e-40, 0.99],
        ]
        self.assertAlmostEqual(stability_cert.spectral_radius(j5), 0.99 + 1e-8, places=12)

    def test_cyclic_feedback_survives_scaling_and_permutation(self) -> None:
        diagonal = 0.999999
        cycle = [[diagonal, 0.0, 1.0], [1.0, diagonal, 0.0], [0.0, 1e-15, diagonal]]
        for exponent in (-960, -600, 600, 960):
            for order in itertools.permutations(range(3)):
                with self.subTest(exponent=exponent, order=order):
                    scaled = [[math.ldexp(cycle[row][col], exponent) for col in order] for row in order]
                    radius = stability_cert.spectral_radius(scaled)
                    self.assertAlmostEqual(math.ldexp(radius, -exponent), diagonal + 1e-5, places=11)

    def test_tiny_positive_edge_does_not_hide_unstable_cycle(self) -> None:
        diagonal = 0.999999995
        for edge in (1e-300, 1e-310, math.ulp(0.0)):
            cycle = [[diagonal, 1.0, edge], [0.0, diagonal, 1.0], [1e-24, 0.0, diagonal]]
            for order in itertools.permutations(range(3)):
                with self.subTest(edge=edge, order=order):
                    matrix = [[cycle[row][col] for col in order] for row in order]
                    radius = stability_cert.spectral_radius(matrix)
                    self.assertGreater(radius, 1.0)
                    self.assertAlmostEqual(radius, diagonal + 1e-8, places=12)

    def test_gdn_schur_and_kloop_crouzeix_validation_and_dynamic_summary(self) -> None:
        with self.assertRaises(ValueError):
            stability_cert.build_gdn_transition(1.0, 1.0, [2.0, 0.0])  # non-unit k
        with self.assertRaises(ValueError):
            stability_cert.build_gdn_transition(float("nan"), 1.0, [1.0, 0.0])
        with self.assertRaises(ValueError):
            stability_cert.audit_kloop_crouzeix_surface(t_passes=[0])
        with self.assertRaises(ValueError):
            stability_cert.audit_kloop_crouzeix_surface(t_passes=[])
        with self.assertRaises(ValueError):
            stability_cert.audit_kloop_crouzeix_surface(cases=[])
        with self.assertRaises(ValueError):
            stability_cert.audit_gdn_decay_surface(g_values=[])
        with self.assertRaises(ValueError):
            stability_cert.audit_gdn_decay_surface(beta_values=[])

        res = stability_cert.run_benchmark()
        self.assertIn(res["overall_verdict"], VALID_VERDICTS)
        gdn_surf, kloop_surf = res["surfaces"]
        self.assertEqual(gdn_surf["verdict"], "PASS")
        self.assertEqual(kloop_surf["crouzeix_bound_violations"], 0)
        # Non-normal unprotected regime must blow up despite rho(Phi) < 1
        unprot = kloop_surf["regimes"][0]
        self.assertTrue(unprot["is_asymptotically_stable"])
        self.assertFalse(unprot["is_crouzeix_power_bounded"])
        self.assertFalse(unprot["is_norm_contractive"])
        self.assertGreater(unprot["W_Phi_upper"], 1.0)
        self.assertGreater(unprot["peak_empirical_norm"], 10.0)
        # Damped regime must be norm-contractive across all T
        damped = kloop_surf["regimes"][2]
        self.assertLessEqual(damped["W_Phi_upper"], 1.0)
        self.assertTrue(damped["is_crouzeix_power_bounded"])
        self.assertTrue(damped["is_norm_contractive"])
        self.assertIsNone(damped["first_amplification_gt1_T"])
        # Crouzeix-power-bounded non-contractive regime separates the two flags
        crouzeix_only = kloop_surf["regimes"][3]
        self.assertTrue(crouzeix_only["is_asymptotically_stable"])
        self.assertTrue(crouzeix_only["is_crouzeix_power_bounded"])
        self.assertFalse(crouzeix_only["is_norm_contractive"])
        self.assertGreater(crouzeix_only["peak_empirical_norm"], 1.0)
        self.assertLessEqual(crouzeix_only["peak_empirical_norm"], stability_cert.CROUZEIX_PALENCIA_CONST)

        # P2-05: dynamic summary changes with non-default cases / t_passes
        res_custom = stability_cert.run_benchmark(
            t_passes=[1, 2],
            cases=[{"regime": "custom_damped", "gamma": 2.6, "shear": 2.6, "alpha": 0.25}],
        )
        self.assertNotEqual(res_custom["summary"], res["summary"])
        self.assertIn("0/2 Crouzeix bound violations across 1 regimes", res_custom["summary"])


class TestDiscrepancyQuant097(unittest.TestCase):
    def test_rejects_bad_directions_lengths_empty_grids_and_seeds(self) -> None:
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_gram_schmidt_walk([1.0, 2.0], [[0.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_gram_schmidt_walk([1.0, 2.0], [[1.0, 0.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_greedy_sequential([1.0, float("inf")], [[1.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant._solve_linear_system([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0])

        # P2-04: evaluate_quant_errors length & empty direction checks
        with self.assertRaises(ValueError):
            discrepancy_quant.evaluate_quant_errors([1.0, 2.0], [1.0, 2.0, 3.0], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            discrepancy_quant.evaluate_quant_errors([1.0, 2.0], [1.0, 2.0], [[1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            discrepancy_quant.evaluate_quant_errors([1.0, 2.0], [1.0, 2.0], [])

        # P2-03: empty bits_list & invalid seed
        with self.assertRaises(ValueError):
            discrepancy_quant.run_benchmark(bits_list=[])
        for bad_seed in (True, False, 1.5, float("nan"), "97"):
            with self.assertRaises(ValueError):
                discrepancy_quant.run_benchmark(seed=bad_seed)  # type: ignore[arg-type]

    def test_gsw_constant_paired_fwht_and_dynamic_summary(self) -> None:
        res_const = discrepancy_quant.quantize_gram_schmidt_walk(
            [2.0, 2.0, 2.0, 2.0],
            [[1.0, 0.0, 0.0, 0.0]],
            bits=2,
        )
        self.assertEqual(res_const.worst_proj_err, 0.0)
        self.assertEqual(res_const.l2_err, 0.0)

        bench = discrepancy_quant.run_benchmark(n_blocks=12)
        self.assertIn(bench["overall_verdict"], VALID_VERDICTS)
        corr_3b = [
            r for r in bench["runs"]
            if r["regime"] == "correlated_block" and r["bits"] == 3
        ][0]
        fwht_3b = [
            r for r in bench["runs"]
            if r["regime"] == "fwht_rotated_block" and r["bits"] == 3
        ][0]
        self.assertGreater(corr_3b["gsw_proj_reduction_vs_rtn_pct"], 25.0)
        self.assertLessEqual(corr_3b["gsw_l2_ratio_vs_rtn"], 1.6)
        # P2-07: paired source seed metadata matches
        self.assertEqual(corr_3b["paired_block_seed_base"], fwht_3b["paired_block_seed_base"])
        self.assertEqual(corr_3b["paired_block_seed_count"], fwht_3b["paired_block_seed_count"])

        # P2-05: dynamic summary changes with non-default params
        bench_small = discrepancy_quant.run_benchmark(dim=8, num_dirs=4, bits_list=[2], n_blocks=4)
        self.assertNotEqual(bench_small["summary"], bench["summary"])
        self.assertIn("dim=8, num_dirs=4, n_blocks=4", bench_small["summary"])


class TestRoutingTopkLab(unittest.TestCase):
    def test_rejects_malformed_logits_invalid_k_and_empty_grids_p2_02_03(self) -> None:
        valid_2d = [[1.0, 0.5, -0.2], [0.1, 0.9, 0.3]]
        # Empty batches, empty expert vectors, ragged rows, bool/NaN/Inf logits
        bad_2d_inputs = [
            [],
            [[]],
            [[1.0, 2.0], [3.0]],
            [[True, 1.0, 0.0]],
            [[float("nan"), 1.0, 0.0]],
            [[float("inf"), 1.0, 0.0]],
            [[float("-inf"), 1.0, 0.0]],
        ]
        for bad_logits in bad_2d_inputs:
            with self.assertRaises(ValueError):
                routing_topk_lab.route_topk_baseline(bad_logits, top_k=1)
            with self.assertRaises(ValueError):
                routing_topk_lab.route_sinkhorn_2switch(bad_logits, top_k=1)
            with self.assertRaises(ValueError):
                routing_topk_lab.route_expander_deepselect(bad_logits, pass_idx=0, top_k=1)
            with self.assertRaises(ValueError):
                routing_topk_lab._score_router("topk_baseline", [bad_logits], top_k=1)

        # Invalid k: bool, non-int, k < 1, k > n_experts
        for bad_k in (True, False, 1.5, 0, -1, 4):
            with self.assertRaises(ValueError):
                routing_topk_lab.route_topk_baseline(valid_2d, top_k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                routing_topk_lab.route_sinkhorn_2switch(valid_2d, top_k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                routing_topk_lab.route_expander_deepselect(valid_2d, pass_idx=0, top_k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                routing_topk_lab._score_router("topk_baseline", [valid_2d], top_k=bad_k)  # type: ignore[arg-type]

        # Empty grids & invalid seed
        with self.assertRaises(ValueError):
            routing_topk_lab.run_benchmark(experts_list=[])
        with self.assertRaises(ValueError):
            routing_topk_lab.run_benchmark(passes_list=[])
        for bad_seed in (True, False, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                routing_topk_lab.run_benchmark(seed=bad_seed)  # type: ignore[arg-type]

    def test_expander_uniform_coverage_and_router_budgets(self) -> None:
        n_experts = 16
        degree = 6
        counts = [0] * n_experts
        for b in range(64):
            cand = routing_topk_lab._build_expander_mask(n_experts, b, pass_idx=2, degree=degree)
            self.assertEqual(len(cand), degree)
            self.assertEqual(len(set(cand)), degree)
            for e in cand:
                counts[e] += 1
        self.assertEqual(set(counts), {64 * degree // n_experts})

        with self.assertRaises(ValueError):
            routing_topk_lab.run_benchmark(top_k=-1)
        with self.assertRaises(ValueError):
            routing_topk_lab.run_benchmark(experts_list=[4], top_k=4)

    def test_sinkhorn_capacity_repulsion_and_dynamic_summary(self) -> None:
        res = routing_topk_lab.run_benchmark(experts_list=(16,), passes_list=(4,), batch_tokens=32)
        self.assertIn(res["overall_verdict"], VALID_VERDICTS)
        run0 = res["runs"][0]
        by_name = {r["router"]: r for r in run0["routers"]}
        self.assertEqual(by_name["sinkhorn_2switch"]["capacity_violated_expert_passes"], 0)
        self.assertLessEqual(by_name["sinkhorn_2switch"]["max_to_mean_load_imbalance"], 1.05)
        self.assertGreater(
            by_name["cumulative_repulsion"]["mean_unique_experts_per_token"],
            by_name["topk_baseline"]["mean_unique_experts_per_token"],
        )
        self.assertLess(by_name["expander_deepselect"]["mean_active_k"], 4.0)

        # P2-05: non-divisible experts_list=[10] produces imbalance != 1.0000x and updates summary dynamically
        res_nondiv = routing_topk_lab.run_benchmark(
            experts_list=[10],
            passes_list=[2],
            top_k=4,
            batch_tokens=16,
        )
        self.assertNotEqual(res_nondiv["summary"], res["summary"])
        self.assertIn("configs (k=4, B=16)", res_nondiv["summary"])
        sink_imbal = res_nondiv["runs"][0]["routers"][2]["max_to_mean_load_imbalance"]
        self.assertGreater(sink_imbal, 1.0)
        self.assertIn(f"{sink_imbal:.4f}x", res_nondiv["summary"])

        # P2-11: overflow-safe utility scoring for extreme finite logits
        extreme_logits = [[[1e308, -1e308]]]
        for router_name in (
            "topk_baseline",
            "cumulative_repulsion",
            "sinkhorn_2switch",
            "expander_deepselect",
        ):
            scored = routing_topk_lab.score_router(router_name, extreme_logits, 1)
            self.assertTrue(math.isfinite(scored["retained_utility_ratio"]))
            self.assertEqual(scored["retained_utility_ratio"], 1.0)

        # Pass #3 P2-11: DeepSelect fsum overflow + Sinkhorn -inf/NaN extreme logit geometry
        ds_ext = routing_topk_lab.score_router(
            "expander_deepselect", [[[1e308, 1e308, -1e308]]], 2
        )
        self.assertTrue(math.isfinite(ds_ext["retained_utility_ratio"]))
        self.assertGreater(ds_ext["retained_utility_ratio"], 0.0)

        m_ext = 1e308
        sink_sel, _, _ = routing_topk_lab.route_sinkhorn_2switch(
            [[-m_ext, 0.0, m_ext], [-m_ext, m_ext, 0.0]], 1
        )
        self.assertEqual(sink_sel, [[2], [1]])
        sink_score = routing_topk_lab.score_router(
            "sinkhorn_2switch", [[[-m_ext, 0.0, m_ext], [-m_ext, m_ext, 0.0]]], 1
        )
        self.assertEqual(sink_score["retained_utility_ratio"], 1.0)


class TestMatrixMeceAndArtifactReproducibility(unittest.TestCase):
    def test_committed_artifacts_match_byte_for_byte(self) -> None:
        fresh_receipt = matrix.build_wave1_receipt()
        ok, errs = matrix.verify_artifacts(matrix.DEFAULT_DIR, expected_receipt=fresh_receipt)
        self.assertTrue(ok, f"Committed artifact verification failed: {errs}")
        with mock.patch.object(matrix, "build_wave1_receipt", side_effect=lambda: copy.deepcopy(fresh_receipt)):
            self.assertEqual(matrix.main(["--verify-only"]), 0)

    def test_mece_composition_and_catalan_correction_invariants(self) -> None:
        receipt = json.loads((matrix.DEFAULT_DIR / matrix.RECEIPT_FILENAME).read_text(encoding="ascii"))
        mat_doc = json.loads((matrix.DEFAULT_DIR / matrix.MATRIX_FILENAME).read_text(encoding="ascii"))

        self.assertEqual(receipt["schema_version"], SCHEMA_VERSION)
        self.assertEqual(mat_doc["schema_version"], SCHEMA_VERSION)

        # Verify receipt SHA-256
        body = {k: v for k, v in receipt.items() if k != "payload_sha256"}
        self.assertEqual(receipt["payload_sha256"], matrix._sha256_canonical(body))
        self.assertEqual(mat_doc["wave1_receipt_sha256"], receipt["payload_sha256"])

        # Track B.1 #005 Catalan correction: FWHT cites #076/#130/#179/#238/#379, never attributing FWHT to #005
        axis1 = [ax for ax in mat_doc["mece_axes"] if ax["axis_id"] == "AXIS_1_SUB4BIT_QUANT_AND_DISCREPANCY"][0]
        fwht_item = [it for it in axis1["items"] if it["item_id"] == "v07_soa_fwht_h64"][0]
        for fam in ("#076", "#130", "#179", "#238", "#379"):
            self.assertIn(fam, fwht_item["summary"])
        self.assertIn("not #005 Catalan", fwht_item["summary"])

        # MECE 8 axes + PURE_MATH_NON_TRANSFERABLE, zero duplicates
        axes = mat_doc["mece_axes"]
        self.assertEqual(len(axes), 9)
        axis_ids = [ax["axis_id"] for ax in axes]
        self.assertEqual(axis_ids[:8], list(matrix.EIGHT_MATH_AXES))
        self.assertEqual(axis_ids[8], matrix.NON_TRANSFERABLE_CATEGORY)

        seen_items: set[str] = set()
        for ax in axes:
            for item in ax["items"]:
                self.assertNotIn(item["item_id"], seen_items)
                seen_items.add(item["item_id"])
        self.assertEqual(mat_doc["mece_validation"]["unique_item_count"], len(seen_items))
        self.assertEqual(mat_doc["mece_validation"]["duplicate_items"], 0)

        # Valid verdicts and symmetric composition matrix
        for p in mat_doc["wave1_prototypes"]:
            self.assertIn(p["verdict"], VALID_VERDICTS)

        comp = mat_doc["composition_matrix"]
        pids = comp["prototypes"]
        cmat = comp["matrix"]
        self.assertEqual(len(pids), 4)
        for pa in pids:
            for pb in pids:
                self.assertIn(cmat[pa][pb]["relation"], VALID_COMPOSITION_TAGS)
                self.assertEqual(cmat[pa][pb]["relation"], cmat[pb][pa]["relation"])
                self.assertEqual(cmat[pa][pb]["rationale"], cmat[pb][pa]["rationale"])

    def test_tamper_crlf_digest_auth_and_atomic_write_p2_08_09_10(self) -> None:
        # Compute Wave 1 receipt once; reuse deterministic payload across 8 tamper/recovery checks.
        cached_receipt = matrix.build_wave1_receipt()
        with mock.patch.object(matrix, "build_wave1_receipt", side_effect=lambda: copy.deepcopy(cached_receipt)):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                rc = matrix.main(["--write-artifacts", "--out-dir", str(tmp_dir)])
                self.assertEqual(rc, 0)
                self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 0)

                # P2-10: no leftover temp files in out_dir
                leftovers = [p for p in tmp_dir.iterdir() if ".tmp." in p.name]
                self.assertEqual(leftovers, [])

                # P2-08: CRLF \r\n tampering must fail closed under byte-exact verify_artifacts
                r_path = tmp_dir / matrix.RECEIPT_FILENAME
                orig_bytes = r_path.read_bytes()
                r_path.write_bytes(orig_bytes.replace(b"\n", b"\r\n"))
                ok, errs = matrix.verify_artifacts(tmp_dir)
                self.assertFalse(ok)
                self.assertTrue(any(matrix.RECEIPT_FILENAME in e for e in errs))
                self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 1)
                r_path.write_bytes(orig_bytes)

                # Also test CRLF tampering on design_space_matrix.json
                m_path = tmp_dir / matrix.MATRIX_FILENAME
                m_orig = m_path.read_bytes()
                m_path.write_bytes(m_orig.replace(b"\n", b"\r\n"))
                self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 1)
                m_path.write_bytes(m_orig)

                # P2-10: per-file replacement cleans up temp file if os.replace fails
                with mock.patch("tools.sandrune.sandrune_common.os.replace", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        matrix._atomic_write_ascii(tmp_dir / "atomic_fail.json", "{}\n")
                self.assertEqual([p for p in tmp_dir.iterdir() if ".tmp" in p.name], [])

                # P2-10: crash between receipt and matrix write leaves detectable pair mismatch;
                # verify_artifacts() fails closed and --write-artifacts recovers cleanly.
                m_path.write_text('{"wave1_receipt_sha256": "stale"}\n', encoding="ascii")
                ok_pair, pair_errs = matrix.verify_artifacts(tmp_dir)
                self.assertFalse(ok_pair)
                self.assertTrue(any(matrix.MATRIX_FILENAME in e for e in pair_errs))
                self.assertEqual(matrix.main(["--write-artifacts", "--out-dir", str(tmp_dir)]), 0)
                self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 0)

        # P2-09: tampered payload_sha256 or body in receipt rejected by build_design_space_matrix
        receipt = json.loads((matrix.DEFAULT_DIR / matrix.RECEIPT_FILENAME).read_text(encoding="ascii"))
        bad_sha_receipt = dict(receipt)
        bad_sha_receipt["payload_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            matrix.build_design_space_matrix(bad_sha_receipt)

        bad_body_receipt = copy.deepcopy(receipt)
        bad_body_receipt["verdict_counts"]["PASS"] = 99
        with self.assertRaises(ValueError):
            matrix.build_design_space_matrix(bad_body_receipt)

        with self.assertRaises(ValueError):
            matrix.validate_no_nonfinite_recursive({"nested": [1.0, float("nan")]})

    def test_zero_bare_asserts_strict_ascii_and_allow_nan_false(self) -> None:
        prod_files = [
            p for p in sorted(matrix.DEFAULT_DIR.glob("*.py"))
            if not p.name.startswith("test_")
        ]
        self.assertGreaterEqual(len(prod_files), 6)
        for py_path in sorted(matrix.DEFAULT_DIR.glob("*")):
            if py_path.suffix not in (".py", ".json"):
                continue
            raw_bytes = py_path.read_bytes()
            for idx, b in enumerate(raw_bytes):
                self.assertLess(b, 128, f"Non-ASCII byte at offset {idx} in {py_path.name}")
            if py_path.suffix == ".py":
                tree = ast.parse(raw_bytes.decode("ascii"), filename=str(py_path))
                for node in ast.walk(tree):
                    if py_path in prod_files:
                        self.assertNotIsInstance(
                            node,
                            ast.Assert,
                            f"Bare assert statement found in prod module {py_path.name}",
                        )
                    if isinstance(node, ast.Call):
                        fn = node.func
                        fn_name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                        if fn_name in ("dump", "dumps"):
                            allow_nan_kws = [
                                kw for kw in node.keywords if kw.arg == "allow_nan"
                            ]
                            self.assertEqual(
                                len(allow_nan_kws),
                                1,
                                f"{py_path.name}:{node.lineno} json.{fn_name} missing allow_nan=False",
                            )
                            val_node = allow_nan_kws[0].value
                            self.assertIsInstance(val_node, ast.Constant)
                            self.assertIs(
                                val_node.value,
                                False,
                                f"{py_path.name}:{node.lineno} json.{fn_name} allow_nan must be False",
                            )


if __name__ == "__main__":
    unittest.main()
