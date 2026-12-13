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
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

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

    def test_complex_eigenvalues_and_numerical_radius_exact_2x2(self) -> None:
        # Pure 2D rotation by 60 degrees => eigenvalues cos(60) +- i sin(60), rho == 1
        c = math.cos(math.pi / 3.0)
        s = math.sin(math.pi / 3.0)
        rot = [[c, -s], [s, c]]
        self.assertAlmostEqual(stability_cert.spectral_radius(rot), 1.0, places=9)

        # Upper triangular 2x2 [[1, 2], [0, 1]]: W(A) is disk around 1 of radius |2|/2 = 1 => W(A) = 2
        jordan_2 = [[1.0, 2.0], [0.0, 1.0]]
        self.assertAlmostEqual(stability_cert.spectral_radius(jordan_2), 1.0, places=9)
        self.assertAlmostEqual(stability_cert.numerical_radius(jordan_2), 2.0, places=6)

        # 3x3 rotation + scaling matrix
        mat3 = [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.8]]
        self.assertAlmostEqual(stability_cert.spectral_radius(mat3), 0.8, places=9)

    def test_gdn_schur_and_kloop_crouzeix_validation(self) -> None:
        with self.assertRaises(ValueError):
            stability_cert.build_gdn_transition(1.0, 1.0, [2.0, 0.0])  # non-unit k
        with self.assertRaises(ValueError):
            stability_cert.build_gdn_transition(float("nan"), 1.0, [1.0, 0.0])
        with self.assertRaises(ValueError):
            stability_cert.audit_kloop_crouzeix_surface(t_passes=[0])

        res = stability_cert.run_benchmark()
        self.assertIn(res["overall_verdict"], VALID_VERDICTS)
        gdn_surf, kloop_surf = res["surfaces"]
        self.assertEqual(gdn_surf["verdict"], "PASS")
        self.assertEqual(kloop_surf["crouzeix_bound_violations"], 0)
        # Non-normal unprotected regime must blow up despite rho(Phi) < 1
        unprot = kloop_surf["regimes"][0]
        self.assertTrue(unprot["schur_asymptotic_stable"])
        self.assertGreater(unprot["W_Phi"], 1.0)
        self.assertGreater(unprot["peak_empirical_norm"], 10.0)
        # Damped regime must contract across all T
        damped = kloop_surf["regimes"][2]
        self.assertLessEqual(damped["W_Phi"], 1.0)
        self.assertIsNone(damped["first_blowup_T"])


class TestDiscrepancyQuant097(unittest.TestCase):
    def test_rejects_bad_directions_and_singular_system(self) -> None:
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_gram_schmidt_walk([1.0, 2.0], [[0.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_gram_schmidt_walk([1.0, 2.0], [[1.0, 0.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant.quantize_greedy_sequential([1.0, float("inf")], [[1.0, 0.0]], bits=2)
        with self.assertRaises(ValueError):
            discrepancy_quant._solve_linear_system([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0])

    def test_gsw_constant_and_directional_reduction(self) -> None:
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
        self.assertGreater(corr_3b["gsw_proj_reduction_vs_rtn_pct"], 25.0)
        self.assertLessEqual(corr_3b["gsw_l2_ratio_vs_rtn"], 1.6)


class TestRoutingTopkLab(unittest.TestCase):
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

    def test_sinkhorn_capacity_and_repulsion_diversity(self) -> None:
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


class TestMatrixMeceAndArtifactReproducibility(unittest.TestCase):
    def test_committed_artifacts_match_byte_for_byte(self) -> None:
        ok, errs = matrix.verify_artifacts(matrix.DEFAULT_DIR)
        self.assertTrue(ok, f"Committed artifact verification failed: {errs}")
        self.assertEqual(matrix.main(["--verify-only"]), 0)

    def test_mece_and_composition_invariants(self) -> None:
        receipt = json.loads((matrix.DEFAULT_DIR / matrix.RECEIPT_FILENAME).read_text(encoding="ascii"))
        mat_doc = json.loads((matrix.DEFAULT_DIR / matrix.MATRIX_FILENAME).read_text(encoding="ascii"))

        self.assertEqual(receipt["schema_version"], SCHEMA_VERSION)
        self.assertEqual(mat_doc["schema_version"], SCHEMA_VERSION)

        # Verify receipt SHA-256
        body = {k: v for k, v in receipt.items() if k != "payload_sha256"}
        self.assertEqual(receipt["payload_sha256"], matrix._sha256_canonical(body))
        self.assertEqual(mat_doc["wave1_receipt_sha256"], receipt["payload_sha256"])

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

    def test_tamper_detection_and_temp_dir_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rc = matrix.main(["--write-artifacts", "--out-dir", str(tmp_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 0)

            # Tamper with wave1_receipt.json -> verify-only must fail
            r_path = tmp_dir / matrix.RECEIPT_FILENAME
            r_path.write_text(r_path.read_text(encoding="ascii") + " ", encoding="ascii")
            self.assertEqual(matrix.main(["--verify-only", "--out-dir", str(tmp_dir)]), 1)

        with self.assertRaises(ValueError):
            matrix.validate_no_nonfinite_recursive({"nested": [1.0, float("nan")]})

    def test_zero_bare_asserts_and_strict_ascii_in_prod_modules(self) -> None:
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
            if py_path in prod_files:
                tree = ast.parse(raw_bytes.decode("ascii"), filename=str(py_path))
                for node in ast.walk(tree):
                    self.assertNotIsInstance(
                        node,
                        ast.Assert,
                        f"Bare assert statement found in prod module {py_path.name}",
                    )


if __name__ == "__main__":
    unittest.main()
