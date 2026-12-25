#!/usr/bin/env python3
"""
Unit, adversarial, and physics regression tests for:
  - tools/sandrune/moe_capacity_flow.py
  - tools/sandrune/gdn_state_envelope.py

Runs cleanly under both `python3` and `python3 -O` using pure Python stdlib.
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
import math
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.sandrune.lab import gdn_state_envelope as gdn  # noqa: E402
import moe_capacity_flow as moe  # noqa: E402


def _numerical_power_spectral_norm(mat: list[list[float]], iters: int = 80) -> float:
    """Compute spectral norm ||M||_2 via explicit power iteration on M^T M."""
    n = len(mat)
    mtm = [[sum(mat[k][i] * mat[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    vec = [1.0 / math.sqrt(float(n))] * n
    lam = 0.0
    for _ in range(iters):
        nxt = [sum(mtm[i][j] * vec[j] for j in range(n)) for i in range(n)]
        nrm = math.sqrt(sum(x * x for x in nxt))
        if nrm == 0.0:
            return 0.0
        vec = [x / nrm for x in nxt]
        lam = nrm
    return math.sqrt(max(0.0, lam))


class TestMoECapacityFlow(unittest.TestCase):
    def test_augmenting_path_beats_all_three_greedy_baselines(self) -> None:
        # Case A: Slot-maximizing bipartite swap where all 3 greedy baselines drop a slot.
        caps = [1, 1]
        cands = [
            [(0, 0.90), (1, 0.85)],
            [(0, 0.80)],
        ]
        sol = moe.solve_moe_min_cost_flow(2, caps, cands, 1, verify=True)
        g_topk = moe.greedy_top_k_drop(2, caps, cands, 1)
        g_fb = moe.greedy_fallback_token_order(2, caps, cands, 1)
        g_sc = moe.greedy_score_order(2, caps, cands, 1)

        self.assertTrue(sol.feasible)
        self.assertEqual(sol.routed_slots, 2)
        self.assertEqual(sol.dropped_slots, 0)
        self.assertAlmostEqual(sol.total_score, 1.65, places=9)
        self.assertEqual(g_topk.dropped_slots, 1)
        self.assertEqual(g_fb.dropped_slots, 1)
        self.assertEqual(g_sc.dropped_slots, 1)

        # Case B: Equal throughput where score-order greedy locks a suboptimal assignment.
        cands_w = [
            [(0, 0.90), (1, 0.80)],
            [(0, 0.85), (1, 0.05)],
        ]
        sol_w = moe.solve_moe_min_cost_flow(2, caps, cands_w, 1, verify=True)
        g_sc_w = moe.greedy_score_order(2, caps, cands_w, 1)
        g_fb_w = moe.greedy_fallback_token_order(2, caps, cands_w, 1)
        self.assertTrue(sol_w.feasible)
        self.assertAlmostEqual(sol_w.total_score, 1.65, places=9)
        self.assertAlmostEqual(g_sc_w.total_score, 0.95, places=9)
        self.assertAlmostEqual(g_fb_w.total_score, 0.95, places=9)
        self.assertGreater(sol_w.total_score, g_sc_w.total_score + 0.6)

    def test_multislot_negative_tied_and_empty_edge_cases(self) -> None:
        # Empty tokens / zero demand
        sol_empty = moe.solve_moe_min_cost_flow(4, [2, 2, 2, 2], [], 2, verify=True)
        self.assertTrue(sol_empty.feasible)
        self.assertEqual(sol_empty.routed_slots, 0)
        self.assertEqual(sol_empty.dropped_slots, 0)

        sol_zero_k = moe.solve_moe_min_cost_flow(
            2, [1, 1], [[(0, 1.0)], [(1, -3.5)]], 0, verify=True
        )
        self.assertTrue(sol_zero_k.feasible)
        self.assertEqual(sol_zero_k.routed_slots, 0)

        # Zero experts with positive demand fails closed with empty effective capacity.
        sol_zero_exp = moe.solve_moe_min_cost_flow(0, [], [[]], 1, verify=True)
        self.assertFalse(sol_zero_exp.feasible)
        self.assertEqual(sol_zero_exp.dropped_slots, 1)
        self.assertIsNotNone(sol_zero_exp.certificate)
        self.assertIsNotNone(sol_zero_exp.certificate.hall_witness)
        self.assertEqual(sol_zero_exp.certificate.hall_witness.deficit, 1)

        # Negative and tied scores with variable per-token top_k and zero-cap expert.
        caps = [0, 2, 2, 1]
        cands = [
            [(0, -0.1), (1, -2.5), (2, -2.5), (3, -5.0)],
            [(1, -1.0), (2, -1.0)],
            [(1, -0.5), (2, -3.0), (3, -0.6)],
        ]
        demands = [2, 1, 2]
        sol = moe.solve_moe_min_cost_flow(4, caps, cands, demands, verify=True)
        self.assertTrue(sol.feasible)
        self.assertTrue(sol.certificate is not None and sol.certificate.verified)
        self.assertEqual(sol.expert_loads[0], 0)
        for i, row in enumerate(sol.assignments):
            self.assertEqual(len(row), demands[i])
            self.assertEqual(len({eid for eid, _ in row}), len(row))

    def test_randomized_multislot_kkt_and_capacity_bounds(self) -> None:
        rng = random.Random(2026)
        for k in (2, 4, 8):
            num_exp = 16
            num_tok = 24
            caps = [rng.randint(1, 10) for _ in range(num_exp)]
            cands: list[list[tuple[int, float]]] = []
            for _ in range(num_tok):
                pool = rng.sample(range(num_exp), rng.randint(k, num_exp))
                cands.append([(eid, round(rng.uniform(-4.0, 4.0), 4)) for eid in pool])

            sol = moe.solve_moe_min_cost_flow(num_exp, caps, cands, k, verify=True)
            self.assertIsNotNone(sol.certificate)
            self.assertTrue(sol.certificate.verified)
            self.assertGreaterEqual(sol.certificate.min_residual_reduced_cost, 0)
            for j, load in enumerate(sol.expert_loads):
                self.assertLessEqual(load, caps[j])
            for tok_assign in sol.assignments:
                self.assertEqual(len({e for e, _ in tok_assign}), len(tok_assign))
                self.assertLessEqual(len(tok_assign), k)

    def test_hall_witness_hot_expert_and_degree_deficit(self) -> None:
        # (a) Hot-expert capacity bottleneck
        caps_a = [1, 1, 4]
        cands_a = [
            [(0, 0.9), (1, 0.8)],
            [(0, 0.85), (1, 0.75)],
            [(0, 0.7), (1, 0.6)],
            [(2, 0.99)],
        ]
        feasible_a, routed_a, demand_a, hw_a = moe.check_capacity_feasibility(3, caps_a, cands_a, 1)
        self.assertFalse(feasible_a)
        self.assertEqual(routed_a, 3)
        self.assertEqual(demand_a, 4)
        self.assertIsNotNone(hw_a)
        self.assertEqual(hw_a.deficit, 1)
        self.assertGreater(hw_a.demand_sum, hw_a.effective_capacity)
        self.assertEqual(set(hw_a.violated_tokens), {0, 1, 2})

        # (b) Candidate-degree deficit (len(candidates[0]) == 1 < demand == 3)
        caps_b = [10, 10, 10]
        cands_b = [
            [(0, 0.9)],
            [(1, 0.8), (2, 0.7)],
        ]
        sol_b = moe.solve_moe_min_cost_flow(3, caps_b, cands_b, [3, 2], verify=True)
        self.assertFalse(sol_b.feasible)
        self.assertEqual(sol_b.routed_slots, 3)
        self.assertEqual(sol_b.dropped_slots, 2)
        self.assertIsNotNone(sol_b.certificate)
        hw_b = sol_b.certificate.hall_witness
        self.assertIsNotNone(hw_b)
        self.assertEqual(hw_b.violated_tokens, (0,))
        self.assertEqual(hw_b.demand_sum, 3)
        self.assertEqual(hw_b.effective_capacity, 1)
        self.assertEqual(hw_b.deficit, 2)

    def test_certificate_tamper_rejection(self) -> None:
        caps = [1, 1]
        cands = [
            [(0, 0.90), (1, 0.85)],
            [(0, 0.80)],
        ]
        sol = moe.solve_moe_min_cost_flow(2, caps, cands, 1, verify=True)
        cert = sol.certificate
        self.assertIsNotNone(cert)

        # 1. Corrupt potential to trigger negative reduced cost
        bad_pi = list(cert.potentials)
        bad_pi[1] -= 10_000_000
        tampered_pi = replace(sol, certificate=replace(cert, potentials=tuple(bad_pi)))
        with self.assertRaises(ValueError):
            moe.verify_flow_certificate(caps, cands, tampered_pi, strict=True)
        ok_flag, reason = moe.verify_flow_certificate(caps, cands, tampered_pi, strict=False)
        self.assertFalse(ok_flag)
        self.assertIn("negative reduced cost", reason)

        # 2. Duplicate expert assignment on one token
        dup_assign = (((0, 0.90), (0, 0.90)), sol.assignments[1])
        tampered_dup = replace(sol, assignments=dup_assign)
        with self.assertRaises(ValueError):
            moe.verify_flow_certificate(caps, cands, tampered_dup, strict=True)

        # 3. Capacity exceeded
        over_assign = (((0, 0.90),), ((0, 0.80),))
        tampered_cap = replace(sol, assignments=over_assign, expert_loads=(2, 0))
        with self.assertRaises(ValueError):
            moe.verify_flow_certificate(caps, cands, tampered_cap, strict=True)

        # 4. Score tampering
        bad_score_assign = (((1, 0.99),), sol.assignments[1])
        tampered_sc = replace(sol, assignments=bad_score_assign)
        with self.assertRaises(ValueError):
            moe.verify_flow_certificate(caps, cands, tampered_sc, strict=True)

        # 5. Missing Hall witness on infeasible solution
        sol_inf = moe.solve_moe_min_cost_flow(2, [1, 0], cands, 1, verify=True)
        self.assertIsNotNone(sol_inf.certificate)
        tampered_hw = replace(sol_inf, certificate=replace(sol_inf.certificate, hall_witness=None))
        with self.assertRaises(ValueError):
            moe.verify_flow_certificate([1, 0], cands, tampered_hw, strict=True)

    def test_adversarial_validation_moe(self) -> None:
        base_caps = [2, 2]
        base_cands = [[(0, 0.5), (1, 0.4)]]
        bad_calls = [
            (True, base_caps, base_cands, 1, 1000),
            (2, [True, 1], base_cands, 1, 1000),
            (2, [-1, 1], base_cands, 1, 1000),
            (2, [1], base_cands, 1, 1000),
            (2, base_caps, base_cands, True, 1000),
            (2, base_caps, base_cands, [1, 1], 1000),
            (2, base_caps, base_cands, 1, True),
            (2, base_caps, base_cands, 1, 0),
            (2, base_caps, [[(0, float("nan"))]], 1, 1000),
            (2, base_caps, [[(0, float("inf"))]], 1, 1000),
            (2, base_caps, [[(0, float("-inf"))]], 1, 1000),
            (2, base_caps, [[(0, 1e305)]], 1, 1_000_000),
            (2, base_caps, [[(0, True)]], 1, 1000),
            (2, base_caps, [[(True, 0.5)]], 1, 1000),
            (2, base_caps, [[(2, 0.5)]], 1, 1000),
            (2, base_caps, [[(-1, 0.5)]], 1, 1000),
            (2, base_caps, [[(0, 0.5), (0, 0.4)]], 1, 1000),
        ]
        for num_e, caps, cands, k, scale in bad_calls:
            with self.assertRaises(ValueError, msg=f"failed to reject {(num_e, caps, cands, k, scale)!r}"):
                moe.solve_moe_min_cost_flow(num_e, caps, cands, k, cost_scale=scale)

        with self.assertRaises(ValueError):
            moe._bellman_ford_potentials(2, [[0], [1]], [1, 0], [1, 1], [-1, -1], 0)

    def test_zipfian_benchmark_beats_greedy_and_verifies_kkt(self) -> None:
        rows = moe.benchmark_greedy_vs_flow()
        self.assertEqual(len(rows), 6)
        pool_rows = [r for r in rows if r.candidate_pool_size > r.top_k]
        self.assertEqual(len(pool_rows), 3)
        for row in rows:
            self.assertTrue(row.certificate_verified)
            self.assertLessEqual(row.flow_dropped_slots, row.greedy_topk_dropped_slots)
            self.assertLessEqual(row.flow_dropped_slots, row.greedy_fallback_dropped_slots)
            self.assertLessEqual(row.flow_dropped_slots, row.greedy_score_dropped_slots)
            self.assertGreaterEqual(row.score_gain_vs_topk, -1e-9)
            self.assertGreaterEqual(row.score_gain_vs_fallback, -1e-9)
            self.assertGreaterEqual(row.score_gain_vs_score_order, -1e-9)
        for row in pool_rows:
            self.assertGreater(row.dropped_reduction_vs_topk, 0)
            self.assertGreater(row.score_gain_vs_fallback, 0.0)


class TestGDNStateEnvelope(unittest.TestCase):
    def test_quantization_primitives_and_split16(self) -> None:
        self.assertEqual(gdn.quantize_fp16(65504.0), 65504.0)
        self.assertTrue(math.isinf(gdn.quantize_fp16(65520.0)))
        self.assertEqual(gdn.quantize_fp16(-65504.0), -65504.0)
        self.assertTrue(math.isinf(gdn.quantize_fp16(-65520.0)))
        self.assertTrue(math.isnan(gdn.quantize_fp16(float("nan"))))
        self.assertTrue(math.isnan(gdn.quantize_bf16(float("nan"))))

        rng = random.Random(11)
        for _ in range(100):
            x = rng.uniform(-1000.0, 1000.0)
            s16 = gdn.quantize_split16(x)
            err = abs(x - s16)
            bound = (2.0**-21) * abs(x) + (2.0**-25)
            self.assertLessEqual(err, bound)

        mat = [[rng.uniform(-5.0, 5.0) for _ in range(8)] for _ in range(8)]
        q_int8 = gdn.quantize_matrix(mat, "int8")
        diff_fro = gdn._mat_diff_fro(mat, q_int8)
        mat_fro = gdn._mat_fro(mat)
        eps_int8 = gdn.PRECISION_SPECS["int8"].matrix_rel_eps(8)
        self.assertLessEqual(diff_fro, eps_int8 * mat_fro)

    def test_fp64_chunk16_two_8x8_equivalence_and_partial_tails(self) -> None:
        for regime in ("normal", "weak", "extreme"):
            for n_steps in (23, 27, 64):
                k_seq, v_seq, betas, log_gs, s0 = gdn.generate_gdn_trajectory(
                    n_steps, 8, decay_regime=regime, beta_scale=0.8, seed=100 + n_steps
                )
                rec = gdn.simulate_gdn_trajectory_drift(
                    k_seq,
                    v_seq,
                    betas,
                    log_gs,
                    s0,
                    mode="chunk16_wy",
                    chunk_size=16,
                    gemm_prec="fp64",
                    trisolve_prec="fp64",
                    state_prec="fp64",
                    compute_prec="fp64",
                )
                self.assertEqual(rec.envelope_violations, 0)
                self.assertFalse(rec.overflow_observed)
                self.assertLess(rec.max_empirical_error, 1e-11)

    def test_step_operator_norm_matches_numerical_spectral_norm(self) -> None:
        rng = random.Random(99)
        cases = [
            (0.0, 0.75, 0.9),
            (-0.4, 1.5, 1.1),
            (-0.1, 2.5, 1.05),
            (0.08, 0.9, 1.0),
        ]
        for log_g, beta, k_norm in cases:
            k_raw = [rng.gauss(0.0, 1.0) for _ in range(8)]
            scale = k_norm / gdn._vec_l2(k_raw)
            k_vec = [x * scale for x in k_raw]
            g_exp = math.exp(log_g)
            a_mat = [
                [g_exp * ((1.0 if i == j else 0.0) - beta * k_vec[i] * k_vec[j]) for j in range(8)]
                for i in range(8)
            ]
            spec_num = _numerical_power_spectral_norm(a_mat, iters=100)
            spec_exact = gdn.step_operator_norm(log_g, beta, k_norm)
            self.assertAlmostEqual(spec_exact, spec_num, places=9)

    def test_envelope_soundness_across_all_precisions_and_decays(self) -> None:
        configs = [
            ("chunk16_wy", "fp32", "fp32", "fp32"),
            ("chunk16_wy", "split16_f32", "fp32", "fp32"),
            ("chunk16_wy", "fp16", "fp32", "fp32"),
            ("chunk16_wy", "fp16", "fp16", "fp32"),
            ("chunk16_wy", "bf16", "fp32", "bf16"),
            ("chunk16_wy", "int8", "fp32", "int8"),
            ("state_compressed", "fp32", "fp32", "fp32"),
            ("state_compressed", "fp32", "fp32", "split16_f32"),
            ("state_compressed", "fp32", "fp32", "fp16"),
            ("state_compressed", "fp32", "fp32", "bf16"),
            ("state_compressed", "fp32", "fp32", "int8"),
        ]
        for regime in ("normal", "weak", "extreme"):
            k_seq, v_seq, betas, log_gs, s0 = gdn.generate_gdn_trajectory(
                48, 8, decay_regime=regime, beta_scale=0.85, seed=303
            )
            k_norms = [gdn._vec_l2(r) for r in k_seq]
            v_norms = [gdn._vec_l2(r) for r in v_seq]
            init_nrm = gdn._mat_fro(s0)
            for mode, gp, tp, sp in configs:
                rec = gdn.simulate_gdn_trajectory_drift(
                    k_seq,
                    v_seq,
                    betas,
                    log_gs,
                    s0,
                    mode=mode,
                    gemm_prec=gp,
                    trisolve_prec=tp,
                    state_prec=sp,
                    compute_prec="fp32",
                )
                self.assertEqual(
                    rec.envelope_violations,
                    0,
                    msg=f"envelope violated for {(regime, mode, gp, tp, sp)}",
                )
                self.assertFalse(rec.overflow_observed)

                oblivious = gdn.compute_gdn_state_envelope(
                    k_norms,
                    v_norms,
                    betas,
                    log_gs,
                    head_dim=8,
                    init_state_norm=init_nrm,
                    mode=mode,
                    gemm_prec=gp,
                    trisolve_prec=tp,
                    state_prec=sp,
                    compute_prec="fp32",
                    key_gram_abs=None,
                )
                oblivious_max_bound = max(
                    c.cumulative_error_bound for c in oblivious.chunk_summaries
                )
                self.assertLessEqual(rec.max_empirical_error, oblivious_max_bound * (1.0 + 1e-11))
                self.assertLessEqual(rec.max_envelope_bound, oblivious_max_bound * (1.0 + 1e-11))

    def test_beat4_physics_reproduction_and_chunk_compression_advantage(self) -> None:
        k_seq, v_seq, betas, log_gs, s0 = gdn.generate_gdn_trajectory(
            48, 8, decay_regime="weak", beta_scale=0.85, seed=55
        )
        r_fp16_tri = gdn.simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode="chunk16_wy",
            gemm_prec="fp16",
            trisolve_prec="fp16",
            state_prec="fp32",
        )
        r_fp32_tri = gdn.simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode="chunk16_wy",
            gemm_prec="fp16",
            trisolve_prec="fp32",
            state_prec="fp32",
        )
        r_split16 = gdn.simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode="chunk16_wy",
            gemm_prec="split16_f32",
            trisolve_prec="fp32",
            state_prec="fp32",
        )
        r_chunk_int8 = gdn.simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode="chunk16_wy",
            gemm_prec="fp32",
            trisolve_prec="fp32",
            state_prec="int8",
        )
        r_step_int8 = gdn.simulate_gdn_trajectory_drift(
            k_seq,
            v_seq,
            betas,
            log_gs,
            s0,
            mode="state_compressed",
            state_prec="int8",
        )

        self.assertGreater(r_fp16_tri.final_empirical_error, r_fp32_tri.final_empirical_error)
        self.assertLess(r_split16.final_empirical_error * 100.0, r_fp32_tri.final_empirical_error)
        self.assertLess(r_chunk_int8.final_empirical_error, r_step_int8.final_empirical_error)
        self.assertLess(r_chunk_int8.envelope.final_abs_bound, r_step_int8.envelope.final_abs_bound)

    def test_fail_closed_precision_regime_gate_all_four_verdicts(self) -> None:
        # 1. Safe FP16 coopmat
        dec_safe = gdn.classify_precision_regime(
            [0.8] * 32,
            [1.0] * 32,
            [0.6] * 32,
            [-0.15] * 32,
            head_dim=16,
            init_state_norm=2.0,
            max_rel_error=0.25,
        )
        self.assertEqual(dec_safe.verdict, "safe_fp16_coopmat")

        # 2. Require split16_f32 when tolerance rejects fp16_coopmat
        env_fp16_ref = dec_safe.candidates["fp16_coopmat"].final_rel_bound
        env_s16_ref = dec_safe.candidates["split16_f32"].final_rel_bound
        mid_tol = 0.5 * (env_fp16_ref + env_s16_ref)
        self.assertLess(env_s16_ref, mid_tol)
        dec_s16 = gdn.classify_precision_regime(
            [0.8] * 32,
            [1.0] * 32,
            [0.6] * 32,
            [-0.15] * 32,
            head_dim=16,
            init_state_norm=2.0,
            max_rel_error=mid_tol,
        )
        self.assertEqual(dec_s16.verdict, "require_split16_f32")

        # 3. Require fp32_state when state norm exceeds FP16 max_finite (65504)
        dec_fp32 = gdn.classify_precision_regime(
            [0.8] * 16,
            [1.0] * 16,
            [0.6] * 16,
            [-0.2] * 16,
            head_dim=16,
            init_state_norm=70000.0,
            max_rel_error=1e-2,
        )
        self.assertEqual(dec_fp32.verdict, "require_fp32_state")
        self.assertTrue(dec_fp32.candidates["fp16_coopmat"].overflow_risk)
        self.assertTrue(dec_fp32.candidates["split16_f32"].overflow_risk)

        # 4a. Unstable fail-closed on expansive Householder step (beta * ||k||^2 = 2.5 -> rho > 1)
        dec_exp_k = gdn.classify_precision_regime(
            [1.0] * 16, [1.0] * 16, [2.5] * 16, [-0.05] * 16, head_dim=128
        )
        self.assertEqual(dec_exp_k.verdict, "unstable_fail_closed")

        # 4b. Unstable fail-closed on positive decay exponent (log_g > 0 -> exp(log_g) > 1)
        dec_pos_g = gdn.classify_precision_regime(
            [0.8] * 16, [1.0] * 16, [0.5] * 16, [0.05] * 16, head_dim=128
        )
        self.assertEqual(dec_pos_g.verdict, "unstable_fail_closed")

        # 4c. Unstable fail-closed when WY amplification exceeds cap
        dec_wy_cap = gdn.classify_precision_regime(
            [0.8] * 16, [1.0] * 16, [0.5] * 16, [-0.01] * 16, head_dim=128, max_wy_amplification=2.0
        )
        self.assertEqual(dec_wy_cap.verdict, "unstable_fail_closed")

    def test_adversarial_validation_gdn(self) -> None:
        bad_step_calls = [
            (float("nan"), 0.5, 1.0),
            (0.0, float("inf"), 1.0),
            (0.0, 0.5, float("-inf")),
            (True, 0.5, 1.0),
            (0.0, True, 1.0),
            (0.0, 0.5, False),
            (0.0, -0.1, 1.0),
            (0.0, 0.5, -0.1),
            (701.0, 0.5, 1.0),
        ]
        for lg, bt, kn in bad_step_calls:
            with self.assertRaises(ValueError):
                gdn.step_operator_norm(lg, bt, kn)

        bad_env_kwargs = [
            {"k_norms": [], "v_norms": [], "betas": [], "log_gs": []},
            {"k_norms": [1.0, 1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1]},
            {"k_norms": [float("nan")], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1]},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "head_dim": True},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "head_dim": 0},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "chunk_size": 0},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "mode": "bad"},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "gemm_prec": "fp8"},
            {
                "k_norms": [1.0, 1.0],
                "v_norms": [1.0, 1.0],
                "betas": [0.5, 0.5],
                "log_gs": [-0.1, -0.1],
                "chunk_size": 2,
                "key_gram_abs": [[[1.0, 0.0], [0.0, -0.1]]],
            },
            {
                "k_norms": [1.0, 1.0],
                "v_norms": [1.0, 1.0],
                "betas": [0.5, 0.5],
                "log_gs": [-0.1, -0.1],
                "chunk_size": 2,
                "key_gram_abs": [[[1.0]]],
            },
        ]
        for kw in bad_env_kwargs:
            with self.assertRaises(ValueError):
                gdn.compute_gdn_state_envelope(**kw)

        with self.assertRaises(ValueError):
            gdn.classify_precision_regime([1.0], [1.0], [0.5], [-0.1], max_rel_error=float("nan"))

    def test_cli_self_test_entry_points(self) -> None:
        buf_moe = io.StringIO()
        with patch("sys.stdout", buf_moe):
            rc_moe = moe.main(["--self-test", "--json"])
        self.assertEqual(rc_moe, 0)
        parsed_moe = json.loads(buf_moe.getvalue())
        self.assertEqual(parsed_moe["self_test"]["self_test"], "PASS")

        buf_gdn = io.StringIO()
        with patch("sys.stdout", buf_gdn):
            rc_gdn = gdn.main(["--self-test", "--json"])
        self.assertEqual(rc_gdn, 0)
        parsed_gdn = json.loads(buf_gdn.getvalue())
        self.assertEqual(parsed_gdn["self_test"]["gate_safe"], "safe_fp16_coopmat")
        self.assertEqual(parsed_gdn["self_test"]["gate_unstable"], "unstable_fail_closed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
