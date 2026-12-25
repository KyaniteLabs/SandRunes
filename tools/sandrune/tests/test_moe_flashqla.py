#!/usr/bin/env python3
"""Unit, adversarial, and physics tests for moe_capacity_flow.py and gdn_state_envelope.py."""

from __future__ import annotations

from dataclasses import replace
import io
import json
import math
import random
import unittest
from unittest.mock import patch

try:
    from . import _test_support as _ts  # noqa: F401
except ImportError:
    import _test_support as _ts  # noqa: F401

from tools.sandrune.lab import gdn_state_envelope as gdn  # noqa: E402
import moe_capacity_flow as moe  # noqa: E402


def _power_spec_norm(mat: list[list[float]], iters: int = 100) -> float:
    n = len(mat)
    mtm = [[sum(mat[k][i] * mat[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    vec, lam = [1.0 / math.sqrt(float(n))] * n, 0.0
    for _ in range(iters):
        nxt = [sum(mtm[i][j] * vec[j] for j in range(n)) for i in range(n)]
        nrm = math.sqrt(sum(x * x for x in nxt))
        if nrm == 0.0:
            return 0.0
        vec, lam = [x / nrm for x in nxt], nrm
    return math.sqrt(max(0.0, lam))


class TestMoECapacityFlow(unittest.TestCase):
    def test_augmenting_path_beats_greedy_and_edge_cases(self) -> None:
        caps, cands = [1, 1], [[(0, 0.90), (1, 0.85)], [(0, 0.80)]]
        sol = moe.solve_moe_min_cost_flow(2, caps, cands, 1, verify=True)
        self.assertEqual((sol.feasible, sol.routed_slots, sol.dropped_slots), (True, 2, 0))
        self.assertAlmostEqual(sol.total_score, 1.65, places=9)
        for g in (moe.greedy_top_k_drop, moe.greedy_fallback_token_order, moe.greedy_score_order):
            self.assertEqual(g(2, caps, cands, 1).dropped_slots, 1)
        cw = [[(0, 0.90), (1, 0.80)], [(0, 0.85), (1, 0.05)]]
        sw = moe.solve_moe_min_cost_flow(2, caps, cw, 1, verify=True)
        self.assertTrue(sw.feasible and sw.total_score > moe.greedy_score_order(2, caps, cw, 1).total_score + 0.6)
        self.assertAlmostEqual(sw.total_score, 1.65, places=9)
        self.assertAlmostEqual(moe.greedy_score_order(2, caps, cw, 1).total_score, 0.95, places=9)
        self.assertAlmostEqual(moe.greedy_fallback_token_order(2, caps, cw, 1).total_score, 0.95, places=9)

        self.assertEqual(moe.solve_moe_min_cost_flow(4, [2, 2, 2, 2], [], 2, verify=True).routed_slots, 0)
        self.assertEqual(moe.solve_moe_min_cost_flow(2, [1, 1], [[(0, 1.0)], [(1, -3.5)]], 0, verify=True).routed_slots, 0)
        sz = moe.solve_moe_min_cost_flow(0, [], [[]], 1, verify=True)
        self.assertTrue((not sz.feasible) and sz.dropped_slots == 1 and sz.certificate.hall_witness.deficit == 1)
        sm = moe.solve_moe_min_cost_flow(4, [0, 2, 2, 1], [[(0, -0.1), (1, -2.5), (2, -2.5), (3, -5.0)], [(1, -1.0), (2, -1.0)], [(1, -0.5), (2, -3.0), (3, -0.6)]], [2, 1, 2], verify=True)
        self.assertTrue(sm.feasible and sm.certificate.verified and sm.expert_loads[0] == 0)
        for i, row in enumerate(sm.assignments):
            self.assertEqual((len(row), len({e for e, _ in row})), ([2, 1, 2][i], len(row)))

    def test_randomized_kkt_hall_tamper_and_benchmark(self) -> None:
        rng = random.Random(2026)
        for k in (2, 4, 8):
            caps = [rng.randint(1, 10) for _ in range(16)]
            cands = [[(eid, round(rng.uniform(-4.0, 4.0), 4)) for eid in rng.sample(range(16), rng.randint(k, 16))] for _ in range(24)]
            sol = moe.solve_moe_min_cost_flow(16, caps, cands, k, verify=True)
            self.assertTrue(sol.certificate.verified and sol.certificate.min_residual_reduced_cost >= 0)
            self.assertTrue(all(ld <= cp for ld, cp in zip(sol.expert_loads, caps)))
            self.assertTrue(all(len({e for e, _ in r}) == len(r) <= k for r in sol.assignments))

        fa, ra, da, hwa = moe.check_capacity_feasibility(3, [1, 1, 4], [[(0, 0.9), (1, 0.8)], [(0, 0.85), (1, 0.75)], [(0, 0.7), (1, 0.6)], [(2, 0.99)]], 1)
        self.assertTrue((not fa) and (ra, da, hwa.deficit, set(hwa.violated_tokens)) == (3, 4, 1, {0, 1, 2}) and hwa.demand_sum > hwa.effective_capacity)
        sb = moe.solve_moe_min_cost_flow(3, [10, 10, 10], [[(0, 0.9)], [(1, 0.8), (2, 0.7)]], [3, 2], verify=True)
        hwb = sb.certificate.hall_witness
        self.assertEqual((sb.feasible, sb.routed_slots, sb.dropped_slots, hwb.violated_tokens, hwb.demand_sum, hwb.effective_capacity, hwb.deficit), (False, 3, 2, (0,), 3, 1, 2))

        caps, cands = [1, 1], [[(0, 0.90), (1, 0.85)], [(0, 0.80)]]
        sol = moe.solve_moe_min_cost_flow(2, caps, cands, 1, verify=True)
        bad_pi = list(sol.certificate.potentials)
        bad_pi[1] -= 10_000_000
        tp = replace(sol, certificate=replace(sol.certificate, potentials=tuple(bad_pi)))
        ok_f, reason = moe.verify_flow_certificate(caps, cands, tp, strict=False)
        self.assertTrue((not ok_f) and "negative reduced cost" in reason)
        sol_inf = moe.solve_moe_min_cost_flow(2, [1, 0], cands, 1, verify=True)
        for c_arg, t_sol in (
            (caps, tp), (caps, replace(sol, assignments=(((0, 0.90), (0, 0.90)), sol.assignments[1]))),
            (caps, replace(sol, assignments=(((0, 0.90),), ((0, 0.80),)), expert_loads=(2, 0))),
            (caps, replace(sol, assignments=(((1, 0.99),), sol.assignments[1]))),
            ([1, 0], replace(sol_inf, certificate=replace(sol_inf.certificate, hall_witness=None))),
        ):
            with self.assertRaises(ValueError):
                moe.verify_flow_certificate(c_arg, cands, t_sol, strict=True)

        rows = moe.benchmark_greedy_vs_flow()
        pools = [r for r in rows if r.candidate_pool_size > r.top_k]
        self.assertEqual((len(rows), len(pools)), (6, 3))
        for r in rows:
            self.assertTrue(r.certificate_verified and r.flow_dropped_slots <= min(r.greedy_topk_dropped_slots, r.greedy_fallback_dropped_slots, r.greedy_score_dropped_slots))
            self.assertTrue(min(r.score_gain_vs_topk, r.score_gain_vs_fallback, r.score_gain_vs_score_order) >= -1e-9)
        self.assertTrue(all(r.dropped_reduction_vs_topk > 0 and r.score_gain_vs_fallback > 0.0 for r in pools))

    def test_adversarial_validation_moe(self) -> None:
        bc, bca = [2, 2], [[(0, 0.5), (1, 0.4)]]
        for args in (
            (True, bc, bca, 1, 1000), (2, [True, 1], bca, 1, 1000), (2, [-1, 1], bca, 1, 1000),
            (2, [1], bca, 1, 1000), (2, bc, bca, True, 1000), (2, bc, bca, [1, 1], 1000),
            (2, bc, bca, 1, True), (2, bc, bca, 1, 0), (2, bc, [[(0, float("nan"))]], 1, 1000),
            (2, bc, [[(0, float("inf"))]], 1, 1000), (2, bc, [[(0, float("-inf"))]], 1, 1000),
            (2, bc, [[(0, 1e305)]], 1, 1_000_000), (2, bc, [[(0, True)]], 1, 1000),
            (2, bc, [[(True, 0.5)]], 1, 1000), (2, bc, [[(2, 0.5)]], 1, 1000),
            (2, bc, [[(-1, 0.5)]], 1, 1000), (2, bc, [[(0, 0.5), (0, 0.4)]], 1, 1000),
        ):
            with self.assertRaises(ValueError):
                moe.solve_moe_min_cost_flow(args[0], args[1], args[2], args[3], cost_scale=args[4])
        with self.assertRaises(ValueError):
            moe._bellman_ford_potentials(2, [[0], [1]], [1, 0], [1, 1], [-1, -1], 0)


class TestGDNStateEnvelope(unittest.TestCase):
    def test_quant_primitives_and_spectral_norm(self) -> None:
        self.assertTrue((gdn.quantize_fp16(65504.0), gdn.quantize_fp16(-65504.0)) == (65504.0, -65504.0) and math.isinf(gdn.quantize_fp16(65520.0)) and math.isinf(gdn.quantize_fp16(-65520.0)) and math.isnan(gdn.quantize_fp16(float("nan"))) and math.isnan(gdn.quantize_bf16(float("nan"))))
        rng = random.Random(11)
        for _ in range(100):
            x = rng.uniform(-1000.0, 1000.0)
            self.assertLessEqual(abs(x - gdn.quantize_split16(x)), (2.0 ** -21) * abs(x) + (2.0 ** -25))
        mat = [[rng.uniform(-5.0, 5.0) for _ in range(8)] for _ in range(8)]
        self.assertLessEqual(gdn._mat_diff_fro(mat, gdn.quantize_matrix(mat, "int8")), gdn.PRECISION_SPECS["int8"].matrix_rel_eps(8) * gdn._mat_fro(mat))
        rng2 = random.Random(99)
        for lg, bt, kn in ((0.0, 0.75, 0.9), (-0.4, 1.5, 1.1), (-0.1, 2.5, 1.05), (0.08, 0.9, 1.0)):
            kr = [rng2.gauss(0.0, 1.0) for _ in range(8)]
            kv = [x * (kn / gdn._vec_l2(kr)) for x in kr]
            ge = math.exp(lg)
            amat = [[ge * ((1.0 if i == j else 0.0) - bt * kv[i] * kv[j]) for j in range(8)] for i in range(8)]
            self.assertAlmostEqual(gdn.step_operator_norm(lg, bt, kn), _power_spec_norm(amat), places=9)

    def test_fp64_envelope_soundness_and_physics(self) -> None:
        for reg in ("normal", "weak", "extreme"):
            for ns in (23, 27, 64):
                traj = gdn.generate_gdn_trajectory(ns, 8, decay_regime=reg, beta_scale=0.8, seed=100 + ns)
                rec = gdn.simulate_gdn_trajectory_drift(*traj, mode="chunk16_wy", chunk_size=16, gemm_prec="fp64", trisolve_prec="fp64", state_prec="fp64", compute_prec="fp64")
                self.assertTrue(rec.envelope_violations == 0 and not rec.overflow_observed and rec.max_empirical_error < 1e-11)
        cfgs = [
            ("chunk16_wy", "fp32", "fp32", "fp32"), ("chunk16_wy", "split16_f32", "fp32", "fp32"),
            ("chunk16_wy", "fp16", "fp32", "fp32"), ("chunk16_wy", "fp16", "fp16", "fp32"),
            ("chunk16_wy", "bf16", "fp32", "bf16"), ("chunk16_wy", "int8", "fp32", "int8"),
            ("state_compressed", "fp32", "fp32", "fp32"), ("state_compressed", "fp32", "fp32", "split16_f32"),
            ("state_compressed", "fp32", "fp32", "fp16"), ("state_compressed", "fp32", "fp32", "bf16"),
            ("state_compressed", "fp32", "fp32", "int8"),
        ]
        for reg in ("normal", "weak", "extreme"):
            ks, vs, bs, lgs, s0 = gdn.generate_gdn_trajectory(48, 8, decay_regime=reg, beta_scale=0.85, seed=303)
            kns, vns, inrm = [gdn._vec_l2(r) for r in ks], [gdn._vec_l2(r) for r in vs], gdn._mat_fro(s0)
            for mode, gp, tp, sp in cfgs:
                rec = gdn.simulate_gdn_trajectory_drift(ks, vs, bs, lgs, s0, mode=mode, gemm_prec=gp, trisolve_prec=tp, state_prec=sp, compute_prec="fp32")
                self.assertTrue(rec.envelope_violations == 0 and not rec.overflow_observed, (reg, mode, gp, tp, sp))
                ob = max(c.cumulative_error_bound for c in gdn.compute_gdn_state_envelope(kns, vns, bs, lgs, head_dim=8, init_state_norm=inrm, mode=mode, gemm_prec=gp, trisolve_prec=tp, state_prec=sp, compute_prec="fp32", key_gram_abs=None).chunk_summaries)
                self.assertTrue(rec.max_empirical_error <= ob * (1.0 + 1e-11) and rec.max_envelope_bound <= ob * (1.0 + 1e-11))
        traj = gdn.generate_gdn_trajectory(48, 8, decay_regime="weak", beta_scale=0.85, seed=55)
        rf16 = gdn.simulate_gdn_trajectory_drift(*traj, mode="chunk16_wy", gemm_prec="fp16", trisolve_prec="fp16", state_prec="fp32")
        rf32 = gdn.simulate_gdn_trajectory_drift(*traj, mode="chunk16_wy", gemm_prec="fp16", trisolve_prec="fp32", state_prec="fp32")
        rs16 = gdn.simulate_gdn_trajectory_drift(*traj, mode="chunk16_wy", gemm_prec="split16_f32", trisolve_prec="fp32", state_prec="fp32")
        rci8 = gdn.simulate_gdn_trajectory_drift(*traj, mode="chunk16_wy", gemm_prec="fp32", trisolve_prec="fp32", state_prec="int8")
        rsi8 = gdn.simulate_gdn_trajectory_drift(*traj, mode="state_compressed", state_prec="int8")
        self.assertTrue(rf16.final_empirical_error > rf32.final_empirical_error and rs16.final_empirical_error * 100.0 < rf32.final_empirical_error and rci8.final_empirical_error < rsi8.final_empirical_error and rci8.envelope.final_abs_bound < rsi8.envelope.final_abs_bound)

    def test_gate_verdicts_validation_and_cli_self_tests(self) -> None:
        safe = gdn.classify_precision_regime([0.8] * 32, [1.0] * 32, [0.6] * 32, [-0.15] * 32, head_dim=16, init_state_norm=2.0, max_rel_error=0.25)
        mid = 0.5 * (safe.candidates["fp16_coopmat"].final_rel_bound + safe.candidates["split16_f32"].final_rel_bound)
        s16 = gdn.classify_precision_regime([0.8] * 32, [1.0] * 32, [0.6] * 32, [-0.15] * 32, head_dim=16, init_state_norm=2.0, max_rel_error=mid)
        fp32 = gdn.classify_precision_regime([0.8] * 16, [1.0] * 16, [0.6] * 16, [-0.2] * 16, head_dim=16, init_state_norm=70000.0, max_rel_error=1e-2)
        self.assertEqual((safe.verdict, s16.verdict, fp32.verdict), ("safe_fp16_coopmat", "require_split16_f32", "require_fp32_state"))
        self.assertTrue(safe.candidates["split16_f32"].final_rel_bound < mid and fp32.candidates["fp16_coopmat"].overflow_risk and fp32.candidates["split16_f32"].overflow_risk)
        for args, kw in (
            (([1.0] * 16, [1.0] * 16, [2.5] * 16, [-0.05] * 16), {}),
            (([0.8] * 16, [1.0] * 16, [0.5] * 16, [0.05] * 16), {}),
            (([0.8] * 16, [1.0] * 16, [0.5] * 16, [-0.01] * 16), {"max_wy_amplification": 2.0}),
        ):
            self.assertEqual(gdn.classify_precision_regime(*args, head_dim=128, **kw).verdict, "unstable_fail_closed")
        for a in ((float("nan"), 0.5, 1.0), (0.0, float("inf"), 1.0), (0.0, 0.5, float("-inf")), (True, 0.5, 1.0), (0.0, True, 1.0), (0.0, 0.5, False), (0.0, -0.1, 1.0), (0.0, 0.5, -0.1), (701.0, 0.5, 1.0)):
            with self.assertRaises(ValueError):
                gdn.step_operator_norm(*a)
        for kw in (
            {"k_norms": [], "v_norms": [], "betas": [], "log_gs": []}, {"k_norms": [1.0, 1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1]},
            {"k_norms": [float("nan")], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1]}, {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "head_dim": True},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "head_dim": 0}, {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "chunk_size": 0},
            {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "mode": "bad"}, {"k_norms": [1.0], "v_norms": [1.0], "betas": [0.5], "log_gs": [-0.1], "gemm_prec": "fp8"},
            {"k_norms": [1.0, 1.0], "v_norms": [1.0, 1.0], "betas": [0.5, 0.5], "log_gs": [-0.1, -0.1], "chunk_size": 2, "key_gram_abs": [[[1.0, 0.0], [0.0, -0.1]]]},
            {"k_norms": [1.0, 1.0], "v_norms": [1.0, 1.0], "betas": [0.5, 0.5], "log_gs": [-0.1, -0.1], "chunk_size": 2, "key_gram_abs": [[[1.0]]]},
        ):
            with self.assertRaises(ValueError):
                gdn.compute_gdn_state_envelope(**kw)
        with self.assertRaises(ValueError):
            gdn.classify_precision_regime([1.0], [1.0], [0.5], [-0.1], max_rel_error=float("nan"))
        bm, bg = io.StringIO(), io.StringIO()
        with patch("sys.stdout", bm):
            self.assertEqual(moe.main(["--self-test", "--json"]), 0)
        with patch("sys.stdout", bg):
            self.assertEqual(gdn.main(["--self-test", "--json"]), 0)
        self.assertEqual(json.loads(bm.getvalue())["self_test"]["self_test"], "PASS")
        self.assertEqual((json.loads(bg.getvalue())["self_test"]["gate_safe"], json.loads(bg.getvalue())["self_test"]["gate_unstable"]), ("safe_fp16_coopmat", "unstable_fail_closed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
