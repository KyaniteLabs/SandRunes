#!/usr/bin/env python3
"""
Unit & regression test suite for tools/sandrune/gdn_chunk_oracle.py.

Verifies:
  1. Exact FP64 equivalence (< 1e-12) for C=8 and C=16 across partial tails,
     KDA in {0, 1}, normal/weak/extreme decays, nonzero s0, correlated keys, beta=0.
  2. Explicit C=16 block triangular decomposition (two <=8x8 forward subs +
     one <=8x8 off-diagonal GEMM) against np.linalg.solve.
  3. Replay & keep semantics (n_rep clamping, K=1 keep vs !keep, K>1 with n_tokens>=1 and 0).
  4. K > 1 snapshot ring semantics across chunk boundaries and n_tokens < K partial fill.
  5. Prefix-difference overflow immunity vs naive reciprocal NaN explosion under extreme decay.
  6. Mixed-precision agx_0x6f_hybrid accuracy & finiteness vs naive_fp16 degradation.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdn_chunk_oracle import (  # noqa: E402
    GDNInputs,
    _solve_triangular_chunk,
    compute_error_metrics,
    gdn_chunked,
    gdn_sequential_ref,
    make_synthetic_inputs,
    quantify_naive_reciprocal_threshold,
)


class TestGDNChunkOracle(unittest.TestCase):
    def test_fp64_exactness_across_lengths_kda_decays(self) -> None:
        lengths = [1, 7, 8, 9, 15, 16, 17, 31, 32, 64]
        for C in (8, 16):
            for kda in (0, 1):
                for decay in ("normal", "weak", "extreme"):
                    for idx, n_tok in enumerate(lengths):
                        inp = make_synthetic_inputs(
                            n_tokens=n_tok,
                            sv=64,
                            kda=kda,
                            decay_regime=decay,
                            seed=500 + C * 37 + kda * 13 + idx,
                            nonzero_s0=(idx % 2 == 1),
                        )
                        ref = gdn_sequential_ref(inp, dtype=np.float64)
                        out = gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")
                        m_attn = compute_error_metrics(out.attn_out, ref.attn_out)
                        m_state = compute_error_metrics(out.state_out, ref.state_out)
                        self.assertTrue(m_attn["all_finite"])
                        self.assertTrue(m_state["all_finite"])
                        self.assertLess(
                            m_attn["max_abs_err"],
                            1e-12,
                            f"attn mismatch C={C} kda={kda} decay={decay} n={n_tok}",
                        )
                        self.assertLess(
                            m_state["max_abs_err"],
                            1e-12,
                            f"state mismatch C={C} kda={kda} decay={decay} n={n_tok}",
                        )

    def test_correlated_keys_and_zero_beta_edge(self) -> None:
        for C in (8, 16):
            for kda in (0, 1):
                inp_corr = make_synthetic_inputs(
                    n_tokens=33, sv=64, kda=kda, decay_regime="weak",
                    seed=777 + kda, nonzero_s0=True, correlated=True,
                )
                ref_c = gdn_sequential_ref(inp_corr, dtype=np.float64)
                out_c = gdn_chunked(inp_corr, chunk_size=C, regime="fp64_chunk")
                self.assertLess(compute_error_metrics(out_c.attn_out, ref_c.attn_out)["max_abs_err"], 1e-12)
                self.assertLess(compute_error_metrics(out_c.state_out, ref_c.state_out)["max_abs_err"], 1e-12)

                # Zero beta edge case must not divide by zero or fail
                inp_zero_b = make_synthetic_inputs(
                    n_tokens=19, sv=32, kda=kda, decay_regime="normal",
                    seed=888 + kda, nonzero_s0=True,
                )
                inp_zero_b.beta[:] = 0.0
                ref_zb = gdn_sequential_ref(inp_zero_b, dtype=np.float64)
                out_zb = gdn_chunked(inp_zero_b, chunk_size=C, regime="fp64_chunk")
                self.assertLess(compute_error_metrics(out_zb.attn_out, ref_zb.attn_out)["max_abs_err"], 1e-12)
                self.assertLess(compute_error_metrics(out_zb.state_out, ref_zb.state_out)["max_abs_err"], 1e-12)

    def test_c16_block_triangular_decomposition(self) -> None:
        rng = np.random.default_rng(1234)
        for L in (1, 5, 8, 9, 12, 16):
            M = np.tril(rng.normal(0.0, 0.3, size=(L, L)), k=-1)
            A = np.eye(L, dtype=np.float64) + M
            rhs = rng.normal(0.0, 1.0, size=(L, 64))
            expected = np.linalg.solve(A, rhs)
            got = _solve_triangular_chunk(A, rhs, chunk_size=16, regime="fp64_chunk")
            self.assertLess(float(np.max(np.abs(got - expected))), 1e-13)

    def test_replay_clamping_and_keep_semantics(self) -> None:
        for C in (8, 16):
            for kda in (0, 1):
                for n_rep, expected_n_r in ((-2, 0), (0, 0), (3, 3), (6, 6), (11, 6)):
                    for keep in (False, True):
                        inp = make_synthetic_inputs(
                            n_tokens=17, sv=48, kda=kda, decay_regime="normal",
                            seed=910 + n_rep + int(keep) * 100,
                            nonzero_s0=True, K=1, n_pend=6, n_rep=n_rep, keep=keep,
                        )
                        ref = gdn_sequential_ref(inp, dtype=np.float64)
                        out = gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")

                        self.assertLess(
                            compute_error_metrics(out.attn_out, ref.attn_out)["max_abs_err"],
                            1e-12,
                        )
                        self.assertLess(
                            compute_error_metrics(out.post_replay_state, ref.post_replay_state)["max_abs_err"],
                            1e-12,
                        )
                        self.assertLess(
                            compute_error_metrics(out.final_state, ref.final_state)["max_abs_err"],
                            1e-12,
                        )
                        self.assertLess(
                            compute_error_metrics(out.state_out, ref.state_out)["max_abs_err"],
                            1e-12,
                        )
                        # Verify keep=True with K=1 keeps post_replay_state as state_out
                        if keep and expected_n_r > 0:
                            self.assertGreater(
                                float(np.max(np.abs(out.final_state - out.post_replay_state))),
                                1e-3,
                            )
                            self.assertLess(
                                float(np.max(np.abs(out.state_out - out.post_replay_state))),
                                1e-12,
                            )
                        elif not keep:
                            self.assertLess(
                                float(np.max(np.abs(out.state_out - out.final_state))),
                                1e-12,
                            )

                # n_tokens == 0 with replay + keep=True and K > 1 preserves slot 0 = post_replay_state
                base = make_synthetic_inputs(
                    n_tokens=0, sv=32, kda=kda, decay_regime="normal",
                    seed=950 + kda, nonzero_s0=True, K=4, n_pend=5, n_rep=4, keep=True,
                )
                ref0 = gdn_sequential_ref(base, dtype=np.float64)
                out0 = gdn_chunked(base, chunk_size=C, regime="fp64_chunk")
                self.assertEqual(out0.attn_out.shape, (0, 32))
                self.assertTrue(np.array_equal(out0.written_slots, np.array([True, False, False, False])))
                self.assertTrue(np.array_equal(ref0.written_slots, np.array([True, False, False, False])))
                self.assertLess(
                    compute_error_metrics(out0.snapshots[0], ref0.snapshots[0])["max_abs_err"],
                    1e-12,
                )

    def test_snapshot_ring_across_chunk_boundaries_and_partial_fill(self) -> None:
        # Case 1: n_tokens=21, K=5 crosses C=16 (16+5) and C=8 (8+8+5) chunk boundaries
        for C in (8, 16):
            for kda in (0, 1):
                inp = make_synthetic_inputs(
                    n_tokens=21, sv=48, kda=kda, decay_regime="normal",
                    seed=1200 + C + kda, nonzero_s0=True, K=5, n_pend=4, n_rep=3, keep=True,
                )
                ref = gdn_sequential_ref(inp, dtype=np.float64)
                out = gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")
                self.assertTrue(np.all(out.written_slots))
                self.assertTrue(np.all(ref.written_slots))
                m_snaps = compute_error_metrics(out.snapshots, ref.snapshots)
                self.assertLess(m_snaps["max_abs_err"], 1e-12)
                # When n_tokens >= 1, slot 0 is final_state (overwriting keep post_replay_state)
                self.assertLess(float(np.max(np.abs(out.snapshots[0] - out.final_state))), 1e-12)

        # Case 2: n_tokens=3 < K=6 -> only slots 0..2 written; slots 3..5 preserve caller data
        rng = np.random.default_rng(321)
        caller_snaps = rng.normal(0.0, 1.0, size=(6, 32, 32))
        inp_part = make_synthetic_inputs(
            n_tokens=3, sv=32, kda=1, decay_regime="weak", seed=1300, nonzero_s0=True, K=6,
        )
        inp_part = GDNInputs(
            q=inp_part.q, k=inp_part.k, v=inp_part.v, g=inp_part.g, beta=inp_part.beta,
            s0=inp_part.s0, scale=inp_part.scale, kda=inp_part.kda, K=6,
            initial_snapshots=caller_snaps,
        )
        ref_p = gdn_sequential_ref(inp_part, dtype=np.float64)
        out_p = gdn_chunked(inp_part, chunk_size=16, regime="fp64_chunk")
        expected_mask = np.array([True, True, True, False, False, False])
        self.assertTrue(np.array_equal(out_p.written_slots, expected_mask))
        self.assertTrue(np.array_equal(ref_p.written_slots, expected_mask))
        self.assertLess(compute_error_metrics(out_p.snapshots[:3], ref_p.snapshots[:3])["max_abs_err"], 1e-12)
        self.assertTrue(np.array_equal(out_p.snapshots[3:], caller_snaps[3:]))

    def test_empty_pending_replay_keep_preserves_initial_state(self) -> None:
        rng = np.random.default_rng(777)
        n_tokens = 16
        sv = 32
        s0 = rng.normal(0.0, 0.25, size=(sv, sv)).astype(np.float64)
        for kda in (0, 1):
            base = make_synthetic_inputs(
                n_tokens=n_tokens,
                sv=sv,
                kda=kda,
                decay_regime="weak",
                seed=7000 + kda,
                nonzero_s0=True,
                K=1,
            )
            pg_empty = np.empty((0,) if kda == 0 else (0, sv), dtype=np.float64)
            inp = GDNInputs(
                q=base.q,
                k=base.k,
                v=base.v,
                g=base.g,
                beta=base.beta,
                s0=s0,
                scale=base.scale,
                kda=kda,
                pk=np.empty((0, sv), dtype=np.float64),
                pv=np.empty((0, sv), dtype=np.float64),
                pg=pg_empty,
                p_beta=np.empty((0,), dtype=np.float64),
                n_pend=0,
                n_rep=0,
                keep=True,
                K=1,
            )
            ref = gdn_sequential_ref(inp, dtype=np.float64)
            self.assertTrue(np.array_equal(ref.post_replay_state, s0))
            self.assertTrue(np.array_equal(ref.state_out, s0))
            self.assertTrue(np.array_equal(ref.snapshots[0], s0))
            self.assertFalse(np.array_equal(ref.final_state, s0))

            for C in (8, 16):
                out64 = gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")
                out32 = gdn_chunked(inp, chunk_size=C, regime="fp32_chunk")
                self.assertTrue(np.array_equal(out64.post_replay_state, s0))
                self.assertTrue(np.array_equal(out64.state_out, s0))
                self.assertTrue(np.array_equal(out64.snapshots[0], s0))
                self.assertEqual(compute_error_metrics(out32.state_out, s0.astype(np.float32))["max_abs_err"], 0.0)
                self.assertLess(compute_error_metrics(out64.attn_out, ref.attn_out)["max_abs_err"], 1e-12)
                self.assertLess(compute_error_metrics(out32.attn_out, ref.attn_out)["max_abs_err"], 1e-5)

    def test_prefix_difference_vs_naive_reciprocal_extreme_decay(self) -> None:
        for C in (8, 16):
            for kda in (0, 1):
                inp = make_synthetic_inputs(
                    n_tokens=32, sv=64, kda=kda, decay_regime="extreme",
                    seed=2200 + C + kda, nonzero_s0=True,
                )
                ref = gdn_sequential_ref(inp, dtype=np.float64)
                out_safe = gdn_chunked(inp, chunk_size=C, regime="fp32_chunk")
                out_nr = gdn_chunked(inp, chunk_size=C, regime="naive_reciprocal")

                m_safe = compute_error_metrics(out_safe.attn_out, ref.attn_out)
                m_nr = compute_error_metrics(out_nr.attn_out, ref.attn_out)
                self.assertTrue(m_safe["all_finite"])
                self.assertLess(m_safe["max_abs_err"], 1e-5)
                self.assertFalse(m_nr["all_finite"])
                self.assertGreater(m_nr["nan_count"] + m_nr["inf_count"], 0)

        thresh = quantify_naive_reciprocal_threshold(sv=64)
        self.assertLess(thresh["fp32_exp_neg_G_overflow_threshold"], -88.0)
        self.assertFalse(thresh["chunk_results"]["C=16"]["attn_all_finite"])

    def test_agx_hybrid_vs_naive_fp16_separation(self) -> None:
        inp = make_synthetic_inputs(
            n_tokens=256, sv=128, kda=1, decay_regime="weak",
            seed=4101, nonzero_s0=True, v_range=(-0.3, 5.0),
        )
        ref = gdn_sequential_ref(inp, dtype=np.float64)
        out_agx = gdn_chunked(inp, chunk_size=16, regime="agx_0x6f_hybrid")
        out_fp16 = gdn_chunked(inp, chunk_size=16, regime="naive_fp16")

        m_agx_a = compute_error_metrics(out_agx.attn_out, ref.attn_out)
        m_agx_s = compute_error_metrics(out_agx.state_out, ref.state_out)
        m_fp16_s = compute_error_metrics(out_fp16.state_out, ref.state_out)

        self.assertTrue(m_agx_a["all_finite"])
        self.assertTrue(m_agx_s["all_finite"])
        self.assertLess(m_agx_a["max_abs_err"], 1e-3)
        self.assertLess(m_agx_s["max_abs_err"], 5e-3)
        # naive_fp16 suffers state precision collapse (> 5e-3)
        self.assertGreater(m_fp16_s["max_abs_err"], 5e-3)

    def test_strict_json_error_metrics(self) -> None:
        got = np.array([1.0, np.nan, np.inf], dtype=np.float64)
        ref = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        m = compute_error_metrics(got, ref)
        self.assertFalse(m["all_finite"])
        self.assertEqual(m["nan_count"], 1)
        self.assertEqual(m["inf_count"], 1)
        serialized = json.dumps(m, allow_nan=False)
        self.assertIn('"all_finite": false', serialized)


if __name__ == "__main__":
    unittest.main()
