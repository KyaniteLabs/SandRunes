#!/usr/bin/env python3
"""Unit & regression test suite for tools/sandrune/gdn_chunk_oracle.py."""

from __future__ import annotations

import json
import unittest

try:
    import numpy as np
    from gdn_chunk_oracle import (  # noqa: E402
        GDNInputs,
        _solve_triangular_chunk,
        compute_error_metrics,
        gdn_chunked,
        gdn_sequential_ref,
        make_synthetic_inputs,
        quantify_naive_reciprocal_threshold,
    )
except ImportError:
    np = None  # type: ignore[assignment]


@unittest.skipIf(np is None, "numpy is required for gdn_chunk_oracle tests")
class TestGDNChunkOracle(unittest.TestCase):
    def _assert_close(self, got, ref, tol=1e-12, msg=""):
        m = compute_error_metrics(got, ref)
        self.assertTrue(m["all_finite"] and m["max_abs_err"] < tol, msg or str(m))

    def test_fp64_exactness_correlated_zero_beta_and_c16_tri(self) -> None:
        lengths = (1, 7, 8, 9, 15, 16, 17, 31, 32, 64)
        for C in (8, 16):
            for kda in (0, 1):
                for decay in ("normal", "weak", "extreme"):
                    for idx, n_tok in enumerate(lengths):
                        inp = make_synthetic_inputs(n_tokens=n_tok, sv=64, kda=kda, decay_regime=decay, seed=500 + C * 37 + kda * 13 + idx, nonzero_s0=(idx % 2 == 1))
                        ref, out = gdn_sequential_ref(inp, dtype=np.float64), gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")
                        self._assert_close(out.attn_out, ref.attn_out, msg=f"attn C={C} kda={kda} decay={decay} n={n_tok}")
                        self._assert_close(out.state_out, ref.state_out, msg=f"state C={C} kda={kda} decay={decay} n={n_tok}")
                inp_c = make_synthetic_inputs(n_tokens=33, sv=64, kda=kda, decay_regime="weak", seed=777 + kda, nonzero_s0=True, correlated=True)
                rc, oc = gdn_sequential_ref(inp_c, dtype=np.float64), gdn_chunked(inp_c, chunk_size=C, regime="fp64_chunk")
                self._assert_close(oc.attn_out, rc.attn_out)
                self._assert_close(oc.state_out, rc.state_out)
                inp_z = make_synthetic_inputs(n_tokens=19, sv=32, kda=kda, decay_regime="normal", seed=888 + kda, nonzero_s0=True)
                inp_z.beta[:] = 0.0
                rz, oz = gdn_sequential_ref(inp_z, dtype=np.float64), gdn_chunked(inp_z, chunk_size=C, regime="fp64_chunk")
                self._assert_close(oz.attn_out, rz.attn_out)
                self._assert_close(oz.state_out, rz.state_out)

        rng = np.random.default_rng(1234)
        for L in (1, 5, 8, 9, 12, 16):
            A = np.eye(L, dtype=np.float64) + np.tril(rng.normal(0.0, 0.3, size=(L, L)), k=-1)
            rhs = rng.normal(0.0, 1.0, size=(L, 64))
            self.assertLess(float(np.max(np.abs(_solve_triangular_chunk(A, rhs, chunk_size=16, regime="fp64_chunk") - np.linalg.solve(A, rhs)))), 1e-13)

    def test_replay_keep_and_snapshot_ring(self) -> None:
        for C in (8, 16):
            for kda in (0, 1):
                for n_rep, exp_nr in ((-2, 0), (0, 0), (3, 3), (6, 6), (11, 6)):
                    for keep in (False, True):
                        inp = make_synthetic_inputs(n_tokens=17, sv=48, kda=kda, decay_regime="normal", seed=910 + n_rep + int(keep) * 100, nonzero_s0=True, K=1, n_pend=6, n_rep=n_rep, keep=keep)
                        ref, out = gdn_sequential_ref(inp, dtype=np.float64), gdn_chunked(inp, chunk_size=C, regime="fp64_chunk")
                        for attr in ("attn_out", "post_replay_state", "final_state", "state_out"):
                            self._assert_close(getattr(out, attr), getattr(ref, attr))
                        if keep and exp_nr > 0:
                            self.assertGreater(float(np.max(np.abs(out.final_state - out.post_replay_state))), 1e-3)
                            self.assertLess(float(np.max(np.abs(out.state_out - out.post_replay_state))), 1e-12)
                        elif not keep:
                            self.assertLess(float(np.max(np.abs(out.state_out - out.final_state))), 1e-12)

                b0 = make_synthetic_inputs(n_tokens=0, sv=32, kda=kda, decay_regime="normal", seed=950 + kda, nonzero_s0=True, K=4, n_pend=5, n_rep=4, keep=True)
                r0, o0 = gdn_sequential_ref(b0, dtype=np.float64), gdn_chunked(b0, chunk_size=C, regime="fp64_chunk")
                mask0 = np.array([True, False, False, False])
                self.assertTrue(o0.attn_out.shape == (0, 32) and np.array_equal(o0.written_slots, mask0) and np.array_equal(r0.written_slots, mask0))
                self._assert_close(o0.snapshots[0], r0.snapshots[0])

                inp_r = make_synthetic_inputs(n_tokens=21, sv=48, kda=kda, decay_regime="normal", seed=1200 + C + kda, nonzero_s0=True, K=5, n_pend=4, n_rep=3, keep=True)
                rr, or_ = gdn_sequential_ref(inp_r, dtype=np.float64), gdn_chunked(inp_r, chunk_size=C, regime="fp64_chunk")
                self.assertTrue(np.all(or_.written_slots) and np.all(rr.written_slots))
                self._assert_close(or_.snapshots, rr.snapshots)
                self.assertLess(float(np.max(np.abs(or_.snapshots[0] - or_.final_state))), 1e-12)

        rng = np.random.default_rng(321)
        snaps = rng.normal(0.0, 1.0, size=(6, 32, 32))
        bp = make_synthetic_inputs(n_tokens=3, sv=32, kda=1, decay_regime="weak", seed=1300, nonzero_s0=True, K=6)
        inp_p = GDNInputs(q=bp.q, k=bp.k, v=bp.v, g=bp.g, beta=bp.beta, s0=bp.s0, scale=bp.scale, kda=bp.kda, K=6, initial_snapshots=snaps)
        rp, op = gdn_sequential_ref(inp_p, dtype=np.float64), gdn_chunked(inp_p, chunk_size=16, regime="fp64_chunk")
        exp_m = np.array([True, True, True, False, False, False])
        self.assertTrue(np.array_equal(op.written_slots, exp_m) and np.array_equal(rp.written_slots, exp_m) and np.array_equal(op.snapshots[3:], snaps[3:]))
        self._assert_close(op.snapshots[:3], rp.snapshots[:3])

    def test_empty_pending_extreme_decay_hybrid_and_json_metrics(self) -> None:
        s0 = np.random.default_rng(777).normal(0.0, 0.25, size=(32, 32)).astype(np.float64)
        for kda in (0, 1):
            base = make_synthetic_inputs(n_tokens=16, sv=32, kda=kda, decay_regime="weak", seed=7000 + kda, nonzero_s0=True, K=1)
            inp = GDNInputs(q=base.q, k=base.k, v=base.v, g=base.g, beta=base.beta, s0=s0, scale=base.scale, kda=kda,
                            pk=np.empty((0, 32)), pv=np.empty((0, 32)), pg=np.empty((0,) if kda == 0 else (0, 32)),
                            p_beta=np.empty((0,)), n_pend=0, n_rep=0, keep=True, K=1)
            ref = gdn_sequential_ref(inp, dtype=np.float64)
            self.assertTrue(np.array_equal(ref.post_replay_state, s0) and np.array_equal(ref.state_out, s0) and np.array_equal(ref.snapshots[0], s0) and not np.array_equal(ref.final_state, s0))
            for C in (8, 16):
                o64, o32 = gdn_chunked(inp, chunk_size=C, regime="fp64_chunk"), gdn_chunked(inp, chunk_size=C, regime="fp32_chunk")
                self.assertTrue(np.array_equal(o64.post_replay_state, s0) and np.array_equal(o64.state_out, s0) and np.array_equal(o64.snapshots[0], s0))
                self.assertEqual(compute_error_metrics(o32.state_out, s0.astype(np.float32))["max_abs_err"], 0.0)
                self._assert_close(o64.attn_out, ref.attn_out, 1e-12)
                self._assert_close(o32.attn_out, ref.attn_out, 1e-5)

        for C in (8, 16):
            for kda in (0, 1):
                inp = make_synthetic_inputs(n_tokens=32, sv=64, kda=kda, decay_regime="extreme", seed=2200 + C + kda, nonzero_s0=True)
                ref = gdn_sequential_ref(inp, dtype=np.float64)
                self._assert_close(gdn_chunked(inp, chunk_size=C, regime="fp32_chunk").attn_out, ref.attn_out, 1e-5)
                mnr = compute_error_metrics(gdn_chunked(inp, chunk_size=C, regime="naive_reciprocal").attn_out, ref.attn_out)
                self.assertTrue(not mnr["all_finite"] and (mnr["nan_count"] + mnr["inf_count"]) > 0)
        th = quantify_naive_reciprocal_threshold(sv=64)
        self.assertTrue(th["fp32_exp_neg_G_overflow_threshold"] < -88.0 and not th["chunk_results"]["C=16"]["attn_all_finite"])

        ih = make_synthetic_inputs(n_tokens=256, sv=128, kda=1, decay_regime="weak", seed=4101, nonzero_s0=True, v_range=(-0.3, 5.0))
        rh = gdn_sequential_ref(ih, dtype=np.float64)
        oh = gdn_chunked(ih, chunk_size=16, regime="agx_0x6f_hybrid")
        self._assert_close(oh.attn_out, rh.attn_out, 1e-3)
        self._assert_close(oh.state_out, rh.state_out, 5e-3)
        self.assertGreater(compute_error_metrics(gdn_chunked(ih, chunk_size=16, regime="naive_fp16").state_out, rh.state_out)["max_abs_err"], 5e-3)

        m = compute_error_metrics(np.array([1.0, np.nan, np.inf]), np.array([1.0, 2.0, 3.0]))
        self.assertEqual((m["all_finite"], m["nan_count"], m["inf_count"]), (False, 1, 1))
        self.assertIn('"all_finite": false', json.dumps(m, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
