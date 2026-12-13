#!/usr/bin/env python3
"""
Pure-Python unittest suite for tools/sandrune/mtp_tvd_audit.py.

Verifies:
  1. Exact D_TV(p, q) = 0.5 * sum |p_i - q_i| properties (identity, symmetry, triangle inequality)
  2. Speculative rejection-sampling identity: sum min(p_i, q_i) == 1 - D_TV(p, q)
  3. Vocabulary impossibility bound: D_TV(p, q) >= 1 - p(S) => P(accept) <= p(S), plus tightness
  4. QWEN4_MTP_VOCAB_LIMIT (+1000.0f bias + zero-pad) vs frequency-sorted subset S_freq masking
  5. Synthetic CE_only vs KL_only vs Gemma4_TVD convergence and Astra PASS/KILL verdict logic

Run:
  python3 -m unittest tools/sandrune/test_mtp_tvd_audit.py -v
"""

from __future__ import annotations

import contextlib
import io
import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import mtp_tvd_audit as mta  # noqa: E402


def _rand_prob(rng: random.Random, vocab_size: int, spread: float = 2.0) -> list[float]:
    logits = [rng.gauss(0.0, spread) for _ in range(vocab_size)]
    return mta.softmax_1d(logits, temperature=1.0)


class TestMtpTvdMathAndBounds(unittest.TestCase):
    def test_exact_tvd_axioms(self) -> None:
        rng = random.Random(1234)
        for _ in range(25):
            p = _rand_prob(rng, 16)
            q = _rand_prob(rng, 16)
            r = _rand_prob(rng, 16)

            self.assertAlmostEqual(mta.exact_tvd(p, p), 0.0, places=12)
            self.assertAlmostEqual(mta.exact_tvd(p, q), mta.exact_tvd(q, p), places=12)
            tvd_pq = mta.exact_tvd(p, q)
            self.assertGreaterEqual(tvd_pq, 0.0)
            self.assertLessEqual(tvd_pq, 1.0 + 1e-12)
            # Triangle inequality
            self.assertLessEqual(mta.exact_tvd(p, r), tvd_pq + mta.exact_tvd(q, r) + 1e-12)

        # Disjoint supports => D_TV == 1.0
        p_disj = [0.5, 0.5, 0.0, 0.0]
        q_disj = [0.0, 0.0, 0.25, 0.75]
        self.assertAlmostEqual(mta.exact_tvd(p_disj, q_disj), 1.0, places=12)

    def test_speculative_rejection_sampling_identity(self) -> None:
        """Verify sum_i min(p_i, q_i) == 1 - D_TV(p, q) across random distributions."""
        rng = random.Random(5678)
        for v in (2, 8, 64, 256):
            for _ in range(20):
                p = _rand_prob(rng, v, spread=3.0)
                q = _rand_prob(rng, v, spread=3.0)
                tvd = mta.exact_tvd(p, q)
                accept = mta.speculative_accept_prob(p, q)
                self.assertAlmostEqual(accept, 1.0 - tvd, places=11)

    def test_vocabulary_impossibility_bound_and_tightness(self) -> None:
        """
        For any q supported solely on S (q[i] = 0 for i not in S):
          P(accept) = sum_{i in S} min(p_i, q_i) <= p(S)
          D_TV(p, q) >= 1 - p(S)
        And q_i = p_i / p(S) on S achieves equality P(accept) == p(S).
        """
        rng = random.Random(999)
        vocab_size = 40
        subset = set(range(15))
        for _ in range(30):
            p = _rand_prob(rng, vocab_size, spread=2.5)
            sub_stats = mta.vocab_subset_metrics(p, subset)
            p_s = sub_stats["subset_mass"]

            # Arbitrary q supported on subset S
            q_raw = _rand_prob(rng, len(subset), spread=2.5)
            q = [q_raw[i] if i in subset else 0.0 for i in range(vocab_size)]
            accept = mta.speculative_accept_prob(p, q)
            tvd = mta.exact_tvd(p, q)

            self.assertLessEqual(accept, p_s + 1e-12)
            self.assertGreaterEqual(tvd, (1.0 - p_s) - 1e-12)

            # Optimal proportional drafter q* = p|_S / p(S) achieves exact equality
            if p_s > 1e-9:
                q_opt = [(p[i] / p_s) if i in subset else 0.0 for i in range(vocab_size)]
                self.assertAlmostEqual(mta.speculative_accept_prob(p, q_opt), p_s, places=11)
                self.assertAlmostEqual(mta.exact_tvd(p, q_opt), 1.0 - p_s, places=11)

    def test_qwen4_vocab_limit_and_prefix_vs_freq_masking(self) -> None:
        """
        Confirm QWEN4_MTP_VOCAB_LIMIT (+1000.0f bias on 0..M-1, zero pad M..V-1)
        zeros tail probabilities and matches truncated softmax, and verify
        frequency-sorted S_freq captures tail-heavy high-ID tokens missed by S_prefix.
        """
        logits = [1.2, -0.5, 3.1, 0.4, 5.0, 2.7, -1.0, 4.2]
        m = 4
        shifted = mta.apply_qwen4_vocab_limit_logits(logits, vocab_limit=m, bias=1000.0)
        self.assertEqual(shifted[m:], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(shifted[0], logits[0] + 1000.0, places=12)

        q_shifted = mta.softmax_1d(shifted, temperature=1.0)
        q_trunc = mta.softmax_1d(logits[:m], temperature=1.0)
        for i in range(m):
            self.assertAlmostEqual(q_shifted[i], q_trunc[i], places=12)
        for i in range(m, len(logits)):
            self.assertEqual(q_shifted[i], 0.0)

        # Prefix [0..3] vs Frequency top-4 when high-freq tokens live at IDs 4..7
        p_tail_heavy = [0.02, 0.03, 0.02, 0.03, 0.40, 0.25, 0.15, 0.10]
        counts = Counter({4: 400, 5: 250, 6: 150, 7: 100, 1: 30, 3: 30, 0: 20, 2: 20})
        s_pref = mta.build_prefix_subset(m, len(p_tail_heavy))
        s_freq = mta.build_freq_subset(counts, m, len(p_tail_heavy))

        self.assertEqual(s_pref, [0, 1, 2, 3])
        self.assertEqual(s_freq, [4, 5, 6, 7])

        pref_metrics = mta.vocab_subset_metrics(p_tail_heavy, s_pref)
        freq_metrics = mta.vocab_subset_metrics(p_tail_heavy, s_freq)
        self.assertAlmostEqual(pref_metrics["max_accept_prob"], 0.10, places=12)
        self.assertAlmostEqual(pref_metrics["excluded_tail_mass"], 0.90, places=12)
        self.assertEqual(pref_metrics["greedy_top1_in_subset"], 0.0)

        self.assertAlmostEqual(freq_metrics["max_accept_prob"], 0.90, places=12)
        self.assertAlmostEqual(freq_metrics["excluded_tail_mass"], 0.10, places=12)
        self.assertEqual(freq_metrics["greedy_top1_in_subset"], 1.0)

    def test_synthetic_ce_kl_tvd_convergence_and_offline_mock(self) -> None:
        """
        Verify synthetic CE_only, KL_only, and Gemma4_TVD training all converge
        (accept_prob beats random 1/V baseline) and --offline-mock runs cleanly.
        """
        hs_tr, ps_tr, ys_tr, _ = mta._make_synthetic_dataset(n_samples=320, dim=6, vocab_size=16, seed=11)
        hs_ev, ps_ev, ys_ev, doms_ev = mta._make_synthetic_dataset(n_samples=120, dim=6, vocab_size=16, seed=22)

        baseline = mta.train_linear_drafter_pure_python(
            hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev,
            objective="CE_only", vocab_limit=0, steps=0, lr=0.08, batch_size=32, seed=5,
        )
        base_acc = baseline["combined"]["accept_prob"]

        results = {}
        for obj in ("CE_only", "KL_only", "Gemma4_TVD"):
            res = mta.train_linear_drafter_pure_python(
                hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev,
                objective=obj, vocab_limit=0, steps=90, lr=0.08, batch_size=32, seed=5,
            )
            results[obj] = res
            acc = res["combined"]["accept_prob"]
            tvd = res["combined"]["tvd"]
            self.assertAlmostEqual(acc, 1.0 - tvd, places=9)
            self.assertGreater(acc, base_acc + 0.10)

        # Verify Gemma4_TVD achieves strong acceptance vs untrained baseline and CE_only
        self.assertGreater(results["Gemma4_TVD"]["combined"]["accept_prob"], base_acc + 0.15)
        self.assertGreaterEqual(
            results["Gemma4_TVD"]["combined"]["accept_prob"],
            results["CE_only"]["combined"]["accept_prob"],
        )

        mock_out = mta.run_offline_mock()
        self.assertEqual(mock_out["mode"], "offline_mock")
        self.assertIn(mock_out["verdict"]["overall_verdict"], ("PASS", "KILL"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mta.main(["--offline-mock"]), 0)

    def test_astra_verdict_threshold_logic(self) -> None:
        """Verify Astra PASS (+5 pp accept OR +10% expected tokens) vs KILL bar."""
        pass_runs = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.40, "expected_accepted_tokens": 0.40}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.455, "expected_accepted_tokens": 0.455}},
            }
        }
        v_pass = mta.decide_astra_verdict(pass_runs)
        self.assertEqual(v_pass["overall_verdict"], "PASS")
        self.assertEqual(v_pass["arm_verdicts"]["full"]["verdict"], "PASS")

        # +12.5% relative accepted tokens (0.24 -> 0.27 = +3.0 pp < 5 pp, but +12.5% >= 10%)
        rel_pass_runs = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.24, "expected_accepted_tokens": 0.24}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.27, "expected_accepted_tokens": 0.27}},
            }
        }
        v_rel = mta.decide_astra_verdict(rel_pass_runs)
        self.assertEqual(v_rel["overall_verdict"], "PASS")

        kill_runs = {
            "full": {
                "CE_only": {"combined": {"accept_prob": 0.50, "expected_accepted_tokens": 0.50}},
                "Gemma4_TVD": {"combined": {"accept_prob": 0.51, "expected_accepted_tokens": 0.51}},
            }
        }
        v_kill = mta.decide_astra_verdict(kill_runs)
        self.assertEqual(v_kill["overall_verdict"], "KILL")
        self.assertTrue(math.isclose(v_kill["arm_verdicts"]["full"]["accept_diff_pp"], 1.0, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
