#!/usr/bin/env python3
"""Unit and falsification tests for DeepInfer MTP variable-length scheduler."""

from __future__ import annotations

import json
import random
import re
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune.lab.mtp_varlen_scheduler import (  # noqa: E402
    MtpBatchState, clamp_confidence, compute_cumulative_probs,
    equal_depth_allocation, run_benchmark_suite, schedule_mtp_varlen, verify_prefix_contiguity,
)


class TestMtpVarlenScheduler(unittest.TestCase):
    def test_clamp_cumulative_allocation_ties_and_fuzz(self) -> None:
        for val, exp in ((-0.25, 0.0), (0.0, 0.0), (0.73, 0.73), (1.0, 1.0), (1.42, 1.0)):
            self.assertEqual(clamp_confidence(val), exp)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                clamp_confidence(bad)

        cum = compute_cumulative_probs([[0.9, 0.8, 0.5], [-0.1, 1.5, 0.5]])
        for got, exp in zip(cum[0], (0.9, 0.72, 0.36)):
            self.assertAlmostEqual(got, exp, places=12)
        self.assertEqual(cum[1], [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            compute_cumulative_probs([[0.5, 0.5], [0.5]])
        rng = random.Random(12345)
        for _ in range(500):
            cr = compute_cumulative_probs([[rng.random() for _ in range(8)]])[0]
            self.assertTrue(all(0.0 <= cr[j] <= cr[j - 1] <= 1.0 for j in range(1, len(cr))))

        confs = [[0.90] * 4, [0.60] * 4, [0.30] * 4]
        res = schedule_mtp_varlen(confs, total_draft_budget=5)
        self.assertEqual((res.allocated_depths, res.total_allocated, res.prefix_contiguous, res.selected_slots), ((4, 1, 0), 5, True, ((0, 1), (0, 2), (0, 3), (0, 4), (1, 1))))
        self.assertEqual((schedule_mtp_varlen(confs, 0).allocated_depths, schedule_mtp_varlen(confs, 2).allocated_depths, schedule_mtp_varlen(confs, 100).allocated_depths, schedule_mtp_varlen(confs, 100).total_allocated), ((0, 0, 0), (2, 0, 0), (4, 4, 4), 12))
        self.assertEqual((schedule_mtp_varlen([], 5).total_allocated, schedule_mtp_varlen([[], []], 5).allocated_depths), (0, (0, 0)))
        with self.assertRaises(ValueError):
            schedule_mtp_varlen(confs, -1)

        ones = [[1.0] * 4 for _ in range(3)]
        for budget in range(14):
            r = schedule_mtp_varlen(ones, budget)
            self.assertEqual((r.prefix_contiguous, r.total_allocated, [i * 4 + (j - 1) for i, j in r.selected_slots]), (True, min(budget, 12), list(range(min(budget, 12)))))
        tie = [[0.8, 1.0, 0.5], [0.8, 0.8, 0.5]]
        self.assertEqual((schedule_mtp_varlen(tie, 2).selected_slots, schedule_mtp_varlen(tie, 2).allocated_depths), (((0, 1), (0, 2)), (2, 0)))
        self.assertEqual((schedule_mtp_varlen(tie, 3).selected_slots, schedule_mtp_varlen(tie, 3).allocated_depths), (((0, 1), (0, 2), (1, 1)), (2, 1)))
        with self.assertRaises(AssertionError):
            verify_prefix_contiguity([(0, 1), (0, 3)], [2], 1, 4, 2)

        rfuzz, pal = random.Random(998877), [0.0, 0.25, 0.5, 0.75, 1.0]
        for _ in range(300):
            b, d = rfuzz.randint(1, 16), rfuzz.randint(1, 8)
            budget = rfuzz.randint(0, b * d + 3)
            c = [[rfuzz.choice(pal) if rfuzz.random() < 0.4 else rfuzz.random() for _ in range(d)] for _ in range(b)]
            r1, r2 = schedule_mtp_varlen(c, budget), schedule_mtp_varlen(c, budget)
            self.assertEqual((r1.prefix_contiguous, sum(r1.allocated_depths), r1.allocated_depths, r1.selected_slots), (True, min(budget, b * d), r2.allocated_depths, r2.selected_slots))

    def test_batch_state_and_conditional_updates(self) -> None:
        st = MtpBatchState(max_depth=4, ema_alpha=0.25)
        st.sync_batch(["req-a", "req-b", "req-c", "req-d"])
        for _ in range(5):
            st.record_verification("req-a", 4, 4)
            st.record_verification("req-c", 2, 0)
        ta, tc = st.get_trace("req-a"), st.get_trace("req-c")
        self.assertTrue(ta is not None and tc is not None)
        c1 = st.get_confidences(["req-c", "req-e", "req-a"])
        self.assertEqual((st.has_request("req-b"), st.has_request("req-d"), st.has_request("req-e"), c1[0], c1[2], c1[1]), (False, False, True, tc.ema_conf, ta.ema_conf, st.bootstrap_prior()))
        for bad in (["req-a", "req-a"], [""]):
            with self.assertRaises(ValueError):
                st.sync_batch(bad)

        st2 = MtpBatchState(max_depth=4, ema_alpha=0.20)
        proven = ["code-0", "code-1", "code-2"]
        st2.sync_batch(proven)
        for _ in range(15):
            for rid in proven:
                st2.record_verification(rid, 4, 4)
            st2.record_verification("code-0", 2, 1)
        r = st2.schedule_batch([*proven, "fresh-new"], 8)
        self.assertTrue(r.prefix_contiguous and r.total_allocated == 8 and 1 <= r.allocated_depths[3] <= 2)
        fc = r.cumulative_probs[3]
        self.assertTrue(all(fc[j] <= fc[j - 1] for j in range(1, len(fc))))

        st3 = MtpBatchState(max_depth=4, ema_alpha=0.5)
        st3.sync_batch(["r1"])
        pr = st3.bootstrap_prior()
        st3.record_verification("r1", 4, 1)
        tr = st3.get_trace("r1")
        self.assertIsNotNone(tr)
        self.assertEqual((tr.obs_counts, tr.ema_conf[2], tr.ema_conf[3]), ([1, 1, 0, 0], pr[2], pr[3]))
        self.assertAlmostEqual(tr.ema_conf[0], 0.5 * pr[0] + 0.5, places=12)
        self.assertAlmostEqual(tr.ema_conf[1], 0.5 * pr[1], places=12)
        with self.assertRaises(ValueError):
            st3.record_verification("r1", 2, 3)

    def test_benchmark_and_receipt(self) -> None:
        self.assertEqual((equal_depth_allocation(4, 4, 8), equal_depth_allocation(3, 4, 5), equal_depth_allocation(2, 4, 100), equal_depth_allocation(0, 4, 4)), ([2, 2, 2, 2], [2, 2, 1], [4, 4], []))
        rep = run_benchmark_suite(num_steps=210, base_seed=42077)
        c = rep["criteria"]
        self.assertTrue(rep["verdict"] == "PASS" and c["heterogeneous_pass"] and float(c["heterogeneous_b_ge_4_min_gain_pct"]) >= 8.0 and c["b1_neutral_baseline_pass"] and c["prefix_violations"] == 0 and c["tie_determinism_pct"] == 100.0)
        self.assertEqual(rep["homogeneous_uniform_exact_control"]["max_abs_gain_pct"], 0.0)
        self.assertTrue(rep["miscalibration_ablation"]["noise_kill_sigma"] is not None and rep["miscalibration_ablation"]["inversion_kill_alpha"] is not None)

        rp = _ts.SANDRUNE_DIR / "receipts" / "mtp_varlen_receipt.json"
        self.assertTrue(rp.is_file(), "mtp_varlen_receipt.json must exist")
        raw = rp.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertTrue(data["verdict"] == "PASS" and data["criteria"]["prefix_violations"] == 0 and data["steps_per_config"] > 200)
        for bad in ("/home/", "/Users/", "C:\\"):
            self.assertNotIn(bad, raw)
        self.assertIsNone(re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw))


if __name__ == "__main__":
    unittest.main()
