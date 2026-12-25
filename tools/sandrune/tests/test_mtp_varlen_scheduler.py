#!/usr/bin/env python3
"""Unit and falsification tests for DeepInfer MTP variable-length scheduler."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
import unittest

_THIS_DIR = Path(__file__).resolve().parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tools.sandrune.lab.mtp_varlen_scheduler import (  # noqa: E402
    MtpBatchState,
    clamp_confidence,
    compute_cumulative_probs,
    equal_depth_allocation,
    run_benchmark_suite,
    schedule_mtp_varlen,
    verify_prefix_contiguity,
)


class TestCumulativeConfidenceScheduler(unittest.TestCase):
    """Tests for cumulative acceptance math, tie-breaking, and invariants."""

    def test_clamp_confidence_and_nonfinite_rejection(self) -> None:
        self.assertEqual(clamp_confidence(-0.25), 0.0)
        self.assertEqual(clamp_confidence(0.0), 0.0)
        self.assertEqual(clamp_confidence(0.73), 0.73)
        self.assertEqual(clamp_confidence(1.0), 1.0)
        self.assertEqual(clamp_confidence(1.42), 1.0)

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                clamp_confidence(bad)

    def test_cumulative_probs_exact_and_monotone(self) -> None:
        confs = [
            [0.9, 0.8, 0.5],
            [-0.1, 1.5, 0.5],
        ]
        cum = compute_cumulative_probs(confs)
        self.assertAlmostEqual(cum[0][0], 0.9, places=12)
        self.assertAlmostEqual(cum[0][1], 0.72, places=12)
        self.assertAlmostEqual(cum[0][2], 0.36, places=12)
        self.assertEqual(cum[1], [0.0, 0.0, 0.0])

        # Ragged shape must raise
        with self.assertRaises(ValueError):
            compute_cumulative_probs([[0.5, 0.5], [0.5]])

        # Randomized monotonicity across 500 vectors
        rng = random.Random(12345)
        for _ in range(500):
            row = [rng.random() for _ in range(8)]
            c_row = compute_cumulative_probs([row])[0]
            for j in range(1, len(c_row)):
                self.assertLessEqual(c_row[j], c_row[j - 1])
                self.assertGreaterEqual(c_row[j], 0.0)
                self.assertLessEqual(c_row[j], 1.0)

    def test_exact_deepinfer_allocation_and_budget_conservation(self) -> None:
        # Req 0: r = [0.90, 0.81, 0.729, 0.6561]
        # Req 1: r = [0.60, 0.36, 0.216, 0.1296]
        # Req 2: r = [0.30, 0.09, 0.027, 0.0081]
        confs = [
            [0.90, 0.90, 0.90, 0.90],
            [0.60, 0.60, 0.60, 0.60],
            [0.30, 0.30, 0.30, 0.30],
        ]
        res = schedule_mtp_varlen(confs, total_draft_budget=5)
        # Top 5: (0,1)=0.90, (0,2)=0.81, (0,3)=0.729, (0,4)=0.6561, (1,1)=0.60
        self.assertEqual(res.allocated_depths, (4, 1, 0))
        self.assertEqual(res.total_allocated, 5)
        self.assertTrue(res.prefix_contiguous)
        self.assertEqual(
            res.selected_slots,
            ((0, 1), (0, 2), (0, 3), (0, 4), (1, 1)),
        )

        # Boundary budgets: 0, < B, > B*D
        self.assertEqual(schedule_mtp_varlen(confs, 0).allocated_depths, (0, 0, 0))
        self.assertEqual(schedule_mtp_varlen(confs, 2).allocated_depths, (2, 0, 0))
        res_over = schedule_mtp_varlen(confs, 100)
        self.assertEqual(res_over.allocated_depths, (4, 4, 4))
        self.assertEqual(res_over.total_allocated, 12)

        # Empty / zero-depth / negative budget
        self.assertEqual(schedule_mtp_varlen([], 5).total_allocated, 0)
        self.assertEqual(schedule_mtp_varlen([[], []], 5).allocated_depths, (0, 0))
        with self.assertRaises(ValueError):
            schedule_mtp_varlen(confs, -1)

    def test_deterministic_tie_breaking_all_ones_and_equal_r(self) -> None:
        # c = 1.0 everywhere => all r_{i,j} == 1.0.
        # Lower flattened index i * D + (j - 1) must win AND preserve strict prefix contiguity.
        confs_ones = [[1.0, 1.0, 1.0, 1.0] for _ in range(3)]
        for budget in range(0, 14):
            res = schedule_mtp_varlen(confs_ones, budget)
            self.assertTrue(res.prefix_contiguous)
            self.assertEqual(res.total_allocated, min(budget, 12))
            expected_flat = list(range(min(budget, 12)))
            actual_flat = [i * 4 + (j - 1) for i, j in res.selected_slots]
            self.assertEqual(actual_flat, expected_flat)

        # Cross-request exact ties at r = 0.8:
        # Req 0: c=[0.8, 1.0, 0.5] -> r=[0.8, 0.8, 0.4], flat=[0, 1, 2]
        # Req 1: c=[0.8, 0.8, 0.5] -> r=[0.8, 0.64, 0.32], flat=[3, 4, 5]
        confs_tie = [
            [0.8, 1.0, 0.5],
            [0.8, 0.8, 0.5],
        ]
        res2 = schedule_mtp_varlen(confs_tie, total_draft_budget=2)
        self.assertEqual(res2.selected_slots, ((0, 1), (0, 2)))
        self.assertEqual(res2.allocated_depths, (2, 0))

        res3 = schedule_mtp_varlen(confs_tie, total_draft_budget=3)
        self.assertEqual(res3.selected_slots, ((0, 1), (0, 2), (1, 1)))
        self.assertEqual(res3.allocated_depths, (2, 1))

    def test_prefix_contiguity_verifier_rejects_holes(self) -> None:
        with self.assertRaises(AssertionError):
            verify_prefix_contiguity(
                selected_slots=[(0, 1), (0, 3)],
                allocated_depths=[2],
                batch_size=1,
                max_depth=4,
                expected_total=2,
            )

    def test_randomized_prefix_contiguity_fuzz(self) -> None:
        rng = random.Random(998877)
        for _ in range(300):
            b = rng.randint(1, 16)
            d = rng.randint(1, 8)
            budget = rng.randint(0, b * d + 3)
            # Mix boundary 0.0, 1.0, repeated quantized floats, and continuous floats
            palette = [0.0, 0.25, 0.5, 0.75, 1.0]
            confs = [
                [
                    rng.choice(palette) if rng.random() < 0.4 else rng.random()
                    for _ in range(d)
                ]
                for _ in range(b)
            ]
            r1 = schedule_mtp_varlen(confs, budget)
            r2 = schedule_mtp_varlen(confs, budget)
            self.assertTrue(r1.prefix_contiguous)
            self.assertEqual(sum(r1.allocated_depths), min(budget, b * d))
            self.assertEqual(r1.allocated_depths, r2.allocated_depths)
            self.assertEqual(r1.selected_slots, r2.selected_slots)


class TestMtpBatchState(unittest.TestCase):
    """Tests for request_id state tracking across remapping, eviction, and fresh arrivals."""

    def test_remapping_compaction_reordering_and_eviction(self) -> None:
        state = MtpBatchState(max_depth=4, ema_alpha=0.25)
        batch_t0 = ["req-a", "req-b", "req-c", "req-d"]
        state.sync_batch(batch_t0)

        # Differentiate req-a (all accepted) vs req-c (rejected at step 0)
        for _ in range(5):
            state.record_verification("req-a", allocated_depth=4, accepted_count=4)
            state.record_verification("req-c", allocated_depth=2, accepted_count=0)

        trace_a_before = state.get_trace("req-a")
        trace_c_before = state.get_trace("req-c")
        self.assertIsNotNone(trace_a_before)
        self.assertIsNotNone(trace_c_before)
        assert trace_a_before is not None and trace_c_before is not None

        # Evict req-b and req-d, reorder req-c ahead of req-a, insert fresh req-e at slot 1.
        batch_t1 = ["req-c", "req-e", "req-a"]
        confs_t1 = state.get_confidences(batch_t1)

        self.assertFalse(state.has_request("req-b"))
        self.assertFalse(state.has_request("req-d"))
        self.assertTrue(state.has_request("req-e"))

        # Preserved traces follow request_id across slot remapping
        self.assertEqual(confs_t1[0], trace_c_before.ema_conf)
        self.assertEqual(confs_t1[2], trace_a_before.ema_conf)
        # Fresh request gets exact bootstrap prior
        self.assertEqual(confs_t1[1], state.bootstrap_prior())

        # Duplicate / empty request_id validation
        with self.assertRaises(ValueError):
            state.sync_batch(["req-a", "req-a"])
        with self.assertRaises(ValueError):
            state.sync_batch([""])

    def test_fresh_request_non_starvation_and_prefix_monotonicity(self) -> None:
        state = MtpBatchState(max_depth=4, ema_alpha=0.20)
        proven_ids = ["code-0", "code-1", "code-2"]
        state.sync_batch(proven_ids)
        # Train proven requests to ~0.90-0.93 confidence
        for _ in range(15):
            for rid in proven_ids:
                state.record_verification(rid, allocated_depth=4, accepted_count=4)
                # Slightly temper one request so confidences are realistic ~0.92
            state.record_verification("code-0", allocated_depth=2, accepted_count=1)

        # Fresh request joins at slot 3 under B=4, D=4, budget=8
        batch = ["code-0", "code-1", "code-2", "fresh-new"]
        res = state.schedule_batch(batch, total_draft_budget=8)
        self.assertTrue(res.prefix_contiguous)
        self.assertEqual(res.total_allocated, 8)
        # Fresh request must NOT starve (gets >= 1 probe token), without hogging deep slots
        self.assertGreaterEqual(res.allocated_depths[3], 1)
        self.assertLessEqual(res.allocated_depths[3], 2)

        # Cumulative probs of fresh request are strictly non-increasing
        fresh_cum = res.cumulative_probs[3]
        for j in range(1, len(fresh_cum)):
            self.assertLessEqual(fresh_cum[j], fresh_cum[j - 1])

    def test_unbiased_conditional_verification_update(self) -> None:
        state = MtpBatchState(max_depth=4, ema_alpha=0.5)
        state.sync_batch(["r1"])
        prior = state.bootstrap_prior()

        # allocated=4, accepted=1 => j=0 accepted (1.0), j=1 rejected (0.0), j=2,3 unverified!
        state.record_verification("r1", allocated_depth=4, accepted_count=1)
        trace = state.get_trace("r1")
        assert trace is not None
        self.assertEqual(trace.obs_counts, [1, 1, 0, 0])
        self.assertAlmostEqual(trace.ema_conf[0], 0.5 * prior[0] + 0.5 * 1.0, places=12)
        self.assertAlmostEqual(trace.ema_conf[1], 0.5 * prior[1] + 0.5 * 0.0, places=12)
        self.assertEqual(trace.ema_conf[2], prior[2])
        self.assertEqual(trace.ema_conf[3], prior[3])

        with self.assertRaises(ValueError):
            state.record_verification("r1", allocated_depth=2, accepted_count=3)


class TestBenchmarkAndReceipt(unittest.TestCase):
    """End-to-end trace-replay falsification tests and receipt hygiene checks."""

    def test_equal_depth_allocation(self) -> None:
        self.assertEqual(equal_depth_allocation(4, 4, 8), [2, 2, 2, 2])
        self.assertEqual(equal_depth_allocation(3, 4, 5), [2, 2, 1])
        self.assertEqual(equal_depth_allocation(2, 4, 100), [4, 4])
        self.assertEqual(equal_depth_allocation(0, 4, 4), [])

    def test_trace_replay_falsification_pass_and_kill_boundaries(self) -> None:
        report = run_benchmark_suite(num_steps=210, base_seed=42077)
        self.assertEqual(report["verdict"], "PASS")
        criteria = report["criteria"]
        assert isinstance(criteria, dict)
        self.assertTrue(criteria["heterogeneous_pass"])
        self.assertGreaterEqual(float(criteria["heterogeneous_b_ge_4_min_gain_pct"]), 8.0)
        self.assertTrue(criteria["b1_neutral_baseline_pass"])
        self.assertEqual(criteria["prefix_violations"], 0)
        self.assertEqual(criteria["tie_determinism_pct"], 100.0)

        uniform = report["homogeneous_uniform_exact_control"]
        assert isinstance(uniform, dict)
        self.assertEqual(uniform["max_abs_gain_pct"], 0.0)

        ablation = report["miscalibration_ablation"]
        assert isinstance(ablation, dict)
        self.assertIsNotNone(ablation["noise_kill_sigma"])
        self.assertIsNotNone(ablation["inversion_kill_alpha"])

    def test_committed_receipt_valid_and_public_clean(self) -> None:
        receipt_path = _THIS_DIR / "receipts" / "mtp_varlen_receipt.json"
        self.assertTrue(receipt_path.is_file(), "mtp_varlen_receipt.json must exist")
        raw_text = receipt_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        self.assertEqual(data["verdict"], "PASS")
        self.assertEqual(data["criteria"]["prefix_violations"], 0)
        self.assertGreater(data["steps_per_config"], 200)

        # Ensure no private local filesystem paths or email leaks in receipt
        for forbidden in ("/home/", "/Users/", "C:\\"):
            self.assertNotIn(forbidden, raw_text)
        self.assertIsNone(
            re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw_text)
        )


if __name__ == "__main__":
    unittest.main()
