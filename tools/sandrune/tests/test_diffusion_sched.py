#!/usr/bin/env python3
"""Unit tests for tools/sandrune/diffusion_sched.py (MO-13)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import diffusion_sched as ds

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_cli(payload_text: str, *, extra_args: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.json"
        in_path.write_text(payload_text, encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.diffusion_sched", "--in", str(in_path), *extra_args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )


class TestParallelUnmask(unittest.TestCase):
    def test_parallel_unmask_multiple_tokens_per_step(self):
        plan = ds.plan_denoise_step(
            [True] * 8,
            [0.99, 0.2, 0.97, 0.1, 0.9, 0.5, 0.8, 0.3],
            confidence_threshold=0.85,
        )
        self.assertEqual(plan["unmask_indices"], [0, 2, 4])
        self.assertEqual(plan["remaining_masked"], 5)
        self.assertFalse(plan["early_exit"])

    def test_deterministic_order_descending_confidence(self):
        plan = ds.plan_denoise_step(
            [True] * 4,
            [0.9, 0.95, 0.9, 0.99],
            confidence_threshold=0.85,
        )
        # Sorted ascending by index in the receipt; all four pass the threshold.
        self.assertEqual(plan["unmask_indices"], [0, 1, 2, 3])
        self.assertTrue(plan["early_exit"])

    def test_max_unmask_caps_parallel_selection(self):
        plan = ds.plan_denoise_step(
            [True] * 6,
            [0.9, 0.95, 0.88, 0.99, 0.5, 0.4],
            confidence_threshold=0.85,
            max_unmask=2,
        )
        # Top-2 confidences: index 3 (0.99) and index 1 (0.95).
        self.assertEqual(plan["unmask_indices"], [1, 3])
        self.assertEqual(plan["remaining_masked"], 4)

    def test_tie_breaking_truncation_under_max_and_min_unmask(self):
        # All masked positions tie at 0.95; max_unmask=2 picks lowest indices [0, 2]
        # (index 1 is already unmasked).
        plan = ds.plan_denoise_step(
            [True, False, True, True, True],
            [0.95, 0.99, 0.95, 0.95, 0.95],
            confidence_threshold=0.85,
            max_unmask=2,
        )
        self.assertEqual(plan["unmask_indices"], [0, 2])
        self.assertEqual(plan["remaining_masked"], 2)

        # All masked positions tie below threshold; min_unmask=2 picks lowest indices [1, 2].
        plan_min = ds.plan_denoise_step(
            [False, True, True, True, True],
            [0.99, 0.4, 0.4, 0.4, 0.4],
            confidence_threshold=0.85,
            min_unmask=2,
        )
        self.assertEqual(plan_min["unmask_indices"], [1, 2])
        self.assertEqual(plan_min["remaining_masked"], 2)

    def test_all_below_threshold_falls_back_to_min_unmask(self):
        plan = ds.plan_denoise_step(
            [True] * 5,
            [0.1, 0.7, 0.2, 0.6, 0.3],
            confidence_threshold=0.85,
            min_unmask=2,
        )
        # Top-2 by confidence: index 1 (0.7) and index 3 (0.6).
        self.assertEqual(plan["unmask_indices"], [1, 3])
        self.assertEqual(plan["remaining_masked"], 3)
        self.assertFalse(plan["early_exit"])

    def test_min_unmask_progress_guarantee(self):
        plan = ds.plan_denoise_step(
            [True, True, False],
            [0.0, 0.0, 0.0],
            confidence_threshold=0.85,
            min_unmask=1,
        )
        self.assertEqual(plan["unmask_indices"], [0])
        self.assertEqual(plan["remaining_masked"], 1)

    def test_no_masked_positions_no_unmask(self):
        plan = ds.plan_denoise_step(
            [False, False],
            [0.5, 0.5],
        )
        self.assertEqual(plan["unmask_indices"], [])
        self.assertEqual(plan["remaining_masked"], 0)
        self.assertTrue(plan["early_exit"])


class TestKVReuse(unittest.TestCase):
    def test_reusable_kv_blocks_exact(self):
        # 12 positions, block size 4 -> 3 blocks; block 0 fully unmasked before step.
        plan = ds.plan_denoise_step(
            [False, False, False, False, True, True, False, True, True, True, True, True],
            [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            confidence_threshold=0.85,
            kv_block_size=4,
        )
        self.assertEqual(plan["total_blocks"], 3)
        self.assertEqual(plan["reusable_kv_blocks"], 1)
        self.assertAlmostEqual(plan["kv_reuse_ratio"], 1.0 / 3.0)

    def test_partial_block_is_not_reusable(self):
        plan = ds.plan_denoise_step(
            [False, True, False, False],
            [0.5, 0.9, 0.5, 0.5],
            kv_block_size=4,
        )
        self.assertEqual(plan["reusable_kv_blocks"], 0)
        self.assertEqual(plan["kv_reuse_ratio"], 0.0)

    def test_uneven_final_block_counts(self):
        # 5 positions, block size 2 -> 3 blocks (last block size 1).
        plan = ds.plan_denoise_step(
            [False, False, False, False, True],
            [0.1, 0.1, 0.1, 0.1, 0.9],
            kv_block_size=2,
        )
        self.assertEqual(plan["total_blocks"], 3)
        self.assertEqual(plan["reusable_kv_blocks"], 2)
        self.assertAlmostEqual(plan["kv_reuse_ratio"], 2.0 / 3.0)

    def test_kv_block_size_larger_than_seq(self):
        plan = ds.plan_denoise_step(
            [False, True],
            [0.5, 0.9],
            kv_block_size=64,
        )
        self.assertEqual(plan["total_blocks"], 1)
        self.assertEqual(plan["reusable_kv_blocks"], 0)


class TestFailClosed(unittest.TestCase):
    def test_empty_lists_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([], [])
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [])

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True, True], [0.5])

    def test_non_bool_mask_entries_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([1, True], [0.5, 0.5])
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([0, False], [0.5, 0.5])

    def test_bool_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [True])
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [False])

    def test_nan_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [float("nan")])

    def test_inf_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [float("inf")])

    def test_overflow_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [10**400])

    def test_out_of_range_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [1.5])
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [-0.1])

    def test_out_of_range_threshold_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [0.5], confidence_threshold=2.0)
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True], [0.5], confidence_threshold=-0.5)

    def test_invalid_min_unmask_and_kv_block_size(self):
        bad_vals = (
            0,
            -1,
            True,
            False,
            1.5,
            float("nan"),
            float("inf"),
            "2",
            ds.MAX_INT64 + 1,
        )
        for bad in bad_vals:
            with self.subTest(field="min_unmask", bad=bad):
                with self.assertRaises(ValueError):
                    ds.plan_denoise_step([True], [0.5], min_unmask=bad)
            with self.subTest(field="kv_block_size", bad=bad):
                with self.assertRaises(ValueError):
                    ds.plan_denoise_step([True], [0.5], kv_block_size=bad)
            with self.subTest(field="max_unmask", bad=bad):
                with self.assertRaises(ValueError):
                    ds.plan_denoise_step([True], [0.5], max_unmask=bad)
            with self.subTest(field="sim_kv_block_size", bad=bad):
                with self.assertRaises(ValueError):
                    ds.simulate_diffusion_decode(1, [[0.5]], max_steps=1, kv_block_size=bad)

    def test_min_unmask_greater_than_max_unmask_rejected(self):
        with self.assertRaises(ValueError):
            ds.plan_denoise_step([True] * 4, [0.9] * 4, min_unmask=3, max_unmask=2)

    def test_oversized_seq_len_and_max_steps_rejected(self):
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(ds.MAX_INT64 + 1, [[0.5]], max_steps=1)
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(1, [[0.5]], max_steps=ds.MAX_INT64 + 1)


class TestSimulate(unittest.TestCase):
    def test_early_exit_speedup_above_one(self):
        # Step 1: 3 of 4 tokens clear the threshold; step 2: the last one does.
        receipt = ds.simulate_diffusion_decode(
            4,
            [
                [0.9, 0.9, 0.9, 0.1],
                [0.0, 0.0, 0.0, 0.95],
            ],
            max_steps=8,
        )
        self.assertEqual(receipt["steps_run"], 2)
        self.assertEqual(receipt["max_steps"], 8)
        self.assertGreater(receipt["step_speedup"], 1.0)
        self.assertAlmostEqual(receipt["step_speedup"], 4.0)
        self.assertTrue(receipt["all_unmasked"])
        self.assertEqual(receipt["schema"], ds.SCHEMA)

    def test_no_early_exit_runs_all_steps(self):
        receipt = ds.simulate_diffusion_decode(
            4,
            [[0.2, 0.2, 0.2, 0.2]] * 3,
            max_steps=3,
        )
        self.assertEqual(receipt["steps_run"], 3)
        self.assertEqual(receipt["step_speedup"], 1.0)
        self.assertFalse(receipt["all_unmasked"])

    def test_simulate_caps_steps_at_max_steps(self):
        receipt = ds.simulate_diffusion_decode(
            5,
            [[0.1, 0.1, 0.1, 0.1, 0.1]] * 6,
            max_steps=2,
        )
        self.assertEqual(receipt["steps_run"], 2)
        self.assertEqual(receipt["max_steps"], 2)
        self.assertEqual(receipt["step_speedup"], 1.0)
        self.assertFalse(receipt["all_unmasked"])

    def test_simulate_short_trace_without_early_exit_speedup_is_one(self):
        receipt = ds.simulate_diffusion_decode(
            5,
            [[0.1, 0.1, 0.1, 0.1, 0.1]] * 2,
            max_steps=5,
        )
        self.assertEqual(receipt["steps_run"], 2)
        self.assertEqual(receipt["max_steps"], 5)
        self.assertEqual(receipt["step_speedup"], 1.0)
        self.assertFalse(receipt["all_unmasked"])

    def test_kv_reuse_ratio_averaged_across_steps(self):
        # Step 1 unmasks positions 0-1; step 2 (block size 2) sees block 0
        # fully unmasked before it -> reusable ratio 1/2 for that step.
        receipt = ds.simulate_diffusion_decode(
            4,
            [
                [0.9, 0.9, 0.1, 0.1],
                [0.0, 0.0, 0.95, 0.95],
            ],
            max_steps=4,
            kv_block_size=2,
        )
        # Step 1: no fully-unmasked blocks before it -> 0.0; step 2: 1 of 2
        # blocks reusable -> 0.5. Mean = 0.25.
        self.assertEqual(receipt["steps_run"], 2)
        self.assertAlmostEqual(receipt["mean_kv_reuse_ratio"], 0.25)

    def test_simulate_validation(self):
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(0, [[0.5]], max_steps=1)
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(2, [[0.5]], max_steps=1)
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(2, [], max_steps=1)
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(2, [[0.5]] * 2, max_steps=0)
        with self.assertRaises(ValueError):
            ds.simulate_diffusion_decode(2, [[float("nan")]] * 2, max_steps=2)


class TestCLI(unittest.TestCase):
    def test_cli_json_success(self):
        payload = json.dumps({
            "mask_state": [True] * 4,
            "confidences": [0.9, 0.95, 0.88, 0.99],
            "max_unmask": 2,
        })
        proc = run_cli(payload, extra_args=("--json",))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["unmask_indices"], [1, 3])
        self.assertEqual(out["remaining_masked"], 2)
        self.assertFalse(out["early_exit"])

    def test_cli_human_readable_output(self):
        payload = json.dumps({"mask_state": [True, True, True], "confidences": [0.9, 0.9, 0.1]})
        proc = run_cli(payload)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("unmask_indices: [0, 1]", proc.stdout)
        self.assertIn("remaining_masked: 1", proc.stdout)
        self.assertIn("early_exit: False", proc.stdout)

    def test_cli_exit_2_on_nan_constant(self):
        proc = run_cli('{"mask_state": [true], "confidences": [NaN]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)

    def test_cli_exit_2_on_infinity_constant(self):
        proc = run_cli('{"mask_state": [true], "confidences": [Infinity]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)

    def test_cli_exit_2_on_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.diffusion_sched",
                 "--in", str(Path(tmp) / "nope.json")],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)

    def test_cli_exit_2_on_invalid_payload(self):
        proc = run_cli('{"mask_state": [true], "confidences": [1.5]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)

    def test_cli_exit_2_on_bad_json_syntax(self):
        proc = run_cli("{not json")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR:", proc.stderr)

    def test_cli_exit_2_on_duplicate_json_keys(self):
        proc = run_cli('{"mask_state": [true], "confidences": [0.9], "confidences": [0.1]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("duplicate JSON key", proc.stderr)

    def test_cli_exit_2_on_float_overflow_1e400(self):
        proc = run_cli('{"mask_state": [true], "confidences": [1e400]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("non-finite JSON float", proc.stderr)
        proc2 = run_cli('{"mask_state": [true], "confidences": [0.5], "kv_block_size": 1e400}')
        self.assertEqual(proc2.returncode, 2)
        self.assertIn("non-finite JSON float", proc2.stderr)


if __name__ == "__main__":
    unittest.main()