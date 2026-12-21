#!/usr/bin/env python3
"""Tests for QT-10 offline model pruning planner (model_pruner.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

from tools.sandrune import model_pruner as mp


def run_cli(payload: str, extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write(payload)
        path = fh.name
    try:
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.model_pruner", "--in", path]
            + (extra_args or []),
            capture_output=True,
            text=True,
        )
    finally:
        os.unlink(path)


class TestDepthPruning(unittest.TestCase):
    IMP = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.5]

    def test_basic_depth_pruning(self):
        plan = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.8)
        # 10 layers, keep floor(8) -> drop 2 lowest middle importances
        # (indices 3 and 5; index 1 is protected by protect_first).
        self.assertEqual(plan["dropped_layers"], [3, 5])
        self.assertEqual(len(plan["kept_layers"]), 8)
        self.assertEqual(plan["schema"], mp.SCHEMA)

    def test_first_last_protection(self):
        plan = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.01)
        self.assertIn(0, plan["kept_layers"])
        self.assertIn(1, plan["kept_layers"])
        self.assertIn(8, plan["kept_layers"])
        self.assertIn(9, plan["kept_layers"])
        self.assertGreaterEqual(len(plan["kept_layers"]), 4)

    def test_deterministic_tie_break(self):
        imps = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0]
        a = mp.plan_depth_pruning(imps, target_keep_ratio=0.5)
        b = mp.plan_depth_pruning(imps, target_keep_ratio=0.5)
        self.assertEqual(a["dropped_layers"], b["dropped_layers"])
        self.assertEqual(a["dropped_layers"], [2, 3, 4, 5])

    def test_no_drop_at_full_ratio(self):
        plan = mp.plan_depth_pruning(self.IMP, target_keep_ratio=1.0)
        self.assertEqual(plan["dropped_layers"], [])
        self.assertEqual(plan["compression_ratio"], 1.0)
        self.assertEqual(plan["est_speedup"], 1.0)
        self.assertEqual(plan["healing_steps_recommended"], 0)

    def test_ratio_bounds(self):
        plan = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.5)
        self.assertGreaterEqual(plan["compression_ratio"], 1.0)
        self.assertGreaterEqual(plan["est_speedup"], 1.0)

    def test_retained_importance_ratio(self):
        imps = [1.0, 0.0, 0.0, 0.0, 1.0]
        plan = mp.plan_depth_pruning(imps, target_keep_ratio=0.75)
        self.assertEqual(plan["retained_importance_ratio"], 1.0)

    def test_zero_total_importance_guard(self):
        plan = mp.plan_depth_pruning([0.0] * 6, target_keep_ratio=0.5)
        self.assertEqual(plan["retained_importance_ratio"], 1.0)

    def test_kld_gate_states(self):
        self.assertEqual(
            mp.plan_depth_pruning(self.IMP, kld_measured=0.01)["kld_gate"], "PASS"
        )
        self.assertEqual(
            mp.plan_depth_pruning(self.IMP, kld_measured=0.9)["kld_gate"],
            "FAIL_KLD_EXCEEDED",
        )
        self.assertEqual(mp.plan_depth_pruning(self.IMP)["kld_gate"], "HOLD_UNVERIFIED")

    def test_healing_steps_scales_with_gate(self):
        hold = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.5)
        fail = mp.plan_depth_pruning(
            self.IMP, target_keep_ratio=0.5, kld_measured=1.0
        )
        ok = mp.plan_depth_pruning(
            self.IMP, target_keep_ratio=0.5, kld_measured=0.0
        )
        ndrop = len(hold["dropped_layers"])
        self.assertEqual(ok["healing_steps_recommended"], 100 * ndrop)
        self.assertEqual(hold["healing_steps_recommended"], 100 * ndrop + 200)
        self.assertEqual(fail["healing_steps_recommended"], 100 * ndrop + 1000)

    def test_invalid_protect_bounds(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([0.5] * 3, protect_first=2, protect_last=2)
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, protect_first=-1)
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, protect_last=True)

    def test_empty_importances_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([])

    def test_bool_importance_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([True, 0.5, 0.5, 0.5])

    def test_nan_inf_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(mp.PruneError):
                mp.plan_depth_pruning([bad, 0.5, 0.5, 0.5])

    def test_huge_int_overflow_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([10**400, 0.5, 0.5, 0.5])

    def test_unbounded_float_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([1e20, 0.5, 0.5, 0.5])

    def test_negative_importance_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning([-0.1, 0.5, 0.5, 0.5])

    def test_invalid_bytes_and_ratio(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, layer_bytes=0)
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, shared_bytes=True)
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.0)
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, target_keep_ratio=1.5)

    def test_negative_kld_max_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_depth_pruning(self.IMP, kld_max=-0.1)

    def test_negative_kld_measured_rejected(self):
        with self.assertRaisesRegex(mp.PruneError, "non-negative"):
            mp.plan_depth_pruning(self.IMP, kld_measured=-0.5)

    def test_zero_protect_low_ratio_keeps_at_least_one_layer(self):
        plan = mp.plan_depth_pruning(
            [0.2, 0.9, 0.1, 0.4],
            target_keep_ratio=0.1,
            protect_first=0,
            protect_last=0,
        )
        self.assertEqual(plan["kept_layers"], [1])
        self.assertEqual(plan["dropped_layers"], [0, 2, 3])
        self.assertEqual(plan["est_speedup"], 4.0)


class TestWidthPruning(unittest.TestCase):
    IMP = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4]  # 8 Q heads, 4 groups of 2

    def test_gqa_basic_pruning(self):
        plan = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.75)
        # 8 Q heads / 4 KV groups -> 2 heads per group; ratio 0.75 keeps 1
        # group of 2 per KV group.
        self.assertEqual(len(plan["kept_heads"]), 4)
        self.assertEqual(len(plan["dropped_heads"]), 4)
        self.assertTrue(plan["gqa_valid"])

    def test_even_drops_per_kv_group(self):
        plan = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.5)
        # 2 groups kept -> drop exactly one head per KV group.
        self.assertEqual(len(plan["dropped_heads"]), 4)
        self.assertEqual(len(plan["kept_heads"]) % 4, 0)

    def test_head_reduction_ratio(self):
        plan = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.5)
        self.assertAlmostEqual(plan["head_reduction_ratio"], 0.5)

    def test_minimum_one_group_per_kv(self):
        plan = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.01)
        self.assertEqual(len(plan["kept_heads"]), 4)
        self.assertTrue(plan["gqa_valid"])

    def test_full_keep(self):
        plan = mp.plan_width_pruning(self.IMP, n_kv_heads=2, target_head_keep_ratio=1.0)
        self.assertEqual(plan["dropped_heads"], [])
        self.assertEqual(plan["head_reduction_ratio"], 0.0)

    def test_indivisible_length_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_width_pruning([0.5] * 7, n_kv_heads=2)

    def test_invalid_kv_heads(self):
        for bad in (0, -2, True, 1.5):
            with self.assertRaises(mp.PruneError):
                mp.plan_width_pruning(self.IMP, n_kv_heads=bad)

    def test_tie_break_deterministic(self):
        imps = [0.5] * 8
        a = mp.plan_width_pruning(imps, n_kv_heads=2, target_head_keep_ratio=0.5)
        b = mp.plan_width_pruning(imps, n_kv_heads=2, target_head_keep_ratio=0.5)
        self.assertEqual(a["dropped_heads"], b["dropped_heads"])

    def test_width_validation_rejects_bad_values(self):
        with self.assertRaises(mp.PruneError):
            mp.plan_width_pruning([float("nan")] * 8, n_kv_heads=4)
        with self.assertRaises(mp.PruneError):
            mp.plan_width_pruning([1e30] * 8, n_kv_heads=4)
        with self.assertRaises(mp.PruneError):
            mp.plan_width_pruning([0.5] * 8, n_kv_heads=4, target_head_keep_ratio=0.0)


class TestJsonAndCli(unittest.TestCase):
    def test_duplicate_keys_rejected(self):
        payload = '{"layer_importances": [0.5, 0.5], "layer_importances": [0.5]}'
        with self.assertRaises(mp.PruneError):
            mp.load_plan(payload)

    def test_overflow_literal_rejected(self):
        with self.assertRaises(ValueError):
            mp.load_plan('{"layer_importances": [1e400, 0.5]}')

    def test_nan_constant_rejected(self):
        for const in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                mp.load_plan('{"layer_importances": [%s, 0.5]}' % const)

    def test_deep_nesting_recursion_error(self):
        payload = "[" * 200000 + "]" * 200000
        with self.assertRaises(mp.PruneError):
            mp.load_plan(payload)

    def test_missing_plan_key_rejected(self):
        with self.assertRaises(mp.PruneError):
            mp.load_plan('{"foo": 1}')

    def test_cli_depth_roundtrip(self):
        payload = json.dumps({"layer_importances": [0.9, 0.1, 0.8, 0.2, 0.7, 0.6]})
        proc = run_cli(payload, ["--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["schema"], mp.SCHEMA)
        self.assertEqual(plan["kld_gate"], "HOLD_UNVERIFIED")
        self.assertEqual(plan["dropped_layers"], [2, 3])
        self.assertEqual(plan["kept_layers"], [0, 1, 4, 5])

    def test_cli_width_roundtrip(self):
        payload = json.dumps(
            {"head_importances": [0.9, 0.1, 0.8, 0.2], "n_kv_heads": 2}
        )
        proc = run_cli(payload, ["--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["kept_heads"], [0, 2])
        self.assertTrue(plan["gqa_valid"])

    def test_cli_bad_json_exits_2(self):
        proc = run_cli("not json at all")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertEqual(proc.stdout, "")

    def test_cli_missing_file_exits_2(self):
        proc = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.model_pruner", "--in", "/nonexistent.json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))

    def test_cli_dup_keys_exits_2(self):
        proc = run_cli('{"layer_importances": [0.5], "layer_importances": [0.6]}')
        self.assertEqual(proc.returncode, 2)
        self.assertIn("duplicate", proc.stderr)

    def test_strict_dumps_rejects_nan(self):
        with self.assertRaises(ValueError):
            mp.dumps_strict({"x": float("nan")})

    def test_human_output_mode(self):
        payload = json.dumps({"layer_importances": [0.9, 0.1, 0.8, 0.2, 0.7, 0.6]})
        proc = run_cli(payload)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("depth pruning", proc.stdout)

    def test_dual_mode_payload_rejected(self):
        payload = json.dumps(
            {
                "layer_importances": [0.9, 0.5, 0.5, 0.8],
                "head_importances": [0.9, 0.1, 0.8, 0.2],
                "n_kv_heads": 2,
            }
        )
        with self.assertRaisesRegex(mp.PruneError, "not both"):
            mp.load_plan(payload)
        proc = run_cli(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertIn("not both", proc.stderr)

    def test_depth_unknown_typo_key_rejected(self):
        payload = json.dumps(
            {
                "layer_importances": [0.9, 0.5, 0.5, 0.8],
                "target_keep_rato": 0.75,
            }
        )
        with self.assertRaisesRegex(mp.PruneError, "target_keep_rato"):
            mp.load_plan(payload)
        proc = run_cli(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertIn("target_keep_rato", proc.stderr)

    def test_width_unknown_typo_key_rejected(self):
        payload = json.dumps(
            {
                "head_importances": [0.9, 0.1, 0.8, 0.2],
                "n_kv_heads": 2,
                "target_head_keep_rato": 0.5,
            }
        )
        with self.assertRaisesRegex(mp.PruneError, "target_head_keep_rato"):
            mp.load_plan(payload)
        proc = run_cli(payload)
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertIn("target_head_keep_rato", proc.stderr)

    def test_cli_zero_protect_low_ratio_keeps_one(self):
        payload = json.dumps(
            {
                "layer_importances": [0.2, 0.9, 0.1, 0.4],
                "target_keep_ratio": 0.1,
                "protect_first": 0,
                "protect_last": 0,
            }
        )
        proc = run_cli(payload, ["--json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["kept_layers"], [1])
        self.assertEqual(plan["dropped_layers"], [0, 2, 3])
        self.assertEqual(plan["est_speedup"], 4.0)

    def test_cli_negative_kld_measured_exits_2(self):
        payload = json.dumps(
            {
                "layer_importances": [0.9, 0.5, 0.4, 0.3, 0.5, 0.8],
                "kld_measured": -0.5,
            }
        )
        proc = run_cli(payload, ["--json"])
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR: "))
        self.assertIn("non-negative", proc.stderr)

    def test_cli_symlink_rejected_exits_2(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "real.json")
            link = os.path.join(tmpdir, "link.json")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"layer_importances": [0.9, 0.5, 0.5, 0.8]}))
            os.symlink(target, link)
            proc = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.model_pruner", "--in", link],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertTrue(proc.stderr.startswith("ERROR: "))
            self.assertEqual(proc.stdout, "")

    def test_cli_non_regular_file_rejected_exits_2(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fifo = os.path.join(tmpdir, "pipe.json")
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)
                proc = subprocess.run(
                    [sys.executable, "-m", "tools.sandrune.model_pruner", "--in", fifo],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(proc.returncode, 2)
                self.assertTrue(proc.stderr.startswith("ERROR: "))
                self.assertIn("regular file", proc.stderr)
            proc_dir = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.model_pruner", "--in", tmpdir],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_dir.returncode, 2)
            self.assertTrue(proc_dir.stderr.startswith("ERROR: "))
            self.assertIn("regular file", proc_dir.stderr)


if __name__ == "__main__":
    unittest.main()
