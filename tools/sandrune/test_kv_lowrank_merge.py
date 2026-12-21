#!/usr/bin/env python3
"""Unit tests for KV-14 low-rank KV projection and cold token-merging planner."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from tools.sandrune import kv_lowrank_merge as mod


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mod.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestLowRankPlanning(unittest.TestCase):
    def test_lowrank_exact_byte_math(self) -> None:
        plan = mod.plan_lowrank_kv_projection(
            n_layers=32,
            n_kv_heads=8,
            head_dim=128,
            seq_len=4096,
            rank_k=32,
            rank_v=32,
            dtype_bytes=2,
        )
        self.assertEqual(plan["schema"], mod.SCHEMA)
        kv_slots = 32 * 8
        expected_base = 2 * kv_slots * 4096 * 128 * 2
        expected_lr = kv_slots * 4096 * (32 + 32) * 2
        expected_proj = kv_slots * 2 * 128 * (32 + 32) * 2
        expected_net = expected_lr + expected_proj
        self.assertEqual(plan["baseline_bytes"], expected_base)
        self.assertEqual(plan["lowrank_kv_bytes"], expected_lr)
        self.assertEqual(plan["projection_overhead_bytes"], expected_proj)
        self.assertEqual(plan["net_bytes"], expected_net)
        self.assertEqual(plan["saved_bytes"], expected_base - expected_net)
        self.assertAlmostEqual(
            plan["kv_compression_ratio"], expected_base / expected_net, places=12
        )
        self.assertAlmostEqual(
            plan["raw_kv_compression_ratio"], expected_base / expected_lr, places=12
        )
        self.assertGreater(plan["break_even_seq_len"], 1)
        self.assertLess(plan["break_even_seq_len"], 4096)

    def test_lowrank_asymmetric_ranks_and_proj_dtype(self) -> None:
        plan = mod.plan_lowrank_kv_projection(
            n_layers=16,
            n_kv_heads=4,
            head_dim=64,
            seq_len=2048,
            rank_k=24,
            rank_v=16,
            dtype_bytes=2,
            proj_dtype_bytes=4,
            batch_size=2,
        )
        kv_slots = 16 * 4
        self.assertEqual(plan["lowrank_k_bytes"], kv_slots * 2 * 2048 * 24 * 2)
        self.assertEqual(plan["lowrank_v_bytes"], kv_slots * 2 * 2048 * 16 * 2)
        self.assertEqual(plan["proj_k_bytes"], kv_slots * 2 * 64 * 24 * 4)
        self.assertEqual(plan["proj_v_bytes"], kv_slots * 2 * 64 * 16 * 4)
        self.assertEqual(
            plan["net_bytes"],
            plan["lowrank_kv_bytes"] + plan["projection_overhead_bytes"],
        )
        self.assertGreater(plan["kv_compression_ratio"], 1.0)

    def test_lowrank_unverified_hold_by_default(self) -> None:
        plan = mod.plan_lowrank_kv_projection(
            n_layers=8,
            n_kv_heads=4,
            head_dim=64,
            seq_len=1024,
            rank_k=16,
            rank_v=16,
        )
        self.assertEqual(plan["status"], mod.STATUS_HOLD_UNVERIFIED)
        self.assertFalse(plan["promoted"])
        self.assertFalse(plan["quality_gate"]["passed"])

    def test_lowrank_quality_gate_pass_and_fail(self) -> None:
        ok = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, kld_measured=0.02, niah_measured=0.98,
        )
        self.assertEqual(ok["status"], mod.STATUS_PASS)
        self.assertTrue(ok["promoted"])

        only_kld = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, kld_measured=0.02, niah_measured=None,
        )
        self.assertEqual(only_kld["status"], mod.STATUS_HOLD_UNVERIFIED)
        self.assertFalse(only_kld["promoted"])

        bad_kld = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, kld_measured=0.09, niah_measured=0.99,
        )
        self.assertEqual(bad_kld["status"], mod.STATUS_FAIL_QUALITY_GATE)
        self.assertFalse(bad_kld["promoted"])
        self.assertEqual(bad_kld["quality_gate"]["reason"], "kld_exceeded")

        bad_niah = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, kld_measured=0.01, niah_measured=0.80,
        )
        self.assertEqual(bad_niah["status"], mod.STATUS_FAIL_QUALITY_GATE)
        self.assertFalse(bad_niah["promoted"])
        self.assertEqual(bad_niah["quality_gate"]["reason"], "niah_below_min")

    def test_lowrank_rejects_rank_ge_head_dim(self) -> None:
        for rk, rv in ((64, 16), (80, 16), (16, 64), (16, 65)):
            with self.assertRaises(ValueError):
                mod.plan_lowrank_kv_projection(
                    n_layers=4, n_kv_heads=4, head_dim=64, seq_len=4096,
                    rank_k=rk, rank_v=rv,
                )

    def test_lowrank_rejects_no_net_benefit_short_seq(self) -> None:
        with self.assertRaises(ValueError):
            mod.plan_lowrank_kv_projection(
                n_layers=4, n_kv_heads=4, head_dim=128, seq_len=32,
                rank_k=32, rank_v=32, dtype_bytes=2,
            )
        # Exact break-even for head_dim=128, rk=rv=32: 2*128*64/(256-64) = 85.33 -> 86
        with self.assertRaises(ValueError):
            mod.plan_lowrank_kv_projection(
                n_layers=4, n_kv_heads=4, head_dim=128, seq_len=85,
                rank_k=32, rank_v=32, dtype_bytes=2,
            )
        plan = mod.plan_lowrank_kv_projection(
            n_layers=4, n_kv_heads=4, head_dim=128, seq_len=86,
            rank_k=32, rank_v=32, dtype_bytes=2,
        )
        self.assertEqual(plan["break_even_seq_len"], 86)
        self.assertLess(plan["net_bytes"], plan["baseline_bytes"])

    def test_lowrank_vram_budget_fit_and_exceed(self) -> None:
        fit = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, vram_budget_mib=1024.0,
            kld_measured=0.01, niah_measured=0.99,
        )
        self.assertTrue(fit["fits_vram_budget"])
        self.assertEqual(fit["status"], mod.STATUS_PASS)

        tight = mod.plan_lowrank_kv_projection(
            n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, vram_budget_mib=0.1,
            kld_measured=0.01, niah_measured=0.99,
        )
        self.assertFalse(tight["fits_vram_budget"])
        self.assertEqual(tight["status"], mod.STATUS_FAIL_VRAM_BUDGET)
        self.assertFalse(tight["promoted"])

        with self.assertRaises(ValueError):
            mod.plan_lowrank_kv_projection(
                n_layers=8, n_kv_heads=4, head_dim=64, seq_len=1024,
                rank_k=16, rank_v=16, vram_budget_mib=1.1e6,
            )

    def test_lowrank_rejects_invalid_geometry(self) -> None:
        base = dict(
            n_layers=4, n_kv_heads=4, head_dim=64, seq_len=1024,
            rank_k=16, rank_v=16, dtype_bytes=2,
        )
        bad_overrides = [
            {"n_layers": 0},
            {"n_layers": -1},
            {"n_layers": True},
            {"n_layers": 10**400},
            {"n_layers": mod.MAX_INT32 + 1},
            {"n_kv_heads": False},
            {"head_dim": 1},
            {"seq_len": 0},
            {"rank_k": 0},
            {"rank_v": -2},
            {"dtype_bytes": 0},
            {"dtype_bytes": 17},
            {"proj_dtype_bytes": 0},
            {"batch_size": 0},
            {"kld_measured": math.nan},
            {"niah_measured": 1.2},
        ]
        for ov in bad_overrides:
            kwargs = dict(base)
            kwargs.update(ov)
            with self.subTest(override=ov):
                with self.assertRaises(ValueError):
                    mod.plan_lowrank_kv_projection(**kwargs)


class TestLowRankReconstruction(unittest.TestCase):
    def test_recon_exact_rank_k_pass(self) -> None:
        # Keys lie entirely in span(e0, e1) inside R^4; rank-2 projection is exact.
        keys = [
            [1.0, 2.0, 0.0, 0.0],
            [-3.0, 0.5, 0.0, 0.0],
            [0.25, -1.5, 0.0, 0.0],
        ]
        proj_down = [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
        proj_up = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
        res = mod.verify_lowrank_reconstruction(keys, proj_down, proj_up, max_rel_l2=0.01)
        self.assertEqual(res["status"], mod.STATUS_PASS)
        self.assertTrue(res["passed"])
        self.assertTrue(res["finite"])
        self.assertAlmostEqual(res["rel_l2"], 0.0, places=12)
        self.assertAlmostEqual(res["max_abs_err"], 0.0, places=12)

    def test_recon_identity_full_rank_pass(self) -> None:
        keys = [[3.0, -4.0], [1.0, 2.0]]
        eye = [[1.0, 0.0], [0.0, 1.0]]
        res = mod.verify_lowrank_reconstruction(keys, eye, eye, max_rel_l2=1e-9)
        self.assertEqual(res["status"], mod.STATUS_PASS)
        self.assertEqual(res["rel_l2"], 0.0)

    def test_recon_error_exceeds_threshold_fails_closed(self) -> None:
        keys = [[1.0, 2.0]]
        proj_down = [[1.0], [0.0]]
        proj_up = [[1.0, 0.0]]
        res = mod.verify_lowrank_reconstruction(keys, proj_down, proj_up, max_rel_l2=0.10)
        self.assertEqual(res["status"], mod.STATUS_FAIL_RECON_ERR)
        self.assertFalse(res["passed"])
        self.assertTrue(res["finite"])
        self.assertAlmostEqual(res["rel_l2"], math.sqrt(4.0 / 5.0), places=12)
        self.assertEqual(res["reason"], "rel_l2_exceeded")

    def test_recon_zero_reference_exact_and_nonzero_err(self) -> None:
        keys = [[0.0, 0.0], [0.0, 0.0]]
        down = [[1.0], [0.0]]
        up = [[1.0, 0.0]]
        ok = mod.verify_lowrank_reconstruction(keys, down, up)
        self.assertEqual(ok["status"], mod.STATUS_PASS)
        self.assertEqual(ok["rel_l2"], 0.0)

        keys_mixed = [[0.0, 0.0], [1.0, 0.0]]
        bad_down = [[0.0], [1.0]]
        bad_up = [[1.0, 0.0]]
        bad = mod.verify_lowrank_reconstruction(keys_mixed, bad_down, bad_up)
        self.assertEqual(bad["status"], mod.STATUS_FAIL_RECON_ERR)
        self.assertFalse(bad["passed"])
        self.assertTrue(bad["finite"])
        self.assertAlmostEqual(bad["rel_l2"], 1.0, places=12)

        # Tiny key whose squared norm would underflow without math.hypot.
        keys_underflow = [[1e-200, 0.0]]
        amp_down = [[1e12], [0.0]]
        amp_up = [[1e12, 0.0]]
        bad_amp = mod.verify_lowrank_reconstruction(keys_underflow, amp_down, amp_up)
        self.assertEqual(bad_amp["status"], mod.STATUS_FAIL_RECON_ERR)
        self.assertFalse(bad_amp["passed"])
        self.assertTrue(bad_amp["finite"])
        self.assertGreater(bad_amp["rel_l2"], 1e20)
        # Must still serialize strictly with allow_nan=False.
        self.assertIsInstance(mod.dumps_strict_json(bad_amp), str)

    def test_recon_bounded_large_values_json_safe(self) -> None:
        keys = [[1e12, 1e12]]
        down = [[1.0], [0.0]]
        up = [[1.0, 0.0]]
        res = mod.verify_lowrank_reconstruction(keys, down, up, max_rel_l2=0.10)
        self.assertEqual(res["status"], mod.STATUS_FAIL_RECON_ERR)
        self.assertIsInstance(mod.dumps_strict_json(res), str)

    def test_recon_shape_mismatch_and_jagged_rejected(self) -> None:
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 2.0]], [[1.0]], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 2.0]], [[1.0], [0.0]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 2.0]], [[1.0], [0.0]], [[1.0]])
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 2.0], [3.0]], [[1.0], [0.0]], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([], [[1.0]], [[1.0]])
        # rank > head_dim rejected
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction(
                [[1.0, 2.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            )

    def test_recon_rejects_bad_numeric_inputs(self) -> None:
        eye = [[1.0, 0.0], [0.0, 1.0]]
        for bad in (True, False, math.nan, math.inf, -math.inf, 10**400, 1e13, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    mod.verify_lowrank_reconstruction([[bad, 0.0]], eye, eye)
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 0.0]], eye, eye, max_rel_l2=0.0)
        with self.assertRaises(ValueError):
            mod.verify_lowrank_reconstruction([[1.0, 0.0]], eye, eye, max_rel_l2=-0.1)


class TestColdTokenMerging(unittest.TestCase):
    def test_merge_preserves_sink_recent_and_mass(self) -> None:
        keys = [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.1],
            [1.0, 0.11],
            [0.2, 1.0],
            [-1.0, 0.0],
        ]
        values = [
            [10.0, 0.0],
            [0.0, 20.0],
            [1.0, 2.0],
            [3.0, 6.0],
            [5.0, 5.0],
            [99.0, 99.0],
        ]
        scores = [0.5, 0.4, 0.1, 0.3, 0.2, 0.8]
        res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=1, n_recent=1, target_tokens=4
        )
        self.assertEqual(res["schema"], mod.SCHEMA)
        self.assertEqual(res["original_tokens"], 6)
        self.assertEqual(res["merged_tokens"], 4)
        self.assertEqual(res["n_merges"], 2)
        self.assertTrue(res["sink_preserved"])
        self.assertTrue(res["recent_preserved"])
        self.assertEqual(res["merged_keys"][0], keys[0])
        self.assertEqual(res["merged_values"][0], values[0])
        self.assertEqual(res["merged_scores"][0], scores[0])
        self.assertEqual(res["merged_keys"][-1], keys[-1])
        self.assertEqual(res["merged_values"][-1], values[-1])
        self.assertEqual(res["merged_scores"][-1], scores[-1])
        self.assertAlmostEqual(
            res["total_mass_after"], res["total_mass_before"], places=12
        )
        self.assertLessEqual(res["mass_abs_diff"], 1e-12)
        self.assertEqual(res["status"], mod.STATUS_HOLD_UNVERIFIED)
        self.assertFalse(res["promoted"])

    def test_merge_attention_weighted_average_math(self) -> None:
        # 1 sink, 2 cold tokens, 1 recent -> exactly 1 merge of the 2 cold tokens.
        keys = [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, -1.0]]
        values = [[9.0, 9.0], [2.0, 4.0], [6.0, 12.0], [8.0, 8.0]]
        scores = [1.0, 0.25, 0.75, 1.0]
        res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=1, n_recent=1, target_tokens=3
        )
        # (0.25 * [2,4] + 0.75 * [6,12]) / 1.0 = [5.0, 10.0]
        self.assertAlmostEqual(res["merged_values"][1][0], 5.0, places=12)
        self.assertAlmostEqual(res["merged_values"][1][1], 10.0, places=12)
        self.assertAlmostEqual(res["merged_scores"][1], 1.0, places=12)
        self.assertEqual(res["merge_groups"], [[1, 2]])

    def test_merge_cosine_adjacent_vs_global(self) -> None:
        # Cold indices 1 and 3 are identical; index 2 is orthogonal.
        keys = [
            [9.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 9.0],
        ]
        values = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
        scores = [1.0, 0.2, 0.2, 0.2, 1.0]

        g_res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=1, n_recent=1, target_tokens=4,
            strategy="cosine_global",
        )
        self.assertEqual(g_res["merge_events"][0]["orig_indices"], [1, 3])
        self.assertAlmostEqual(g_res["merge_events"][0]["cosine_similarity"], 1.0, places=12)

        a_res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=1, n_recent=1, target_tokens=4,
            strategy="cosine_adjacent",
        )
        self.assertEqual(a_res["merge_events"][0]["orig_indices"], [1, 2])
        self.assertAlmostEqual(a_res["merge_events"][0]["cosine_similarity"], 0.0, places=12)

    def test_merge_deterministic_tie_breaking(self) -> None:
        # All cold tokens identical; tie-break must pick lowest combined weight first.
        keys = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
        values = [[1.0], [2.0], [3.0], [4.0]]
        scores = [0.5, 0.5, 0.1, 0.1]
        res1 = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=0, n_recent=0, target_tokens=3
        )
        res2 = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=0, n_recent=0, target_tokens=3
        )
        self.assertEqual(res1, res2)
        self.assertEqual(res1["merge_events"][0]["orig_indices"], [2, 3])

    def test_merge_zero_attention_scores(self) -> None:
        keys = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
        values = [[10.0], [2.0], [6.0]]
        scores = [0.0, 0.0, 0.0]
        res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=1, n_recent=0, target_tokens=2
        )
        self.assertAlmostEqual(res["merged_values"][1][0], 4.0, places=12)
        self.assertEqual(res["total_mass_before"], 0.0)
        self.assertEqual(res["total_mass_after"], 0.0)

    def test_merge_no_op_and_zero_protected(self) -> None:
        keys = [[1.0, 0.0], [0.0, 1.0]]
        values = [[2.0], [3.0]]
        scores = [0.4, 0.6]
        res = mod.merge_cold_kv_tokens(
            keys, values, scores, n_sink=0, n_recent=0, target_tokens=2
        )
        self.assertEqual(res["n_merges"], 0)
        self.assertEqual(res["merged_keys"], keys)
        self.assertTrue(res["sink_preserved"])
        self.assertTrue(res["recent_preserved"])

    def test_merge_rejects_invalid_bounds(self) -> None:
        keys = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        values = [[1.0], [2.0], [3.0]]
        scores = [0.1, 0.2, 0.3]
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values, scores, n_sink=2, n_recent=2, target_tokens=3)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values, scores, n_sink=1, n_recent=1, target_tokens=1)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values, scores, n_sink=1, n_recent=1, target_tokens=4)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values, [-0.1, 0.2, 0.3], n_sink=0, n_recent=0, target_tokens=2)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values[:2], scores, n_sink=0, n_recent=0, target_tokens=2)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(keys, values, scores[:2], n_sink=0, n_recent=0, target_tokens=2)
        with self.assertRaises(ValueError):
            mod.merge_cold_kv_tokens(
                keys, values, scores, n_sink=0, n_recent=0, target_tokens=2, strategy="bad"
            )

    def test_merge_quality_gate_matrix(self) -> None:
        keys = [[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]]
        values = [[1.0], [2.0], [3.0]]
        scores = [0.5, 0.2, 0.3]

        cases = [
            (None, None, mod.STATUS_HOLD_UNVERIFIED, False),
            (0.01, None, mod.STATUS_HOLD_UNVERIFIED, False),
            (None, 0.99, mod.STATUS_HOLD_UNVERIFIED, False),
            (0.01, 0.99, mod.STATUS_PASS, True),
            (0.05, 0.95, mod.STATUS_PASS, True),
            (0.06, 0.99, mod.STATUS_FAIL_QUALITY_GATE, False),
            (0.01, 0.94, mod.STATUS_FAIL_QUALITY_GATE, False),
            (0.08, 0.80, mod.STATUS_FAIL_QUALITY_GATE, False),
        ]
        for kld, niah, expected_status, expected_promoted in cases:
            with self.subTest(kld=kld, niah=niah):
                res = mod.merge_cold_kv_tokens(
                    keys, values, scores, n_sink=1, n_recent=0, target_tokens=2,
                    kld_measured=kld, kld_max=0.05,
                    niah_measured=niah, niah_min=0.95,
                )
                self.assertEqual(res["status"], expected_status)
                self.assertEqual(res["promoted"], expected_promoted)


class TestHardeningAndJSON(unittest.TestCase):
    def test_json_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(ValueError):
            mod.loads_strict_json('{"a": 1, "a": 2}')

    def test_json_rejects_nonstandard_constants(self) -> None:
        for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    mod.loads_strict_json(raw)

    def test_json_rejects_float_and_int_overflow(self) -> None:
        big_int_400 = "1" + ("0" * 400)
        big_int_5000 = "1" + ("0" * 5000)
        for raw in (
            '{"x": 1e400}',
            '{"x": -1e400}',
            '{"x": 1e13}',
            f'{{"x": {big_int_400}}}',
            f'{{"x": {big_int_5000}}}',
        ):
            with self.subTest(len=len(raw)):
                with self.assertRaises(ValueError):
                    mod.loads_strict_json(raw)

    def test_json_rejects_utf8_bom_and_invalid_utf8(self) -> None:
        with self.assertRaises(ValueError):
            mod.loads_strict_json(b"\xef\xbb\xbf{}")
        with self.assertRaises(ValueError):
            mod.loads_strict_json("\ufeff{}")
        with self.assertRaises(ValueError):
            mod.loads_strict_json(b"\xff\xfe")

    def test_json_rejects_control_chars_and_deep_recursion(self) -> None:
        with self.assertRaises(ValueError):
            mod.loads_strict_json('{"a\\u0000b": 1}')
        with self.assertRaises(ValueError):
            mod.loads_strict_json('{"a": "hi\\u0007"}')
        with self.assertRaises(ValueError):
            mod.loads_strict_json('{"a": "hi\\n"}')
        # Exceeds MAX_JSON_DEPTH (64)
        nested_70 = "[" * 70 + "1" + "]" * 70
        with self.assertRaises(ValueError):
            mod.loads_strict_json(nested_70)
        # Exceeds Python's default recursion limit (~1000)
        nested_1500 = "[" * 1500 + "1" + "]" * 1500
        with self.assertRaises(ValueError):
            mod.loads_strict_json(nested_1500)

    def test_strict_json_output_is_ascii_and_no_nan(self) -> None:
        with self.assertRaises(ValueError):
            mod.dumps_strict_json({"bad": math.nan})
        with self.assertRaises(ValueError):
            mod.dumps_strict_json({"bad": math.inf})
        out = mod.dumps_strict_json({"ok": "sandrune"})
        self.assertTrue(out.isascii())
        self.assertEqual(json.loads(out), {"ok": "sandrune"})


class TestCLI(unittest.TestCase):
    def test_cli_lowrank_json_and_text_roundtrip(self) -> None:
        rc, out, err = _run_cli([
            "lowrank",
            "--n-layers", "16",
            "--n-kv-heads", "8",
            "--head-dim", "128",
            "--seq-len", "4096",
            "--rank-k", "32",
            "--rank-v", "32",
            "--kld-measured", "0.02",
            "--niah-measured", "0.98",
            "--json",
        ])
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(err, "")
        doc = json.loads(out)
        self.assertEqual(doc["schema"], mod.SCHEMA)
        self.assertEqual(doc["status"], mod.STATUS_PASS)
        self.assertTrue(doc["promoted"])
        self.assertTrue(out.isascii())

        rc2, out2, err2 = _run_cli([
            "lowrank",
            "--n-layers", "16",
            "--n-kv-heads", "8",
            "--head-dim", "128",
            "--seq-len", "4096",
            "--rank-k", "32",
            "--rank-v", "32",
        ])
        self.assertEqual(rc2, 0, msg=err2)
        self.assertIn("HOLD_UNVERIFIED", out2)
        self.assertIn("kv_compression_ratio", out2)

    def test_cli_lowrank_with_input_matrix_recon_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_pass = Path(tmp) / "pass.json"
            p_pass.write_text(json.dumps({
                "n_layers": 4,
                "n_kv_heads": 4,
                "head_dim": 4,
                "seq_len": 1024,
                "rank_k": 2,
                "rank_v": 2,
                "kld_measured": 0.01,
                "niah_measured": 0.99,
                "keys": [[1.0, 2.0, 0.0, 0.0]],
                "proj_down": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
                "proj_up": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            }), encoding="utf-8")
            rc, out, err = _run_cli(["lowrank", "--input", str(p_pass), "--json"])
            self.assertEqual(rc, 0, msg=err)
            doc = json.loads(out)
            self.assertEqual(doc["status"], mod.STATUS_PASS)
            self.assertTrue(doc["reconstruction"]["passed"])

            p_fail = Path(tmp) / "fail.json"
            p_fail.write_text(json.dumps({
                "n_layers": 4,
                "n_kv_heads": 4,
                "head_dim": 4,
                "seq_len": 1024,
                "rank_k": 2,
                "rank_v": 2,
                "kld_measured": 0.01,
                "niah_measured": 0.99,
                "keys": [[1.0, 2.0, 3.0, 4.0]],
                "proj_down": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
                "proj_up": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            }), encoding="utf-8")
            rc2, out2, err2 = _run_cli(["lowrank", "--input", str(p_fail), "--json"])
            self.assertEqual(rc2, 0, msg=err2)
            doc2 = json.loads(out2)
            self.assertEqual(doc2["status"], mod.STATUS_FAIL_RECON_ERR)
            self.assertFalse(doc2["promoted"])
            self.assertFalse(doc2["reconstruction"]["passed"])

    def test_cli_merge_json_and_text_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "merge.json"
            p.write_text(json.dumps({
                "keys": [[1.0, 0.0], [1.0, 0.1], [1.0, 0.12], [0.0, 1.0]],
                "values": [[9.0], [1.0], [3.0], [8.0]],
                "scores": [0.5, 0.2, 0.2, 0.5],
                "n_sink": 1,
                "n_recent": 1,
                "target_tokens": 3,
                "kld_measured": 0.02,
                "niah_measured": 0.97,
            }), encoding="utf-8")
            rc, out, err = _run_cli(["merge", "--input", str(p), "--json"])
            self.assertEqual(rc, 0, msg=err)
            doc = json.loads(out)
            self.assertEqual(doc["schema"], mod.SCHEMA)
            self.assertEqual(doc["status"], mod.STATUS_PASS)
            self.assertTrue(doc["sink_preserved"])
            self.assertTrue(doc["recent_preserved"])
            self.assertAlmostEqual(doc["mass_abs_diff"], 0.0, places=12)

            rc2, out2, err2 = _run_cli(["merge", "--input", str(p)])
            self.assertEqual(rc2, 0, msg=err2)
            self.assertIn("tokens: 4 -> 3", out2)

    def test_cli_errors_exit_2_one_line_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = Path(tmp) / "dup.json"
            dup_path.write_text('{"n_layers": 4, "n_layers": 8}', encoding="utf-8")
            bom_path = Path(tmp) / "bom.json"
            bom_path.write_bytes(b"\xef\xbb\xbf{}")
            bad_cases = [
                ["lowrank"],
                ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128",
                 "--seq-len", "16", "--rank-k", "32", "--rank-v", "32"],
                ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128",
                 "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32",
                 "--kld-measured", "nan"],
                ["lowrank", "--n-layers", "4", "--n-kv-heads", "4", "--head-dim", "128",
                 "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32",
                 "--kld-measured", "1e400"],
                ["lowrank", "--n-layers", "1" + "0" * 400, "--n-kv-heads", "4",
                 "--head-dim", "128", "--seq-len", "4096", "--rank-k", "32", "--rank-v", "32"],
                ["lowrank", "--input", str(dup_path)],
                ["lowrank", "--input", str(bom_path)],
                ["lowrank", "--input", "/tmp/bad\x00path.json"],
                ["merge", "--input", str(Path(tmp) / "missing.json")],
                ["bogus"],
            ]
            for argv in bad_cases:
                with self.subTest(argv=argv):
                    rc, _, err = _run_cli(argv)
                    self.assertEqual(rc, 2, msg=f"expected exit 2 for {argv}, got {rc}, err={err!r}")
                    self.assertTrue(err.startswith("ERROR: "), msg=f"bad stderr: {err!r}")
                    self.assertEqual(len(err.strip().splitlines()), 1, msg=f"multiline stderr: {err!r}")


if __name__ == "__main__":
    unittest.main()
