#!/usr/bin/env python3
"""Unit tests for SV-09 cheap-first model cascade router."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.sandrune.cascade_router import (
    DEFAULT_THRESHOLDS,
    SCHEMA,
    CascadeDecision,
    CascadeTier,
    evaluate_escalation,
    route_initial,
)

TIERS = [
    CascadeTier(name="heavy", model="qwen3-32b-q4_k", cost_per_tok=8.0, max_ctx=8192),
    CascadeTier(name="mid", model="qwen3-8b-q4_0", cost_per_tok=3.0, max_ctx=4096),
    CascadeTier(name="small", model="qwen3-4b-q4_0", cost_per_tok=1.0, max_ctx=2048),
]


class TestConstants(unittest.TestCase):
    def test_schema_and_thresholds(self):
        self.assertEqual(SCHEMA, "sandrune.cascade_router_sv09.v1")
        self.assertEqual(DEFAULT_THRESHOLDS["math"], 0.82)


class TestRouteInitial(unittest.TestCase):
    def test_cheap_first_picks_cheapest_eligible(self):
        d = route_initial(TIERS, prompt_tokens=100)
        self.assertEqual(d.selected_tier, "small")
        self.assertEqual(d.reason, "cheap_first")
        self.assertFalse(d.escalated)
        self.assertEqual(d.threshold, DEFAULT_THRESHOLDS["default"])

    def test_cheap_first_saved_ratio(self):
        d = route_initial(TIERS, prompt_tokens=100)
        self.assertAlmostEqual(d.est_compute_saved_ratio, 1.0 - 1.0 / 8.0)

    def test_ctx_skip_skips_small_tier(self):
        d = route_initial(TIERS, prompt_tokens=3000)
        self.assertEqual(d.selected_tier, "mid")

    def test_force_heavy(self):
        d = route_initial(TIERS, prompt_tokens=100, force_heavy=True)
        self.assertEqual(d.selected_tier, "heavy")
        self.assertEqual(d.reason, "forced_heavy")
        self.assertEqual(d.est_compute_saved_ratio, 0.0)

    def test_zero_cost_heaviest_saved_ratio_is_zero(self):
        free_tiers = [
            CascadeTier(name="free", model="m0", cost_per_tok=0.0, max_ctx=1024),
            CascadeTier(name="paid", model="m1", cost_per_tok=0.0, max_ctx=1024),
        ]
        d = route_initial(free_tiers, prompt_tokens=10)
        self.assertEqual(d.selected_tier, "free")
        self.assertEqual(d.est_compute_saved_ratio, 0.0)

    def test_empty_tiers_fail_closed(self):
        with self.assertRaises(ValueError):
            route_initial([], prompt_tokens=10)

    def test_negative_prompt_tokens_fail_closed(self):
        with self.assertRaises(ValueError):
            route_initial(TIERS, prompt_tokens=-1)

    def test_bool_prompt_tokens_fail_closed(self):
        with self.assertRaises(ValueError):
            route_initial(TIERS, prompt_tokens=True)

    def test_no_tier_fits_context_fail_closed(self):
        with self.assertRaises(ValueError):
            route_initial(TIERS, prompt_tokens=100000)

    def test_nan_cost_fail_closed(self):
        bad = [CascadeTier(name="x", model="m", cost_per_tok=float("nan"), max_ctx=1024)]
        with self.assertRaises(ValueError):
            route_initial(bad, prompt_tokens=10)

    def test_bool_cost_fail_closed(self):
        bad = [CascadeTier(name="x", model="m", cost_per_tok=True, max_ctx=1024)]
        with self.assertRaises(ValueError):
            route_initial(bad, prompt_tokens=10)

    def test_negative_cost_fail_closed(self):
        bad = [CascadeTier(name="x", model="m", cost_per_tok=-0.5, max_ctx=1024)]
        with self.assertRaises(ValueError):
            route_initial(bad, prompt_tokens=10)

    def test_task_class_threshold(self):
        d = route_initial(TIERS, prompt_tokens=10, task_class="code")
        self.assertEqual(d.threshold, 0.78)


class TestEvaluateEscalation(unittest.TestCase):
    def test_low_confidence_escalates(self):
        d = evaluate_escalation(TIERS, current_tier="small", confidence=0.5)
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "mid")

    def test_invalid_schema_escalates(self):
        d = evaluate_escalation(
            TIERS, current_tier="small", confidence=1.0, schema_valid=False
        )
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "mid")

    def test_finish_reason_length_escalates(self):
        d = evaluate_escalation(
            TIERS, current_tier="small", confidence=1.0, finish_reason="length"
        )
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "mid")

    def test_confident_stay(self):
        d = evaluate_escalation(TIERS, current_tier="small", confidence=0.9)
        self.assertFalse(d.escalated)
        self.assertEqual(d.reason, "confidence_ok")

    def test_at_top_tier_cap(self):
        d = evaluate_escalation(
            TIERS, current_tier="heavy", confidence=0.1, finish_reason="length"
        )
        self.assertFalse(d.escalated)
        self.assertEqual(d.reason, "at_top_tier")
        self.assertEqual(d.selected_tier, "heavy")

    def test_escalation_skips_ctx_ineligible_tier(self):
        d = evaluate_escalation(
            TIERS,
            current_tier="small",
            confidence=0.1,
            prompt_tokens=3000,
        )
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "mid")

    def test_all_higher_tiers_ctx_ineligible_stays_top(self):
        tiers = [
            CascadeTier(name="small", model="m1", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="big", model="m2", cost_per_tok=9.0, max_ctx=512),
        ]
        d = evaluate_escalation(
            tiers, current_tier="small", confidence=0.0, prompt_tokens=2000
        )
        self.assertFalse(d.escalated)
        self.assertEqual(d.reason, "at_top_tier")

    def test_nan_confidence_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=float("nan"))

    def test_inf_confidence_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=float("inf"))

    def test_bool_confidence_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=True)

    def test_out_of_range_confidence_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=1.5)
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=-0.1)

    def test_unknown_tier_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="ghost", confidence=0.5)

    def test_custom_thresholds(self):
        d = evaluate_escalation(
            TIERS,
            current_tier="small",
            confidence=0.7,
            thresholds={"default": 0.9},
        )
        self.assertTrue(d.escalated)


class TestDecisionShape(unittest.TestCase):
    def test_decision_fields(self):
        d = route_initial(TIERS, prompt_tokens=10)
        self.assertIsInstance(d, CascadeDecision)
        self.assertEqual(
            set(d.__dict__),
            {
                "selected_tier",
                "model",
                "escalated",
                "reason",
                "confidence",
                "threshold",
                "task_class",
                "est_compute_saved_ratio",
            },
        )


class TestCLI(unittest.TestCase):
    def test_cli_json_roundtrip(self):
        tiers_path = Path(tempfile.mkdtemp()) / "tiers.json"
        tiers_path.write_text(
            json.dumps(
                [
                    {"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048},
                    {"name": "heavy", "model": "m2", "cost_per_tok": 8.0, "max_ctx": 8192},
                ]
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable, "-m", "tools.sandrune.cascade_router",
                "--tiers-json", str(tiers_path),
                "--prompt-tokens", "512",
                "--task-class", "code",
                "--confidence", "0.5",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], SCHEMA)
        self.assertEqual(payload["initial"]["selected_tier"], "small")
        self.assertEqual(payload["initial"]["reason"], "cheap_first")
        self.assertTrue(payload["escalation"]["escalated"])
        self.assertEqual(payload["escalation"]["selected_tier"], "heavy")

    def test_cli_initial_only(self):
        tiers_path = Path(tempfile.mkdtemp()) / "tiers.json"
        tiers_path.write_text(
            json.dumps(
                [{"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048}]
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable, "-m", "tools.sandrune.cascade_router",
                "--tiers-json", str(tiers_path),
                "--prompt-tokens", "100",
                "--task-class", "default",
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertNotIn("escalation", payload)
        self.assertEqual(payload["initial"]["selected_tier"], "small")


if __name__ == "__main__":
    unittest.main()