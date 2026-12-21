#!/usr/bin/env python3
"""Unit tests for SV-09 cheap-first model cascade router."""

from __future__ import annotations

import json
import math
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
    load_tiers,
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

    def test_overflow_cost_fail_closed(self):
        bad = [CascadeTier(name="x", model="m", cost_per_tok=10**400, max_ctx=1024)]
        with self.assertRaises(ValueError):
            route_initial(bad, prompt_tokens=10)

    def test_duplicate_tier_names_fail_closed(self):
        bad = [
            CascadeTier(name="dup", model="m1", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="dup", model="m2", cost_per_tok=2.0, max_ctx=2048),
        ]
        with self.assertRaises(ValueError):
            route_initial(bad, prompt_tokens=10)

    def test_bad_tier_name_and_model_fail_closed(self):
        bad_cases = [
            CascadeTier(name="   ", model="m", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name=123, model="m", cost_per_tok=1.0, max_ctx=1024),  # type: ignore[arg-type]
            CascadeTier(name="bad\nname", model="m", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="del\x7fname", model="m", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="ok", model="", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="ok", model="  \t ", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="ok", model=42, cost_per_tok=1.0, max_ctx=1024),  # type: ignore[arg-type]
            CascadeTier(name="ok", model="m\x00x", cost_per_tok=1.0, max_ctx=1024),
            CascadeTier(name="ok", model="m\x7fx", cost_per_tok=1.0, max_ctx=1024),
        ]
        for tier in bad_cases:
            with self.assertRaises(ValueError, msg=f"accepted {tier!r}"):
                route_initial([tier], prompt_tokens=10)

    def test_non_positive_max_ctx_fail_closed(self):
        for ctx in (0, -100):
            bad = [CascadeTier(name="x", model="m", cost_per_tok=1.0, max_ctx=ctx)]
            with self.assertRaises(ValueError, msg=f"accepted max_ctx={ctx}"):
                route_initial(bad, prompt_tokens=0)

    def test_force_heavy_tie_break_prefers_larger_max_ctx(self):
        tiers = [
            CascadeTier(name="z_small", model="m1", cost_per_tok=2.0, max_ctx=2048),
            CascadeTier(name="a_large", model="m2", cost_per_tok=2.0, max_ctx=8192),
        ]
        d = route_initial(tiers, prompt_tokens=100, force_heavy=True)
        self.assertEqual(d.selected_tier, "a_large")

    def test_force_heavy_non_bool_fail_closed(self):
        with self.assertRaises(ValueError):
            route_initial(TIERS, prompt_tokens=10, force_heavy=1)  # type: ignore[arg-type]

    def test_invalid_task_class_fail_closed(self):
        for bad_tc in ("", "   ", 123):
            with self.assertRaises(ValueError, msg=f"accepted {bad_tc!r}"):
                route_initial(TIERS, prompt_tokens=10, task_class=bad_tc)  # type: ignore[arg-type]

    def test_negative_zero_cost_normalized(self):
        tiers = [
            CascadeTier(name="free", model="m0", cost_per_tok=-0.0, max_ctx=1024),
            CascadeTier(name="paid", model="m1", cost_per_tok=2.0, max_ctx=1024),
        ]
        d = route_initial(tiers, prompt_tokens=10)
        self.assertEqual(d.est_compute_saved_ratio, 1.0)
        self.assertFalse(math.copysign(1.0, d.est_compute_saved_ratio) < 0)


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

    def test_overflow_confidence_and_threshold_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(TIERS, current_tier="small", confidence=10**400)
        with self.assertRaises(ValueError):
            evaluate_escalation(
                TIERS,
                current_tier="small",
                confidence=0.5,
                thresholds={"default": 10**400},
            )

    def test_invalid_thresholds_fail_closed(self):
        bad_thresholds = [
            "not-a-dict",
            ["bad"],
            {"": 0.5},
            {"   ": 0.5},
            {123: 0.5},
            {"default": float("nan")},
            {"default": float("inf")},
            {"default": True},
            {"default": -0.1},
            {"default": 1.1},
            {"default": "0.5"},
            {"default": None},
            {"unused_key": float("nan")},
        ]
        for th in bad_thresholds:
            with self.assertRaises(ValueError, msg=f"accepted {th!r}"):
                evaluate_escalation(
                    TIERS,
                    current_tier="small",
                    confidence=0.5,
                    thresholds=th,  # type: ignore[arg-type]
                )

    def test_equal_cost_tier_escalation(self):
        tiers = [
            CascadeTier(name="t_large", model="m2", cost_per_tok=1.0, max_ctx=8192),
            CascadeTier(name="t_small", model="m1", cost_per_tok=1.0, max_ctx=2048),
        ]
        d = evaluate_escalation(
            tiers, current_tier="t_small", confidence=0.1, prompt_tokens=100
        )
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "t_large")
        d_top = evaluate_escalation(
            tiers, current_tier="t_large", confidence=0.1, prompt_tokens=100
        )
        self.assertFalse(d_top.escalated)
        self.assertEqual(d_top.reason, "at_top_tier")

    def test_undersized_current_tier_escalates(self):
        d = evaluate_escalation(
            TIERS,
            current_tier="small",
            confidence=1.0,
            prompt_tokens=3000,
        )
        self.assertTrue(d.escalated)
        self.assertEqual(d.selected_tier, "mid")

    def test_invalid_finish_reason_and_task_class_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(
                TIERS,
                current_tier="small",
                confidence=0.5,
                finish_reason=123,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            evaluate_escalation(
                TIERS,
                current_tier="small",
                confidence=0.5,
                task_class="  ",
            )

    def test_unknown_non_str_current_tier_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_escalation(
                TIERS,
                current_tier=None,  # type: ignore[arg-type]
                confidence=0.5,
            )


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


class TestLoadTiers(unittest.TestCase):
    def test_rejects_json_non_finite_constants(self):
        for raw in (
            '[{"name":"a","model":"m","cost_per_tok":NaN,"max_ctx":1024}]',
            '[{"name":"a","model":"m","cost_per_tok":Infinity,"max_ctx":1024}]',
            '[{"name":"a","model":"m","cost_per_tok":-Infinity,"max_ctx":1024}]',
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "tiers.json"
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"accepted {raw}"):
                    load_tiers(path)

    def test_rejects_overflow_json_integer_cost(self):
        huge = "1" + "0" * 400
        raw = f'[{{"name":"a","model":"m","cost_per_tok":{huge},"max_ctx":1024}}]'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiers.json"
            path.write_text(raw, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tiers(path)

    def test_rejects_missing_required_keys_with_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiers.json"
            path.write_text(json.dumps([{"name": "a"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tiers(path)

    def test_rejects_coerced_types_and_nulls(self):
        bad_entries = [
            {"name": 123, "model": "m", "cost_per_tok": 1.0, "max_ctx": 1024},
            {"name": "a", "model": None, "cost_per_tok": 1.0, "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": "1.0", "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": True, "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": 1024.0},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": "1024"},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": True},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": 0},
        ]
        for entry in bad_entries:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "tiers.json"
                path.write_text(json.dumps([entry]), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"accepted {entry!r}"):
                    load_tiers(path)

    def test_normalizes_negative_zero_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiers.json"
            path.write_text(
                '[{"name":"a","model":"m","cost_per_tok":-0.0,"max_ctx":1024}]',
                encoding="utf-8",
            )
            loaded = load_tiers(path)
            self.assertEqual(loaded[0].cost_per_tok, 0.0)
            self.assertFalse(math.copysign(1.0, loaded[0].cost_per_tok) < 0)


class TestCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.cascade_router", *args],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[2]),
        )

    def test_cli_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiers_path = Path(tmp) / "tiers.json"
            tiers_path.write_text(
                json.dumps(
                    [
                        {"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048},
                        {"name": "heavy", "model": "m2", "cost_per_tok": 8.0, "max_ctx": 8192},
                    ]
                ),
                encoding="utf-8",
            )
            proc = self._run_cli(
                "--tiers-json", str(tiers_path),
                "--prompt-tokens", "512",
                "--task-class", "code",
                "--confidence", "0.5",
                "--json",
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], SCHEMA)
        self.assertEqual(payload["initial"]["selected_tier"], "small")
        self.assertEqual(payload["initial"]["reason"], "cheap_first")
        self.assertTrue(payload["escalation"]["escalated"])
        self.assertEqual(payload["escalation"]["selected_tier"], "heavy")

    def test_cli_initial_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiers_path = Path(tmp) / "tiers.json"
            tiers_path.write_text(
                json.dumps(
                    [{"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048}]
                ),
                encoding="utf-8",
            )
            proc = self._run_cli(
                "--tiers-json", str(tiers_path),
                "--prompt-tokens", "100",
                "--task-class", "default",
                "--json",
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertNotIn("escalation", payload)
        self.assertEqual(payload["initial"]["selected_tier"], "small")

    def test_cli_error_returns_exit_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_path = Path(tmp) / "missing.json"
            proc_missing = self._run_cli(
                "--tiers-json", str(missing_path),
                "--prompt-tokens", "10",
            )
            self.assertEqual(proc_missing.returncode, 2)
            self.assertIn("ERROR:", proc_missing.stderr)
            self.assertNotIn("Traceback", proc_missing.stderr)

            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00")
            proc_utf8 = self._run_cli(
                "--tiers-json", str(bad_utf8),
                "--prompt-tokens", "10",
            )
            self.assertEqual(proc_utf8.returncode, 2)
            self.assertIn("ERROR:", proc_utf8.stderr)
            self.assertNotIn("Traceback", proc_utf8.stderr)

            nan_json = Path(tmp) / "nan.json"
            nan_json.write_text(
                '[{"name":"a","model":"m","cost_per_tok":NaN,"max_ctx":1024}]',
                encoding="utf-8",
            )
            proc_nan = self._run_cli(
                "--tiers-json", str(nan_json),
                "--prompt-tokens", "10",
                "--json",
            )
            self.assertEqual(proc_nan.returncode, 2)
            self.assertIn("ERROR:", proc_nan.stderr)
            self.assertNotIn("Traceback", proc_nan.stderr)

            huge_json = Path(tmp) / "huge.json"
            huge_json.write_text(
                '[{"name":"a","model":"m","cost_per_tok":1' + ("0" * 400) + ',"max_ctx":1024}]',
                encoding="utf-8",
            )
            proc_huge = self._run_cli(
                "--tiers-json", str(huge_json),
                "--prompt-tokens", "10",
                "--json",
            )
            self.assertEqual(proc_huge.returncode, 2)
            self.assertIn("ERROR:", proc_huge.stderr)
            self.assertNotIn("Traceback", proc_huge.stderr)

            ok_json = Path(tmp) / "ok.json"
            ok_json.write_text(
                json.dumps(
                    [{"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": 1024}]
                ),
                encoding="utf-8",
            )
            proc_conf = self._run_cli(
                "--tiers-json", str(ok_json),
                "--prompt-tokens", "10",
                "--confidence", "nan",
                "--json",
            )
            self.assertEqual(proc_conf.returncode, 2)
            self.assertIn("ERROR:", proc_conf.stderr)
            self.assertNotIn("Traceback", proc_conf.stderr)


if __name__ == "__main__":
    unittest.main()
