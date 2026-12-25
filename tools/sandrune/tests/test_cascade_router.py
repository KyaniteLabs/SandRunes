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

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune.cascade_router import (  # noqa: E402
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


class TestRouteInitial(unittest.TestCase):
    def test_constants_and_happy_paths(self):
        self.assertEqual((SCHEMA, DEFAULT_THRESHOLDS["math"]), ("sandrune.cascade_router_sv09.v1", 0.82))
        d = route_initial(TIERS, prompt_tokens=100)
        self.assertIsInstance(d, CascadeDecision)
        self.assertEqual(set(d.__dict__), {"selected_tier", "model", "escalated", "reason", "confidence", "threshold", "task_class", "est_compute_saved_ratio"})
        self.assertEqual((d.selected_tier, d.reason, d.escalated, d.threshold), ("small", "cheap_first", False, DEFAULT_THRESHOLDS["default"]))
        self.assertAlmostEqual(d.est_compute_saved_ratio, 1.0 - 1.0 / 8.0)

        self.assertEqual(route_initial(TIERS, prompt_tokens=3000).selected_tier, "mid")
        self.assertEqual(route_initial(TIERS, prompt_tokens=10, task_class="code").threshold, 0.78)

        hf = route_initial(TIERS, prompt_tokens=100, force_heavy=True)
        self.assertEqual((hf.selected_tier, hf.reason, hf.est_compute_saved_ratio), ("heavy", "forced_heavy", 0.0))

        free = route_initial([CascadeTier("free", "m0", 0.0, 1024), CascadeTier("paid", "m1", 0.0, 1024)], prompt_tokens=10)
        self.assertEqual((free.selected_tier, free.est_compute_saved_ratio), ("free", 0.0))

        ties = route_initial([CascadeTier("z_small", "m1", 2.0, 2048), CascadeTier("a_large", "m2", 2.0, 8192)], prompt_tokens=100, force_heavy=True)
        self.assertEqual(ties.selected_tier, "a_large")

        nz = route_initial([CascadeTier("free", "m0", -0.0, 1024), CascadeTier("paid", "m1", 2.0, 1024)], prompt_tokens=10)
        self.assertEqual((nz.est_compute_saved_ratio, math.copysign(1.0, nz.est_compute_saved_ratio) < 0), (1.0, False))

    def test_route_initial_fail_closed(self):
        cases = [
            ([], 10, {}), (TIERS, -1, {}), (TIERS, True, {}), (TIERS, 100000, {}),
            ([CascadeTier("x", "m", float("nan"), 1024)], 10, {}),
            ([CascadeTier("x", "m", True, 1024)], 10, {}),
            ([CascadeTier("x", "m", -0.5, 1024)], 10, {}),
            ([CascadeTier("x", "m", 10**400, 1024)], 10, {}),
            ([CascadeTier("dup", "m1", 1.0, 1024), CascadeTier("dup", "m2", 2.0, 2048)], 10, {}),
            (TIERS, 10, {"force_heavy": 1}),
        ]
        for name in ("   ", 123, "bad\nname", "del\x7fname"):
            cases.append(([CascadeTier(name, "m", 1.0, 1024)], 10, {}))
        for model in ("", "  \t ", 42, "m\x00x", "m\x7fx"):
            cases.append(([CascadeTier("ok", model, 1.0, 1024)], 10, {}))
        for ctx in (0, -100):
            cases.append(([CascadeTier("x", "m", 1.0, ctx)], 0, {}))
        for tc in ("", "   ", 123):
            cases.append((TIERS, 10, {"task_class": tc}))

        def check(c):
            tiers, ptoks, kw = c
            with self.assertRaises(ValueError):
                route_initial(tiers, prompt_tokens=ptoks, **kw)

        _ts.run_table_subtests(self, cases, check, label_fn=lambda c: repr(c)[:60])


class TestEvaluateEscalation(unittest.TestCase):
    def test_escalation_matrix(self):
        cases = [
            (TIERS, dict(current_tier="small", confidence=0.5), True, "mid", None),
            (TIERS, dict(current_tier="small", confidence=1.0, schema_valid=False), True, "mid", None),
            (TIERS, dict(current_tier="small", confidence=1.0, finish_reason="length"), True, "mid", None),
            (TIERS, dict(current_tier="small", confidence=0.9), False, None, "confidence_ok"),
            (TIERS, dict(current_tier="heavy", confidence=0.1, finish_reason="length"), False, "heavy", "at_top_tier"),
            (TIERS, dict(current_tier="small", confidence=0.1, prompt_tokens=3000), True, "mid", None),
            (TIERS, dict(current_tier="small", confidence=1.0, prompt_tokens=3000), True, "mid", None),
            (TIERS, dict(current_tier="small", confidence=0.7, thresholds={"default": 0.9}), True, None, None),
            ([CascadeTier("small", "m1", 1.0, 1024), CascadeTier("big", "m2", 9.0, 512)],
             dict(current_tier="small", confidence=0.0, prompt_tokens=2000), False, None, "at_top_tier"),
            ([CascadeTier("t_large", "m2", 1.0, 8192), CascadeTier("t_small", "m1", 1.0, 2048)],
             dict(current_tier="t_small", confidence=0.1, prompt_tokens=100), True, "t_large", None),
            ([CascadeTier("t_large", "m2", 1.0, 8192), CascadeTier("t_small", "m1", 1.0, 2048)],
             dict(current_tier="t_large", confidence=0.1, prompt_tokens=100), False, None, "at_top_tier"),
        ]
        for tiers, kw, esc, sel, reason in cases:
            with self.subTest(kw=kw):
                d = evaluate_escalation(tiers, **kw)
                self.assertEqual(d.escalated, esc)
                if sel is not None:
                    self.assertEqual(d.selected_tier, sel)
                if reason is not None:
                    self.assertEqual(d.reason, reason)

    def test_escalation_fail_closed(self):
        bad_kw = [
            dict(current_tier="small", confidence=float("nan")),
            dict(current_tier="small", confidence=float("inf")),
            dict(current_tier="small", confidence=True),
            dict(current_tier="small", confidence=1.5),
            dict(current_tier="small", confidence=-0.1),
            dict(current_tier="small", confidence=10**400),
            dict(current_tier="ghost", confidence=0.5),
            dict(current_tier="small", confidence=0.5, finish_reason=123),
            dict(current_tier="small", confidence=0.5, task_class="  "),
            dict(current_tier=None, confidence=0.5),
        ]
        for th in ("not-a-dict", ["bad"], {"": 0.5}, {"   ": 0.5}, {123: 0.5},
                   {"default": float("nan")}, {"default": float("inf")}, {"default": True},
                   {"default": -0.1}, {"default": 1.1}, {"default": "0.5"},
                   {"default": None}, {"unused_key": float("nan")}, {"default": 10**400}):
            bad_kw.append(dict(current_tier="small", confidence=0.5, thresholds=th))

        for kw in bad_kw:
            with self.subTest(kw=repr(kw)[:60]), self.assertRaises(ValueError):
                evaluate_escalation(TIERS, **kw)


class TestLoadTiersAndCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "tools.sandrune.cascade_router", *args], capture_output=True, text=True, cwd=str(_ts.REPO_ROOT))

    def test_load_tiers_validation_and_norm(self):
        bad_raws = [
            '[{"name":"a","model":"m","cost_per_tok":NaN,"max_ctx":1024}]',
            '[{"name":"a","model":"m","cost_per_tok":Infinity,"max_ctx":1024}]',
            '[{"name":"a","model":"m","cost_per_tok":-Infinity,"max_ctx":1024}]',
            '[{"name":"a","model":"m","cost_per_tok":1' + "0" * 400 + ',"max_ctx":1024}]',
            json.dumps([{"name": "a"}]),
        ]
        for entry in (
            {"name": 123, "model": "m", "cost_per_tok": 1.0, "max_ctx": 1024},
            {"name": "a", "model": None, "cost_per_tok": 1.0, "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": "1.0", "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": True, "max_ctx": 1024},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": 1024.0},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": "1024"},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": True},
            {"name": "a", "model": "m", "cost_per_tok": 1.0, "max_ctx": 0},
        ):
            bad_raws.append(json.dumps([entry]))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiers.json"
            for raw in bad_raws:
                with self.subTest(raw=raw[:60]):
                    p.write_text(raw, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_tiers(p)
            p.write_text('[{"name":"a","model":"m","cost_per_tok":-0.0,"max_ctx":1024}]', encoding="utf-8")
            loaded = load_tiers(p)
            self.assertEqual((loaded[0].cost_per_tok, math.copysign(1.0, loaded[0].cost_per_tok) < 0), (0.0, False))

    def test_cli_roundtrips_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "tiers.json"
            tp.write_text(json.dumps([{"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048},
                                      {"name": "heavy", "model": "m2", "cost_per_tok": 8.0, "max_ctx": 8192}]), encoding="utf-8")
            proc = self._run_cli("--tiers-json", str(tp), "--prompt-tokens", "512", "--task-class", "code", "--confidence", "0.5", "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pl = json.loads(proc.stdout)
            self.assertEqual((pl["schema"], pl["initial"]["selected_tier"], pl["initial"]["reason"], pl["escalation"]["escalated"], pl["escalation"]["selected_tier"]),
                             (SCHEMA, "small", "cheap_first", True, "heavy"))

            tp.write_text(json.dumps([{"name": "small", "model": "m1", "cost_per_tok": 1.0, "max_ctx": 2048}]), encoding="utf-8")
            p2 = self._run_cli("--tiers-json", str(tp), "--prompt-tokens", "100", "--task-class", "default", "--json")
            self.assertEqual(p2.returncode, 0, p2.stderr)
            pl2 = json.loads(p2.stdout)
            self.assertTrue("escalation" not in pl2 and pl2["initial"]["selected_tier"] == "small")

            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00")
            nan_p = Path(tmp) / "nan.json"
            nan_p.write_text('[{"name":"a","model":"m","cost_per_tok":NaN,"max_ctx":1024}]', encoding="utf-8")
            huge_p = Path(tmp) / "huge.json"
            huge_p.write_text('[{"name":"a","model":"m","cost_per_tok":1' + ("0" * 400) + ',"max_ctx":1024}]', encoding="utf-8")
            for args in (
                ("--tiers-json", str(Path(tmp) / "missing.json"), "--prompt-tokens", "10"),
                ("--tiers-json", str(bad_utf8), "--prompt-tokens", "10"),
                ("--tiers-json", str(nan_p), "--prompt-tokens", "10", "--json"),
                ("--tiers-json", str(huge_p), "--prompt-tokens", "10", "--json"),
                ("--tiers-json", str(tp), "--prompt-tokens", "10", "--confidence", "nan", "--json"),
            ):
                with self.subTest(args=args[1]):
                    err = self._run_cli(*args)
                    self.assertTrue(err.returncode == 2 and "ERROR:" in err.stderr and "Traceback" not in err.stderr)


if __name__ == "__main__":
    unittest.main()
