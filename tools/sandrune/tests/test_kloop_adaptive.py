#!/usr/bin/env python3
"""
Unit, adversarial, and CLI regression tests for tools/sandrune/kloop_adaptive.py (MO-08).

Covers:
  1. Deterministic plan selection (easy/medium/hard tiers) and env var pinning.
  2. min/max pass clamping and deterministic fallback onto a plan subset.
  3. stability_k anti-flip-flop early exit (identical top-1 token ID required).
  4. compute_multiplier > 1.0x on easy tokens, full depth on hard tokens.
  5. Fail-closed rejection of bool/NaN/Inf/10**400/invalid JSON/invalid UTF-8.
  6. CLI --json round-trips and exit-2 without tracebacks.

Run under both normal and -O modes:
  python3 -m unittest -v tools.sandrune.test_kloop_adaptive
  python3 -O -m unittest -v tools.sandrune.test_kloop_adaptive
"""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parents[1]
_REPO = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import kloop_adaptive as ka  # noqa: E402

EASY = {"top1_token_id": 7, "top1": 0.95, "top2": 0.04}
HARD = {"top1_token_id": 3, "top1": 0.45, "top2": 0.35}


def _run_cli(*argv: str, text_input: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.sandrune.kloop_adaptive", *argv],
        cwd=str(_REPO), text=True, capture_output=True, timeout=180, input=text_input,
    )


def _run_main(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = ka.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestPlanSelection(unittest.TestCase):
    def test_easy_medium_hard_deterministic_mapping(self) -> None:
        easy = ka.select_kloop_plan({"task_class": "chat", "prompt_tokens": 120}, plans=3)
        medium = ka.select_kloop_plan({"task_class": "summarization", "prompt_tokens": 1024}, plans=3)
        hard = ka.select_kloop_plan({"task_class": "reasoning", "prompt_tokens": 4096}, plans=3)

        self.assertEqual((easy.plan_index, easy.plan_name, easy.pass_spec), (0, "easy", "tier=0"))
        self.assertEqual((medium.plan_index, medium.plan_name, medium.pass_spec), (1, "medium", "tier=1"))
        self.assertEqual((hard.plan_index, hard.plan_name, hard.pass_spec), (2, "hard", "tier=2"))
        self.assertEqual(ka.SCHEMA, "sandrune.kloop_adaptive_mo08.v1")
        self.assertEqual(easy.to_dict()["schema"], ka.SCHEMA)

        for feats in ({"task_class": "chat", "prompt_tokens": 120}, {"task_class": "math", "prompt_tokens": 9000}):
            first = ka.select_kloop_plan(feats, plans=[0, 1, 2])
            for _ in range(5):
                self.assertEqual(ka.select_kloop_plan(feats, plans=[0, 1, 2]), first)
        self.assertEqual(easy, ka.select_kloop_plan({"task_class": "Chat ", "prompt_tokens": 120}, plans="easy,medium,hard"))

    def test_env_vars_pin_spec_idx_and_passes(self) -> None:
        plan = ka.select_kloop_plan({"task_class": "code", "prompt_tokens": 4096, "has_code_or_math": True}, plans=3)
        self.assertEqual(plan.env, {
            "MINICPM5_LOOP_PASS_SPEC": "tier=2",
            "MINICPM5_LOOP_PLAN_IDX": "2",
            "MINICPM5_LOOP_PASSES": "8",
        })
        self.assertEqual(plan.loop_passes, 8)
        medium = ka.select_kloop_plan({"task_class": "summarization", "prompt_tokens": 1024}, plans=3)
        self.assertEqual(medium.env["MINICPM5_LOOP_PASS_SPEC"], "tier=1")
        self.assertEqual(medium.env["MINICPM5_LOOP_PLAN_IDX"], "1")
        self.assertEqual(medium.env["MINICPM5_LOOP_PASSES"], "4")
        self.assertEqual(ka.select_kloop_plan({"task_class": "chat", "prompt_tokens": 10}, plans=3).env["MINICPM5_LOOP_PASSES"], "2")

    def test_pass_clamping_to_min_max_bounds(self) -> None:
        feats = {"task_class": "chat", "prompt_tokens": 10}
        raised = ka.select_kloop_plan(feats, plans=3, min_passes=4, max_passes=8)
        self.assertEqual((raised.plan_index, raised.loop_passes), (0, 4))
        lowered = ka.select_kloop_plan({"task_class": "math", "prompt_tokens": 10}, plans=3, min_passes=1, max_passes=3)
        self.assertEqual((lowered.plan_index, lowered.loop_passes), (2, 3))
        pinned = ka.select_kloop_plan(feats, plans=3, min_passes=5, max_passes=5)
        self.assertEqual(pinned.loop_passes, 5)
        self.assertEqual(ka.select_kloop_plan(feats, plans=3, min_passes=1, max_passes=1).env["MINICPM5_LOOP_PASSES"], "1")

    def test_features_raise_tier_monotonically(self) -> None:
        base = {"task_class": "chat", "prompt_tokens": 100}
        self.assertEqual(ka.select_kloop_plan(base, plans=3).plan_index, 0)
        with_entropy = dict(base, entropy_hint=0.9, prompt_tokens=1024)
        self.assertEqual(ka.select_kloop_plan(with_entropy, plans=3).plan_index, 1)
        low_entropy = dict(base, prompt_tokens=1024, entropy_hint=0.1)
        self.assertLess(ka.select_kloop_plan(low_entropy, plans=3).score,
                        ka.select_kloop_plan(dict(base, prompt_tokens=1024), plans=3).score)
        code_flag = dict(base, has_code_or_math=True)
        self.assertEqual(ka.select_kloop_plan(code_flag, plans=3).score, ka.select_kloop_plan(base, plans=3).score + 2)
        long_prompt = dict(base, prompt_tokens=9000)
        self.assertEqual(ka.select_kloop_plan(long_prompt, plans=3).plan_index, 1)
        self.assertEqual(ka.select_kloop_plan(dict(base, prompt_tokens=257), plans=3).score,
                         ka.select_kloop_plan(dict(base, prompt_tokens=2048), plans=3).score)

    def test_plan_subset_fallback_is_deterministic(self) -> None:
        hard_feats = {"task_class": "math", "prompt_tokens": 4096}
        self.assertEqual(ka.select_kloop_plan(hard_feats, plans=[0, 1]).plan_index, 1)
        self.assertEqual(ka.select_kloop_plan(hard_feats, plans=["easy", "medium"]).plan_index, 1)
        self.assertEqual(ka.select_kloop_plan(hard_feats, plans=[0]).plan_index, 0)
        easy_feats = {"task_class": "chat", "prompt_tokens": 10}
        self.assertEqual(ka.select_kloop_plan(easy_feats, plans=[1, 2]).plan_index, 1)
        self.assertEqual(ka.select_kloop_plan(easy_feats, plans=["tier=2"]).plan_index, 2)
        self.assertEqual(ka.select_kloop_plan(easy_feats, plans="tier=1").pass_spec, "tier=1")
        fixed = ka.select_kloop_plan(easy_feats, plans=1)
        self.assertEqual((fixed.plan_index, fixed.pass_spec, fixed.env["MINICPM5_LOOP_PLAN_IDX"]), (0, "fixed", "0"))
        self.assertEqual(fixed, ka.select_kloop_plan(easy_feats, plans=[0]))
        self.assertTrue(any("fell back" in r for r in ka.select_kloop_plan(hard_feats, plans=[0, 1]).reasons))

    def test_pass_bounds_fail_closed(self) -> None:
        feats = {"task_class": "chat", "prompt_tokens": 10}
        for kwargs in (
            {"min_passes": 4, "max_passes": 2},
            {"min_passes": 0}, {"max_passes": 0},
            {"min_passes": -1}, {"max_passes": -8},
            {"min_passes": True}, {"max_passes": False},
            {"min_passes": 1.0}, {"max_passes": 2.5},
            {"min_passes": 1, "max_passes": ka.MAX_LOOP_PASSES + 1},
            {"max_passes": float("nan")}, {"min_passes": 10 ** 400},
        ):
            with self.subTest(kwargs=str(kwargs)[:60]):
                with self.assertRaises(ValueError):
                    ka.select_kloop_plan(feats, plans=3, **kwargs)
        with self.assertRaises(OverflowError):
            ka.select_kloop_plan(feats, plans=3, min_passes=10 ** 400)

    def test_hostile_features_rejected(self) -> None:
        good = {"task_class": "chat", "prompt_tokens": 10}
        hostile = [
            "chat", None, [], 42,
            {}, {"task_class": "chat"}, {"prompt_tokens": 10},
            dict(good, task_class=""), dict(good, task_class="hexadecimal-astrology"),
            dict(good, task_class=7), dict(good, prompt_tokens=True), dict(good, prompt_tokens=1.5),
            dict(good, prompt_tokens=-1), dict(good, prompt_tokens=10 ** 400),
            dict(good, prompt_tokens=ka.MAX_PROMPT_TOKENS + 1),
            dict(good, entropy_hint=float("nan")), dict(good, entropy_hint=float("inf")),
            dict(good, entropy_hint=-0.01), dict(good, entropy_hint=1.5),
            dict(good, entropy_hint=True), dict(good, entropy_hint="0.3"), dict(good, entropy_hint=10 ** 400),
            dict(good, has_code_or_math=1), dict(good, has_code_or_math="yes"), dict(good, has_code_or_math=0),
            dict(good, task_class="chat\n"), dict(good, task_class="\tchat"),
            dict(good, task_class="chat\r"), dict(good, task_class="chat\x00"),
            dict(good, task_class="chat\x7f"),
            dict(good, unknown_key=1),
        ]
        for item in hostile:
            with self.subTest(item=str(item)[:70]):
                with self.assertRaises(ValueError):
                    ka.select_kloop_plan(item, plans=3)
        with self.assertRaises(OverflowError):
            ka.select_kloop_plan(dict(good, entropy_hint=10 ** 400), plans=3)

    def test_hostile_plans_rejected(self) -> None:
        feats = {"task_class": "chat", "prompt_tokens": 10}
        for plans in (True, False, 0, 2, 4, -3, 3.0, "", "0,,1", ",,", " ", [], [[]], [3], [-1], ["insane"], ["tier=3"], [True], [None], [1.0], {"0": 1},
                      "easy\n", "0,1\r", ["medium\t"], ["hard\x00"], ["easy\x7f"]):
            with self.subTest(plans=repr(plans)):
                with self.assertRaises(ValueError):
                    ka.select_kloop_plan(feats, plans=plans)
        self.assertEqual(ka.select_kloop_plan(feats, plans=[2, 0, 1, 0]).plan_index, 0)


class TestAdaptiveLoopController(unittest.TestCase):
    def test_early_exit_requires_stability_k_consecutive_passes(self) -> None:
        ctl = ka.AdaptiveLoopController(2, 8, stability_k=3)
        decisions = [ctl.observe(EASY).exited for _ in range(3)]
        self.assertEqual(decisions, [False, False, True])
        self.assertEqual(ctl.pass_index, 3)

        strict = ka.AdaptiveLoopController(1, 8, stability_k=8)
        exits = [strict.observe(EASY).exited for _ in range(8)]
        self.assertEqual(exits, [False] * 7 + [True])

    def test_stability_k_blocks_flip_flop_exit(self) -> None:
        flip = [{"top1_token_id": 10, "top1": 0.95, "top2": 0.04}, {"top1_token_id": 11, "top1": 0.96, "top2": 0.03}]
        k2 = ka.AdaptiveLoopController(1, 8, stability_k=2)
        self.assertEqual([d.exited for d in (k2.observe(flip[0]), k2.observe(flip[1]))], [False, False])
        self.assertTrue(k2.observe(flip[1]).exited)
        self.assertEqual(k2.pass_index, 3)

        k1 = ka.AdaptiveLoopController(1, 8, stability_k=1)
        self.assertTrue(k1.observe(flip[0]).exited)
        k1.reset()
        self.assertTrue(k1.observe(flip[1]).exited)

        seesaw = ka.AdaptiveLoopController(1, 8, stability_k=2)
        for _ in range(4):
            seesaw.observe(flip[0])
            self.assertFalse(seesaw.observe(flip[1]).exited)

    def test_top1_token_id_must_be_identical(self) -> None:
        ctl = ka.AdaptiveLoopController(1, 4, stability_k=2)
        a = dict(EASY, top1_token_id=1)
        b = dict(EASY, top1_token_id=2)
        self.assertEqual(ctl.simulate_token([a, b, a, b]), (4, None))
        self.assertEqual(ctl.simulate_token([a, b, b, b]), (3, 3))
        self.assertEqual(ctl.passes_saved, 4 + 4 - 4 - 3)

    def test_confidence_break_resets_stability_run(self) -> None:
        ctl = ka.AdaptiveLoopController(1, 8, stability_k=2)
        self.assertEqual(ctl.simulate_token([EASY, HARD, EASY, EASY, EASY]), (4, 4))

        ctl = ka.AdaptiveLoopController(1, 8, stability_k=2)
        low_margin = {"top1_token_id": 7, "top1": 0.55, "top2": 0.44}
        self.assertEqual(ctl.simulate_token([low_margin] * 8), (8, None))
        high_entropy = {"top1_token_id": 7, "margin": 0.9, "entropy": 0.51}
        self.assertEqual(ctl.simulate_token([high_entropy] * 8), (8, None))
        self.assertEqual(ctl.passes_saved, 0)

    def test_min_passes_floor(self) -> None:
        ctl = ka.AdaptiveLoopController(3, 6, stability_k=1)
        self.assertEqual(ctl.simulate_token(EASY), (3, 3))
        self.assertEqual(ctl.simulate_token(HARD), (6, None))
        self.assertEqual(ctl.compute_multiplier, 6 / 4.5)
        self.assertEqual(ctl.history, (3, 6))

    def test_observe_lifecycle_errors(self) -> None:
        ctl = ka.AdaptiveLoopController(1, 2, stability_k=1)
        with self.assertRaises(ValueError):
            ctl.finish_token()
        self.assertTrue(ctl.observe(EASY).exited)
        with self.assertRaises(ValueError):
            ctl.observe(EASY)
        ctl.reset()
        ctl.observe(HARD)
        ctl.observe(HARD)
        with self.assertRaises(ValueError):
            ctl.observe(HARD)
        self.assertEqual(ctl.finish_token(), 2)
        self.assertEqual(ctl.pass_index, 0)

    def test_top2_residual_mass_and_logits(self) -> None:
        spread = {"top1_token_id": 7, "top1": 0.5, "top2": 0.05}
        decision = ka.AdaptiveLoopController(1, 8, stability_k=1).observe(spread)
        self.assertAlmostEqual(decision.margin, 0.45)
        self.assertGreater(decision.entropy, 0.5)
        self.assertFalse(decision.confident)

        probs = {"top1_token_id": 7, "probs": [0.95, 0.04, 0.01]}
        logits = {"top1_token_id": 7, "logits": [math.log(0.95), math.log(0.04), math.log(0.01)]}
        a = ka.AdaptiveLoopController(1, 8).observe(probs)
        b = ka.AdaptiveLoopController(1, 8).observe(logits)
        self.assertAlmostEqual(a.margin, 0.91)
        self.assertAlmostEqual(a.entropy, b.entropy, places=9)
        self.assertAlmostEqual(a.entropy, b.entropy)
        self.assertTrue(a.confident and b.confident)
        self.assertAlmostEqual(ka.normalized_entropy([0.5, 0.5]), 1.0)
        self.assertEqual(ka.normalized_entropy([1.0, 0.0]), 0.0)

    def test_unsorted_logits_and_probs_margin(self) -> None:
        asc_logits = {"top1_token_id": 7, "logits": [1.0, 2.0, 3.0]}
        desc_logits = {"top1_token_id": 7, "logits": [3.0, 2.0, 1.0]}
        d_asc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe(asc_logits)
        d_desc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe(desc_logits)
        self.assertAlmostEqual(d_asc.margin, d_desc.margin, places=12)
        self.assertGreater(d_asc.margin, 0.0)
        self.assertAlmostEqual(d_asc.margin, 0.4205126455200269, places=6)
        self.assertAlmostEqual(d_asc.entropy, d_desc.entropy, places=12)

        asc_probs = {"top1_token_id": 7, "probs": [0.01, 0.04, 0.95]}
        desc_probs = {"top1_token_id": 7, "probs": [0.95, 0.04, 0.01]}
        p_asc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe(asc_probs)
        p_desc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe(desc_probs)
        self.assertAlmostEqual(p_asc.margin, 0.91, places=12)
        self.assertAlmostEqual(p_asc.margin, p_desc.margin, places=12)
        self.assertAlmostEqual(p_asc.entropy, p_desc.entropy, places=12)

    def test_entropy_override_rejected_for_non_margin_forms(self) -> None:
        for obs in (
            {"top1_token_id": 7, "top1": 0.5, "top2": 0.05, "entropy": 0.0},
            {"top1_token_id": 7, "probs": [0.5, 0.05], "entropy": 0.0},
            {"top1_token_id": 7, "logits": [1.0, 2.0, 3.0], "entropy": 0.0},
        ):
            with self.subTest(obs=obs):
                with self.assertRaises(ka.KloopAdaptiveError):
                    ka.AdaptiveLoopController(1, 8, stability_k=1).observe(obs)

    def test_observation_fail_closed(self) -> None:
        bad = [
            None, "x", [], {}, {"top1": 0.9, "top2": 0.1},
            {"top1_token_id": True, "top1": 0.9, "top2": 0.1},
            {"top1_token_id": -1, "top1": 0.9, "top2": 0.1},
            {"top1_token_id": 1.0, "top1": 0.9, "top2": 0.1},
            {"top1_token_id": 1, "top1": 0.9},
            {"top1_token_id": 1, "top1": 0.9, "top2": 0.3},
            {"top1_token_id": 1, "top1": 0.9, "top2": float("nan")},
            {"top1_token_id": 1, "top1": 0.9, "top2": float("inf")},
            {"top1_token_id": 1, "top1": 0.9, "top2": 10 ** 400},
            {"top1_token_id": 1, "top1": True, "top2": 0.1},
            {"top1_token_id": 1, "top1": 1.2, "top2": 0.0},
            {"top1_token_id": 1, "probs": [0.5]},
            {"top1_token_id": 1, "probs": "0.5,0.5"},
            {"top1_token_id": 1, "probs": [0.6, 0.6]},
            {"top1_token_id": 1, "probs": [-0.1, 0.6]},
            {"top1_token_id": 1, "probs": [0.0, 0.0]},
            {"top1_token_id": 1, "logits": [1.0]},
            {"top1_token_id": 1, "logits": [1.0, float("nan")]},
            {"top1_token_id": 1, "margin": 0.9},
            {"top1_token_id": 1, "margin": 0.9, "entropy": 1.5},
            {"top1_token_id": 1, "margin": 2.0, "entropy": 0.1},
            {"top1_token_id": 1, "margin": 0.9, "entropy": 0.1, "probs": [0.9, 0.1]},
            {"top1_token_id": 1, "top1": 0.9, "top2": 0.1, "margin": 0.9, "entropy": 0.1},
        ]
        for obs in bad:
            with self.subTest(obs=str(obs)[:70]):
                with self.assertRaises(ValueError):
                    ka.AdaptiveLoopController(1, 8).observe(obs)
        with self.assertRaises(OverflowError):
            ka.AdaptiveLoopController(1, 8).observe({"top1_token_id": 1, "margin": 10 ** 400, "entropy": 0.1})

    def test_constructor_fail_closed(self) -> None:
        for args in (
            (0, 8), (1, 0), (-1, 8), (1, -1), (4, 2), (True, 8), (1, True), (1.0, 8), (1, 8.0),
            (1, ka.MAX_LOOP_PASSES + 1), (10 ** 400, 8),
            (1, 8, float("nan")), (1, 8, float("inf")), (1, 8, -0.1), (1, 8, 1.1), (1, 8, True),
            (1, 8, 0.25, float("nan")), (1, 8, 0.25, -1.0), (1, 8, 0.25, 0.5, 0), (1, 8, 0.25, 0.5, True),
            (1, 8, 0.25, 0.5, 2.0), (1, 8, 10 ** 400, 0.5),
        ):
            with self.subTest(args=str(args)[:60]):
                with self.assertRaises(ValueError):
                    ka.AdaptiveLoopController(*args)
        with self.assertRaises(OverflowError):
            ka.AdaptiveLoopController(1, 8, 0.25, 10 ** 400)
        ctl = ka.AdaptiveLoopController(1, 8)
        self.assertEqual((ctl.min_passes, ctl.max_passes, ctl.margin_threshold, ctl.entropy_threshold, ctl.stability_k),
                         (1, 8, 0.25, 0.5, 2))
        self.assertIsNone(ctl.compute_multiplier)
        self.assertEqual(ctl.passes_saved, 0)

    def test_compute_multiplier_easy_vs_hard(self) -> None:
        easy = ka.AdaptiveLoopController(1, 8).simulate_sequence([EASY, EASY, dict(EASY, top1_token_id=9)])
        self.assertEqual((easy["passes_run"], easy["passes_budget"], easy["passes_saved"]), (6, 24, 18))
        self.assertEqual(easy["mean_passes_run"], 2.0)
        self.assertEqual(easy["compute_multiplier"], 4.0)
        self.assertEqual((easy["early_exit_tokens"], easy["full_depth_tokens"], easy["early_exit_rate"]), (3, 0, 1.0))
        self.assertGreater(easy["compute_multiplier"], 1.0)

        hard = ka.AdaptiveLoopController(1, 8).simulate_sequence([[HARD] * 8, [HARD] * 8])
        self.assertEqual((hard["passes_run"], hard["passes_saved"], hard["compute_multiplier"]), (16, 0, 1.0))
        self.assertEqual((hard["early_exit_tokens"], hard["full_depth_tokens"]), (0, 2))

        mixed = ka.AdaptiveLoopController(1, 8).simulate_sequence([EASY, [HARD] * 8])
        self.assertAlmostEqual(mixed["compute_multiplier"], 8 / 5.0)
        self.assertEqual(mixed["per_token"], [
            {"index": 0, "passes_run": 2, "early_exit": True, "exit_pass": 2},
            {"index": 1, "passes_run": 8, "early_exit": False, "exit_pass": None},
        ])

    def test_simulate_receipt_is_strict_rfc8259_json(self) -> None:
        ctl = ka.AdaptiveLoopController(2, 6, margin_threshold=0.3, entropy_threshold=0.4, stability_k=2)
        receipt = ctl.simulate_sequence([EASY, [HARD] * 6], include_details=False)
        self.assertEqual(receipt["schema"], ka.SCHEMA)
        self.assertEqual(receipt["controller"], {
            "min_passes": 2, "max_passes": 6, "margin_threshold": 0.3, "entropy_threshold": 0.4, "stability_k": 2,
        })
        self.assertNotIn("per_token", receipt)
        text = json.dumps(receipt, allow_nan=False)
        self.assertEqual(json.loads(text), receipt)
        for value in receipt.values():
            if isinstance(value, float):
                self.assertTrue(math.isfinite(value))
        self.assertTrue(text.isascii())
        self.assertEqual(receipt["passes_saved"], 12 - 8)
        self.assertEqual((ctl.passes_run_total, ctl.passes_saved, ctl.compute_multiplier), (8, 4, 1.5))

    def test_simulate_fail_closed(self) -> None:
        ctl = ka.AdaptiveLoopController(1, 8)
        for traces in ([], "abc", b"abc", {}, None, 5, [[[]]], [[]], [[EASY] * 9], [42], [[EASY, 7]],
                       [{"top1": 0.9, "top2": 0.1}], [[EASY, HARD]], [[HARD] * 3]):
            with self.subTest(traces=str(traces)[:60]):
                with self.assertRaises(ValueError):
                    ctl.simulate_sequence(traces)
        with self.assertRaises(ValueError):
            ctl.simulate_sequence([EASY], include_details=1)
        with self.assertRaisesRegex(ValueError, r"token_traces\[1\]"):
            ctl.simulate_sequence([EASY, [HARD] * 2])


class TestStrictJson(unittest.TestCase):
    def test_parse_constant_rejects_nan_and_infinity(self) -> None:
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '[NaN]', '{"a": 1e400}', '{"a": -1e400}',
                     '{"a": 1' + '0' * 400 + '}', '{"a": 1, "a": 2}', 'not json', '[1,]', '', '{"a": 1} trailing',
                     '\ufeff{"a": 1}', '[{"a": 1, "a": 2}]', '{"a": [NaN]}'):
            with self.subTest(text=text[:40]):
                with self.assertRaises(ValueError):
                    ka.loads_strict(text)
        with self.assertRaises(OverflowError):
            ka.loads_strict('{"a": 1e400}')
        with self.assertRaises(ka.KloopAdaptiveError):
            ka.loads_strict("[" * 50000 + "]" * 50000)

    def test_strict_parse_accepts_valid_documents(self) -> None:
        self.assertEqual(ka.loads_strict('{"a": [1, 2.5, "x", true, null]}'), {"a": [1, 2.5, "x", True, None]})
        self.assertEqual(ka.loads_strict(b'{"a": 0.25}'), {"a": 0.25})
        self.assertEqual(ka.loads_strict('{"big": 9223372036854775807}'), {"big": 2 ** 63 - 1})
        self.assertEqual(ka.loads_strict('{"n": -3}'), {"n": -3})
        for raw in (None, 5, [], b"\xff\xfe", b'{"a": "\xff"}'):
            with self.subTest(raw=repr(raw)):
                with self.assertRaises(ValueError):
                    ka.loads_strict(raw)
        self.assertEqual(ka.dumps_strict({"b": 1, "a": [0.1]}), '{"a":[0.1],"b":1}')
        with self.assertRaises(ValueError):
            ka.dumps_strict({"x": float("nan")})


class TestCli(unittest.TestCase):
    def test_cli_plan_json_and_text(self) -> None:
        res = _run_cli("plan", "--task-class", "code", "--prompt-tokens", "4096", "--has-code-or-math", "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        payload = json.loads(res.stdout)
        self.assertEqual(payload["schema"], ka.SCHEMA)
        self.assertEqual((payload["plan_index"], payload["plan_name"], payload["pass_spec"]), (2, "hard", "tier=2"))
        self.assertEqual(payload["env"], {
            "MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2", "MINICPM5_LOOP_PASSES": "8",
        })
        self.assertTrue(res.stdout.isascii())

        res = _run_cli("plan", "--task-class", "chat", "--prompt-tokens", "120", "--entropy-hint", "0.1",
                       "--plans", "easy,medium,hard", "--max-passes", "3")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("plan: 0 (easy) pass_spec=tier=0 loop_passes=2", res.stdout)
        self.assertIn("MINICPM5_LOOP_PASSES=2", res.stdout)

        res = _run_cli("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 10}', "--plans", "1", "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["env"]["MINICPM5_LOOP_PASS_SPEC"], "fixed")

    def test_cli_simulate_json_roundtrip(self) -> None:
        doc = {
            "schema": ka.SCHEMA,
            "min_passes": 1, "max_passes": 8, "margin_threshold": 0.25, "entropy_threshold": 0.5, "stability_k": 2,
            "token_traces": [EASY, {"top1_token_id": 3, "probs": [0.45, 0.35, 0.2]}],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "traces.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            res = _run_cli("simulate", "--traces", str(path), "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        receipt = json.loads(res.stdout, parse_constant=lambda c: self.fail(f"non-finite {c}"))
        self.assertEqual(receipt["passes_run"], 10)
        self.assertEqual(receipt["compute_multiplier"], 1.6)
        self.assertEqual(receipt["per_token"][0]["exit_pass"], 2)

        res = _run_cli("simulate", "--traces-json", json.dumps([[EASY] * 2, [HARD] * 8]), "--no-details")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("compute_multiplier: 1.6000x", res.stdout)
        self.assertNotIn("Traceback", res.stderr)

        code, out, err = _run_main("simulate", "--traces-json", json.dumps([[HARD] * 8]), "--max-passes", "8", "--stability-k", "3", "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["passes_saved"], 0)

    def test_cli_exit_2_without_traceback(self) -> None:
        hostile = [
            ("plan", "--task-class", "chat", "--prompt-tokens", "-1", "--json"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "1e400"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--entropy-hint", "nan"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--entropy-hint", "inf"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--min-passes", "5", "--max-passes", "2"),
            ("plan", "--task-class", "sorcery", "--prompt-tokens", "10"),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": true}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": NaN}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 1e400}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 1, "prompt_tokens": 2}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": '),
            ("plan", "--features-json", '[1]'),
            ("plan", "--prompt-tokens", "10"),
            ("plan", "--task-class", "chat"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--plans", "2"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--plans", ""),
            ("simulate", "--traces-json", '{"token_traces": [], "min_passes": 3, "max_passes": 1}'),
            ("simulate", "--traces-json", '[NaN]'),
            ("simulate", "--traces-json", '[{"top1_token_id": 1, "top1": 0.9, "top2": Infinity}]'),
            ("simulate", "--traces-json", '[{"top1_token_id": true, "top1": 0.9, "top2": 0.1}]'),
            ("simulate", "--traces-json", '{"token_traces": [1]}'),
            ("simulate", "--traces-json", '{"schema": "other.v9", "token_traces": []}'),
            ("simulate", "--traces-json", '{"token_traces": [], "bogus": 1}'),
            ("simulate", "--traces-json", '[not json]'),
            ("simulate", "--traces-json", '[]'),
            ("simulate", "--traces", "/nonexistent/kloop/traces.json"),
        ]
        for argv in hostile:
            with self.subTest(argv=" ".join(argv)[:90]):
                res = _run_cli(*argv, "--json")
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                self.assertNotIn("Traceback", res.stderr)
                self.assertIn("kloop_adaptive: error:", res.stderr)
                payload = json.loads(res.stdout)
                self.assertEqual((payload["schema"], payload["ok"]), (ka.SCHEMA, False))
                self.assertTrue(payload["error"])

        res = _run_cli("plan", "--task-class", "chat", "--prompt-tokens", "-1")
        self.assertEqual(res.returncode, 2)
        self.assertEqual(res.stdout, "")
        self.assertNotIn("Traceback", res.stderr)

    def test_cli_invalid_utf8_and_argparse_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "traces.json"
            for raw in (b"\xff\xfe[", b'\xef\xbb\xbf[{"top1_token_id": 1, "top1": 0.9, "top2": 0.1}]',
                        b'[{"top1_token_id": 1, "top1": 0.9, "top2": 0.\xff}]'):
                path.write_bytes(raw)
                res = _run_cli("simulate", "--traces", str(path), "--json")
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                self.assertNotIn("Traceback", res.stderr)
                self.assertFalse(json.loads(res.stdout)["ok"])

        res = _run_cli("bogus")
        self.assertEqual(res.returncode, 2)
        res = _run_cli("simulate")
        self.assertEqual(res.returncode, 2)
        res = _run_cli("plan", "--task-class", "chat", "--prompt-tokens", "ten")
        self.assertEqual(res.returncode, 2)
        self.assertNotIn("Traceback", res.stderr)

    def test_module_sources_are_ascii(self) -> None:
        for name in ("kloop_adaptive.py", "tests/test_kloop_adaptive.py"):
            text = (_THIS_DIR / name).read_bytes()
            self.assertTrue(text.decode("ascii"), name)
            self.assertNotIn(b"\r\n", text)


if __name__ == "__main__":
    unittest.main()
