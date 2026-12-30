#!/usr/bin/env python3
"""Unit, adversarial, and CLI regression tests for tools/sandrune/kloop_adaptive.py (MO-08)."""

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

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import kloop_adaptive as ka  # noqa: E402

EASY = {"top1_token_id": 7, "top1": 0.95, "top2": 0.04}
HARD = {"top1_token_id": 3, "top1": 0.45, "top2": 0.35}


def _run_cli(*argv: str, text_input: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.kloop_adaptive", *argv], cwd=str(_ts.REPO_ROOT), text=True, capture_output=True, timeout=180, input=text_input)


def _run_main(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = ka.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestPlanSelection(unittest.TestCase):
    def test_tiers_env_clamping_monotonicity_and_fallback(self) -> None:
        easy = ka.select_kloop_plan({"task_class": "chat", "prompt_tokens": 120}, plans=3)
        medium = ka.select_kloop_plan({"task_class": "summarization", "prompt_tokens": 1024}, plans=3)
        hard = ka.select_kloop_plan({"task_class": "reasoning", "prompt_tokens": 4096}, plans=3)
        self.assertEqual((easy.plan_index, easy.plan_name, easy.pass_spec), (0, "easy", "tier=0"))
        self.assertEqual((medium.plan_index, medium.plan_name, medium.pass_spec), (1, "medium", "tier=1"))
        self.assertEqual((hard.plan_index, hard.plan_name, hard.pass_spec), (2, "hard", "tier=2"))
        self.assertEqual((ka.SCHEMA, easy.to_dict()["schema"]), ("sandrune.kloop_adaptive_mo08.v1", ka.SCHEMA))
        self.assertEqual(easy, ka.select_kloop_plan({"task_class": "Chat ", "prompt_tokens": 120}, plans="easy,medium,hard"))
        for feats in ({"task_class": "chat", "prompt_tokens": 120}, {"task_class": "math", "prompt_tokens": 9000}):
            first = ka.select_kloop_plan(feats, plans=[0, 1, 2])
            for _ in range(5):
                self.assertEqual(ka.select_kloop_plan(feats, plans=[0, 1, 2]), first)

        code_p = ka.select_kloop_plan({"task_class": "code", "prompt_tokens": 4096, "has_code_or_math": True}, plans=3)
        self.assertEqual((code_p.loop_passes, code_p.env), (8, {"MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2", "MINICPM5_LOOP_PASSES": "8"}))
        self.assertEqual(medium.env, {"MINICPM5_LOOP_PASS_SPEC": "tier=1", "MINICPM5_LOOP_PLAN_IDX": "1", "MINICPM5_LOOP_PASSES": "4"})
        self.assertEqual(ka.select_kloop_plan({"task_class": "chat", "prompt_tokens": 10}, plans=3).env["MINICPM5_LOOP_PASSES"], "2")

        chat = {"task_class": "chat", "prompt_tokens": 10}
        self.assertEqual((ka.select_kloop_plan(chat, plans=3, min_passes=4, max_passes=8).plan_index, ka.select_kloop_plan(chat, plans=3, min_passes=4, max_passes=8).loop_passes), (0, 4))
        self.assertEqual((ka.select_kloop_plan({"task_class": "math", "prompt_tokens": 10}, plans=3, min_passes=1, max_passes=3).plan_index, ka.select_kloop_plan({"task_class": "math", "prompt_tokens": 10}, plans=3, min_passes=1, max_passes=3).loop_passes), (2, 3))
        self.assertEqual(ka.select_kloop_plan(chat, plans=3, min_passes=5, max_passes=5).loop_passes, 5)
        self.assertEqual(ka.select_kloop_plan(chat, plans=3, min_passes=1, max_passes=1).env["MINICPM5_LOOP_PASSES"], "1")

        base = {"task_class": "chat", "prompt_tokens": 100}
        self.assertEqual(ka.select_kloop_plan(base, plans=3).plan_index, 0)
        self.assertEqual(ka.select_kloop_plan(dict(base, entropy_hint=0.9, prompt_tokens=1024), plans=3).plan_index, 1)
        self.assertLess(ka.select_kloop_plan(dict(base, prompt_tokens=1024, entropy_hint=0.1), plans=3).score,
                        ka.select_kloop_plan(dict(base, prompt_tokens=1024), plans=3).score)
        self.assertEqual(ka.select_kloop_plan(dict(base, has_code_or_math=True), plans=3).score, ka.select_kloop_plan(base, plans=3).score + 2)
        self.assertEqual(ka.select_kloop_plan(dict(base, prompt_tokens=9000), plans=3).plan_index, 1)
        self.assertEqual(ka.select_kloop_plan(dict(base, prompt_tokens=257), plans=3).score, ka.select_kloop_plan(dict(base, prompt_tokens=2048), plans=3).score)

        hf = {"task_class": "math", "prompt_tokens": 4096}
        self.assertEqual((ka.select_kloop_plan(hf, plans=[0, 1]).plan_index, ka.select_kloop_plan(hf, plans=["easy", "medium"]).plan_index, ka.select_kloop_plan(hf, plans=[0]).plan_index), (1, 1, 0))
        self.assertTrue(any("fell back" in r for r in ka.select_kloop_plan(hf, plans=[0, 1]).reasons))
        self.assertEqual((ka.select_kloop_plan(chat, plans=[1, 2]).plan_index, ka.select_kloop_plan(chat, plans=["tier=2"]).plan_index, ka.select_kloop_plan(chat, plans="tier=1").pass_spec), (1, 2, "tier=1"))
        fixed = ka.select_kloop_plan(chat, plans=1)
        self.assertEqual((fixed.plan_index, fixed.pass_spec, fixed.env["MINICPM5_LOOP_PLAN_IDX"], fixed), (0, "fixed", "0", ka.select_kloop_plan(chat, plans=[0])))

    def test_hostile_bounds_features_and_plans(self) -> None:
        good = {"task_class": "chat", "prompt_tokens": 10}
        for kw in ({"min_passes": 4, "max_passes": 2}, {"min_passes": 0}, {"max_passes": 0}, {"min_passes": -1}, {"max_passes": -8},
                   {"min_passes": True}, {"max_passes": False}, {"min_passes": 1.0}, {"max_passes": 2.5},
                   {"min_passes": 1, "max_passes": ka.MAX_LOOP_PASSES + 1}, {"max_passes": float("nan")}, {"min_passes": 10 ** 400}):
            with self.subTest(kw=str(kw)[:60]), self.assertRaises(ValueError):
                ka.select_kloop_plan(good, plans=3, **kw)
        with self.assertRaises(OverflowError):
            ka.select_kloop_plan(good, plans=3, min_passes=10 ** 400)

        hostile = [
            "chat", None, [], 42, {}, {"task_class": "chat"}, {"prompt_tokens": 10},
            dict(good, task_class=""), dict(good, task_class="hexadecimal-astrology"), dict(good, task_class=7),
            dict(good, prompt_tokens=True), dict(good, prompt_tokens=1.5), dict(good, prompt_tokens=-1),
            dict(good, prompt_tokens=10 ** 400), dict(good, prompt_tokens=ka.MAX_PROMPT_TOKENS + 1),
            dict(good, entropy_hint=float("nan")), dict(good, entropy_hint=float("inf")), dict(good, entropy_hint=-0.01),
            dict(good, entropy_hint=1.5), dict(good, entropy_hint=True), dict(good, entropy_hint="0.3"), dict(good, entropy_hint=10 ** 400),
            dict(good, has_code_or_math=1), dict(good, has_code_or_math="yes"), dict(good, has_code_or_math=0),
            dict(good, task_class="chat\n"), dict(good, task_class="\tchat"), dict(good, task_class="chat\r"),
            dict(good, task_class="chat\x00"), dict(good, task_class="chat\x7f"), dict(good, unknown_key=1),
        ]
        for item in hostile:
            with self.subTest(item=str(item)[:70]), self.assertRaises(ValueError):
                ka.select_kloop_plan(item, plans=3)
        with self.assertRaises(OverflowError):
            ka.select_kloop_plan(dict(good, entropy_hint=10 ** 400), plans=3)

        for plans in (True, False, 0, 2, 4, -3, 3.0, "", "0,,1", ",,", " ", [], [[]], [3], [-1], ["insane"], ["tier=3"], [True], [None], [1.0], {"0": 1},
                      "easy\n", "0,1\r", ["medium\t"], ["hard\x00"], ["easy\x7f"]):
            with self.subTest(plans=repr(plans)), self.assertRaises(ValueError):
                ka.select_kloop_plan(good, plans=plans)
        self.assertEqual(ka.select_kloop_plan(good, plans=[2, 0, 1, 0]).plan_index, 0)


class TestServeHintAndV3Env(unittest.TestCase):
    """MO-08 helpers consumed by `sandrunes serve --kloop-adaptive` (hint grammar + v3-safe env)."""

    def test_parse_task_hint_grammar_and_fail_closed_inputs(self) -> None:
        self.assertEqual(ka.parse_task_hint("chat"), {"task_class": "chat", "prompt_tokens": 0})
        self.assertEqual(ka.parse_task_hint(" reasoning:4096 "), {"task_class": "reasoning", "prompt_tokens": 4096})
        self.assertEqual(ka.parse_task_hint("tool-use: 64"), {"task_class": "tool_use", "prompt_tokens": 64})
        self.assertEqual(ka.parse_task_hint("Question Answering"), {"task_class": "question_answering", "prompt_tokens": 0})
        self.assertEqual(ka.parse_task_hint("chat:" + str(ka.MAX_PROMPT_TOKENS)), {"task_class": "chat", "prompt_tokens": ka.MAX_PROMPT_TOKENS})
        for raw in ("chat", "reasoning:4096", "code:8192"):
            self.assertEqual(set(ka.parse_task_hint(raw)), {"task_class", "prompt_tokens"})
        for bad in (
            "", "  ", ":", "::", "chat:", "chat: ", "chat:abc", "chat:1.5", "chat:-1", "chat:10:20", "chat:0x10",
            "chat:" + str(ka.MAX_PROMPT_TOKENS + 1), "chat\n", "chat\r", "chat\t", "chat\x00", "chat\x7f", "chat:4\n",
            "tier=3", "easy", "medium", "hard", "sorcery", "chat;id", None, 7, 1.5, b"chat", ["chat"], {"task_class": "chat"},
        ):
            with self.subTest(bad=repr(bad)[:40]), self.assertRaises(ka.KloopAdaptiveError):
                ka.parse_task_hint(bad)
        with self.assertRaises(ka.KloopAdaptiveError):
            ka.parse_task_hint("chat:" + "9" * 400)
        with self.assertRaises(ka.OversizedNumberError):
            ka.parse_task_hint("chat:" + "9" * 400)

    def test_hint_to_v3_env_selection(self) -> None:
        for hint, plans, exp in (
            ("chat", 3, {"MINICPM5_LOOP_PASS_SPEC": "tier=0", "MINICPM5_LOOP_PLAN_IDX": "0"}),
            ("summarization:1024", 3, {"MINICPM5_LOOP_PASS_SPEC": "tier=1", "MINICPM5_LOOP_PLAN_IDX": "1"}),
            ("reasoning:4096", 3, {"MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2"}),
            ("code", 3, {"MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2"}),
            ("math:9000", [0, 1], {"MINICPM5_LOOP_PASS_SPEC": "tier=1", "MINICPM5_LOOP_PLAN_IDX": "1"}),
            ("reasoning:4096", 1, {"MINICPM5_LOOP_PASS_SPEC": "fixed", "MINICPM5_LOOP_PLAN_IDX": "0"}),
        ):
            with self.subTest(hint=hint, plans=plans):
                plan = ka.select_kloop_plan(ka.parse_task_hint(hint), plans=plans)
                self.assertEqual(plan.kloop_v3_env, exp)
                self.assertEqual(plan.kloop_v3_env, {k: v for k, v in plan.env.items() if k != ka.ENV_LOOP_PASSES})
                self.assertEqual(set(plan.kloop_v3_env), {ka.ENV_PASS_SPEC, ka.ENV_PLAN_IDX})
                self.assertEqual(plan.to_dict()["env"][ka.ENV_LOOP_PASSES], str(plan.loop_passes))
        self.assertEqual(ka.select_kloop_plan(ka.parse_task_hint("chat"), plans=3).kloop_v3_env, ka.select_kloop_plan(ka.parse_task_hint("Chat "), plans=3).kloop_v3_env)

    def test_v3_env_omission_matches_runtime_guard(self) -> None:
        """The .kloop v3 runtime rejects MINICPM5_LOOP_PASSES next to a v3 adapter, so kloop_v3_env must never emit it."""
        src = (_ts.REPO_ROOT / "src/models/minicpm5-kloop-v3.cpp").read_text(encoding="utf-8")
        st = src.index("void reject_conflicting_v3_env(")
        body = src[st : src.index("\n}\n", st)]
        self.assertIn('detail::fail_msg("MINICPM5_LOOP_PASSES"', body)
        self.assertIn("env.has_loop_passes", body)


class TestAdaptiveLoopController(unittest.TestCase):
    def test_stability_lifecycle_and_entropy(self) -> None:
        ctl = ka.AdaptiveLoopController(2, 8, stability_k=3)
        self.assertEqual(([ctl.observe(EASY).exited for _ in range(3)], ctl.pass_index), ([False, False, True], 3))
        strict = ka.AdaptiveLoopController(1, 8, stability_k=8)
        self.assertEqual([strict.observe(EASY).exited for _ in range(8)], [False] * 7 + [True])

        flip = [{"top1_token_id": 10, "top1": 0.95, "top2": 0.04}, {"top1_token_id": 11, "top1": 0.96, "top2": 0.03}]
        k2 = ka.AdaptiveLoopController(1, 8, stability_k=2)
        self.assertEqual(([k2.observe(flip[0]).exited, k2.observe(flip[1]).exited, k2.observe(flip[1]).exited], k2.pass_index), ([False, False, True], 3))
        k1 = ka.AdaptiveLoopController(1, 8, stability_k=1)
        self.assertTrue(k1.observe(flip[0]).exited)
        k1.reset()
        self.assertTrue(k1.observe(flip[1]).exited)
        seesaw = ka.AdaptiveLoopController(1, 8, stability_k=2)
        for _ in range(4):
            seesaw.observe(flip[0])
            self.assertFalse(seesaw.observe(flip[1]).exited)

        c_id = ka.AdaptiveLoopController(1, 4, stability_k=2)
        a, b = dict(EASY, top1_token_id=1), dict(EASY, top1_token_id=2)
        self.assertEqual((c_id.simulate_token([a, b, a, b]), c_id.simulate_token([a, b, b, b]), c_id.passes_saved), ((4, None), (3, 3), 1))

        self.assertEqual(ka.AdaptiveLoopController(1, 8, stability_k=2).simulate_token([EASY, HARD, EASY, EASY, EASY]), (4, 4))
        c_brk = ka.AdaptiveLoopController(1, 8, stability_k=2)
        self.assertEqual((c_brk.simulate_token([{"top1_token_id": 7, "top1": 0.55, "top2": 0.44}] * 8),
                          c_brk.simulate_token([{"top1_token_id": 7, "margin": 0.9, "entropy": 0.51}] * 8), c_brk.passes_saved),
                         ((8, None), (8, None), 0))

        c_fl = ka.AdaptiveLoopController(3, 6, stability_k=1)
        self.assertEqual((c_fl.simulate_token(EASY), c_fl.simulate_token(HARD), c_fl.compute_multiplier, c_fl.history), ((3, 3), (6, None), 6 / 4.5, (3, 6)))

        c_lc = ka.AdaptiveLoopController(1, 2, stability_k=1)
        with self.assertRaises(ValueError):
            c_lc.finish_token()
        self.assertTrue(c_lc.observe(EASY).exited)
        with self.assertRaises(ValueError):
            c_lc.observe(EASY)
        c_lc.reset()
        c_lc.observe(HARD)
        c_lc.observe(HARD)
        with self.assertRaises(ValueError):
            c_lc.observe(HARD)
        self.assertEqual((c_lc.finish_token(), c_lc.pass_index), (2, 0))

        spread = ka.AdaptiveLoopController(1, 8, stability_k=1).observe({"top1_token_id": 7, "top1": 0.5, "top2": 0.05})
        self.assertAlmostEqual(spread.margin, 0.45)
        self.assertTrue(spread.entropy > 0.5 and not spread.confident)
        pa = ka.AdaptiveLoopController(1, 8).observe({"top1_token_id": 7, "probs": [0.95, 0.04, 0.01]})
        lb = ka.AdaptiveLoopController(1, 8).observe({"top1_token_id": 7, "logits": [math.log(0.95), math.log(0.04), math.log(0.01)]})
        self.assertAlmostEqual(pa.margin, 0.91)
        self.assertAlmostEqual(pa.entropy, lb.entropy)
        self.assertTrue(pa.confident and lb.confident)
        self.assertAlmostEqual(ka.normalized_entropy([0.5, 0.5]), 1.0)
        self.assertEqual(ka.normalized_entropy([1.0, 0.0]), 0.0)

        d_asc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe({"top1_token_id": 7, "logits": [1.0, 2.0, 3.0]})
        d_desc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe({"top1_token_id": 7, "logits": [3.0, 2.0, 1.0]})
        self.assertAlmostEqual(d_asc.margin, d_desc.margin, places=12)
        self.assertAlmostEqual(d_asc.margin, 0.4205126455200269, places=6)
        self.assertAlmostEqual(d_asc.entropy, d_desc.entropy, places=12)
        p_asc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe({"top1_token_id": 7, "probs": [0.01, 0.04, 0.95]})
        p_desc = ka.AdaptiveLoopController(1, 8, stability_k=1).observe({"top1_token_id": 7, "probs": [0.95, 0.04, 0.01]})
        self.assertAlmostEqual(p_asc.margin, 0.91, places=12)
        self.assertAlmostEqual(p_asc.margin, p_desc.margin, places=12)
        self.assertAlmostEqual(p_asc.entropy, p_desc.entropy, places=12)

    def test_observation_constructor_and_simulate_guards(self) -> None:
        for obs in (
            {"top1_token_id": 7, "top1": 0.5, "top2": 0.05, "entropy": 0.0},
            {"top1_token_id": 7, "probs": [0.5, 0.05], "entropy": 0.0},
            {"top1_token_id": 7, "logits": [1.0, 2.0, 3.0], "entropy": 0.0},
        ):
            with self.subTest(obs=obs), self.assertRaises(ka.KloopAdaptiveError):
                ka.AdaptiveLoopController(1, 8, stability_k=1).observe(obs)

        bad_obs = [
            None, "x", [], {}, {"top1": 0.9, "top2": 0.1},
            {"top1_token_id": True, "top1": 0.9, "top2": 0.1}, {"top1_token_id": -1, "top1": 0.9, "top2": 0.1},
            {"top1_token_id": 1.0, "top1": 0.9, "top2": 0.1}, {"top1_token_id": 1, "top1": 0.9},
            {"top1_token_id": 1, "top1": 0.9, "top2": 0.3}, {"top1_token_id": 1, "top1": 0.9, "top2": float("nan")},
            {"top1_token_id": 1, "top1": 0.9, "top2": float("inf")}, {"top1_token_id": 1, "top1": 0.9, "top2": 10 ** 400},
            {"top1_token_id": 1, "top1": True, "top2": 0.1}, {"top1_token_id": 1, "top1": 1.2, "top2": 0.0},
            {"top1_token_id": 1, "probs": [0.5]}, {"top1_token_id": 1, "probs": "0.5,0.5"},
            {"top1_token_id": 1, "probs": [0.6, 0.6]}, {"top1_token_id": 1, "probs": [-0.1, 0.6]},
            {"top1_token_id": 1, "probs": [0.0, 0.0]}, {"top1_token_id": 1, "logits": [1.0]},
            {"top1_token_id": 1, "logits": [1.0, float("nan")]}, {"top1_token_id": 1, "margin": 0.9},
            {"top1_token_id": 1, "margin": 0.9, "entropy": 1.5}, {"top1_token_id": 1, "margin": 2.0, "entropy": 0.1},
            {"top1_token_id": 1, "margin": 0.9, "entropy": 0.1, "probs": [0.9, 0.1]},
            {"top1_token_id": 1, "top1": 0.9, "top2": 0.1, "margin": 0.9, "entropy": 0.1},
        ]
        for obs in bad_obs:
            with self.subTest(obs=str(obs)[:70]), self.assertRaises(ValueError):
                ka.AdaptiveLoopController(1, 8).observe(obs)
        with self.assertRaises(OverflowError):
            ka.AdaptiveLoopController(1, 8).observe({"top1_token_id": 1, "margin": 10 ** 400, "entropy": 0.1})

        for args in (
            (0, 8), (1, 0), (-1, 8), (1, -1), (4, 2), (True, 8), (1, True), (1.0, 8), (1, 8.0),
            (1, ka.MAX_LOOP_PASSES + 1), (10 ** 400, 8), (1, 8, float("nan")), (1, 8, float("inf")),
            (1, 8, -0.1), (1, 8, 1.1), (1, 8, True), (1, 8, 0.25, float("nan")), (1, 8, 0.25, -1.0),
            (1, 8, 0.25, 0.5, 0), (1, 8, 0.25, 0.5, True), (1, 8, 0.25, 0.5, 2.0), (1, 8, 10 ** 400, 0.5),
        ):
            with self.subTest(args=str(args)[:60]), self.assertRaises(ValueError):
                ka.AdaptiveLoopController(*args)
        with self.assertRaises(OverflowError):
            ka.AdaptiveLoopController(1, 8, 0.25, 10 ** 400)

        ctl = ka.AdaptiveLoopController(1, 8)
        self.assertEqual((ctl.min_passes, ctl.max_passes, ctl.margin_threshold, ctl.entropy_threshold, ctl.stability_k, ctl.compute_multiplier, ctl.passes_saved),
                         (1, 8, 0.25, 0.5, 2, None, 0))
        for traces in ([], "abc", b"abc", {}, None, 5, [[[]]], [[]], [[EASY] * 9], [42], [[EASY, 7]],
                       [{"top1": 0.9, "top2": 0.1}], [[EASY, HARD]], [[HARD] * 3]):
            with self.subTest(traces=str(traces)[:60]), self.assertRaises(ValueError):
                ctl.simulate_sequence(traces)
        with self.assertRaises(ValueError):
            ctl.simulate_sequence([EASY], include_details=1)
        with self.assertRaisesRegex(ValueError, r"token_traces\[1\]"):
            ctl.simulate_sequence([EASY, [HARD] * 2])

    def test_compute_multiplier_and_strict_receipt(self) -> None:
        easy = ka.AdaptiveLoopController(1, 8).simulate_sequence([EASY, EASY, dict(EASY, top1_token_id=9)])
        self.assertEqual((easy["passes_run"], easy["passes_budget"], easy["passes_saved"], easy["mean_passes_run"], easy["compute_multiplier"], easy["early_exit_tokens"], easy["full_depth_tokens"], easy["early_exit_rate"]),
                         (6, 24, 18, 2.0, 4.0, 3, 0, 1.0))
        hard = ka.AdaptiveLoopController(1, 8).simulate_sequence([[HARD] * 8, [HARD] * 8])
        self.assertEqual((hard["passes_run"], hard["passes_saved"], hard["compute_multiplier"], hard["early_exit_tokens"], hard["full_depth_tokens"]), (16, 0, 1.0, 0, 2))
        mixed = ka.AdaptiveLoopController(1, 8).simulate_sequence([EASY, [HARD] * 8])
        self.assertAlmostEqual(mixed["compute_multiplier"], 8 / 5.0)
        self.assertEqual(mixed["per_token"], [{"index": 0, "passes_run": 2, "early_exit": True, "exit_pass": 2},
                                              {"index": 1, "passes_run": 8, "early_exit": False, "exit_pass": None}])

        ctl = ka.AdaptiveLoopController(2, 6, margin_threshold=0.3, entropy_threshold=0.4, stability_k=2)
        receipt = ctl.simulate_sequence([EASY, [HARD] * 6], include_details=False)
        self.assertEqual((receipt["schema"], receipt["controller"], "per_token" in receipt, receipt["passes_saved"]),
                         (ka.SCHEMA, {"min_passes": 2, "max_passes": 6, "margin_threshold": 0.3, "entropy_threshold": 0.4, "stability_k": 2}, False, 4))
        text = json.dumps(receipt, allow_nan=False)
        self.assertTrue(json.loads(text) == receipt and text.isascii() and all(math.isfinite(v) for v in receipt.values() if isinstance(v, float)))
        self.assertEqual((ctl.passes_run_total, ctl.passes_saved, ctl.compute_multiplier), (8, 4, 1.5))


class TestStrictJson(unittest.TestCase):
    def test_parse_constant_rejects_nan_and_infinity(self) -> None:
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '[NaN]', '{"a": 1e400}', '{"a": -1e400}',
                     '{"a": 1' + '0' * 400 + '}', '{"a": 1, "a": 2}', 'not json', '[1,]', '', '{"a": 1} trailing',
                     '\ufeff{"a": 1}', '[{"a": 1, "a": 2}]', '{"a": [NaN]}'):
            with self.subTest(text=text[:40]), self.assertRaises(ValueError):
                ka.loads_strict(text)
        with self.assertRaises(OverflowError):
            ka.loads_strict('{"a": 1e400}')
        with self.assertRaises(ka.KloopAdaptiveError):
            ka.loads_strict("[" * 50000 + "]" * 50000)
        with self.assertRaises(ka.KloopAdaptiveError):
            ka.loads_strict("[" * (ka.MAX_JSON_DEPTH + 1) + "]" * (ka.MAX_JSON_DEPTH + 1))
        # Brackets inside JSON string literals must not count toward nesting depth
        self.assertEqual(ka.loads_strict('{"s": "' + ("[" * 120) + '"}'), {"s": "[" * 120})

        self.assertEqual(ka.loads_strict('{"a": [1, 2.5, "x", true, null]}'), {"a": [1, 2.5, "x", True, None]})
        self.assertEqual(ka.loads_strict(b'{"a": 0.25}'), {"a": 0.25})
        self.assertEqual(ka.loads_strict('{"big": 9223372036854775807}'), {"big": 2 ** 63 - 1})
        self.assertEqual(ka.loads_strict('{"n": -3}'), {"n": -3})
        for raw in (None, 5, [], b"\xff\xfe", b'{"a": "\xff"}'):
            with self.subTest(raw=repr(raw)), self.assertRaises(ValueError):
                ka.loads_strict(raw)
        self.assertEqual(ka.dumps_strict({"b": 1, "a": [0.1]}), '{"a":[0.1],"b":1}')
        with self.assertRaises(ValueError):
            ka.dumps_strict({"x": float("nan")})


class TestCliAndHygiene(unittest.TestCase):
    def test_cli_plan_simulate_and_errors(self) -> None:
        res = _run_cli("plan", "--task-class", "code", "--prompt-tokens", "4096", "--has-code-or-math", "--json")
        pl = json.loads(res.stdout)
        self.assertEqual((res.returncode, pl["schema"], pl["plan_index"], pl["plan_name"], pl["pass_spec"], pl["env"], res.stdout.isascii()),
                         (0, ka.SCHEMA, 2, "hard", "tier=2", {"MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2", "MINICPM5_LOOP_PASSES": "8"}, True), res.stderr)

        res_t = _run_cli("plan", "--task-class", "chat", "--prompt-tokens", "120", "--entropy-hint", "0.1", "--plans", "easy,medium,hard", "--max-passes", "3")
        self.assertTrue(res_t.returncode == 0 and "plan: 0 (easy) pass_spec=tier=0 loop_passes=2" in res_t.stdout and "MINICPM5_LOOP_PASSES=2" in res_t.stdout)
        res_f = _run_cli("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 10}', "--plans", "1", "--json")
        self.assertEqual((res_f.returncode, json.loads(res_f.stdout)["env"]["MINICPM5_LOOP_PASS_SPEC"]), (0, "fixed"))

        doc = {"schema": ka.SCHEMA, "min_passes": 1, "max_passes": 8, "margin_threshold": 0.25, "entropy_threshold": 0.5, "stability_k": 2,
               "token_traces": [EASY, {"top1_token_id": 3, "probs": [0.45, 0.35, 0.2]}]}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "traces.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            rs = _run_cli("simulate", "--traces", str(path), "--json")
            rec = json.loads(rs.stdout, parse_constant=lambda c: self.fail(f"non-finite {c}"))
            self.assertEqual((rs.returncode, rec["passes_run"], rec["compute_multiplier"], rec["per_token"][0]["exit_pass"]), (0, 10, 1.6, 2), rs.stderr)
            for raw in (b"\xff\xfe[", b'\xef\xbb\xbf[{"top1_token_id": 1, "top1": 0.9, "top2": 0.1}]', b'[{"top1_token_id": 1, "top1": 0.9, "top2": 0.\xff}]'):
                path.write_bytes(raw)
                rb = _run_cli("simulate", "--traces", str(path), "--json")
                self.assertTrue(rb.returncode == 2 and "Traceback" not in rb.stderr and not json.loads(rb.stdout)["ok"])

        rn = _run_cli("simulate", "--traces-json", json.dumps([[EASY] * 2, [HARD] * 8]), "--no-details")
        self.assertTrue(rn.returncode == 0 and "compute_multiplier: 1.6000x" in rn.stdout and "Traceback" not in rn.stderr)
        code, out, err = _run_main("simulate", "--traces-json", json.dumps([[HARD] * 8]), "--max-passes", "8", "--stability-k", "3", "--json")
        self.assertEqual((code, err, json.loads(out)["passes_saved"]), (0, "", 0))

        hostile = [
            ("plan", "--task-class", "chat", "--prompt-tokens", "-1", "--json"), ("plan", "--task-class", "chat", "--prompt-tokens", "1e400"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--entropy-hint", "nan"), ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--entropy-hint", "inf"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--min-passes", "5", "--max-passes", "2"), ("plan", "--task-class", "sorcery", "--prompt-tokens", "10"),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": true}'), ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": NaN}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 1e400}'), ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": 1, "prompt_tokens": 2}'),
            ("plan", "--features-json", '{"task_class": "chat", "prompt_tokens": '), ("plan", "--features-json", '[1]'),
            ("plan", "--prompt-tokens", "10"), ("plan", "--task-class", "chat"),
            ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--plans", "2"), ("plan", "--task-class", "chat", "--prompt-tokens", "10", "--plans", ""),
            ("simulate", "--traces-json", '{"token_traces": [], "min_passes": 3, "max_passes": 1}'), ("simulate", "--traces-json", '[NaN]'),
            ("simulate", "--traces-json", '[{"top1_token_id": 1, "top1": 0.9, "top2": Infinity}]'), ("simulate", "--traces-json", '[{"top1_token_id": true, "top1": 0.9, "top2": 0.1}]'),
            ("simulate", "--traces-json", '{"token_traces": [1]}'), ("simulate", "--traces-json", '{"schema": "other.v9", "token_traces": []}'),
            ("simulate", "--traces-json", '{"token_traces": [], "bogus": 1}'), ("simulate", "--traces-json", '[not json]'),
            ("simulate", "--traces-json", '[]'), ("simulate", "--traces", "/nonexistent/kloop/traces.json"),
        ]
        for argv in hostile:
            with self.subTest(argv=" ".join(argv)[:90]):
                rh = _run_cli(*argv, "--json")
                plh = json.loads(rh.stdout)
                self.assertTrue(rh.returncode == 2 and "Traceback" not in rh.stderr and "kloop_adaptive: error:" in rh.stderr and (plh["schema"], plh["ok"]) == (ka.SCHEMA, False) and plh["error"])

        rp = _run_cli("plan", "--task-class", "chat", "--prompt-tokens", "-1")
        self.assertEqual((rp.returncode, rp.stdout, "Traceback" in rp.stderr), (2, "", False))
        for argv in (("bogus",), ("simulate",), ("plan", "--task-class", "chat", "--prompt-tokens", "ten")):
            rx = _run_cli(*argv)
            self.assertTrue(rx.returncode == 2 and "Traceback" not in rx.stderr)

    def test_module_sources_are_ascii(self) -> None:
        for name in ("kloop_adaptive.py", "tests/test_kloop_adaptive.py"):
            raw = (_ts.SANDRUNE_DIR / name).read_bytes()
            self.assertTrue(raw.decode("ascii"), name)
            self.assertNotIn(b"\r\n", raw)


if __name__ == "__main__":
    unittest.main()
