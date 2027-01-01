#!/usr/bin/env python3
"""Contract and grader tests for docs/sandrune/evals/sandrunes_arena_v1.json."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SANDRUNE_DIR = REPO_ROOT / "tools/sandrune"
if str(SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(SANDRUNE_DIR))

import bench_ledger_validate as blv  # noqa: E402
import run_release_rigor_bench as rrb  # noqa: E402

ARENA_PATH = REPO_ROOT / "docs/sandrune/evals/sandrunes_arena_v1.json"


def _good_output(task: dict) -> str:
    g = task["grader"]
    exp = task["expected"]
    if g == "exact_int":
        return f"{task['prompt']}\n{int(exp)}\n"
    if g == "exact_token":
        return f"{task['prompt']}\n{exp}\n"
    if g == "json_schema_match":
        payload = {k: exp["exact_values"].get(k, "placeholder") for k in exp["required_keys"]}
        payload.update(exp["exact_values"])
        return f"{task['prompt']}\n{json.dumps(payload)}\n"
    if g == "regex_group":
        return f"{task['prompt']}\n{task.get('sample_match') or exp.get('sample_match') or exp['value']}\n"
    raise AssertionError(f"Unsupported grader: {g}")


def _bad_output(task: dict) -> str:
    g = task["grader"]
    exp = task["expected"]
    if g == "exact_int":
        return f"{task['prompt']}\n{int(exp) + 1}\n"
    if g == "exact_token":
        return f"{task['prompt']}\nWRONG_{exp}\n"
    if g == "json_schema_match":
        return f"{task['prompt']}\n{{}}\n"
    if g == "regex_group":
        return f"{task['prompt']}\nno match here\n"
    raise AssertionError(f"Unsupported grader: {g}")


class TestEvalArenaV1(unittest.TestCase):
    def test_arena_schema_categories_ascii_and_leaks(self) -> None:
        self.assertTrue(ARENA_PATH.is_file(), f"Missing {ARENA_PATH}")
        raw = ARENA_PATH.read_text(encoding="utf-8")
        self.assertTrue(all(ord(ch) < 128 for ch in raw), "sandrunes_arena_v1.json must be pure ASCII")
        data = json.loads(raw)
        leaks: list[str] = []
        blv._scan_leaks(data, leaks)
        self.assertEqual(leaks, [], f"Leak scan hits: {leaks}")

        suite_id, digest, loaded = rrb.load_arena_tasks_file(ARENA_PATH)
        self.assertEqual(suite_id, "sandrunes.eval_arena.v1:1.0.0")
        self.assertEqual(len(digest), 64)
        self.assertEqual(len(loaded), 24)

        by_cat: dict[str, int] = {}
        lc_tiers: dict[str, int] = {}
        for t in data["tasks"]:
            cat = t["category"]
            by_cat[cat] = by_cat.get(cat, 0) + 1
            if cat == "long_context":
                lc_tiers[t["ctx_tier"]] = lc_tiers.get(t["ctx_tier"], 0) + 1
            self.assertTrue(64 <= int(t["max_tokens"]) <= 256, t["id"])
            self.assertTrue(str(t.get("verify_note") or "").strip(), t["id"])
        self.assertEqual(
            by_cat,
            {"code_trace": 6, "structured_json": 6, "long_context": 6, "quant_reasoning": 6},
        )
        self.assertEqual(lc_tiers, {"standard_4k": 4, "long_16k": 2})

    def test_all_24_tasks_grade_true_and_corrupted_fail(self) -> None:
        data = json.loads(ARENA_PATH.read_text(encoding="utf-8"))
        for task in data["tasks"]:
            with self.subTest(task_id=task["id"]):
                if task["grader"] == "regex_group":
                    sample = task.get("sample_match")
                    if sample is not None:
                        self.assertTrue(rrb.grade_arena_task(f"{task['prompt']}\n{sample}\n", task["prompt"], task))
                else:
                    self.assertTrue(rrb.grade_arena_task(_good_output(task), task["prompt"], task))
                self.assertFalse(rrb.grade_arena_task(_bad_output(task), task["prompt"], task))

    def test_strict_grader_rejects_abuse_and_strips_closed_think_blocks(self) -> None:
        tasks = {t["id"]: t for t in json.loads(ARENA_PATH.read_text(encoding="utf-8"))["tasks"]}
        abuse_cases = [
            ("code_01", "13 is wrong. My answer is 999"),
            ("code_01", "13.5"),
            ("code_05", f"{tasks['code_05']['expected']} WRONG"),
            ("json_03", json.dumps(dict(tasks["json_03"]["expected"]["exact_values"], fake=9))),
            ("niah_03", "WRONG CHECKSUM: QX-81C7"),
            ("code_01", "<think>unclosed reasoning 13"),
        ]
        for tid, bad in abuse_cases:
            with self.subTest(task_id=tid, bad=bad):
                task = tasks[tid]
                self.assertFalse(rrb.grade_arena_task(f"{task['prompt']}\n{bad}", task["prompt"], task))

        # Duplicate JSON keys and bool/int conflation inside nested lists must fail.
        jtask = {
            "grader": "json_schema_match",
            "expected": {"required_keys": ["a", "arr"], "exact_values": {"a": 1, "arr": [True, 1]}},
        }
        self.assertFalse(rrb.grade_arena_task('{"a": 2, "a": 1, "arr": [true, 1]}', "", jtask))
        self.assertFalse(rrb.grade_arena_task('{"a": 1, "arr": [1, 1]}', "", jtask))
        self.assertFalse(rrb.grade_arena_task('```json\n{"a": 1, "arr": [true, 1]}\n```', "", jtask))
        self.assertTrue(rrb.grade_arena_task('{"a": 1, "arr": [true, 1]}', "", jtask))

        # Closed <think>...</think> blocks (including blank lines) and leading </think> strip cleanly.
        c1 = tasks["code_01"]
        self.assertTrue(rrb.grade_arena_task(f"{c1['prompt']}\n<think>step 1\n\nstep 2</think>\n13\n", c1["prompt"], c1))
        self.assertTrue(rrb.grade_arena_task(f"{c1['prompt']}</think>13\n", c1["prompt"], c1))


if __name__ == "__main__":
    unittest.main()
