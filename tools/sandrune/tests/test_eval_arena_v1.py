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


if __name__ == "__main__":
    unittest.main()
