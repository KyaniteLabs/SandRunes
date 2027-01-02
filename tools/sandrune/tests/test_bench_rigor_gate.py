#!/usr/bin/env python3
"""Unit tests for bench_rigor_gate.py."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import random
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SANDRUNE_DIR = Path(__file__).resolve().parents[1]
if str(_SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(_SANDRUNE_DIR))

import bench_ledger_validate as blv  # noqa: E402
import bench_rigor_gate as brg  # noqa: E402
import stat_bench as sb  # noqa: E402

N_PAIRS = 12
UP_SHA = "525dba5c3a1f0b9e7d6c5b4a39281706f5e4d3c2"
PRIOR_SHA = "91be8fb913d9d788613fb1387057a9ef3386ea02"
CAND_SHA = "c7007216a06180dac972f9d0c9425701d311e8b0"
MODEL_SHA = "ab" * 32
MODEL_PATH = "models/qwen3.5-4b-q4_k_m.gguf"
ACTIVE_BYTES_PER_TOK = 2.5e9
PIN_PEAK_GBS = 200.0
STREAM_COPY_ROOF_GBS = 165.0
TG_CELL = "m1pro_qwen35_q4km_tg64"
PP_CELL = "rtx2060_qwen35_q4km_pp512"
TASK_CELL = "m1pro_task_arena"
ALL_ARMS = ("upstream_stock", "prior_release", "candidate")


def _levels(start: float, step: float) -> list[float]:
    return [start + step * i for i in range(N_PAIRS)]


def _spread(ratio: float | list[float]) -> list[float]:
    return list(ratio) if isinstance(ratio, list) else [float(ratio)] * N_PAIRS


def _arms() -> dict:
    return {
        "upstream_stock": {"sha": UP_SHA, "binary": "/opt/stock/bin/llama-bench"},
        "prior_release": {"sha": PRIOR_SHA, "binary": "/opt/v1.1/bin/llama-bench"},
        "candidate": {"sha": CAND_SHA, "binary": "/opt/head/bin/llama-bench"},
    }


def _args_by_arm() -> dict:
    tail = ["-m", MODEL_PATH, "-ngl", "99", "-fa", "1", "-r", "1"]
    return {arm: [f"/opt/{arm}/bin/llama-bench", *tail] for arm in ALL_ARMS}


def _comparison(baseline_arm: str, metric: str, *, higher_is_better: bool = True) -> dict:
    return {"baseline_arm": baseline_arm, "metric": metric, "higher_is_better": higher_is_better}


def _roofline(series: list[float]) -> dict:
    bw_gbs = ACTIVE_BYTES_PER_TOK / 1e9 * statistics.median(series)
    return {
        "active_bytes_per_tok": ACTIVE_BYTES_PER_TOK,
        "pin_peak_gbs": PIN_PEAK_GBS,
        "stream_copy_roof_gbs": STREAM_COPY_ROOF_GBS,
        "pin_peak_pct": 100.0 * bw_gbs / PIN_PEAK_GBS,
        "stream_copy_roof_pct": 100.0 * bw_gbs / STREAM_COPY_ROOF_GBS,
    }


def _base_cell(cell_id: str, *, kind: str, task: str, platform: str, backend: str, tags: list[str]) -> dict:
    return {
        "cell_id": cell_id,
        "kind": kind,
        "task": task,
        "platform": platform,
        "backend": backend,
        "model_path": MODEL_PATH,
        "model_sha256": MODEL_SHA,
        "quant": "Q4_K_M",
        "ctx": 8192,
        "kv_type": "f16",
        "cli_flags": ["-ngl", "99", "-fa", "1", "-r", "1"],
        "iso_config": True,
        "args_by_arm": _args_by_arm(),
        "arms": _arms(),
        "n_pairs": N_PAIRS,
        "cold_launch_r1": True,
        "schedule": "ABCCBA",
        "exercised_tags": tags,
        "host_unconfounded": True,
    }


def _make_throughput_cell(
    cell_id: str,
    *,
    task: str = "tg64",
    ratio: float | list[float] = 1.08,
    platform: str = "apple_m1_pro",
    backend: str = "vulkan",
    tags: list[str] | None = None,
) -> dict:
    metric = f"{task}_tps"
    start = 19.0 if task.startswith("tg") else 1400.0
    up = _levels(start, 0.05)
    prior = _levels(start * 0.98, 0.05)
    cand = [u * r for u, r in zip(up, _spread(ratio))]
    cell = _base_cell(cell_id, kind="throughput", task=task, platform=platform, backend=backend, tags=tags or ["vulkan", "decode"])
    cell["pairs"] = {"upstream_stock": {metric: up}, "prior_release": {metric: prior}, "candidate": {metric: cand}}
    cell["comparisons"] = [_comparison("upstream_stock", metric), _comparison("prior_release", metric)]
    if task.startswith("tg"):
        cell["roofline"] = {arm: _roofline(series[metric]) for arm, series in cell["pairs"].items()}
    return cell


def _make_task_cell(
    cell_id: str = TASK_CELL,
    *,
    baseline_passed: int = 12,
    candidate_passed: int = 12,
    stratum: str | None = None,
) -> dict:
    up_tps, prior_tps = _levels(19.0, 0.05), _levels(18.6, 0.05)
    up_sec, prior_sec = _levels(120.0, 0.5), _levels(118.0, 0.5)
    cand_sec = [u * 0.90 for u in up_sec]
    up_rate = [1.0 / s for s in up_sec]
    prior_rate = [1.0 / s for s in prior_sec]
    cand_rate = [1.0 / s for s in cand_sec]
    up_tok, prior_tok = _levels(900.0, 1.0), _levels(905.0, 1.0)
    alternating = [1.01 if i % 2 else 0.99 for i in range(N_PAIRS)]
    cell = _base_cell(cell_id, kind="task_arena", task="task_arena", platform="apple_m1_pro", backend="vulkan", tags=["vulkan", "honeykrisp", "task_arena"])
    cell["n_tasks"] = 12
    cell["usable_ctx_tokens"] = 8192
    cell["baseline_passed"] = baseline_passed
    cell["candidate_passed"] = candidate_passed
    cell["pairs"] = {
        "upstream_stock": {
            "tg_tps": up_tps,
            "sec_per_solved_task": up_sec,
            "compute_s_per_solved_task": [s * 0.5 for s in up_sec],
            "solved_tasks_per_sec": up_rate,
            "tokens_per_solved_task": up_tok,
        },
        "prior_release": {
            "tg_tps": prior_tps,
            "sec_per_solved_task": prior_sec,
            "compute_s_per_solved_task": [s * 0.5 for s in prior_sec],
            "solved_tasks_per_sec": prior_rate,
            "tokens_per_solved_task": prior_tok,
        },
        "candidate": {
            "tg_tps": [u * 1.08 for u in up_tps],
            "sec_per_solved_task": cand_sec,
            "compute_s_per_solved_task": [s * 0.5 for s in cand_sec],
            "solved_tasks_per_sec": cand_rate,
            "tokens_per_solved_task": [u * r for u, r in zip(up_tok, alternating)],
        },
    }
    cell["comparisons"] = [
        _comparison("upstream_stock", "tg_tps"),
        _comparison("prior_release", "tg_tps"),
        _comparison("upstream_stock", "sec_per_solved_task", higher_is_better=False),
        _comparison("prior_release", "sec_per_solved_task", higher_is_better=False),
        _comparison("upstream_stock", "compute_s_per_solved_task", higher_is_better=False),
        _comparison("prior_release", "compute_s_per_solved_task", higher_is_better=False),
        _comparison("upstream_stock", "solved_tasks_per_sec", higher_is_better=True),
        _comparison("prior_release", "solved_tasks_per_sec", higher_is_better=True),
        _comparison("upstream_stock", "tokens_per_solved_task", higher_is_better=False),
        _comparison("prior_release", "tokens_per_solved_task", higher_is_better=False),
    ]
    cell["roofline"] = {arm: _roofline(series["tg_tps"]) for arm, series in cell["pairs"].items()}
    if stratum is not None:
        cell["stratum"] = stratum
    return cell


def _finalize_with_stat_bench(data: dict) -> dict:
    """Recompute stats using stat_bench (supports m > 20 and stratified Holm)."""
    strat = str(data.get("holm_strategy") or "") == "stratified_host"
    fams: dict[str, list[dict]] = {}
    for cell in data["cells"]:
        for comp in cell["comparisons"]:
            base = cell["pairs"][comp["baseline_arm"]][comp["metric"]]
            cand = cell["pairs"]["candidate"][comp["metric"]]
            _, comp["p_wilcoxon"] = sb.wilcoxon_signed_rank_diffs_exact([math.log(c / b) for b, c in zip(base, cand)])
            comp["median_ratio"] = statistics.median([c / b for b, c in zip(base, cand)])
            comp["ci_lo"], comp["ci_hi"] = brg.paired_bootstrap_ci(base, cand)
            fam = str(cell.get("holm_family") or f"{cell.get('platform') or 'unknown'}:{comp['baseline_arm']}") if strat else "global"
            fams.setdefault(fam, []).append(comp)
    for fam_hyps in fams.values():
        pvals = [h["p_wilcoxon"] for h in fam_hyps]
        for comp, p_holm in zip(fam_hyps, blv.holm_bonferroni(pvals)):
            comp["p_holm"] = p_holm
            better = comp["median_ratio"] > 1.0 if comp.get("higher_is_better", True) else comp["median_ratio"] < 1.0
            if p_holm >= blv.ALPHA or comp["ci_lo"] <= 1.0 <= comp["ci_hi"]:
                comp["verdict"] = "INCONCLUSIVE"
            else:
                comp["verdict"] = "WIN" if better else "REGRESSION"
    return data


def _finalize(data: dict) -> dict:
    return _finalize_with_stat_bench(data)


def _make_suite() -> dict:
    cells = [
        _make_throughput_cell(TG_CELL, tags=["vulkan", "honeykrisp", "coopmat", "decode"]),
        _make_throughput_cell(PP_CELL, task="pp512", ratio=1.12, platform="rtx_2060", tags=["vulkan", "turing", "prefill"]),
        _make_task_cell(),
    ]
    return {
        "schema": "sandrunes.rigor_suite.v1",
        "suite_id": "v1.2_rc1",
        "claimed_changes": [
            {"id": "PR-503", "required_tags": ["vulkan", "turing"]},
            {"id": "PR-504", "required_tags": ["vulkan", "honeykrisp"]},
        ],
        "cells": cells,
        "summary": {"iso_passing_speedup": {"geomean_ratio": 1.09, "cell_ids": [c["cell_id"] for c in cells]}},
    }


_CLEAN_SUITE = _finalize(_make_suite())


def _make_clean_suite() -> dict:
    return copy.deepcopy(_CLEAN_SUITE)


def _cell(data: dict, cell_id: str) -> dict:
    return next(c for c in data["cells"] if c["cell_id"] == cell_id)


def _to_two_arm(data: dict) -> dict:
    """Rewrite every cell as the historical 2-arm (prior_release vs candidate) ABBA scratch design."""
    for cell in data["cells"]:
        for key in ("arms", "pairs", "roofline", "args_by_arm"):
            if isinstance(cell.get(key), dict):
                cell[key].pop("upstream_stock", None)
        cell["comparisons"] = [c for c in cell["comparisons"] if c["baseline_arm"] != "upstream_stock"]
        cell["schedule"] = "ABBA"
    return _finalize(data)


class TestBenchRigorGate(unittest.TestCase):
    def _assert_fails(self, data: dict, code: str, **kwargs) -> dict:
        res = brg.validate_suite(data, **kwargs)
        self.assertFalse(res["ok"], res["errors"])
        self.assertIn(code, res["codes"], res["errors"])
        return res

    def _assert_code_count(self, res: dict, code: str, count: int) -> None:
        self.assertEqual(sum(1 for v in res["violations"] if v["code"] == code), count, res["errors"])

    # ------------------------------------------------------------------ positive

    def test_clean_release_suite_passes(self) -> None:
        res = brg.validate_suite(_make_clean_suite())
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["codes"], [])
        self.assertEqual(res["n_cells"], 3)
        self.assertEqual(res["mode"], "release")

    def test_validation_is_deterministic(self) -> None:
        s = _make_clean_suite()
        s["cells"][1]["arms"]["prior_release"]["sha"] = "1212d814"
        first = brg.validate_suite(s)
        second = brg.validate_suite(copy.deepcopy(s))
        self.assertEqual(first["errors"], second["errors"])
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_abbreviated_and_full_sha_of_one_commit_are_not_mixed(self) -> None:
        s = _make_clean_suite()
        _cell(s, TG_CELL)["arms"]["prior_release"]["sha"] = PRIOR_SHA[:8]
        _cell(s, TG_CELL)["arms"]["candidate"]["sha"] = CAND_SHA.upper()
        res = brg.validate_suite(s)
        self.assertTrue(res["ok"], res["errors"])

    def test_upstream_sha_may_differ_across_platforms_but_not_within_one(self) -> None:
        s = _make_clean_suite()
        _cell(s, PP_CELL)["arms"]["upstream_stock"]["sha"] = "1212d814"
        self.assertTrue(brg.validate_suite(s)["ok"])
        _cell(s, TG_CELL)["arms"]["upstream_stock"]["sha"] = "1212d814"
        _cell(s, TASK_CELL)["arms"]["upstream_stock"]["sha"] = UP_SHA
        self._assert_fails(s, "MIXED_BASELINE_SHAS")

    def test_two_arm_abba_allowed_only_in_micro_ablation_mode(self) -> None:
        s = _to_two_arm(_make_clean_suite())
        res_micro = brg.validate_suite(s, mode="micro-ablation")
        self.assertTrue(res_micro["ok"], res_micro["errors"])
        res_release = self._assert_fails(s, "MISSING_UPSTREAM_STOCK_ARM")
        self.assertIn("NON_COLD_INTERLEAVED", res_release["codes"])

    def test_micro_ablation_allows_empty_claimed_changes(self) -> None:
        s = _make_clean_suite()
        s["claimed_changes"] = []
        self.assertTrue(brg.validate_suite(s, mode="micro-ablation")["ok"])
        self._assert_fails(s, "UNEXERCISED_CLAIMED_CHANGE")

    def test_full_precision_quant_needs_explicit_diagnostic_flag(self) -> None:
        for quant in ("F16", "BF16", "F32", "FP16", "FP32"):
            with self.subTest(quant=quant):
                s = _make_clean_suite()
                _cell(s, TG_CELL)["quant"] = quant
                self._assert_fails(s, "IMPRACTICAL_WEIGHT_QUANT")
                res = brg.validate_suite(s, allow_diagnostic_fp=True)
                self.assertTrue(res["ok"], res["errors"])
                self.assertTrue(res["allow_diagnostic_full_precision"])

    def test_roofline_percentage_tolerance_is_exactly_0_15_points(self) -> None:
        s = _make_clean_suite()
        for arm in ALL_ARMS:
            _cell(s, TG_CELL)["roofline"][arm]["pin_peak_pct"] += 0.1
        self.assertTrue(brg.validate_suite(s)["ok"])
        for arm in ALL_ARMS:
            _cell(s, TG_CELL)["roofline"][arm]["pin_peak_pct"] += 0.1
        self._assert_fails(s, "IMPOSSIBLE_PIN_CEILING")

    def test_properly_stratified_rescue_is_not_pooled_and_passes(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TASK_CELL)
        cell["baseline_passed"] = 0
        cell["candidate_passed"] = 10
        cell["stratum"] = "correctness_rescue"
        cell["comparisons"] = [c for c in cell["comparisons"] if c["metric"] == "tg_tps"]
        del cell["pairs"]["upstream_stock"]["sec_per_solved_task"], cell["pairs"]["upstream_stock"]["tokens_per_solved_task"]
        s["summary"]["iso_passing_speedup"]["cell_ids"] = [TG_CELL, PP_CELL]
        s["summary"]["correctness_rescue"] = {"n_cells": 1, "cell_ids": [TASK_CELL]}
        _finalize(s)
        res = brg.validate_suite(s)
        self.assertTrue(res["ok"], res["errors"])

    # ------------------------------------------------------------------ negative: arms, SHAs, iso-config

    def test_missing_upstream_stock_arm(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        del cell["arms"]["upstream_stock"]
        del cell["pairs"]["upstream_stock"]
        del cell["roofline"]["upstream_stock"]
        del cell["args_by_arm"]["upstream_stock"]
        cell["comparisons"] = [c for c in cell["comparisons"] if c["baseline_arm"] != "upstream_stock"]
        _finalize(s)
        res = self._assert_fails(s, "MISSING_UPSTREAM_STOCK_ARM")
        self._assert_code_count(res, "MISSING_UPSTREAM_STOCK_ARM", 1)

    def test_missing_candidate_arm(self) -> None:
        s = _make_clean_suite()
        del _cell(s, TG_CELL)["arms"]["candidate"]
        res = self._assert_fails(s, "MISSING_REQUIRED_ARM")
        self.assertNotIn("MISSING_UPSTREAM_STOCK_ARM", res["codes"])

    def test_invalid_sha_syntax_is_rejected(self) -> None:
        for bad in ("91be8f", "91be8fb913d9d788613fb1387057a9ef3386ea021", "not-a-sha", "91be8fb913d9d788613fb1387057a9ef3386ea0zz", 91, None):
            with self.subTest(sha=bad):
                s = _make_clean_suite()
                _cell(s, PP_CELL)["arms"]["prior_release"]["sha"] = bad
                self._assert_fails(s, "MIXED_BASELINE_SHAS")

    def test_mixed_baseline_shas_across_cells(self) -> None:
        s = _make_clean_suite()
        _cell(s, PP_CELL)["arms"]["prior_release"]["sha"] = "1212d814"
        res = self._assert_fails(s, "MIXED_BASELINE_SHAS")
        self.assertTrue(any("91be8fb9" in e and "1212d814" in e for e in res["errors"]), res["errors"])

    def test_candidate_sha_must_be_identical_across_cells(self) -> None:
        s = _make_clean_suite()
        _cell(s, TASK_CELL)["arms"]["candidate"]["sha"] = "deadbeef"
        self._assert_fails(s, "MIXED_BASELINE_SHAS")

    def test_non_iso_config(self) -> None:
        mutations = {
            "iso_config_false": lambda cell: cell.__setitem__("iso_config", False),
            "args_differ": lambda cell: cell["args_by_arm"]["candidate"].__setitem__(-2, "0"),
            "args_missing_arm": lambda cell: cell["args_by_arm"].pop("candidate"),
            "quant_empty": lambda cell: cell.__setitem__("quant", ""),
            "digest_bad": lambda cell: cell.__setitem__("model_sha256", "abc"),
            "ctx_zero": lambda cell: cell.__setitem__("ctx", 0),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TG_CELL))
                self._assert_fails(s, "NON_ISO_CONFIG")

    # ------------------------------------------------------------------ negative: design and power

    def test_underpowered_pairs(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        cell["n_pairs"] = 6
        for arm in ALL_ARMS:
            cell["pairs"][arm]["tg64_tps"] = cell["pairs"][arm]["tg64_tps"][:6]
        _finalize(s)
        self._assert_fails(s, "UNDERPOWERED_PAIRS")

    def test_truncated_pair_array(self) -> None:
        s = _make_clean_suite()
        _cell(s, TG_CELL)["pairs"]["candidate"]["tg64_tps"].pop()
        self._assert_fails(s, "UNDERPOWERED_PAIRS")

    def test_missing_raw_pairs(self) -> None:
        s = _make_clean_suite()
        del _cell(s, PP_CELL)["pairs"]
        res = self._assert_fails(s, "UNDERPOWERED_PAIRS")
        self._assert_code_count(res, "UNDERPOWERED_PAIRS", 4)

    def test_underpowered_task_arena(self) -> None:
        s = _make_clean_suite()
        _cell(s, TASK_CELL)["n_tasks"] = 6
        self._assert_fails(s, "UNDERPOWERED_PAIRS")

    def test_non_cold_interleaved(self) -> None:
        mutations = {
            "warm_launch": lambda cell: cell.__setitem__("cold_launch_r1", False),
            "cold_launch_string": lambda cell: cell.__setitem__("cold_launch_r1", "true"),
            "abba_in_release": lambda cell: cell.__setitem__("schedule", "ABBA"),
            "no_schedule": lambda cell: cell.pop("schedule"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TG_CELL))
                self._assert_fails(s, "NON_COLD_INTERLEAVED")

    def test_abba_with_three_arms_is_not_interleaved(self) -> None:
        s = _make_clean_suite()
        _cell(s, TG_CELL)["schedule"] = "ABBA"
        self._assert_fails(s, "NON_COLD_INTERLEAVED", mode="micro-ablation")

    # ------------------------------------------------------------------ negative: statistics

    def test_stat_mismatch_mutations(self) -> None:
        def cherry_pick(cell: dict) -> None:
            for comp in cell["comparisons"]:
                comp["p_holm"] = comp["p_wilcoxon"]

        mutations = {
            "p_wilcoxon": lambda cell: cell["comparisons"][0].__setitem__("p_wilcoxon", cell["comparisons"][0]["p_wilcoxon"] + 0.01),
            "p_holm_m1_cherry_pick": cherry_pick,
            "median_ratio": lambda cell: cell["comparisons"][0].__setitem__("median_ratio", 1.0),
            "ci_lo": lambda cell: cell["comparisons"][0].__setitem__("ci_lo", 1.0),
            "ci_hi": lambda cell: cell["comparisons"][0].__setitem__("ci_hi", 1.0),
            "p_holm_missing": lambda cell: cell["comparisons"][0].pop("p_holm"),
            "bootstrap_under_resampled": lambda cell: cell.__setitem__("bootstrap_resamples", 500),
            "bootstrap_off_seed": lambda cell: cell.__setitem__("bootstrap_seed", 7),
            "non_positive_pair": lambda cell: cell["pairs"]["candidate"]["tg64_tps"].__setitem__(0, 0.0),
            "nan_pair": lambda cell: cell["pairs"]["candidate"]["tg64_tps"].__setitem__(0, float("nan")),
            "empty_comparisons": lambda cell: cell.__setitem__("comparisons", []),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TG_CELL))
                self._assert_fails(s, "STAT_MISMATCH_OR_OVERCLAIM")

    def test_exact_wilcoxon_beyond_20_pairs_succeeds_via_stat_bench(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        cell["n_pairs"] = 24
        for arm in ALL_ARMS:
            arr = cell["pairs"][arm]["tg64_tps"]
            cell["pairs"][arm]["tg64_tps"] = arr + [x + 0.013 for x in arr]
            cell["roofline"][arm] = _roofline(cell["pairs"][arm]["tg64_tps"])
        _finalize_with_stat_bench(s)
        res = brg.validate_suite(s)
        self.assertTrue(res["ok"], res["errors"])

    def _make_pr_task_cell(self, n_pairs: int) -> dict:
        import hashlib
        arena_path = Path(__file__).resolve().parents[3] / "docs/sandrune/evals/sandrunes_arena_v1.json"
        arena_bytes = arena_path.read_bytes()
        arena_ids = [t["id"] for t in json.loads(arena_bytes)["tasks"]]
        task = _make_task_cell()
        task["n_pairs"] = n_pairs
        task["n_tasks"] = n_pairs * 2
        task["baseline_passed"] = n_pairs * 2
        task["candidate_passed"] = n_pairs * 2
        task["quality_delta"] = False
        task["task_suite_sha256"] = hashlib.sha256(arena_bytes).hexdigest()
        for arm in ALL_ARMS:
            ap = task["pairs"][arm]
            for k in list(ap):
                ap[k] = ap[k][:n_pairs]
            ap["tokens_per_solved_task"] = [float(int(round(v))) for v in ap["tokens_per_solved_task"]]
            task["roofline"][arm] = _roofline(ap["tg_tps"])
        raw = []
        for arm in ALL_ARMS:
            ap = task["pairs"][arm]
            for p in range(n_pairs):
                sec = float(ap["sec_per_solved_task"][p])
                cs = float(ap["compute_s_per_solved_task"][p])
                tok = int(ap["tokens_per_solved_task"][p])
                tps = float(ap["tg_tps"][p])
                for offset in (0, 1):
                    tid = arena_ids[p * 2 + offset]
                    for _attempt in range(2):
                        raw.append({
                            "arm": arm, "pair": p, "task_id": tid, "ok": True,
                            "wall_s": sec, "compute_s": cs, "out_tokens": tok, "gen_tps": tps,
                            "output_sha256": "a" * 64,
                        })
        task["raw_task_observations"] = raw
        return task

    def test_pr_mode_requires_10_pairs_and_blocks_6(self) -> None:
        self.assertEqual(brg.MIN_PAIRS_PR, 10)
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        cell["n_pairs"] = 6
        for arm in ALL_ARMS:
            cell["pairs"][arm]["tg64_tps"] = cell["pairs"][arm]["tg64_tps"][:6]
            cell["roofline"][arm] = _roofline(cell["pairs"][arm]["tg64_tps"])
        s["cells"] = [cell, self._make_pr_task_cell(6)]
        s["claimed_changes"] = [{"id": "PR-504", "required_tags": ["vulkan", "honeykrisp"]}]
        _finalize_with_stat_bench(s)
        res = brg.validate_suite(s, mode="pr")
        self.assertFalse(res["ok"])
        self.assertIn("UNDERPOWERED_PAIRS", res["codes"])

        s10 = _make_clean_suite()
        c10 = _cell(s10, TG_CELL)
        c10["n_pairs"] = 10
        for arm in ALL_ARMS:
            c10["pairs"][arm]["tg64_tps"] = c10["pairs"][arm]["tg64_tps"][:10]
            c10["roofline"][arm] = _roofline(c10["pairs"][arm]["tg64_tps"])
        s10["cells"] = [c10, self._make_pr_task_cell(10)]
        s10["claimed_changes"] = [{"id": "PR-504", "required_tags": ["vulkan", "honeykrisp"]}]
        _finalize_with_stat_bench(s10)
        res10 = brg.validate_suite(s10, mode="pr")
        self.assertTrue(res10["ok"], res10["errors"])

        # PR mode rejects suites without task_arena, summary-only arenas, bad suite SHA, invented task_id, and imbalanced pairs.
        no_arena = copy.deepcopy(s10)
        no_arena["cells"] = [c10]
        _finalize_with_stat_bench(no_arena)
        self._assert_fails(no_arena, "MISSING_TASK_ARENA_CELLS", mode="pr")

        summary_only = copy.deepcopy(s10)
        summary_only["cells"][1].pop("raw_task_observations", None)
        self._assert_fails(summary_only, "TASK_ARENA_CONTRACT", mode="pr")

        bad_sha = copy.deepcopy(s10)
        bad_sha["cells"][1]["task_suite_sha256"] = "0" * 64
        self._assert_fails(bad_sha, "TASK_ARENA_CONTRACT", mode="pr")

        bad_tid = copy.deepcopy(s10)
        bad_tid["cells"][1]["raw_task_observations"][0]["task_id"] = "invented_99"
        self._assert_fails(bad_tid, "TASK_ARENA_CONTRACT", mode="pr")

        imbalanced = copy.deepcopy(s10)
        cand_p0 = [r for r in imbalanced["cells"][1]["raw_task_observations"] if r["arm"] == "candidate" and r["pair"] == 0]
        cand_p0[0]["task_id"] = cand_p0[2]["task_id"]
        self._assert_fails(imbalanced, "TASK_ARENA_CONTRACT", mode="pr")

    def test_decoupled_pairs_tasks_latency_and_quality_delta_sha(self) -> None:
        s = _make_clean_suite()
        tcell = _cell(s, TASK_CELL)
        tcell["n_pairs"] = 12
        tcell["n_tasks"] = 24
        tcell["quality_delta"] = False
        raw = []
        for arm in ALL_ARMS:
            for p in range(12):
                for offset in (0, 1):
                    tid = f"t_{p * 2 + offset:02d}"
                    for _ in range(2):
                        raw.append({
                            "arm": arm, "pair": p, "task_id": tid, "ok": True,
                            "wall_s": 2.0, "compute_s": 1.0, "load_s": 1.0,
                            "out_tokens": 10, "gen_tps": 10.0,
                            "output_sha256": "a" * 64,
                        })
        tcell["raw_task_observations"] = raw
        tcell["baseline_passed"] = 24
        tcell["candidate_passed"] = 24
        errs = brg.validate_raw_task_observations(tcell, require_present=True)
        # Stored pairs arrays intentionally differ from synthetic 2.0/1.0 above; confirm no schema/sha/task_id errors.
        self.assertFalse(any("TASK_ARENA_CONTRACT" == c for c, _ in errs), errs)

        bad_load = copy.deepcopy(tcell)
        bad_load["raw_task_observations"][0]["load_s"] = -0.1
        self.assertTrue(any("load_s" in m for _, m in brg.validate_raw_task_observations(bad_load, require_present=True)))

        bad_wall = copy.deepcopy(tcell)
        bad_wall["raw_task_observations"][0]["wall_s"] = 0.5
        self.assertTrue(any("wall_s" in m for _, m in brg.validate_raw_task_observations(bad_wall, require_present=True)))

        sha_mismatch = copy.deepcopy(tcell)
        for rec in sha_mismatch["raw_task_observations"]:
            if rec["arm"] == "candidate" and rec["pair"] == 0:
                rec["output_sha256"] = "b" * 64
        self.assertTrue(any("output_sha256 mismatch" in m for _, m in brg.validate_raw_task_observations(sha_mismatch, require_present=True)))

        # Swapped lossless SHAs ([A, B] vs [B, A]) must fail single-digest parity.
        sha_swapped = copy.deepcopy(tcell)
        seen_p0: dict[str, int] = {}
        for rec in sha_swapped["raw_task_observations"]:
            if rec["pair"] == 0 and rec["task_id"] == "t_00" and rec["arm"] in ("prior_release", "candidate"):
                idx = seen_p0.get(rec["arm"], 0)
                seen_p0[rec["arm"]] = idx + 1
                rec["output_sha256"] = ("a" if (idx == 0) == (rec["arm"] == "prior_release") else "b") * 64
        self.assertTrue(any("output_sha256 mismatch" in m for _, m in brg.validate_raw_task_observations(sha_swapped, require_present=True)))

        sha_mismatch["quality_delta"] = True
        self.assertFalse(any("output_sha256 mismatch" in m for _, m in brg.validate_raw_task_observations(sha_mismatch, require_present=True)))

        # Non-boolean quality_delta must fail closed.
        bad_qd = copy.deepcopy(tcell)
        bad_qd["quality_delta"] = "false"
        self.assertTrue(any("must be a bool" in m for _, m in brg.validate_raw_task_observations(bad_qd, require_present=True)))

        # Missing output_sha256 on lossless v2 arena run (has task_id) must fail closed when require_present=True.
        no_sha = copy.deepcopy(tcell)
        for rec in no_sha["raw_task_observations"]:
            if rec["arm"] == "candidate" and rec["pair"] == 0:
                rec.pop("output_sha256", None)
        self.assertTrue(any("requires 64-hex output_sha256" in m for _, m in brg.validate_raw_task_observations(no_sha, require_present=True)))

    def test_stratified_holm_groups_within_host_and_baseline(self) -> None:
        s = _make_clean_suite()
        s["holm_strategy"] = "stratified_host"
        _finalize_with_stat_bench(s)
        res = brg.validate_suite(s)
        self.assertTrue(res["ok"], res["errors"])

        # Missing family key in dict planned_holm_family_m must fail closed.
        s_bad = copy.deepcopy(s)
        s_bad["planned_holm_family_m"] = {"apple_m1:prior_release": 4}
        res_bad = brg.validate_suite(s_bad)
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("planned_holm_family_m missing positive entry" in e for e in res_bad["errors"]), res_bad["errors"])

    def test_git_diff_surface_rules_cover_android_mobile_and_dory2_loop(self) -> None:
        required = brg._required_surfaces_from_paths([
            "mobile/android/jni/sandrune_jni.cpp",
            "mobile/common/sandrune_mobile_autotune.h",
            "src/models/dory2.cpp",
            "tests/test-dory2-loop-draft.cpp",
        ])
        self.assertIn("android_mobile", required)
        self.assertIn("dory2_loop", required)
        self.assertIn("mobile/android/jni/sandrune_jni.cpp", required["android_mobile"][1])
        self.assertIn("src/models/dory2.cpp", required["dory2_loop"][1])

    def test_git_diff_surface_rule_covers_opencl_backend(self) -> None:
        required = brg._required_surfaces_from_paths([
            "ggml/src/ggml-opencl/ops/mul_mat.cpp",
            "ggml/src/ggml-opencl/kernels/mul_mat_q4_0.cl",
        ])
        self.assertIn("opencl", required)
        self.assertEqual(required["opencl"][0], "OpenCL backend")
        self.assertEqual(
            required["opencl"][1],
            ["ggml/src/ggml-opencl/ops/mul_mat.cpp", "ggml/src/ggml-opencl/kernels/mul_mat_q4_0.cl"],
        )

        s = _make_clean_suite()
        s["touched_paths"] = ["ggml/src/ggml-opencl/ops/mul_mat.cpp"]
        res = self._assert_fails(s, "UNEXERCISED_GIT_DIFF_SURFACE")
        self._assert_code_count(res, "UNEXERCISED_GIT_DIFF_SURFACE", 1)
        self.assertIn("opencl", res["violations"][0]["message"])

        _cell(s, TASK_CELL)["exercised_tags"].append("opencl")
        self.assertTrue(brg.validate_suite(s)["ok"])

    def test_rescue_suite_with_empty_comparisons_passes_dual_roofline(self) -> None:
        s = _make_clean_suite()
        tcell = _cell(s, TASK_CELL)
        tcell["stratum"] = brg.RESCUE_STRATUM
        tcell["baseline_passed"] = 0
        tcell["candidate_passed"] = tcell["n_tasks"]
        tcell["comparisons"] = []
        s["summary"][brg.SPEEDUP_STRATUM]["cell_ids"] = [
            cid for cid in s["summary"][brg.SPEEDUP_STRATUM]["cell_ids"] if cid != TASK_CELL
        ]
        res = brg.validate_suite(s, mode="release")
        self.assertNotIn("MISSING_DUAL_ROOFLINE", res["codes"], res["errors"])

    def test_lossless_sha_and_quality_delta_fail_closed_even_when_require_present_false(self) -> None:
        s = _make_clean_suite()
        tcell = _cell(s, TASK_CELL)
        tcell["n_pairs"] = 12
        tcell["n_tasks"] = 24
        tcell["quality_delta"] = False
        raw = []
        for arm in ALL_ARMS:
            for p in range(12):
                for offset in (0, 1):
                    tid = f"t_{p * 2 + offset:02d}"
                    for _ in range(2):
                        raw.append({
                            "arm": arm, "pair": p, "task_id": tid, "ok": True,
                            "wall_s": 2.0, "compute_s": 1.0, "load_s": 1.0,
                            "out_tokens": 10, "gen_tps": 10.0,
                            "output_sha256": "a" * 64,
                        })
        tcell["raw_task_observations"] = raw
        tcell["baseline_passed"] = 24
        tcell["candidate_passed"] = 24

        # One-sided candidate SHA omission fails closed even with require_present=False.
        cand_drop = copy.deepcopy(tcell)
        for rec in cand_drop["raw_task_observations"]:
            if rec["arm"] == "candidate" and rec["pair"] == 0:
                rec.pop("output_sha256", None)
        errs_drop = brg.validate_raw_task_observations(cand_drop, require_present=False)
        self.assertTrue(any("output_sha256" in m for _, m in errs_drop), errs_drop)

        # Prior omitted + candidate present fails closed via union key iteration.
        prior_drop = copy.deepcopy(tcell)
        for rec in prior_drop["raw_task_observations"]:
            if rec["arm"] == "prior_release" and rec["pair"] == 0:
                rec.pop("output_sha256", None)
        errs_prior = brg.validate_raw_task_observations(prior_drop, require_present=False)
        self.assertTrue(any("output_sha256" in m for _, m in errs_prior), errs_prior)

        # quality_delta=True with equal pass counts and no KLD/top-p fails closed.
        qd_empty = copy.deepcopy(tcell)
        qd_empty["quality_delta"] = True
        errs_qd = brg.validate_raw_task_observations(qd_empty, require_present=False)
        self.assertTrue(any("quality_delta=true requires" in m for _, m in errs_qd), errs_qd)

        # Passes quality evidence rule when kld_delta <= 0.0 or candidate_passed > baseline_passed.
        qd_kld = copy.deepcopy(qd_empty)
        qd_kld["kld_delta"] = -0.01
        self.assertFalse(any("quality_delta=true requires" in m for _, m in brg.validate_raw_task_observations(qd_kld, require_present=False)))

    def test_dory2_shared_file_hunk_detection(self) -> None:
        s = _make_clean_suite()
        s["touched_paths"] = ["src/llama-context.cpp"]
        for cell in s["cells"]:
            cell["exercised_tags"] = [t for t in cell["exercised_tags"] if t != "dory2_loop"]
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            with mock.patch.object(brg, "_git_diff_paths", return_value=["src/llama-context.cpp"]), \
                 mock.patch.object(brg, "_git_diff_touches_symbol", return_value=["src/llama-context.cpp"]):
                res_hit = brg.validate_suite(s, git_repo=repo)
                self.assertIn("UNEXERCISED_GIT_DIFF_SURFACE", res_hit["codes"], res_hit["errors"])
                self.assertTrue(any("surface:dory2_loop" in e for e in res_hit["errors"]), res_hit["errors"])
            with mock.patch.object(brg, "_git_diff_paths", return_value=["src/llama-context.cpp"]), \
                 mock.patch.object(brg, "_git_diff_touches_symbol", return_value=[]):
                res_miss = brg.validate_suite(s, git_repo=repo)
                self.assertFalse(any("surface:dory2_loop" in e for e in res_miss["errors"]), res_miss["errors"])

    def test_immediate_eos_zero_tps_allowed_only_for_failing_quality_delta_and_rescue_baseline(self) -> None:
        s = _make_clean_suite()
        tcell = _cell(s, TASK_CELL)
        tcell["n_pairs"] = 12
        tcell["n_tasks"] = 24
        tcell["stratum"] = brg.RESCUE_STRATUM
        tcell["quality_delta"] = True
        tcell["baseline_passed"] = 0
        tcell["candidate_passed"] = 24
        tcell["comparisons"] = []
        s["summary"][brg.SPEEDUP_STRATUM]["cell_ids"] = [
            cid for cid in s["summary"][brg.SPEEDUP_STRATUM]["cell_ids"] if cid != TASK_CELL
        ]
        tcell["pairs"]["prior_release"]["tg_tps"] = [0.0] * 12
        tcell["roofline"]["prior_release"]["pin_peak_pct"] = 0.0
        tcell["roofline"]["prior_release"]["stream_copy_roof_pct"] = 0.0
        raw = []
        for arm in ALL_ARMS:
            for p in range(12):
                for offset in (0, 1):
                    tid = f"t_{p * 2 + offset:02d}"
                    for _ in range(2):
                        is_prior = arm == "prior_release"
                        raw.append({
                            "arm": arm, "pair": p, "task_id": tid,
                            "ok": not is_prior,
                            "wall_s": 2.0, "compute_s": 1.0, "load_s": 1.0,
                            "out_tokens": 1 if is_prior else 10,
                            "gen_tps": 0.0 if is_prior else 10.0,
                            "output_sha256": "a" * 64,
                        })
        tcell["raw_task_observations"] = raw
        errs_ok = brg.validate_raw_task_observations(tcell, require_present=True)
        self.assertFalse(any("gen_tps" in m for _, m in errs_ok), errs_ok)
        res_ok = brg.validate_suite(s, mode="release")
        self.assertNotIn("IMPOSSIBLE_PIN_CEILING", res_ok["codes"], res_ok["errors"])
        self.assertNotIn("MISSING_DUAL_ROOFLINE", res_ok["codes"], res_ok["errors"])

        # Candidate arm with 0.0 tg_tps / pin_peak_pct must still fail closed.
        bad_cand = copy.deepcopy(s)
        bt = _cell(bad_cand, TASK_CELL)
        bt["pairs"]["candidate"]["tg_tps"] = [0.0] * 12
        bt["roofline"]["candidate"]["pin_peak_pct"] = 0.0
        bt["roofline"]["candidate"]["stream_copy_roof_pct"] = 0.0
        res_bad_cand = brg.validate_suite(bad_cand, mode="release")
        self.assertIn("IMPOSSIBLE_PIN_CEILING", res_bad_cand["codes"], res_bad_cand["errors"])

        # Passing run or quality_delta=False with gen_tps=0.0 must fail closed.
        bad_pass = copy.deepcopy(tcell)
        bad_pass["raw_task_observations"][0]["gen_tps"] = 0.0
        bad_pass["raw_task_observations"][0]["ok"] = True
        self.assertTrue(any("gen_tps" in m for _, m in brg.validate_raw_task_observations(bad_pass, require_present=True)))

        bad_lossless = copy.deepcopy(tcell)
        bad_lossless["quality_delta"] = False
        self.assertTrue(any("gen_tps" in m for _, m in brg.validate_raw_task_observations(bad_lossless, require_present=True)))

    def test_bootstrap_resamples_may_only_go_up(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        cell["bootstrap_resamples"] = 2500
        for comp in cell["comparisons"]:
            base = cell["pairs"][comp["baseline_arm"]]["tg64_tps"]
            comp["ci_lo"], comp["ci_hi"] = brg.paired_bootstrap_ci(base, cell["pairs"]["candidate"]["tg64_tps"], resamples=2500)
        self.assertTrue(brg.validate_suite(s)["ok"])

    def test_stat_overclaim_win_with_non_significant_or_straddling_ci(self) -> None:
        s = _make_clean_suite()
        inconclusive = [c for c in _cell(s, TASK_CELL)["comparisons"] if c["metric"] == "tokens_per_solved_task"]
        self.assertEqual({c["verdict"] for c in inconclusive}, {"INCONCLUSIVE"})
        self.assertTrue(all(c["p_holm"] >= 0.05 for c in inconclusive))
        for comp in inconclusive:
            comp["verdict"] = "WIN"
        res = self._assert_fails(s, "STAT_OVERCLAIM")
        overclaims = [v for v in res["violations"] if v["code"] == "STAT_OVERCLAIM"]
        self.assertEqual(
            {v["scope"] for v in overclaims},
            {f"{TASK_CELL}#c{i} (tokens_per_solved_task vs {arm})" for i, arm in ((8, "upstream_stock"), (9, "prior_release"))},
        )
        for scope in {v["scope"] for v in overclaims}:
            messages = [v["message"] for v in overclaims if v["scope"] == scope]
            self.assertTrue(any("p_holm=" in m for m in messages), messages)
            self.assertTrue(any("straddles 1.0" in m for m in messages), messages)
        self.assertTrue(all(v["message"].startswith("verdict=WIN") for v in overclaims))

    def test_stat_overclaim_verdict_contradicts_direction(self) -> None:
        s = _make_clean_suite()
        sec = [c for c in _cell(s, TASK_CELL)["comparisons"] if c["metric"] == "sec_per_solved_task"]
        self.assertEqual({c["verdict"] for c in sec}, {"WIN"})
        sec[0]["verdict"] = "REGRESSION"
        self._assert_fails(s, "STAT_OVERCLAIM")

    # ------------------------------------------------------------------ negative: roofline and quant

    def test_impossible_pin_ceiling(self) -> None:
        mutations = {
            "pin_over_100": lambda r: r.__setitem__("pin_peak_pct", 120.0),
            "pin_zero": lambda r: r.__setitem__("pin_peak_pct", 0.0),
            "pin_negative": lambda r: r.__setitem__("pin_peak_pct", -1.0),
            "stream_zero": lambda r: r.__setitem__("stream_copy_roof_pct", 0.0),
            "pin_pct_disagrees": lambda r: r.__setitem__("pin_peak_pct", r["pin_peak_pct"] + 5.0),
            "stream_pct_disagrees": lambda r: r.__setitem__("stream_copy_roof_pct", r["stream_copy_roof_pct"] - 3.0),
            "stream_roof_above_pin": lambda r: r.__setitem__("stream_copy_roof_gbs", 250.0),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TG_CELL)["roofline"]["candidate"])
                self._assert_fails(s, "IMPOSSIBLE_PIN_CEILING")

    def test_missing_dual_roofline(self) -> None:
        def drop_stream_pct(cell: dict) -> None:
            for arm in ALL_ARMS:
                del cell["roofline"][arm]["stream_copy_roof_pct"]

        mutations = {
            "stream_pct_missing": drop_stream_pct,
            "roofline_missing": lambda cell: cell.pop("roofline"),
            "arm_missing": lambda cell: cell["roofline"].pop("candidate"),
            "active_bytes_zero": lambda cell: cell["roofline"]["candidate"].__setitem__("active_bytes_per_tok", 0),
            "stream_roof_zero": lambda cell: cell["roofline"]["candidate"].__setitem__("stream_copy_roof_gbs", 0),
            "pin_peak_missing": lambda cell: cell["roofline"]["prior_release"].pop("pin_peak_gbs"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TG_CELL))
                self._assert_fails(s, "MISSING_DUAL_ROOFLINE")

    def test_decode_cell_without_tps_metric_cannot_verify_roofline(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TG_CELL)
        cell["comparisons"] = [{**c, "metric": "tg_tps"} for c in cell["comparisons"]]
        for arm in ALL_ARMS:
            cell["pairs"][arm]["tg_tps"] = cell["pairs"][arm].pop("tg64_tps")
        _finalize(s)
        self.assertTrue(brg.validate_suite(s)["ok"])
        cell["comparisons"][0]["metric"] = "decode_tps"
        for arm in ("upstream_stock", "candidate"):
            cell["pairs"][arm]["decode_tps"] = cell["pairs"][arm]["tg_tps"]
        _finalize(s)
        res = self._assert_fails(s, "MISSING_DUAL_ROOFLINE")
        self.assertTrue(any("cannot derive median_tps" in e for e in res["errors"]), res["errors"])

    def test_prefill_cell_does_not_require_roofline(self) -> None:
        s = _make_clean_suite()
        _cell(s, PP_CELL)["roofline"] = {"candidate": _roofline(_cell(s, PP_CELL)["pairs"]["candidate"]["pp512_tps"])}
        res = brg.validate_suite(s)
        self.assertFalse(res["ok"])
        self.assertIn("MISSING_DUAL_ROOFLINE", res["codes"])

    def test_impractical_weight_quant(self) -> None:
        s = _make_clean_suite()
        _cell(s, TG_CELL)["quant"] = "F16"
        res = self._assert_fails(s, "IMPRACTICAL_WEIGHT_QUANT")
        self._assert_code_count(res, "IMPRACTICAL_WEIGHT_QUANT", 1)

    # ------------------------------------------------------------------ negative: stratification and claims

    def test_unstratified_correctness_rescue(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TASK_CELL)
        cell["baseline_passed"] = 0
        cell["candidate_passed"] = 10
        res = self._assert_fails(s, "UNSTRATIFIED_CORRECTNESS_RESCUE")
        self._assert_code_count(res, "UNSTRATIFIED_CORRECTNESS_RESCUE", 2)
        self.assertTrue(any("stratum='correctness_rescue'" in e for e in res["errors"]), res["errors"])
        self.assertTrue(any("must not be pooled" in e for e in res["errors"]), res["errors"])

    def test_tagged_rescue_pooled_into_speedup_geomean(self) -> None:
        s = _make_clean_suite()
        cell = _cell(s, TASK_CELL)
        cell.update({"baseline_passed": 0, "candidate_passed": 10, "stratum": "correctness_rescue"})
        res = self._assert_fails(s, "UNSTRATIFIED_CORRECTNESS_RESCUE")
        self._assert_code_count(res, "UNSTRATIFIED_CORRECTNESS_RESCUE", 1)
        s["summary"]["iso_passing_speedup"]["cell_ids"] = [TG_CELL, PP_CELL]
        self.assertTrue(brg.validate_suite(s)["ok"])

    def test_rescue_stratum_on_a_passing_cell_is_mislabeled(self) -> None:
        s = _make_clean_suite()
        _cell(s, TASK_CELL)["stratum"] = "correctness_rescue"
        self._assert_fails(s, "UNSTRATIFIED_CORRECTNESS_RESCUE")

    def test_task_arena_contract(self) -> None:
        mutations = {
            "ctx_too_small": lambda cell: cell.__setitem__("usable_ctx_tokens", 2048),
            "ctx_missing": lambda cell: cell.pop("usable_ctx_tokens"),
            "baseline_passed_missing": lambda cell: cell.pop("baseline_passed"),
            "candidate_passed_over_n_tasks": lambda cell: cell.__setitem__("candidate_passed", 13),
            "sec_endpoint_missing": lambda cell: cell.__setitem__(
                "comparisons", [c for c in cell["comparisons"] if c["metric"] != "sec_per_solved_task"]
            ),
            "rate_endpoint_missing": lambda cell: cell.__setitem__(
                "comparisons", [c for c in cell["comparisons"] if c["metric"] != "solved_tasks_per_sec"]
            ),
            "tok_endpoint_missing": lambda cell: cell.__setitem__(
                "comparisons", [c for c in cell["comparisons"] if c["metric"] != "tokens_per_solved_task"]
            ),
            "n_tasks_missing": lambda cell: cell.pop("n_tasks"),
            "stratum_vocabulary": lambda cell: cell.__setitem__("stratum", "whatever"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                s = _make_clean_suite()
                mutate(_cell(s, TASK_CELL))
                self._assert_fails(s, "TASK_ARENA_CONTRACT")

    def test_unexercised_claimed_change(self) -> None:
        s = _make_clean_suite()
        s["claimed_changes"].append({"id": "PR-502", "required_tags": ["metal", "moe"]})
        res = self._assert_fails(s, "UNEXERCISED_CLAIMED_CHANGE")
        self._assert_code_count(res, "UNEXERCISED_CLAIMED_CHANGE", 1)

    def test_claim_needs_a_full_tag_subset_on_one_cell(self) -> None:
        s = _make_clean_suite()
        s["claimed_changes"] = [{"id": "PR-499", "required_tags": ["turing", "honeykrisp"]}]
        self._assert_fails(s, "UNEXERCISED_CLAIMED_CHANGE")
        s["claimed_changes"] = [{"id": "PR-499", "required_tags": []}]
        self._assert_fails(s, "UNEXERCISED_CLAIMED_CHANGE")
        s["claimed_changes"] = [{"id": "PR-499"}]
        self._assert_fails(s, "UNEXERCISED_CLAIMED_CHANGE")

    # ------------------------------------------------------------------ legacy, schema, leaks, CLI

    def test_legacy_ledgers_are_inspected_deterministically(self) -> None:
        legacy_rows = {"rows": [{"arena": "a1", "n_pairs": 12, "p_wilcoxon_log_ratio": 0.000488, "verdict": "WIN"}]}
        res = brg.validate_suite(legacy_rows)
        self.assertFalse(res["ok"])
        for code in (
            "SCHEMA_MISMATCH",
            "MISSING_UPSTREAM_STOCK_ARM",
            "NON_ISO_CONFIG",
            "NON_COLD_INTERLEAVED",
            "STAT_MISMATCH_OR_OVERCLAIM",
            "UNEXERCISED_CLAIMED_CHANGE",
        ):
            self.assertIn(code, res["codes"], res["errors"])
        self.assertEqual(res["errors"], brg.validate_suite(copy.deepcopy(legacy_rows))["errors"])

        legacy_receipt = {"comparisons": [{"cell_id": "c1", "n_pairs": 12, "baseline_type": "upstream_stock"}]}
        res_receipt = brg.validate_suite(legacy_receipt)
        self.assertFalse(res_receipt["ok"])
        self.assertIn("SCHEMA_MISMATCH", res_receipt["codes"])
        self.assertIn("MISSING_UPSTREAM_STOCK_ARM", res_receipt["codes"])

    def test_schema_mismatch_and_malformed_roots(self) -> None:
        for data in ({"schema": "other.v9", "cells": []}, {"cells": []}, [], "text", None, {"foo": "bar"}):
            with self.subTest(data=data):
                res = brg.validate_suite(data)
                self.assertFalse(res["ok"])
                self.assertIn("SCHEMA_MISMATCH", res["codes"])
        self.assertFalse(brg.validate_suite({"schema": "sandrunes.rigor_suite.v1", "cells": ["nope", 3]})["ok"])
        with self.assertRaises(ValueError):
            brg.validate_suite({}, mode="release-ish")

    def test_rejects_private_leak(self) -> None:
        s = _make_clean_suite()
        s["cells"][0]["note"] = "/" + "home" + "/" + "qu" + "incy" + "/models/x.gguf"
        res = self._assert_fails(s, "LEAK_DETECTED")
        self.assertTrue(any("leak_scan" in e for e in res["errors"]), res["errors"])

    def test_cli_exit_codes_and_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps(_make_clean_suite()), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = brg.main([str(path)])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("RIGOR_GATE=PASS", buf.getvalue())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_json = brg.main([str(path), "--json"])
            self.assertEqual(rc_json, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            failing = _make_clean_suite()
            _cell(failing, PP_CELL)["arms"]["prior_release"]["sha"] = "1212d814"
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(failing), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_bad = brg.main([str(bad)])
            self.assertEqual(rc_bad, 1)
            self.assertIn("RIGOR_GATE=FAIL", buf.getvalue())
            self.assertIn("MIXED_BASELINE_SHAS", buf.getvalue())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc_missing = brg.main([str(Path(tmp) / "missing.json")])
            self.assertEqual(rc_missing, 1)

    def test_composite_v1_1_scratch_defects_fire_all_five_classes(self) -> None:
        s = _make_clean_suite()
        tg = _cell(s, TG_CELL)
        for key in ("arms", "pairs", "roofline", "args_by_arm"):
            tg[key].pop("upstream_stock")
        tg["comparisons"] = [c for c in tg["comparisons"] if c["baseline_arm"] != "upstream_stock"]
        for arm in ("prior_release", "candidate"):
            del tg["roofline"][arm]["stream_copy_roof_pct"]
        _cell(s, PP_CELL)["arms"]["prior_release"]["sha"] = "1212d814"
        _cell(s, TASK_CELL).update({"baseline_passed": 0, "candidate_passed": 10})
        s["claimed_changes"] = [
            {"id": "#503", "required_tags": ["vulkan", "turing", "cm1"]},
            {"id": "#497", "required_tags": ["fitq2", "cuda"]},
            {"id": "#502", "required_tags": ["metal", "moe", "dedup"]},
        ]
        _finalize(s)
        res = brg.validate_suite(s)
        self.assertFalse(res["ok"])
        for code in (
            "MISSING_UPSTREAM_STOCK_ARM",
            "MIXED_BASELINE_SHAS",
            "UNEXERCISED_CLAIMED_CHANGE",
            "UNSTRATIFIED_CORRECTNESS_RESCUE",
            "MISSING_DUAL_ROOFLINE",
        ):
            self.assertIn(code, res["codes"], res["errors"])
        self._assert_code_count(res, "UNEXERCISED_CLAIMED_CHANGE", 3)
        self._assert_code_count(res, "UNSTRATIFIED_CORRECTNESS_RESCUE", 2)

    def test_release_rejects_pure_tok_per_sec_suite_without_task_arena(self) -> None:
        s = _make_clean_suite()
        s["cells"] = [c for c in s["cells"] if c.get("kind") != "task_arena"]
        s["summary"]["iso_passing_speedup"]["cell_ids"] = [c["cell_id"] for c in s["cells"]]
        _finalize(s)
        res = self._assert_fails(s, "MISSING_TASK_ARENA_CELLS")
        self._assert_code_count(res, "MISSING_TASK_ARENA_CELLS", 1)
        # Micro-ablation mode still permits targeted kernel-only microbenchmarks
        s_ab = _to_two_arm(copy.deepcopy(s))
        _finalize(s_ab)
        self.assertTrue(brg.validate_suite(s_ab, mode="micro-ablation")["ok"])

    def test_git_diff_surface_rejects_unexercised_touched_subsystems(self) -> None:
        s = _make_clean_suite()
        s["touched_paths"] = [
            "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
            "common/speculative.cpp",
            "src/llama-grammar.cpp",
            "ggml/src/ggml-fitq2.c",
        ]
        res = self._assert_fails(s, "UNEXERCISED_GIT_DIFF_SURFACE")
        # vulkan is exercised; speculative, grammar_schema, and fitq2 are not
        self._assert_code_count(res, "UNEXERCISED_GIT_DIFF_SURFACE", 3)

        # Exercising speculative + grammar_schema and explicitly waiving fitq2 passes cleanly
        _cell(s, TASK_CELL)["exercised_tags"].extend(["speculative", "grammar_schema"])
        s["waived_surfaces"] = [{"tag": "fitq2", "reason": "Timed in separate CUDA sm_75 micro-ablation receipt"}]
        self.assertTrue(brg.validate_suite(s)["ok"])

        # Short/empty waiver reason fails closed
        s["waived_surfaces"] = [{"tag": "fitq2", "reason": "skip"}]
        self._assert_fails(s, "UNEXERCISED_GIT_DIFF_SURFACE")

    # ------------------------------------------------------------------ plan-only pre-spend manifest

    def _make_plan_manifest(self, *, planned_pairs: int = N_PAIRS) -> dict:
        s = _make_clean_suite()
        s.pop("summary", None)
        for cell in s["cells"]:
            cell.pop("pairs", None)
            cell.pop("comparisons", None)
            cell.pop("roofline", None)
            cell.pop("baseline_passed", None)
            cell.pop("candidate_passed", None)
            cell.pop("n_pairs", None)
            cell["planned_pairs"] = planned_pairs
            cell["n_ctx"] = cell.pop("ctx")
            if cell.get("kind") == "task_arena":
                cell["planned_metrics"] = list(brg.TASK_EFFICIENCY_METRICS)
        return s

    def test_plan_only_passes_on_skeleton_manifest_without_measured_arrays(self) -> None:
        m = self._make_plan_manifest()
        res_plan = brg.validate_suite(m, mode="release", plan_only=True)
        self.assertTrue(res_plan["ok"], res_plan["errors"])
        self.assertTrue(res_plan["plan_only"])
        self.assertEqual(res_plan["n_cells"], 3)

        # Full post-run validation must still fail on a skeleton manifest.
        res_full = brg.validate_suite(m, mode="release", plan_only=False)
        self.assertFalse(res_full["ok"])
        self.assertIn("UNDERPOWERED_PAIRS", res_full["codes"])
        self.assertIn("STAT_MISMATCH_OR_OVERCLAIM", res_full["codes"])

    def test_plan_only_pr_mode_allows_10_pairs_and_rejects_fewer(self) -> None:
        m10 = self._make_plan_manifest(planned_pairs=10)
        res_pr = brg.validate_suite(m10, mode="pr", plan_only=True)
        self.assertTrue(res_pr["ok"], res_pr["errors"])
        self._assert_fails(m10, "UNDERPOWERED_PAIRS", mode="release", plan_only=True)

        m9 = self._make_plan_manifest(planned_pairs=9)
        self._assert_fails(m9, "UNDERPOWERED_PAIRS", mode="pr", plan_only=True)

        m6 = self._make_plan_manifest(planned_pairs=6)
        self._assert_fails(m6, "UNDERPOWERED_PAIRS", mode="pr", plan_only=True)

    def test_plan_only_enforces_arms_sha_collision_schedule_iso_config_and_leaks(self) -> None:
        # Missing upstream_stock arm
        m_no_up = self._make_plan_manifest()
        del _cell(m_no_up, TG_CELL)["arms"]["upstream_stock"]
        self._assert_fails(m_no_up, "MISSING_UPSTREAM_STOCK_ARM", mode="release", plan_only=True)

        # SHA collision across arms within one cell
        m_collide = self._make_plan_manifest()
        _cell(m_collide, TG_CELL)["arms"]["candidate"]["sha"] = PRIOR_SHA
        self._assert_fails(m_collide, "MIXED_BASELINE_SHAS", mode="release", plan_only=True)

        # Non-ABCCBA schedule rejected in release and pr
        m_sched = self._make_plan_manifest()
        _cell(m_sched, TG_CELL)["schedule"] = "ABBA"
        self._assert_fails(m_sched, "NON_COLD_INTERLEAVED", mode="release", plan_only=True)

        # Missing backend fails iso-config check
        m_iso = self._make_plan_manifest()
        _cell(m_iso, TG_CELL)["backend"] = ""
        self._assert_fails(m_iso, "NON_ISO_CONFIG", mode="release", plan_only=True)

        # Leak scan still active in plan-only mode
        m_leak = self._make_plan_manifest()
        _cell(m_leak, TG_CELL)["note"] = "/" + "home" + "/" + "qu" + "incy" + "/models/x.gguf"
        self._assert_fails(m_leak, "LEAK_DETECTED", mode="release", plan_only=True)

    def test_plan_only_enforces_task_arena_and_git_diff_surface_with_real_repo(self) -> None:
        import subprocess

        # Missing task_arena cell rejected in release plan-only
        m_no_ta = self._make_plan_manifest()
        m_no_ta["cells"] = [c for c in m_no_ta["cells"] if c.get("kind") != "task_arena"]
        self._assert_fails(m_no_ta, "MISSING_TASK_ARENA_CELLS", mode="release", plan_only=True)

        # Missing planned task-efficiency metric rejected
        m_bad_ta = self._make_plan_manifest()
        _cell(m_bad_ta, TASK_CELL)["planned_metrics"] = ["sec_per_solved_task"]
        self._assert_fails(m_bad_ta, "TASK_ARENA_CONTRACT", mode="release", plan_only=True)

        # Real git repo diff surface coverage check in plan-only mode
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            def git(*args: str) -> str:
                proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
                return proc.stdout.strip()

            git("init")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test User")
            (repo / "common").mkdir()
            (repo / "common" / "speculative.cpp").write_text("// base\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "base")
            prior = git("rev-parse", "HEAD")

            (repo / "common" / "speculative.cpp").write_text("// changed\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "cand")
            cand = git("rev-parse", "HEAD")

            m = self._make_plan_manifest()
            for cell in m["cells"]:
                cell["arms"]["prior_release"]["sha"] = prior
                cell["arms"]["candidate"]["sha"] = cand
            res_fail = self._assert_fails(m, "UNEXERCISED_GIT_DIFF_SURFACE", mode="release", plan_only=True, git_repo=repo)
            self.assertTrue(any("speculative" in e for e in res_fail["errors"]), res_fail["errors"])

            _cell(m, TASK_CELL)["exercised_tags"].append("speculative")
            res_ok = brg.validate_suite(m, mode="release", plan_only=True, git_repo=repo)
            self.assertTrue(res_ok["ok"], res_ok["errors"])

    def test_plan_only_cli_flag_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "manifest.json"
            manifest.write_text(json.dumps(self._make_plan_manifest()), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = brg.main([str(manifest), "--plan-only", "--json"])
            self.assertEqual(rc, 0, buf.getvalue())
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["plan_only"])

            bad = self._make_plan_manifest(planned_pairs=4)
            bad_path = Path(td) / "bad_manifest.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_bad = brg.main([str(bad_path), "--mode", "pr", "--plan-only"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("UNDERPOWERED_PAIRS", buf.getvalue())

    def test_release_requires_both_baseline_comparisons_per_metric(self) -> None:
        for drop_arm in ("prior_release", "upstream_stock"):
            with self.subTest(drop_arm=drop_arm):
                s = _make_clean_suite()
                cell = _cell(s, TG_CELL)
                cell["comparisons"] = [c for c in cell["comparisons"] if c["baseline_arm"] != drop_arm]
                _finalize(s)
                res = self._assert_fails(s, "STAT_MISMATCH_OR_OVERCLAIM", mode="release")
                self.assertTrue(any(f"missing baseline_arm {drop_arm}" in e for e in res["errors"]), res["errors"])

    def test_raw_task_and_throughput_observations_reconcile(self) -> None:
        s = _make_clean_suite()
        task = _cell(s, TASK_CELL)
        raw_tasks = []
        for arm in ALL_ARMS:
            ap = task["pairs"][arm]
            for p in range(N_PAIRS):
                sec = float(ap["sec_per_solved_task"][p])
                tok = int(round(float(ap["tokens_per_solved_task"][p])))
                ap["tokens_per_solved_task"][p] = float(tok)
                for _attempt in range(2):
                    raw_tasks.append({
                        "arm": arm, "pair": p, "ok": True,
                        "wall_s": sec, "compute_s": sec * 0.5,
                        "out_tokens": tok, "gen_tps": float(ap["tg_tps"][p]),
                    })
        task["raw_task_observations"] = raw_tasks

        tg = _cell(s, TG_CELL)
        tg["raw_pair_observations"] = [
            {
                "arm": arm, "pair": p, "wall_s": 1.0,
                "build_commit": tg["arms"][arm]["sha"],
                "rows": [{"avg_ts": tg["pairs"][arm]["tg64_tps"][p], "n_gen": 64, "n_prompt": 0, "n_depth": 0}],
            }
            for arm in ALL_ARMS for p in range(N_PAIRS) for _run in range(2)
        ]
        _finalize(s)
        ok_res = brg.validate_suite(s, mode="release")
        self.assertTrue(ok_res["ok"], ok_res["errors"])

        # Contradictory task summary fails TASK_ARENA_CONTRACT.
        bad_pass = copy.deepcopy(s)
        for rec in _cell(bad_pass, TASK_CELL)["raw_task_observations"]:
            if rec["arm"] == "candidate":
                rec["ok"] = False
        self._assert_fails(bad_pass, "TASK_ARENA_CONTRACT", mode="release")

        # Tampered task latency vs raw_task_observations fails STAT_MISMATCH_OR_OVERCLAIM.
        bad_lat = copy.deepcopy(s)
        _cell(bad_lat, TASK_CELL)["pairs"]["candidate"]["sec_per_solved_task"][0] += 10.0
        self._assert_fails(bad_lat, "STAT_MISMATCH_OR_OVERCLAIM", mode="release")

        # Tampered throughput raw_pair_observations fails STAT_MISMATCH_OR_OVERCLAIM.
        bad_tp = copy.deepcopy(s)
        _cell(bad_tp, TG_CELL)["raw_pair_observations"][0]["rows"][0]["avg_ts"] += 5.0
        self._assert_fails(bad_tp, "STAT_MISMATCH_OR_OVERCLAIM", mode="release")

        # Tampered compute_s_per_solved_task fails STAT_MISMATCH_OR_OVERCLAIM.
        bad_cs = copy.deepcopy(s)
        _cell(bad_cs, TASK_CELL)["pairs"]["candidate"]["compute_s_per_solved_task"][0] += 5.0
        self._assert_fails(bad_cs, "STAT_MISMATCH_OR_OVERCLAIM", mode="release")

        # Confounded host flag and dirty host_samples both fail CONFOUNDED_HOST.
        bad_host = copy.deepcopy(s)
        _cell(bad_host, TG_CELL)["host_unconfounded"] = False
        self._assert_fails(bad_host, "CONFOUNDED_HOST", mode="release")

        dirty_sample = copy.deepcopy(s)
        _cell(dirty_sample, TASK_CELL)["raw_task_observations"][0]["host_samples"] = [
            {"phase": "mid", "clean": False, "load_ratio": 2.4, "ac_online": False}
        ]
        self._assert_fails(dirty_sample, "CONFOUNDED_HOST", mode="release")

        # Significant compute_s_per_solved_task regression fires COMPUTE_LATENCY_REGRESSION even with INCONCLUSIVE label.
        reg = copy.deepcopy(s)
        rcell = _cell(reg, TASK_CELL)
        rcell["pairs"]["candidate"]["compute_s_per_solved_task"] = [
            v * 1.25 for v in rcell["pairs"]["prior_release"]["compute_s_per_solved_task"]
        ]
        for rec in rcell["raw_task_observations"]:
            if rec["arm"] == "candidate":
                rec["compute_s"] = rcell["pairs"]["candidate"]["compute_s_per_solved_task"][rec["pair"]]
        _finalize(reg)
        for comp in rcell["comparisons"]:
            if comp["baseline_arm"] == "prior_release" and comp["metric"] == "compute_s_per_solved_task":
                comp["verdict"] = "INCONCLUSIVE"
        self._assert_fails(reg, "COMPUTE_LATENCY_REGRESSION", mode="release")


class TestBenchRigorGateHelpers(unittest.TestCase):
    def test_paired_bootstrap_ci_is_deterministic_and_seed_sensitive(self) -> None:
        base = _levels(19.0, 0.05)
        rng = random.Random(3)
        cand = [u * (1.06 + rng.uniform(-0.05, 0.05)) for u in base]
        first = brg.paired_bootstrap_ci(base, cand)
        self.assertEqual(first, brg.paired_bootstrap_ci(base, cand))
        self.assertLess(first[0], first[1])
        self.assertNotEqual(first, brg.paired_bootstrap_ci(base, cand, seed=1))
        self.assertEqual(first, brg.paired_bootstrap_ci(base, cand, seed=brg.BOOTSTRAP_SEED))
        self.assertEqual(brg.paired_bootstrap_ci(base, [b * 1.08 for b in base]), (1.08, 1.08))
        with self.assertRaises(ValueError):
            brg.paired_bootstrap_ci([], [])

    def test_exact_wilcoxon_on_constant_log_ratio(self) -> None:
        p_val, k = blv.exact_wilcoxon_signed_rank([math.log(1.08)] * N_PAIRS)
        self.assertEqual(k, N_PAIRS)
        self.assertAlmostEqual(p_val, 2.0 / (1 << N_PAIRS), places=12)

    def test_sha_groups_merge_abbreviations(self) -> None:
        groups = brg._sha_groups(["91be8fb9", "91be8fb913d9d788613fb1387057a9ef3386ea02", "1212d814"])
        self.assertEqual([sorted(g) for g in groups], [["1212d814"], ["91be8fb9", "91be8fb913d9d788613fb1387057a9ef3386ea02"]])
        self.assertEqual(len(brg._sha_groups([UP_SHA, UP_SHA[:7]])), 1)

    def test_speedup_pool_shapes(self) -> None:
        self.assertEqual(brg._speedup_pool({"iso_passing_speedup": {"cell_ids": ["a", "b"]}}), {"a", "b"})
        self.assertEqual(brg._speedup_pool({"iso_passing_speedup": ["a"]}), {"a"})
        self.assertEqual(brg._speedup_pool({"iso_passing_speedup": 3}), set())
        self.assertEqual(brg._speedup_pool(None), set())


if __name__ == "__main__":
    unittest.main()
