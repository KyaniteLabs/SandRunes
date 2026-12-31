#!/usr/bin/env python3
"""Unit tests for bench_ledger_validate.py."""

from __future__ import annotations

import copy
import math
import unittest

import bench_ledger_validate as blv  # noqa: E402


def _make_optb_sample() -> dict:
    a1 = [100.0 + i for i in range(12)]
    b1 = [x * 1.05 for x in a1]
    a2 = [50.0 + i for i in range(12)]
    b2 = [x * 0.99 for x in a2]
    p1_log, _ = blv.exact_wilcoxon_signed_rank([math.log(y / x) for x, y in zip(a1, b1)])
    p1_raw, _ = blv.exact_wilcoxon_signed_rank([y - x for x, y in zip(a1, b1)])
    p2_log, _ = blv.exact_wilcoxon_signed_rank([math.log(y / x) for x, y in zip(a2, b2)])
    p2_raw, _ = blv.exact_wilcoxon_signed_rank([y - x for x, y in zip(a2, b2)])
    adj_log = blv.holm_bonferroni([p1_log, p2_log], family_m=2)
    adj_raw = blv.holm_bonferroni([p1_raw, p2_raw], family_m=2)
    return {
        "planned_holm_family_m": 2,
        "cells": [
            {"cell_id": "c_q4", "raw": {"stock": {"pp_tps": a1}, "head": {"pp_tps": b1}}},
            {"cell_id": "c_q8", "raw": {"stock": {"pp_tps": a2}, "head": {"pp_tps": b2}}},
        ],
        "comparisons": [
            {
                "arena": "test_gpu",
                "cell_id": "c_q4",
                "model": "qwen35_4b",
                "quant": "Q4_K_M",
                "metric": "pp512",
                "baseline_type": "upstream_stock",
                "n_pairs": 12,
                "geomean_ratio": 1.05,
                "p_wilcoxon_log_ratio": p1_log,
                "p_wilcoxon_raw_diff": p1_raw,
                "p_holm_log": adj_log[0],
                "p_holm_raw": adj_raw[0],
                "p_holm_primary": adj_log[0],
                "verdict": "WIN",
            },
            {
                "arena": "test_gpu",
                "cell_id": "c_q8",
                "model": "qwen35_4b",
                "quant": "Q8_0",
                "metric": "pp512",
                "baseline_type": "upstream_stock",
                "n_pairs": 12,
                "geomean_ratio": 0.99,
                "p_wilcoxon_log_ratio": p2_log,
                "p_wilcoxon_raw_diff": p2_raw,
                "p_holm_log": adj_log[1],
                "p_holm_raw": adj_raw[1],
                "p_holm_primary": adj_log[1],
                "verdict": "REGRESSION",
            },
        ],
    }


def _make_ledger_sample() -> dict:
    return {
        "rows": [
            {
                "arena": "a1",
                "regime": "iso_config_engine",
                "baseline_type": "v0.10.3",
                "candidate_arm": "v1rc",
                "workload": "m1 pp512",
                "model_norm": "modelx_q4km",
                "n_pairs": 12,
                "holm_family_m": 2,
                "p_wilcoxon_log_ratio": 0.000488,
                "p_wilcoxon_raw_diff": 0.000488,
                "p_holm_arena_log": 0.000976,
                "p_holm_arena_raw": 0.000976,
                "p_holm_primary": 0.000976,
                "p_holm_primary_source": "arena_regime_baseline_active",
                "geomean_ratio": 1.08,
                "verdict": "WIN",
                "patch_sha256": "a" * 64,
            },
            {
                "arena": "a1",
                "regime": "iso_config_engine",
                "baseline_type": "v0.10.3",
                "candidate_arm": "v1rc",
                "workload": "m1 tg64",
                "model_norm": "modelx_q4km",
                "n_pairs": 12,
                "holm_family_m": 2,
                "p_wilcoxon_log_ratio": 0.5,
                "p_wilcoxon_raw_diff": 0.5,
                "p_holm_arena_log": 0.5,
                "p_holm_arena_raw": 0.5,
                "p_holm_primary": 0.5,
                "p_holm_primary_source": "arena_regime_baseline_active",
                "geomean_ratio": 1.001,
                "verdict": "INCONCLUSIVE",
                "patch_sha256": None,
            },
        ]
    }


class TestBenchLedgerValidate(unittest.TestCase):
    def test_valid_optb_receipt_passes_multi_quant(self) -> None:
        res = blv.validate_ledger(_make_optb_sample())
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["n_cells_with_gt1_quant"], 1)

    def test_single_quant_requires_flag(self) -> None:
        sample = _make_ledger_sample()
        res_strict = blv.validate_ledger(sample)
        self.assertFalse(res_strict["ok"])
        self.assertTrue(any("single_quant_confound" in e for e in res_strict["errors"]))
        res_allow = blv.validate_ledger(sample, allow_single_quant=True)
        self.assertTrue(res_allow["ok"], res_allow["errors"])

    def test_rejects_empty_rows_and_unknown_schema(self) -> None:
        self.assertFalse(blv.validate_ledger({"rows": []}, allow_single_quant=True)["ok"])
        self.assertFalse(blv.validate_ledger({"foo": "bar"}, allow_single_quant=True)["ok"])

    def test_rejects_bad_pairs_and_truncated_raw(self) -> None:
        s = _make_optb_sample()
        s["cells"][0]["raw"]["stock"]["pp_tps"] = s["cells"][0]["raw"]["stock"]["pp_tps"][:-1]
        res = blv.validate_ledger(s)
        self.assertFalse(res["ok"])
        self.assertTrue(any("pair count mismatch" in e for e in res["errors"]))

        s2 = _make_ledger_sample()
        s2["rows"][0]["n_pairs"] = 0
        res2 = blv.validate_ledger(s2, allow_single_quant=True)
        self.assertFalse(res2["ok"])
        self.assertTrue(any("n_pairs" in e for e in res2["errors"]))

    def test_rejects_empty_oecp_and_prose_patch_digest(self) -> None:
        s = _make_ledger_sample()
        s["oecp"] = {"empty_case": {}}
        s["rows"][0]["patch_digest"] = "not-a-sha256-digest"
        res = blv.validate_ledger(s, allow_single_quant=True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("oecp.empty_case" in e for e in res["errors"]))
        self.assertTrue(any("patch_digest" in e for e in res["errors"]))

    def test_rejects_holm_mismatch_and_hidden_regression(self) -> None:
        s = _make_ledger_sample()
        s["rows"][0]["p_holm_arena_log"] = 0.083008
        s["rows"][0]["p_holm_primary"] = 0.014648
        s["rows"][0]["verdict"] = "INCONCLUSIVE"
        res = blv.validate_ledger(s, allow_single_quant=True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("p_holm_arena_log" in e for e in res["errors"]))
        self.assertTrue(any("INCONCLUSIVE" in e for e in res["errors"]))

    def test_rejects_private_leak(self) -> None:
        s = copy.deepcopy(_make_ledger_sample())
        s["rows"][0]["note"] = "http://" + "100.70" + ".1.2:" + "4681" + "0"
        res = blv.validate_ledger(s, allow_single_quant=True)
        self.assertFalse(res["ok"])
        self.assertTrue(any("leak_scan" in e for e in res["errors"]))

    def test_stratified_and_runtime_proof_accepts_clean(self) -> None:
        doc = {
            "headline_summary": {"kind": "end_to_end_model", "source_cell_ids": ["e2e_1"]},
            "stratified_cells": [
                {
                    "cell_id": "e2e_1",
                    "kind": "end_to_end_model",
                    "claimed_feature": "cpu_repack_q4k",
                    "runtime_counter_proof": {"repack_tensors": 196},
                    "host_unconfounded": True,
                },
                {
                    "cell_id": "op_1",
                    "kind": "microkernel_op",
                    "claimed_feature": "iq2_xs_tgsram",
                    "runtime_counter_proof": "IQ2XS_SHMEM_GRID=1",
                    "host_unconfounded": True,
                },
                {
                    "cell_id": "arena_1",
                    "kind": "task_arena",
                    "sec_per_solved_task": 12.5,
                    "wall_ratio": 1.08,
                },
            ],
        }
        res = blv.validate_ledger(doc)
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["n_stratified_checked"], 3)

    def test_stratified_rejects_pooling_wall_ratio_and_confound(self) -> None:
        doc = {
            "headline_summary": {
                "kind": "end_to_end_model",
                "pooled_kinds": ["end_to_end_model", "microkernel_op"],
                "source_cell_ids": ["op_1"],
            },
            "stratified_cells": [
                {"cell_id": "op_1", "kind": "microkernel_op"},
                {"cell_id": "arena_bad", "kind": "task_arena", "sec_per_solved_task": 9.0},
                {"cell_id": "feat_bad", "kind": "end_to_end_model", "claimed_feature": "repack", "host_unconfounded": False},
                {"cell_id": "kind_bad", "kind": "synthetic_guess"},
            ],
        }
        res = blv.validate_ledger(doc)
        self.assertFalse(res["ok"])
        joined = "\n".join(res["errors"])
        self.assertIn("stratified_pool_violation", joined)
        self.assertIn("wall_ratio", joined)
        self.assertIn("runtime_counter_proof", joined)
        self.assertIn("host_unconfounded", joined)
        self.assertIn("invalid or missing kind", joined)


if __name__ == "__main__":
    unittest.main()
