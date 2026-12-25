#!/usr/bin/env python3
"""Unit, fail-closed, and CLI tests for tools/sandrune/moe_pruner.py (MO-02)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import moe_pruner as mp  # noqa: E402

REPO_ROOT = _ts.REPO_ROOT


def _layer(hits: list[int], *, layer: int = 0, top_k: int = 1, expert_bytes: int = 256,
           shared_bytes: int = 0, sigs: list[list[float]] | None = None) -> dict[str, object]:
    entry: dict[str, object] = {
        "layer": layer, "n_experts": len(hits), "top_k": top_k,
        "expert_hits": {str(i): h for i, h in enumerate(hits)},
        "expert_bytes": expert_bytes, "shared_bytes": shared_bytes,
    }
    if sigs is not None:
        entry["expert_sigs"] = {str(i): s for i, s in enumerate(sigs)}
    return entry


def _dead_layer() -> dict[str, object]:
    return _layer([100, 90, 80, 70, 60, 50, 0, 0], top_k=2, expert_bytes=1000, shared_bytes=500)


def _merge_layer() -> dict[str, object]:
    return _layer([10, 9, 8, 1], layer=1, top_k=1, sigs=[[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [1.0, 0.05]])


def _plan(layers: object, **kwargs: object) -> dict[str, object]:
    return mp.plan_expert_pruning(layers, **kwargs)  # type: ignore[arg-type]


def _write(tmp: str, name: str, payload: object) -> Path:
    path = Path(tmp) / name
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="ascii")
    return path


def _run_cli(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.sandrune.moe_pruner", *argv],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
    )


class TestExpertPruning(unittest.TestCase):
    def test_dead_expert_pruning_and_bytes_saved(self) -> None:
        doc = _plan({"layers": [_dead_layer()]})
        lay = doc["layers"][0]
        self.assertEqual((lay["dead_experts"], lay["cold_experts"], lay["pruned"]), ([6, 7], [], [6, 7]))
        self.assertEqual((lay["experts_kept"], lay["experts_pruned"], lay["experts_merged"]), (6, 2, 0))
        self.assertEqual((lay["bytes_saved"], lay["original_bytes"], lay["new_bytes"], doc["totals"]["bytes_saved"]), (2000, 8500, 6500, 2000))
        self.assertAlmostEqual(lay["compression_ratio"], 8500 / 6500, places=9)
        self.assertEqual(doc["schema"], mp.SCHEMA)

    def test_cold_expert_below_uniform_share_is_labelled(self) -> None:
        lay = _plan([_layer([50, 30, 10, 10, 0, 0], top_k=1, expert_bytes=10)], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay["cold_experts"], lay["dead_experts"], lay["pruned"]), ([3], [4, 5], [3, 4, 5]))
        reasons = {e["old_id"]: e["reason"] for e in lay["router_remap"]}
        self.assertEqual((reasons[3], reasons[4], reasons[0]), ("cold", "dead", "hot"))

    def test_kept_never_below_top_k(self) -> None:
        for ratio, min_e in ((0.01, None), (0.1, 1), (0.25, 2)):
            lay = _plan([_layer([9, 8, 7, 6, 5, 4, 3, 2], top_k=5)], target_keep_ratio=ratio, min_experts_per_layer=min_e)["layers"][0]
            self.assertEqual((lay["experts_kept"], lay["keep_floor"]), (5, 5))
            self.assertGreaterEqual(lay["experts_kept"], lay["top_k"])
            self.assertEqual([e["new_id"] for e in lay["router_remap"] if e["action"] == "kept"], [0, 1, 2, 3, 4])

    def test_min_experts_per_layer_raises_floor(self) -> None:
        doc = _plan([_layer([9, 8, 7, 6, 5, 4, 3, 2], top_k=2)], target_keep_ratio=0.25, min_experts_per_layer=6)
        self.assertEqual((doc["layers"][0]["experts_kept"], doc["layers"][0]["keep_floor"], doc["params"]["min_experts_per_layer"]), (6, 6, 6))

    def test_ratio_one_keeps_everything(self) -> None:
        doc = _plan([_layer([3, 0, 0, 0], top_k=1)], target_keep_ratio=1.0)
        lay = doc["layers"][0]
        self.assertEqual((lay["experts_kept"], lay["pruned"], lay["bytes_saved"], lay["compression_ratio"], doc["quality_gate"]["verdict"]), (4, [], 0, 1.0, mp.VERDICT_HOLD))

    def test_layer_with_zero_total_hits(self) -> None:
        lay = _plan([_layer([0, 0, 0, 0], top_k=1)], target_keep_ratio=0.5)["layers"][0]
        r = lay["router_renormalization"]
        self.assertEqual((r["total_hits"], r["retained_routing_mass_ratio"], r["renormalization_scale"], lay["dead_experts"], lay["pruned"]), (0, 0.0, None, [2, 3], [2, 3]))

    def test_wrapper_mapping_schema_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan({"schema": "other.v9", "layers": [_dead_layer()]})
        self.assertEqual(_plan({"schema": mp.SCHEMA, "layers": [_dead_layer()]})["layers"][0]["layer"], 0)

    def test_layers_sorted_by_index_regardless_of_input_order(self) -> None:
        a, b = _layer([5, 4, 3, 0], layer=7, top_k=1), _layer([5, 4, 3, 0], layer=2, top_k=1)
        doc = _plan([a, b])
        self.assertEqual([lay["layer"] for lay in doc["layers"]], [2, 7])
        self.assertEqual(json.dumps(doc, sort_keys=True), json.dumps(_plan([b, a]), sort_keys=True))


class TestExpertMerging(unittest.TestCase):
    def test_cold_expert_merged_into_hot_expert(self) -> None:
        lay = _plan([_merge_layer()], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay["experts_kept"], lay["pruned"]), (2, [2]))
        self.assertEqual(lay["merged"], [{"survivor": 0, "absorbed": 3, "cosine": round(1.0 / (1.0025 ** 0.5), 12)}])
        self.assertGreaterEqual(lay["merged"][0]["cosine"], 0.92)
        rm = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual((rm[3]["action"], rm[3]["merged_into"], rm[3]["new_id"]), ("merged_into", 0, rm[0]["new_id"]))
        self.assertEqual((rm[0]["action"], rm[0]["absorbs"], rm[2]["action"], rm[2]["new_id"], rm[2]["reason"]), ("kept", [3], "pruned", None, "low_rank"))

    def test_merge_weights_are_frequency_weighted(self) -> None:
        g = _plan([_merge_layer()], target_keep_ratio=0.5)["layers"][0]["merge_groups"][0]
        self.assertEqual((g["members"], g["survivor_old_id"], g["routing_counts"], g["degenerate_uniform_fallback"], g["formula"]),
                         ([0, 3], 0, {"0": 10, "3": 1}, False, "(w_a * E_a + w_b * E_b) / (w_a + w_b)"))
        self.assertAlmostEqual(g["weights"]["0"], 10 / 11, places=9)
        self.assertAlmostEqual(g["weights"]["3"], 1 / 11, places=9)
        self.assertAlmostEqual(sum(g["weights"].values()), 1.0, places=9)

    def test_merge_below_threshold_and_no_signatures_prune(self) -> None:
        lay = _plan([_merge_layer()], target_keep_ratio=0.5, merge_sim_threshold=0.999)["layers"][0]
        self.assertEqual((lay["pruned"], lay["merge_groups"], lay["experts_merged"]), ([2, 3], [], 0))
        lay_ns = _plan([_layer([10, 9, 8, 1], top_k=1)], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay_ns["pruned"], lay_ns["merge_groups"]), ([2, 3], []))

    def test_deterministic_tie_breaking_prefers_lower_id_then_weight(self) -> None:
        tie = _layer([5, 5, 5, 5], top_k=1, sigs=[[1.0, 1.0]] * 4)
        da, db = _plan([tie], target_keep_ratio=0.5), _plan([dict(tie)], target_keep_ratio=0.5)
        lay = da["layers"][0]
        self.assertEqual((lay["experts_kept"], [(m["absorbed"], m["survivor"]) for m in lay["merged"]], lay["merge_groups"][0]["members"]), (2, [(2, 0), (3, 0)], [0, 2, 3]))
        for w in lay["merge_groups"][0]["weights"].values():
            self.assertAlmostEqual(w, 1 / 3, places=9)
        self.assertEqual(json.dumps(da, sort_keys=True), json.dumps(db, sort_keys=True))
        lay_w = _plan([_layer([8, 9, 1, 1], top_k=1, sigs=[[1.0, 1.0]] * 4)], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay_w["merged"]], [(2, 1), (3, 1)])

    def test_partner_highest_cosine_and_at_risk_pair_and_direction(self) -> None:
        lay_c = _plan([_layer([10, 9, 8, 1], top_k=1, sigs=[[1.0, 0.0], [0.95, 0.31224989991991992], [0.6, 0.8], [0.475, 0.15612494995995996]])], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay_c["merged"][0]["survivor"], lay_c["merged"][0]["cosine"]), (1, 1.0))
        lay_p = _plan([_layer([10, 9, 1, 1], top_k=1, sigs=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]])], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay_p["pruned"], [(m["absorbed"], m["survivor"]) for m in lay_p["merged"]], lay_p["experts_kept"], lay_p["retained_routing_mass_ratio"]), ([], [(3, 2)], 3, 1.0))
        rm = {e["old_id"]: e for e in lay_p["router_remap"]}
        self.assertEqual((rm[2]["action"], rm[2]["absorbs"], rm[2]["new_id"]), ("kept", [3], 2))
        lay_z = _plan([_layer([0, 0, 0, 0], top_k=1, sigs=[[1.0, 1.0]] * 4)], target_keep_ratio=0.5)["layers"][0]
        self.assertTrue(lay_z["merge_groups"][0]["degenerate_uniform_fallback"])
        for w in lay_z["merge_groups"][0]["weights"].values():
            self.assertAlmostEqual(w, 1 / 3, places=9)
        lay_d = _plan([_layer([10, 9, 8, 1], top_k=1, sigs=[[2.0, 0.0], [0.0, 0.5], [7.0, 7.0], [100.0, 0.0]])], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual((lay_d["merged"][0]["cosine"], lay_d["merged"][0]["survivor"]), (1.0, 0))

    def test_five_expert_at_risk_survivor_not_double_pruned(self) -> None:
        lay = _plan([_layer([100, 90, 80, 2, 1], top_k=1, sigs=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])], target_keep_ratio=0.6)["layers"][0]
        self.assertEqual((lay["experts_kept"], lay["experts_pruned"], lay["experts_merged"], lay["pruned"]), (4, 0, 1, []))
        self.assertEqual(lay["merged"], [{"survivor": 3, "absorbed": 4, "cosine": 1.0}])
        r = lay["router_renormalization"]
        self.assertEqual((r["dropped_logit_ids"], r["pruned_hits"], r["retained_hits"]), ([], 0, 273))
        rm = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual((rm[3]["action"], rm[3]["absorbs"], rm[4]["action"], rm[4]["merged_into"]), (mp.ACTION_KEPT, [4], mp.ACTION_MERGED, 3))

    def test_merge_chain_records_final_survivor(self) -> None:
        c1 = _layer([100, 90, 5, 4, 1], top_k=1, sigs=[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [math.cos(0.3), math.sin(0.3), 0.0], [math.cos(0.6), math.sin(0.6), 0.0]])
        lay = _plan([c1], target_keep_ratio=0.4, merge_sim_threshold=0.92)["layers"][0]
        self.assertEqual((lay["experts_kept"], lay["experts_pruned"], lay["experts_merged"], lay["pruned"], [(m["absorbed"], m["survivor"]) for m in lay["merged"]]), (3, 0, 2, [], [(3, 2), (4, 2)]))
        rm = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual((rm[2]["action"], rm[2]["absorbs"], rm[3]["merged_into"], rm[4]["merged_into"]), (mp.ACTION_KEPT, [3, 4], 2, 2))
        c2 = _layer([100, 90, 5, 1], top_k=1, sigs=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [math.cos(0.3), math.sin(0.3), 0.0], [math.cos(0.6), math.sin(0.6), 0.0]])
        lh = _plan([c2], target_keep_ratio=0.5, merge_sim_threshold=0.92)["layers"][0]
        self.assertEqual((lh["experts_kept"], lh["experts_pruned"], lh["experts_merged"], [(m["absorbed"], m["survivor"]) for m in lh["merged"]]), (2, 0, 2, [(2, 0), (3, 0)]))

    def test_zero_vector_skipped_at_zero_threshold(self) -> None:
        lay = _plan([_layer([10, 9, 8, 1], top_k=1, sigs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])], target_keep_ratio=0.5, merge_sim_threshold=0.0)["layers"][0]
        self.assertEqual((lay["merged"], lay["pruned"]), ([{"survivor": 1, "absorbed": 2, "cosine": 0.0}], [3]))
        rm = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual((rm[0]["absorbs"], rm[3]["action"], rm[2]["action"], rm[2]["merged_into"]), ([], mp.ACTION_PRUNED, mp.ACTION_MERGED, 1))
        lay2 = _plan([_layer([10, 1], top_k=1, sigs=[[0.0, 0.0], [1.0, 0.0]])], target_keep_ratio=0.5, merge_sim_threshold=0.0)["layers"][0]
        self.assertEqual((lay2["merged"], lay2["pruned"]), ([], [1]))

    def test_negative_zero_normalized_to_positive_zero(self) -> None:
        cos_val = mp._cosine((1.0, -1e-16), (1e-16, 1.0), 1.0, 1.0, "negzero")
        self.assertEqual(cos_val, 0.0)
        self.assertGreater(math.copysign(1.0, cos_val), 0.0)
        doc = _plan([_layer([10, 5], top_k=1, sigs=[[1.0, 0.0], [1.0, 0.0]])], target_keep_ratio=0.5, merge_sim_threshold=-0.0, kld_measured=-0.0)
        self.assertGreater(math.copysign(1.0, doc["params"]["merge_sim_threshold"]), 0.0)
        self.assertGreater(math.copysign(1.0, doc["quality_gate"]["kld_measured"]), 0.0)
        self.assertIsNone(re.search(r"(?<![0-9])-0\.0(?![0-9])", json.dumps(doc, sort_keys=True, allow_nan=False)))

    def test_randomized_partition_invariants_500_trials(self) -> None:
        rng = random.Random(20261220)
        for trial in range(500):
            n = rng.randint(1, 14)
            top_k = rng.randint(1, n)
            mode = trial % 4
            hits = [0] * n if mode == 0 else ([rng.choice((0, 0, 1, 2, 5)) for _ in range(n)] if mode == 1 else [rng.randint(0, 100) for _ in range(n)])
            sigs = None
            if rng.random() < 0.85:
                dim = rng.randint(1, 4)
                sigs = [[0.0] * dim if rng.random() < 0.15 else [rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n)]
            ratio = rng.choice((0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0))
            min_e = None if rng.random() < 0.5 else rng.randint(1, n)
            thr = rng.choice((0.0, 0.1, 0.5, 0.8, 0.92, 0.99, 1.0))
            doc = _plan([_layer(hits, top_k=top_k, expert_bytes=64, shared_bytes=16, sigs=sigs)], target_keep_ratio=ratio, min_experts_per_layer=min_e, merge_sim_threshold=thr)
            lay = doc["layers"][0]
            rm = {r["old_id"]: r for r in lay["router_remap"]}
            kept = {i for i, r in rm.items() if r["action"] == mp.ACTION_KEPT}
            merged = {i for i, r in rm.items() if r["action"] == mp.ACTION_MERGED}
            pruned = {i for i, r in rm.items() if r["action"] == mp.ACTION_PRUNED}
            self.assertEqual((kept & merged, kept & pruned, merged & pruned, kept | merged | pruned), (set(), set(), set(), set(range(n))))
            self.assertEqual((lay["experts_kept"], lay["experts_merged"], lay["experts_pruned"], set(lay["pruned"]), len(lay["pruned"])), (len(kept), len(merged), len(pruned), pruned, len(pruned)))
            self.assertGreaterEqual(lay["experts_kept"], top_k)
            self.assertEqual(sorted(e["new_id"] for e in rm.values() if e["action"] == mp.ACTION_KEPT), list(range(len(kept))))
            rn = lay["router_renormalization"]
            self.assertEqual((set(rn["dropped_logit_ids"]), rn["pruned_hits"], rn["retained_hits"]), (pruned, sum(hits[e] for e in pruned), sum(hits[e] for e in kept | merged)))
            seen: set[int] = set()
            for m in lay["merged"]:
                self.assertNotIn(m["absorbed"], seen)
                seen.add(m["absorbed"])
                self.assertIn(m["survivor"], kept)
                self.assertIn(m["absorbed"], merged)
                self.assertEqual(m["survivor"], rm[m["absorbed"]]["merged_into"])
                self.assertGreaterEqual(m["cosine"], thr)
                if sigs is not None:
                    self.assertGreater(sum(x * x for x in sigs[m["absorbed"]]), 0.0)
                    self.assertGreater(sum(x * x for x in sigs[m["survivor"]]), 0.0)
            self.assertEqual((seen, {p[0]: p[1] for p in rn["redirected_logits"]}), (merged, {e: rm[e]["merged_into"] for e in merged}))
            self.assertIsNone(re.search(r"(?<![0-9])-0\.0(?![0-9])", json.dumps(doc, sort_keys=True, allow_nan=False)))


class TestRouterRemapAndTotals(unittest.TestCase):
    def test_router_remap_completeness_renorm_totals_and_json(self) -> None:
        doc = _plan({"layers": [_dead_layer(), _merge_layer()]}, target_keep_ratio=0.5, kld_measured=0.0)
        for lay in doc["layers"]:
            rm = lay["router_remap"]
            self.assertEqual([e["old_id"] for e in rm], list(range(lay["n_experts"])))
            kept = sorted(e["new_id"] for e in rm if e["action"] == "kept")
            self.assertEqual(kept, list(range(lay["experts_kept"])))
            by_old = {e["old_id"]: e for e in rm}
            for e in rm:
                self.assertIn(e["action"], (mp.ACTION_KEPT, mp.ACTION_MERGED, mp.ACTION_PRUNED))
                if e["action"] == "pruned":
                    self.assertEqual((e["new_id"], e["merged_into"]), (None, None))
                elif e["action"] == "merged_into":
                    surv = by_old[e["merged_into"]]
                    self.assertEqual((surv["action"], e["new_id"]), ("kept", surv["new_id"]))
                    self.assertIn(e["old_id"], surv["absorbs"])
                else:
                    self.assertEqual(e["new_id"], kept.index(e["new_id"]))
            for g in lay["merge_groups"]:
                self.assertEqual(g["survivor_new_id"], by_old[g["survivor_old_id"]]["new_id"])
                self.assertEqual(sorted(g["members"]), [g["survivor_old_id"], *by_old[g["survivor_old_id"]]["absorbs"]])
        lay1 = doc["layers"][1]
        rn = lay1["router_renormalization"]
        self.assertEqual((rn["mode"], rn["dropped_logit_ids"], rn["redirected_logits"], rn["total_hits"], rn["pruned_hits"], rn["retained_hits"]),
                         ("drop_pruned_logits_then_renormalize_top_k", [2], [[3, 0]], 28, 8, 20))
        self.assertAlmostEqual(rn["retained_routing_mass_ratio"], 20 / 28, places=9)
        self.assertAlmostEqual(rn["renormalization_scale"], 28 / 20, places=9)
        self.assertEqual(lay1["retained_routing_mass_ratio"], rn["retained_routing_mass_ratio"])
        self.assertEqual((lay1["bytes_saved"], lay1["compression_ratio"], lay1["expert_compression_ratio"]), (512, 2.0, 2.0))
        tot = doc["totals"]
        self.assertEqual((tot["layers"], tot["experts"], tot["experts_kept"], tot["experts_pruned"], tot["experts_merged"], tot["bytes_saved"]), (2, 12, 6, 5, 1, 4512))
        self.assertEqual((tot["original_bytes"] - tot["new_bytes"], tot["compression_ratio"]["ram"]), (tot["bytes_saved"], tot["compression_ratio"]["vram"]))
        self.assertAlmostEqual(tot["compression_ratio"]["vram"], tot["original_bytes"] / tot["new_bytes"], places=9)
        self.assertEqual(tot["retained_hits"] + sum(x["router_renormalization"]["pruned_hits"] for x in doc["layers"]), tot["total_hits"])
        text = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True, allow_nan=False))


class TestQualityGate(unittest.TestCase):
    def test_gate_verdicts_and_invalid_kld(self) -> None:
        for kld, verdict, prom in ((0.05, mp.VERDICT_PASS, True), (0.0501, mp.VERDICT_FAIL_KLD, False), (None, mp.VERDICT_HOLD, False)):
            g = _plan([_dead_layer()], kld_measured=kld)["quality_gate"]
            self.assertEqual((g["verdict"], g["promotable"], g["kld_measured"]), (verdict, prom, kld))
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), -0.001, 1e13, 10**400):
            with self.subTest(kld=bad), self.assertRaises(ValueError):
                _plan([_dead_layer()], kld_measured=bad)
        for bad in (True, 0.0, -1.0, float("nan"), float("inf"), 2e12, 10**400):
            with self.subTest(kld_max=bad), self.assertRaises(ValueError):
                _plan([_dead_layer()], kld_measured=0.01, kld_max=bad)


class TestFailClosedInputs(unittest.TestCase):
    def test_invalid_parameters_and_layer_fields(self) -> None:
        bad_kw = [
            {"target_keep_ratio": True}, {"merge_sim_threshold": False}, {"min_experts_per_layer": True},
            {"kld_measured": False}, {"kld_max": True},
            {"target_keep_ratio": float("nan")}, {"target_keep_ratio": float("inf")}, {"target_keep_ratio": 1e13},
            {"target_keep_ratio": 0.0}, {"target_keep_ratio": 1.5}, {"target_keep_ratio": -0.1},
            {"merge_sim_threshold": float("nan")}, {"merge_sim_threshold": 1e13},
            {"merge_sim_threshold": -0.01}, {"merge_sim_threshold": 1.01},
            {"min_experts_per_layer": 0}, {"min_experts_per_layer": 10**400}, {"min_experts_per_layer": 1.5},
        ]
        for kw in bad_kw:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                _plan([_dead_layer()], **kw)
        base = _dead_layer()
        for k, v in (
            ("layer", True), ("layer", -1), ("n_experts", True), ("n_experts", 0), ("n_experts", 10**400),
            ("top_k", True), ("top_k", 0), ("top_k", 9), ("expert_bytes", True), ("expert_bytes", 0),
            ("expert_bytes", 10**400), ("shared_bytes", False), ("shared_bytes", -1),
        ):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                _plan([{**base, k: v}])

    def test_expert_hits_sigs_containers_and_huge_bounds(self) -> None:
        base = _dead_layer()
        h = dict(base["expert_hits"])  # type: ignore[arg-type]
        no0 = {k: v for k, v in h.items() if k != "0"}
        for hits in (
            {str(i): x for i, x in enumerate([100, 90, 80, 70, 60, 50, 0])}, {**h, "8": 1},
            {**no0, "01": 100}, {**no0, "": 100}, {**no0, "a": 100}, {**no0, "-1": 100},
            {**h, "0": -1}, {**h, "0": True}, {**h, "0": 1.0}, {**h, "0": 10**400}, {**h, "0\x01": 1},
        ):
            with self.subTest(hits=hits), self.assertRaises(ValueError):
                _plan([{**base, "expert_hits": hits}])
        mbase = _merge_layer()
        sigs = dict(mbase["expert_sigs"])  # type: ignore[arg-type]
        for s in (
            {k: v for k, v in sigs.items() if k != "2"}, {**sigs, "2": [1.0]}, {**sigs, "2": []},
            {**sigs, "2": "1,0"}, {**sigs, "2": [1.0, float("nan")]}, {**sigs, "2": [1.0, float("inf")]},
            {**sigs, "2": [1.0, 1e13]}, {**sigs, "2": [1.0, 10**400]}, {**sigs, "2": [1.0, True]},
            {**sigs, "2": [1.0, "0.5"]}, {**sigs, "01": [1.0, 0.0]}, [[1.0, 0.0]] * 4,
        ):
            with self.subTest(sigs=s), self.assertRaises(ValueError):
                _plan([{**mbase, "expert_sigs": s}], target_keep_ratio=0.5)
        for bad in ([], {"layers": []}, {}, "layers", {"layers": [base], "extra": 1}, [base, base], [{**base, "experts_hits": h}], ["x"], [base, {**base, "layer": "0"}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _plan(bad)
        huge = _plan([_layer([1, 1], top_k=1, expert_bytes=mp.MAX_INT64, shared_bytes=mp.MAX_INT64)], target_keep_ratio=0.5)
        self.assertEqual((huge["layers"][0]["bytes_saved"], huge["layers"][0]["compression_ratio"]), (mp.MAX_INT64, 1.5))


class TestHardenedJsonLoading(unittest.TestCase):
    def test_load_json_rejections_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_cases = [
                ("dup.json", '{"layers": [], "layers": [{"layer": 0}]}', "duplicate"),
                ("bom.json", b"\xef\xbb\xbf{}", "BOM"),
                ("nan.json", '{"x": NaN}', ""),
                ("inf.json", '{"x": Infinity}', ""),
                ("ninf.json", '{"x": -Infinity}', ""),
                ("big.json", '{"x": 1e400}', ""),
                ("huge.json", '{"x": 1' + "0" * 5000 + "}", ""),
                ("ctl.json", '{"layers": [{"layer": 0, "expert_hits": {"0\x01": 1}}]}', ""),
                ("deep.json", '{"layers": ' + "[" * 50000 + "]" * 50000 + "}", ""),
                ("bad.json", "{not json", ""),
                ("utf8.json", b"\xff\xfe{}", ""),
            ]
            for name, payload, needle in bad_cases:
                with self.subTest(name=name), self.assertRaises(ValueError) as ctx:
                    mp.load_json_document(_write(tmp, name, payload), "trace")
                if needle:
                    self.assertIn(needle, str(ctx.exception))
            for bad_path in (Path(tmp) / "missing.json", b"bytes.json"):
                with self.assertRaises(ValueError):
                    mp.load_json_document(bad_path, "trace")  # type: ignore[arg-type]
            esc = mp.load_json_document(_write(tmp, "esc.json", '{"layers": [{"layer": 0, "expert_hits": {"0\\u0001": 1}}]}'), "trace")
            with self.assertRaises(ValueError):
                _plan(esc)
            ok = mp.load_json_document(_write(tmp, "ok.json", {"layers": [_dead_layer()]}), "trace")
            self.assertEqual(_plan(ok)["layers"][0]["experts_kept"], 6)


class TestHealingExportPlan(unittest.TestCase):
    def _plan_doc(self, kld: float | None = None) -> dict[str, object]:
        return _plan([_dead_layer(), _merge_layer()], target_keep_ratio=0.5, kld_measured=kld)

    def _export(self, tmp: str, plan: object | None = None, kld: float | None = 0.01, base: object = "base.gguf", out: object = "out.gguf", raw: bool = False) -> dict[str, object]:
        bp, op = (base, out) if raw else (os.path.join(tmp, base), os.path.join(tmp, out))  # type: ignore[arg-type]
        return mp.build_healing_export_plan(self._plan_doc(kld) if plan is None else plan, base_gguf_path=bp, out_gguf_path=op)

    def test_export_plan_deterministic_plain_argv_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            da, db = self._export(tmp, kld=0.01), self._export(tmp, kld=0.01)
            hold = self._export(tmp, kld=None)
            with self.assertRaises(ValueError) as ctx:
                self._export(tmp, kld=0.5)
            self.assertIn("FAIL_KLD_EXCEEDED", str(ctx.exception))
            rt = self._export(tmp, plan=json.loads(json.dumps(self._plan_doc(kld=0.02))))
        self.assertEqual(json.dumps(da, sort_keys=True), json.dumps(db, sort_keys=True))
        self.assertEqual((da["kind"], da["shell"], da["promotable"], da["promotion"], da["promotion_blockers"], da["summary"]["experts"], len(da["recipes"])),
                         (mp.EXPORT_PLAN_KIND, False, True, mp.VERDICT_PASS, [], 12, 2))
        self.assertEqual([s["id"] for s in da["steps"]], ["backup_base", "apply_prune_merge_and_heal_router", "measure_kld", "measure_niah", "finalize_export", "verify_export"])
        for s in da["steps"]:
            if s["argv"] is not None:
                self.assertTrue(all(isinstance(t, str) and ";" not in t and "|" not in t for t in s["argv"]))
        self.assertEqual((da["steps"][1]["argv"], da["steps"][1]["manual"]), (None, True))
        self.assertEqual(da["steps"][0]["argv"], ["cp", "--", da["base_gguf"], da["backup_gguf"]])
        self.assertEqual(da["steps"][4]["argv"], ["mv", "--", da["intermediate_gguf"], da["out_gguf"]])
        self.assertIn("--kl-divergence-base", da["steps"][2]["argv"])
        self.assertNotIn(da["base_gguf"], da["steps"][4]["argv"][1:])
        self.assertEqual((hold["promotable"], hold["promotion"], hold["quality_gate"]["promotable"]), (False, mp.VERDICT_HOLD, False))
        self.assertTrue(hold["promotion_blockers"])
        self.assertEqual((rt["promotable"], rt["summary"]["experts_kept"]), (True, 6))

    def test_export_path_and_symlink_and_hardlink_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            base, out, bak, part, tgt = t / "base.gguf", t / "out.gguf", t / "base.gguf.mo02.bak", t / "out.gguf.mo02.partial", t / "target.gguf"
            base.write_bytes(b"base")
            tgt.write_bytes(b"target")
            (t / "adir").mkdir()
            (t / "realdir").mkdir()
            for kw in ({"out": "base.gguf"}, {"out": "./base.gguf"}, {"out": "base.gguf.mo02.bak"}, {"base": ".", "out": "out.gguf"}, {"out": "adir"}):
                with self.assertRaises(ValueError):
                    self._export(tmp, **kw)
            for bad in ("../x.gguf", "a/../b.gguf", "..", "-x.gguf", "x\x01.gguf", "x\n.gguf", " x.gguf", "x.gguf ", "a\\b.gguf", "", "out.gguf\x7f", "out.gguf/", "/"):
                with self.assertRaises(ValueError):
                    self._export(tmp, out=bad, raw=True)
                with self.assertRaises(ValueError):
                    self._export(tmp, base=bad, raw=True)
            for bad in (b"base.gguf", True, 42, None):
                with self.assertRaises(ValueError):
                    self._export(tmp, base=bad, raw=True)  # type: ignore[arg-type]
            os.symlink(tgt, t / "link.gguf")
            os.symlink(t / "realdir", t / "dirlink")
            os.symlink(t / "nowhere.gguf", t / "dangling.gguf")
            for kw in ({"out": "link.gguf"}, {"out": "dirlink/x.gguf"}, {"base": "dangling.gguf"}):
                with self.assertRaises(ValueError):
                    self._export(tmp, **kw)
            for setup, teardown in (
                (lambda: os.symlink(tgt, bak), bak.unlink), (lambda: os.symlink(tgt, part), part.unlink),
                (bak.mkdir, bak.rmdir), (part.mkdir, part.rmdir),
                (lambda: os.link(base, bak), bak.unlink), (lambda: os.link(base, part), part.unlink),
                (lambda: (out.write_bytes(b"o"), os.link(out, part)), part.unlink),
                (lambda: (bak.write_bytes(b"b"), os.link(bak, part)), lambda: (part.unlink(), bak.unlink())),
                (lambda: os.link(out, bak), bak.unlink),
            ):
                setup()
                try:
                    with self.assertRaises(ValueError):
                        self._export(tmp)
                finally:
                    teardown()

    def test_export_rejects_malformed_plan_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bp = self._plan_doc()
            l0 = bp["layers"][0]  # type: ignore[index]
            no_rn = {k: v for k, v in l0.items() if k != "router_renormalization"}
            for bad in (
                [], "plan", {"schema": "other", "layers": []}, {**bp, "layers": []}, {**bp, "layers": [{"layer": 0}]},
                {**bp, "layers": [no_rn]}, {**bp, "layers": [{**no_rn, "router_renormalization": []}]},
                {**bp, "layers": [l0, dict(l0)]}, {**bp, "layers": [{**l0, "compression_ratio": -1.0}]},
                {**bp, "layers": [{**l0, "compression_ratio": 0.0}]},
                {**bp, "quality_gate": {"verdict": "MAYBE"}}, {**bp, "quality_gate": {"verdict": "PASS"}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": 0.9, "kld_max": 0.05, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": None, "kld_max": 0.05, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": 0.01, "kld_max": 0.05, "promotable": False}},
                {**bp, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": 0.9, "kld_max": 0.05, "promotable": False}},
                {**bp, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": None, "kld_max": 0.05, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": 0.05, "promotable": False}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": 0.05, "promotable": "yes"}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": 0.0, "kld_max": 0.0, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": -0.01, "kld_max": 0.05, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": float("nan"), "kld_max": 0.05, "promotable": True}},
                {**bp, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": float("inf"), "promotable": True}},
                {**bp, "totals": {"experts": -1}}, {k: v for k, v in bp.items() if k != "totals"},
                {**bp, "totals": {**bp["totals"], "compression_ratio": {}}},  # type: ignore[arg-type]
                {**bp, "totals": {**bp["totals"], "compression_ratio": {"ram": 0.0, "vram": 0.0}}},  # type: ignore[arg-type]
                {**bp, "totals": {**bp["totals"], "compression_ratio": {"ram": -1.5, "vram": -1.5}}},  # type: ignore[arg-type]
                {**bp, "totals": {**bp["totals"], "compression_ratio": {"ram": -1.0, "vram": 1.2}}},  # type: ignore[arg-type]
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    self._export(tmp, plan=bad)
            doc = self._export(tmp, plan={**bp, "quality_gate": {"verdict": "PASS", "kld_measured": -0.0, "kld_max": 0.05}})
            self.assertTrue(doc["promotable"])
            self.assertGreater(math.copysign(1.0, doc["quality_gate"]["kld_measured"]), 0.0)


class TestCli(unittest.TestCase):
    def test_cli_plan_export_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer(), _merge_layer()]})
            p_json = _run_cli("plan", "--trace", str(trace), "--target-keep-ratio", "0.5", "--kld-measured", "0.01", "--json")
            self.assertEqual((p_json.returncode, p_json.stderr), (0, ""))
            doc = json.loads(p_json.stdout)
            self.assertEqual((doc["schema"], doc["totals"]["experts_kept"], doc["quality_gate"]["verdict"]), (mp.SCHEMA, 6, mp.VERDICT_PASS))

            t_one = _write(tmp, "one.json", {"layers": [_dead_layer()]})
            p_txt = _run_cli("plan", "--trace", str(t_one))
            self.assertEqual(p_txt.returncode, 0, msg=p_txt.stderr)
            for s in ("schema: " + mp.SCHEMA, "layer 0: experts 8 -> 6", "quality gate: " + mp.VERDICT_HOLD):
                self.assertIn(s, p_txt.stdout)

            plan_ok = _run_cli("plan", "--trace", str(t_one), "--kld-measured", "0.02", "--json")
            plan_path = _write(tmp, "plan.json", plan_ok.stdout)
            ex = _run_cli("export", "--plan", str(plan_path), "--base-gguf", str(Path(tmp) / "base.gguf"), "--out-gguf", str(Path(tmp) / "out.gguf"), "--json")
            self.assertEqual(ex.returncode, 0, msg=ex.stderr)
            ex_d = json.loads(ex.stdout)
            self.assertEqual((ex_d["kind"], ex_d["promotable"], ex_d["steps"][4]["argv"][0]), (mp.EXPORT_PLAN_KIND, True, "mv"))
            ex_t = _run_cli("export", "--plan", str(plan_path), "--base-gguf", str(Path(tmp) / "base.gguf"), "--out-gguf", str(Path(tmp) / "out.gguf"))
            self.assertIn("promotion: PASS promotable=True", ex_t.stdout)
            self.assertIn("measure_kld", ex_t.stdout)
            self.assertEqual(_run_cli("export", "--plan", str(plan_path), "--base-gguf", "same.gguf", "--out-gguf", "same.gguf", "--json").returncode, 2)
            hold_path = _write(tmp, "hold.json", _run_cli("plan", "--trace", str(t_one), "--json").stdout)
            self.assertFalse(json.loads(_run_cli("export", "--plan", str(hold_path), "--base-gguf", "a.gguf", "--out-gguf", "b.gguf", "--json").stdout)["promotable"])

            for name, payload in (
                ("empty.json", {"layers": []}), ("bom.json", b"\xef\xbb\xbf{}"), ("dup.json", '{"layers": [], "layers": []}'),
                ("bad.json", "{not json"), ("nan.json", '{"layers": [{"layer": 0, "n_experts": 1, "top_k": 1, "expert_bytes": 1, "expert_hits": {"0": NaN}}]}'),
            ):
                p = _run_cli("plan", "--trace", str(_write(tmp, name, payload)), "--json")
                self.assertEqual((p.returncode, p.stdout, len(p.stderr.strip().splitlines())), (2, "", 1), name)
                self.assertTrue(p.stderr.startswith("ERROR: ") and "Traceback" not in p.stderr)
            self.assertEqual(_run_cli("plan", "--trace", str(Path(tmp) / "missing.json"), "--json").returncode, 2)

            for flags in (
                ("--target-keep-ratio", "nan"), ("--target-keep-ratio", "0"), ("--merge-sim-threshold", "inf"),
                ("--kld-measured", "nan"), ("--kld-measured", "-1"), ("--kld-max", "0"),
                ("--kld-max", "1e400"), ("--min-experts-per-layer", "0"),
            ):
                p = _run_cli("plan", "--trace", str(t_one), *flags, "--json")
                self.assertEqual((p.returncode, p.stdout), (2, ""), flags)
                self.assertTrue(p.stderr.startswith("ERROR: "))

            miss_rn = json.loads(plan_ok.stdout)
            del miss_rn["layers"][0]["router_renormalization"]
            forged = json.loads(plan_ok.stdout)
            forged["quality_gate"]["kld_measured"] = 0.9
            for name, pl in (("miss_rn.json", miss_rn), ("forged.json", forged)):
                p = _run_cli("export", "--plan", str(_write(tmp, name, pl)), "--base-gguf", "a.gguf", "--out-gguf", "b.gguf", "--json")
                self.assertEqual((p.returncode, p.stdout), (2, ""), name)
                self.assertTrue(p.stderr.startswith("ERROR: ") and "Traceback" not in p.stderr)

            sp = subprocess.run([sys.executable, str(REPO_ROOT / "tools/sandrune/moe_pruner.py"), "plan", "--trace", str(t_one), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
            self.assertEqual((sp.returncode, json.loads(sp.stdout)["schema"]), (0, mp.SCHEMA))
            err, out = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(mp.main(["plan", "--trace", str(t_one), "--kld-max", "0"]), 2)
            self.assertTrue(err.getvalue().startswith("ERROR: kld_max"))
            with contextlib.redirect_stdout(out):
                self.assertEqual(mp.main(["plan", "--trace", str(t_one), "--kld-measured", "0.02"]), 0)
            self.assertIn("quality gate: PASS", out.getvalue())


class TestSourceHygiene(unittest.TestCase):
    def test_module_is_strict_ascii_without_bare_assert_or_subprocess(self) -> None:
        src = (REPO_ROOT / "tools/sandrune/moe_pruner.py").read_bytes()
        self.assertTrue(all(b < 128 for b in src))
        text = src.decode("ascii")
        self.assertIsNone(re.search(r"^\s*assert\s", text, re.M))
        self.assertIsNone(re.search(r"^\s*(?:import|from)\s+subprocess\b", text, re.M))
        self.assertNotIn("shell=True", text)
        self.assertNotIn("sinkhorn", text.split("Scope fence")[0].lower())
        self.assertNotIn("def _sinkhorn", text.lower())
        self.assertNotIn("deepselect", text.lower().replace("deepselect expander routing are falsified", ""))
        self.assertTrue(all(b < 128 for b in (REPO_ROOT / "tools/sandrune/tests/test_moe_pruner.py").read_bytes()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
