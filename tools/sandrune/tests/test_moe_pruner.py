#!/usr/bin/env python3
"""
Unit, fail-closed and CLI regression tests for tools/sandrune/moe_pruner.py
(MO-02 trace-driven offline expert pruning and similarity merging planner).

Runs cleanly under both `python3` and `python3 -O` using pure Python stdlib.
"""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import moe_pruner as mp  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
MIB = 1024 * 1024


def _layer(
    hits: list[int],
    *,
    layer: int = 0,
    top_k: int = 1,
    expert_bytes: int = 256,
    shared_bytes: int = 0,
    sigs: list[list[float]] | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "layer": layer,
        "n_experts": len(hits),
        "top_k": top_k,
        "expert_hits": {str(i): h for i, h in enumerate(hits)},
        "expert_bytes": expert_bytes,
        "shared_bytes": shared_bytes,
    }
    if sigs is not None:
        entry["expert_sigs"] = {str(i): s for i, s in enumerate(sigs)}
    return entry


def _dead_layer() -> dict[str, object]:
    """8 experts, 2 dead: default 0.75 keep ratio prunes exactly the two dead experts."""
    return _layer([100, 90, 80, 70, 60, 50, 0, 0], top_k=2, expert_bytes=1000, shared_bytes=500)


def _merge_layer() -> dict[str, object]:
    """Expert 3 is cold and near-identical to expert 0; expert 2 is orthogonal to both."""
    return _layer(
        [10, 9, 8, 1],
        layer=1,
        top_k=1,
        sigs=[[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [1.0, 0.05]],
    )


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
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestExpertPruning(unittest.TestCase):
    def test_dead_expert_pruning_and_bytes_saved(self) -> None:
        doc = _plan({"layers": [_dead_layer()]})
        lay = doc["layers"][0]
        self.assertEqual(lay["dead_experts"], [6, 7])
        self.assertEqual(lay["cold_experts"], [])
        self.assertEqual(lay["pruned"], [6, 7])
        self.assertEqual(lay["experts_kept"], 6)
        self.assertEqual(lay["experts_pruned"], 2)
        self.assertEqual(lay["experts_merged"], 0)
        self.assertEqual(lay["bytes_saved"], 2000)
        self.assertEqual(lay["original_bytes"], 8500)
        self.assertEqual(lay["new_bytes"], 6500)
        self.assertAlmostEqual(lay["compression_ratio"], 8500 / 6500, places=9)
        self.assertEqual(doc["totals"]["bytes_saved"], 2000)
        self.assertEqual(doc["schema"], mp.SCHEMA)

    def test_cold_expert_below_uniform_share_is_labelled(self) -> None:
        doc = _plan([_layer([50, 30, 10, 10, 0, 0], top_k=1, expert_bytes=10)], target_keep_ratio=0.5)
        lay = doc["layers"][0]
        # total_hits 100: expert 3 (10 * 6 < 100) is cold, experts 4/5 are dead.
        self.assertEqual(lay["cold_experts"], [3])
        self.assertEqual(lay["dead_experts"], [4, 5])
        self.assertEqual(lay["pruned"], [3, 4, 5])
        reasons = {e["old_id"]: e["reason"] for e in lay["router_remap"]}
        self.assertEqual(reasons[3], "cold")
        self.assertEqual(reasons[4], "dead")
        self.assertEqual(reasons[0], "hot")

    def test_kept_never_below_top_k(self) -> None:
        for ratio, min_experts in ((0.01, None), (0.1, 1), (0.25, 2)):
            doc = _plan([_layer([9, 8, 7, 6, 5, 4, 3, 2], top_k=5)], target_keep_ratio=ratio, min_experts_per_layer=min_experts)
            lay = doc["layers"][0]
            self.assertEqual(lay["experts_kept"], 5, msg=f"ratio={ratio} min={min_experts}")
            self.assertGreaterEqual(lay["experts_kept"], lay["top_k"])
            self.assertEqual(lay["keep_floor"], 5)
            self.assertEqual([e["new_id"] for e in lay["router_remap"] if e["action"] == "kept"], [0, 1, 2, 3, 4])

    def test_min_experts_per_layer_raises_floor(self) -> None:
        doc = _plan([_layer([9, 8, 7, 6, 5, 4, 3, 2], top_k=2)], target_keep_ratio=0.25, min_experts_per_layer=6)
        self.assertEqual(doc["layers"][0]["experts_kept"], 6)
        self.assertEqual(doc["layers"][0]["keep_floor"], 6)
        self.assertEqual(doc["params"]["min_experts_per_layer"], 6)

    def test_ratio_one_keeps_everything(self) -> None:
        doc = _plan([_layer([3, 0, 0, 0], top_k=1)], target_keep_ratio=1.0)
        lay = doc["layers"][0]
        self.assertEqual(lay["experts_kept"], 4)
        self.assertEqual(lay["pruned"], [])
        self.assertEqual(lay["bytes_saved"], 0)
        self.assertEqual(lay["compression_ratio"], 1.0)
        self.assertEqual(doc["quality_gate"]["verdict"], mp.VERDICT_HOLD)

    def test_layer_with_zero_total_hits(self) -> None:
        doc = _plan([_layer([0, 0, 0, 0], top_k=1)], target_keep_ratio=0.5)
        lay = doc["layers"][0]
        renorm = lay["router_renormalization"]
        self.assertEqual(renorm["total_hits"], 0)
        self.assertEqual(renorm["retained_routing_mass_ratio"], 0.0)
        self.assertIsNone(renorm["renormalization_scale"])
        self.assertEqual(lay["dead_experts"], [2, 3])
        self.assertEqual(lay["pruned"], [2, 3])

    def test_wrapper_mapping_schema_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan({"schema": "other.v9", "layers": [_dead_layer()]})
        doc = _plan({"schema": mp.SCHEMA, "layers": [_dead_layer()]})
        self.assertEqual(doc["layers"][0]["layer"], 0)

    def test_layers_sorted_by_index_regardless_of_input_order(self) -> None:
        a = _layer([5, 4, 3, 0], layer=7, top_k=1)
        b = _layer([5, 4, 3, 0], layer=2, top_k=1)
        doc = _plan([a, b])
        self.assertEqual([lay["layer"] for lay in doc["layers"]], [2, 7])
        self.assertEqual(json.dumps(doc, sort_keys=True), json.dumps(_plan([b, a]), sort_keys=True))


class TestExpertMerging(unittest.TestCase):
    def test_cold_expert_merged_into_hot_expert(self) -> None:
        doc = _plan([_merge_layer()], target_keep_ratio=0.5)
        lay = doc["layers"][0]
        self.assertEqual(lay["experts_kept"], 2)
        self.assertEqual(lay["pruned"], [2])
        self.assertEqual(lay["merged"], [{"survivor": 0, "absorbed": 3, "cosine": round(1.0 / (1.0025 ** 0.5), 12)}])
        self.assertGreaterEqual(lay["merged"][0]["cosine"], 0.92)
        remap = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual(remap[3]["action"], "merged_into")
        self.assertEqual(remap[3]["merged_into"], 0)
        self.assertEqual(remap[3]["new_id"], remap[0]["new_id"])
        self.assertEqual(remap[0]["action"], "kept")
        self.assertEqual(remap[0]["absorbs"], [3])
        self.assertEqual(remap[2]["action"], "pruned")
        self.assertIsNone(remap[2]["new_id"])
        self.assertEqual(remap[2]["reason"], "low_rank")

    def test_merge_weights_are_frequency_weighted(self) -> None:
        doc = _plan([_merge_layer()], target_keep_ratio=0.5)
        group = doc["layers"][0]["merge_groups"][0]
        self.assertEqual(group["members"], [0, 3])
        self.assertEqual(group["survivor_old_id"], 0)
        self.assertEqual(group["routing_counts"], {"0": 10, "3": 1})
        self.assertAlmostEqual(group["weights"]["0"], 10 / 11, places=9)
        self.assertAlmostEqual(group["weights"]["3"], 1 / 11, places=9)
        self.assertAlmostEqual(sum(group["weights"].values()), 1.0, places=9)
        self.assertFalse(group["degenerate_uniform_fallback"])
        self.assertEqual(group["formula"], "(w_a * E_a + w_b * E_b) / (w_a + w_b)")

    def test_merge_below_threshold_prunes(self) -> None:
        doc = _plan([_merge_layer()], target_keep_ratio=0.5, merge_sim_threshold=0.999)
        lay = doc["layers"][0]
        self.assertEqual(lay["pruned"], [2, 3])
        self.assertEqual(lay["merge_groups"], [])
        self.assertEqual(lay["experts_merged"], 0)

    def test_no_signatures_never_merges(self) -> None:
        doc = _plan([_layer([10, 9, 8, 1], top_k=1)], target_keep_ratio=0.5)
        self.assertEqual(doc["layers"][0]["pruned"], [2, 3])
        self.assertEqual(doc["layers"][0]["merge_groups"], [])

    def test_deterministic_tie_breaking_prefers_lower_id_then_weight(self) -> None:
        tie = _layer([5, 5, 5, 5], top_k=1, sigs=[[1.0, 1.0]] * 4)
        doc_a = _plan([tie], target_keep_ratio=0.5)
        doc_b = _plan([dict(tie)], target_keep_ratio=0.5)
        lay = doc_a["layers"][0]
        self.assertEqual(lay["experts_kept"], 2)
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay["merged"]], [(2, 0), (3, 0)])
        group = lay["merge_groups"][0]
        self.assertEqual(group["members"], [0, 2, 3])
        for weight in group["weights"].values():
            self.assertAlmostEqual(weight, 1 / 3, places=9)
        self.assertEqual(json.dumps(doc_a, sort_keys=True), json.dumps(doc_b, sort_keys=True))

        weighted = _layer([8, 9, 1, 1], top_k=1, sigs=[[1.0, 1.0]] * 4)
        lay_w = _plan([weighted], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay_w["merged"]], [(2, 1), (3, 1)])

    def test_partner_prefers_highest_cosine(self) -> None:
        lay_in = _layer(
            [10, 9, 8, 1],
            top_k=1,
            sigs=[[1.0, 0.0], [0.95, 0.31224989991991992], [0.6, 0.8], [0.475, 0.15612494995995996]],
        )
        lay = _plan([lay_in], target_keep_ratio=0.5)["layers"][0]
        # Expert 3 is collinear with expert 1 (cos == 1.0) and only 0.95 with expert 0.
        self.assertEqual(lay["merged"][0]["survivor"], 1)
        self.assertEqual(lay["merged"][0]["cosine"], 1.0)

    def test_at_risk_pair_merges_and_survivor_is_lower_id_on_weight_tie(self) -> None:
        lay_in = _layer(
            [10, 9, 1, 1],
            top_k=1,
            sigs=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        )
        lay = _plan([lay_in], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual(lay["pruned"], [])
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay["merged"]], [(3, 2)])
        self.assertEqual(lay["experts_kept"], 3)
        self.assertEqual(lay["retained_routing_mass_ratio"], 1.0)
        remap = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual(remap[2]["action"], "kept")
        self.assertEqual(remap[2]["absorbs"], [3])
        self.assertEqual(remap[2]["new_id"], 2)

    def test_zero_mass_merge_group_uses_uniform_weights(self) -> None:
        lay_in = _layer([0, 0, 0, 0], top_k=1, sigs=[[1.0, 1.0]] * 4)
        lay = _plan([lay_in], target_keep_ratio=0.5)["layers"][0]
        group = lay["merge_groups"][0]
        self.assertTrue(group["degenerate_uniform_fallback"])
        for weight in group["weights"].values():
            self.assertAlmostEqual(weight, 1 / 3, places=9)

    def test_signature_direction_only_matters(self) -> None:
        lay_in = _layer([10, 9, 8, 1], top_k=1, sigs=[[2.0, 0.0], [0.0, 0.5], [7.0, 7.0], [100.0, 0.0]])
        lay = _plan([lay_in], target_keep_ratio=0.5)["layers"][0]
        self.assertEqual(lay["merged"][0]["cosine"], 1.0)
        self.assertEqual(lay["merged"][0]["survivor"], 0)

    def test_five_expert_at_risk_survivor_not_double_pruned(self) -> None:
        # Experts 3 and 4 are at risk and match only each other; expert 4 runs first
        # and merges into 3, so 3 becomes a survivor and must never also be pruned.
        lay_in = _layer(
            [100, 90, 80, 2, 1],
            top_k=1,
            sigs=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        )
        lay = _plan([lay_in], target_keep_ratio=0.6)["layers"][0]
        self.assertEqual(lay["experts_kept"], 4)
        self.assertEqual(lay["experts_pruned"], 0)
        self.assertEqual(lay["experts_merged"], 1)
        self.assertEqual(lay["experts_kept"] + lay["experts_pruned"] + lay["experts_merged"], 5)
        self.assertEqual(lay["pruned"], [])
        self.assertEqual(lay["merged"], [{"survivor": 3, "absorbed": 4, "cosine": 1.0}])
        renorm = lay["router_renormalization"]
        self.assertEqual(renorm["dropped_logit_ids"], [])
        self.assertEqual(renorm["pruned_hits"], 0)
        self.assertEqual(renorm["retained_hits"], 273)
        remap = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual(remap[3]["action"], mp.ACTION_KEPT)
        self.assertEqual(remap[3]["absorbs"], [4])
        self.assertEqual(remap[4]["action"], mp.ACTION_MERGED)
        self.assertEqual(remap[4]["merged_into"], 3)

    def test_merge_chain_records_final_survivor(self) -> None:
        # Chain into at-risk survivor: 4 merges into 3 (acc[3]=5), then 3 merges into 2
        # (acc[2]=5 ties acc[3]=5, lower id 2 wins). Final survivor for both is 2.
        lay_in = _layer(
            [100, 90, 5, 4, 1],
            top_k=1,
            sigs=[
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
                [math.cos(0.3), math.sin(0.3), 0.0],
                [math.cos(0.6), math.sin(0.6), 0.0],
            ],
        )
        lay = _plan([lay_in], target_keep_ratio=0.4, merge_sim_threshold=0.92)["layers"][0]
        self.assertEqual(lay["experts_kept"], 3)
        self.assertEqual(lay["experts_pruned"], 0)
        self.assertEqual(lay["experts_merged"], 2)
        self.assertEqual(lay["pruned"], [])
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay["merged"]], [(3, 2), (4, 2)])
        remap = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual(remap[2]["action"], mp.ACTION_KEPT)
        self.assertEqual(remap[2]["absorbs"], [3, 4])
        self.assertEqual(remap[3]["merged_into"], 2)
        self.assertEqual(remap[4]["merged_into"], 2)

        # Chain into hot survivor: 4 -> 3 -> 0.
        hot_chain = _layer(
            [100, 90, 5, 1],
            top_k=1,
            sigs=[
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [math.cos(0.3), math.sin(0.3), 0.0],
                [math.cos(0.6), math.sin(0.6), 0.0],
            ],
        )
        lay_h = _plan([hot_chain], target_keep_ratio=0.5, merge_sim_threshold=0.92)["layers"][0]
        self.assertEqual(lay_h["experts_kept"], 2)
        self.assertEqual(lay_h["experts_pruned"], 0)
        self.assertEqual(lay_h["experts_merged"], 2)
        self.assertEqual([(m["absorbed"], m["survivor"]) for m in lay_h["merged"]], [(2, 0), (3, 0)])

    def test_zero_vector_skipped_at_zero_threshold(self) -> None:
        lay_in = _layer(
            [10, 9, 8, 1],
            top_k=1,
            sigs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        )
        lay = _plan([lay_in], target_keep_ratio=0.5, merge_sim_threshold=0.0)["layers"][0]
        # Zero-vector experts (0 and 3) must never be paired as high_cosine candidates;
        # orthogonal non-zero experts (1 and 2) have real cosine 0.0 and still match.
        self.assertEqual(lay["merged"], [{"survivor": 1, "absorbed": 2, "cosine": 0.0}])
        self.assertEqual(lay["pruned"], [3])
        remap = {e["old_id"]: e for e in lay["router_remap"]}
        self.assertEqual(remap[0]["absorbs"], [])
        self.assertEqual(remap[3]["action"], mp.ACTION_PRUNED)
        self.assertEqual(remap[2]["action"], mp.ACTION_MERGED)
        self.assertEqual(remap[2]["merged_into"], 1)

        # Non-zero at-risk expert must not merge into a zero-vector hot expert either.
        lay_in2 = _layer(
            [10, 1],
            top_k=1,
            sigs=[[0.0, 0.0], [1.0, 0.0]],
        )
        lay2 = _plan([lay_in2], target_keep_ratio=0.5, merge_sim_threshold=0.0)["layers"][0]
        self.assertEqual(lay2["merged"], [])
        self.assertEqual(lay2["pruned"], [1])

    def test_negative_zero_normalized_to_positive_zero(self) -> None:
        # Very small negative dot product rounds to 0.0, never -0.0.
        cos_val = mp._cosine((1.0, -1e-16), (1e-16, 1.0), 1.0, 1.0, "negzero")
        self.assertEqual(cos_val, 0.0)
        self.assertGreater(math.copysign(1.0, cos_val), 0.0)

        doc = _plan(
            [_layer([10, 5], top_k=1, sigs=[[1.0, 0.0], [1.0, 0.0]])],
            target_keep_ratio=0.5,
            merge_sim_threshold=-0.0,
            kld_measured=-0.0,
        )
        self.assertGreater(math.copysign(1.0, doc["params"]["merge_sim_threshold"]), 0.0)
        self.assertGreater(math.copysign(1.0, doc["quality_gate"]["kld_measured"]), 0.0)
        dumped = json.dumps(doc, sort_keys=True, allow_nan=False)
        self.assertIsNone(re.search(r"(?<![0-9])-0\.0(?![0-9])", dumped))

    def test_randomized_partition_invariants_500_trials(self) -> None:
        rng = random.Random(20261220)
        for trial in range(500):
            n = rng.randint(1, 14)
            top_k = rng.randint(1, n)
            hit_mode = trial % 4
            if hit_mode == 0:
                hits = [0] * n
            elif hit_mode == 1:
                hits = [rng.choice((0, 0, 1, 2, 5)) for _ in range(n)]
            else:
                hits = [rng.randint(0, 100) for _ in range(n)]
            use_sigs = rng.random() < 0.85
            sigs: list[list[float]] | None = None
            if use_sigs:
                dim = rng.randint(1, 4)
                sigs = []
                for _ in range(n):
                    if rng.random() < 0.15:
                        sigs.append([0.0] * dim)
                    else:
                        sigs.append([rng.uniform(-1.0, 1.0) for _ in range(dim)])
            target_keep_ratio = rng.choice((0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0))
            min_experts = None if rng.random() < 0.5 else rng.randint(1, n)
            threshold = rng.choice((0.0, 0.1, 0.5, 0.8, 0.92, 0.99, 1.0))

            doc = _plan(
                [_layer(hits, top_k=top_k, expert_bytes=64, shared_bytes=16, sigs=sigs)],
                target_keep_ratio=target_keep_ratio,
                min_experts_per_layer=min_experts,
                merge_sim_threshold=threshold,
            )
            lay = doc["layers"][0]
            remap = {r["old_id"]: r for r in lay["router_remap"]}
            kept_ids = {eid for eid, r in remap.items() if r["action"] == mp.ACTION_KEPT}
            merged_ids = {eid for eid, r in remap.items() if r["action"] == mp.ACTION_MERGED}
            pruned_ids = {eid for eid, r in remap.items() if r["action"] == mp.ACTION_PRUNED}
            ctx = f"trial={trial} n={n} top_k={top_k} ratio={target_keep_ratio} thr={threshold}"

            self.assertEqual(kept_ids & merged_ids, set(), msg=ctx)
            self.assertEqual(kept_ids & pruned_ids, set(), msg=ctx)
            self.assertEqual(merged_ids & pruned_ids, set(), msg=ctx)
            self.assertEqual(kept_ids | merged_ids | pruned_ids, set(range(n)), msg=ctx)
            self.assertEqual(lay["experts_kept"], len(kept_ids), msg=ctx)
            self.assertEqual(lay["experts_merged"], len(merged_ids), msg=ctx)
            self.assertEqual(lay["experts_pruned"], len(pruned_ids), msg=ctx)
            self.assertEqual(lay["experts_kept"] + lay["experts_pruned"] + lay["experts_merged"], n, msg=ctx)
            self.assertGreaterEqual(lay["experts_kept"], top_k, msg=ctx)
            self.assertEqual(set(lay["pruned"]), pruned_ids, msg=ctx)
            self.assertEqual(len(lay["pruned"]), len(pruned_ids), msg=ctx)
            self.assertEqual(sorted(e["new_id"] for e in remap.values() if e["action"] == mp.ACTION_KEPT), list(range(len(kept_ids))), msg=ctx)

            renorm = lay["router_renormalization"]
            self.assertEqual(set(renorm["dropped_logit_ids"]), pruned_ids, msg=ctx)
            self.assertEqual(renorm["pruned_hits"], sum(hits[e] for e in pruned_ids), msg=ctx)
            self.assertEqual(renorm["retained_hits"], sum(hits[e] for e in kept_ids | merged_ids), msg=ctx)
            self.assertEqual(renorm["retained_hits"] + renorm["pruned_hits"], sum(hits), msg=ctx)

            seen_absorbed: set[int] = set()
            for m in lay["merged"]:
                self.assertNotIn(m["absorbed"], seen_absorbed, msg=ctx)
                seen_absorbed.add(m["absorbed"])
                self.assertIn(m["survivor"], kept_ids, msg=ctx)
                self.assertIn(m["absorbed"], merged_ids, msg=ctx)
                self.assertEqual(m["survivor"], remap[m["absorbed"]]["merged_into"], msg=ctx)
                self.assertGreaterEqual(m["cosine"], threshold, msg=ctx)
                if sigs is not None:
                    self.assertGreater(sum(x * x for x in sigs[m["absorbed"]]), 0.0, msg=ctx)
                    self.assertGreater(sum(x * x for x in sigs[m["survivor"]]), 0.0, msg=ctx)
            self.assertEqual(seen_absorbed, merged_ids, msg=ctx)
            self.assertEqual({pair[0]: pair[1] for pair in renorm["redirected_logits"]}, {eid: remap[eid]["merged_into"] for eid in merged_ids}, msg=ctx)
            dumped = json.dumps(doc, sort_keys=True, allow_nan=False)
            self.assertIsNone(re.search(r"(?<![0-9])-0\.0(?![0-9])", dumped), msg=ctx)


class TestRouterRemapAndTotals(unittest.TestCase):
    def test_router_remap_completeness(self) -> None:
        trace = {"layers": [_dead_layer(), _merge_layer()]}
        doc = _plan(trace, target_keep_ratio=0.5)
        for lay in doc["layers"]:
            remap = lay["router_remap"]
            self.assertEqual([e["old_id"] for e in remap], list(range(lay["n_experts"])))
            kept_ids = sorted(e["new_id"] for e in remap if e["action"] == "kept")
            self.assertEqual(kept_ids, list(range(lay["experts_kept"])))
            by_old = {e["old_id"]: e for e in remap}
            for entry in remap:
                self.assertIn(entry["action"], (mp.ACTION_KEPT, mp.ACTION_MERGED, mp.ACTION_PRUNED))
                if entry["action"] == "pruned":
                    self.assertIsNone(entry["new_id"])
                    self.assertIsNone(entry["merged_into"])
                elif entry["action"] == "merged_into":
                    survivor = by_old[entry["merged_into"]]
                    self.assertEqual(survivor["action"], "kept")
                    self.assertEqual(entry["new_id"], survivor["new_id"])
                    self.assertIn(entry["old_id"], survivor["absorbs"])
                else:
                    self.assertEqual(entry["new_id"], kept_ids.index(entry["new_id"]))
            for group in lay["merge_groups"]:
                self.assertEqual(group["survivor_new_id"], by_old[group["survivor_old_id"]]["new_id"])
                self.assertEqual(sorted(group["members"]), [group["survivor_old_id"], *by_old[group["survivor_old_id"]]["absorbs"]])

    def test_renormalization_and_retained_mass(self) -> None:
        doc = _plan([_merge_layer()], target_keep_ratio=0.5)
        lay = doc["layers"][0]
        renorm = lay["router_renormalization"]
        self.assertEqual(renorm["mode"], "drop_pruned_logits_then_renormalize_top_k")
        self.assertEqual(renorm["dropped_logit_ids"], [2])
        self.assertEqual(renorm["redirected_logits"], [[3, 0]])
        self.assertEqual(renorm["total_hits"], 28)
        self.assertEqual(renorm["pruned_hits"], 8)
        self.assertEqual(renorm["retained_hits"], 20)
        self.assertAlmostEqual(renorm["retained_routing_mass_ratio"], 20 / 28, places=9)
        self.assertAlmostEqual(renorm["renormalization_scale"], 28 / 20, places=9)
        self.assertEqual(renorm["retained_hits"] + renorm["pruned_hits"], renorm["total_hits"])
        self.assertEqual(lay["retained_routing_mass_ratio"], renorm["retained_routing_mass_ratio"])

    def test_compression_ratio_and_totals(self) -> None:
        trace = {"layers": [_dead_layer(), _merge_layer()]}
        doc = _plan(trace, target_keep_ratio=0.5)
        lay = doc["layers"][1]
        self.assertEqual(lay["bytes_saved"], 512)
        self.assertEqual(lay["compression_ratio"], 2.0)
        self.assertEqual(lay["expert_compression_ratio"], 2.0)
        totals = doc["totals"]
        self.assertEqual(totals["layers"], 2)
        self.assertEqual(totals["experts"], 12)
        self.assertEqual(totals["experts_kept"], 6)
        self.assertEqual(totals["experts_pruned"], 5)
        self.assertEqual(totals["experts_merged"], 1)
        self.assertEqual(totals["bytes_saved"], 4000 + 512)
        self.assertEqual(totals["original_bytes"] - totals["new_bytes"], totals["bytes_saved"])
        self.assertEqual(totals["compression_ratio"]["ram"], totals["compression_ratio"]["vram"])
        self.assertAlmostEqual(totals["compression_ratio"]["vram"], totals["original_bytes"] / totals["new_bytes"], places=9)
        self.assertGreater(totals["compression_ratio"]["vram"], 1.0)
        self.assertEqual(totals["retained_hits"] + sum(l["router_renormalization"]["pruned_hits"] for l in doc["layers"]), totals["total_hits"])

    def test_plan_document_strict_json(self) -> None:
        doc = _plan({"layers": [_dead_layer(), _merge_layer()]}, target_keep_ratio=0.5, kld_measured=0.0)
        text = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True, allow_nan=False))
        self.assertEqual(json.loads(text)["schema"], mp.SCHEMA)
        self.assertEqual(len(json.loads(text)["layers"]), 2)


class TestQualityGate(unittest.TestCase):
    def test_gate_pass(self) -> None:
        doc = _plan([_dead_layer()], kld_measured=0.05)
        gate = doc["quality_gate"]
        self.assertEqual(gate["verdict"], mp.VERDICT_PASS)
        self.assertTrue(gate["promotable"])
        self.assertEqual(gate["kld_measured"], 0.05)
        self.assertEqual(gate["kld_max"], 0.05)

    def test_gate_fail_kld_exceeded(self) -> None:
        doc = _plan([_dead_layer()], kld_measured=0.0501)
        self.assertEqual(doc["quality_gate"]["verdict"], mp.VERDICT_FAIL_KLD)
        self.assertFalse(doc["quality_gate"]["promotable"])

    def test_gate_hold_unverified(self) -> None:
        doc = _plan([_dead_layer()])
        self.assertEqual(doc["quality_gate"]["verdict"], mp.VERDICT_HOLD)
        self.assertIsNone(doc["quality_gate"]["kld_measured"])
        self.assertFalse(doc["quality_gate"]["promotable"])

    def test_gate_rejects_invalid_kld(self) -> None:
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), -0.001, 1e13, 10**400):
            with self.subTest(kld=bad):
                with self.assertRaises(ValueError):
                    _plan([_dead_layer()], kld_measured=bad)
        for bad in (True, 0.0, -1.0, float("nan"), float("inf"), 2e12, 10**400):
            with self.subTest(kld_max=bad):
                with self.assertRaises(ValueError):
                    _plan([_dead_layer()], kld_measured=0.01, kld_max=bad)


class TestFailClosedInputs(unittest.TestCase):
    def test_bool_parameters_rejected(self) -> None:
        for kwargs in (
            {"target_keep_ratio": True},
            {"merge_sim_threshold": False},
            {"min_experts_per_layer": True},
            {"kld_measured": False},
            {"kld_max": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _plan([_dead_layer()], **kwargs)

    def test_nan_inf_and_unbounded_parameters_rejected(self) -> None:
        for kwargs in (
            {"target_keep_ratio": float("nan")},
            {"target_keep_ratio": float("inf")},
            {"target_keep_ratio": 1e13},
            {"target_keep_ratio": 0.0},
            {"target_keep_ratio": 1.5},
            {"target_keep_ratio": -0.1},
            {"merge_sim_threshold": float("nan")},
            {"merge_sim_threshold": 1e13},
            {"merge_sim_threshold": -0.01},
            {"merge_sim_threshold": 1.01},
            {"min_experts_per_layer": 0},
            {"min_experts_per_layer": 10**400},
            {"min_experts_per_layer": 1.5},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _plan([_dead_layer()], **kwargs)

    def test_bool_and_range_checks_on_layer_fields(self) -> None:
        base = _dead_layer()
        mutations: list[tuple[str, object]] = [
            ("layer", True),
            ("layer", -1),
            ("n_experts", True),
            ("n_experts", 0),
            ("n_experts", 10**400),
            ("top_k", True),
            ("top_k", 0),
            ("top_k", 9),
            ("expert_bytes", True),
            ("expert_bytes", 0),
            ("expert_bytes", 10**400),
            ("shared_bytes", False),
            ("shared_bytes", -1),
        ]
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                entry = dict(base)
                entry[key] = value
                with self.assertRaises(ValueError):
                    _plan([entry])

    def test_expert_hits_validation(self) -> None:
        base = _dead_layer()
        bad_maps: list[dict[str, object]] = [
            {str(i): h for i, h in enumerate([100, 90, 80, 70, 60, 50, 0])},  # missing expert 7
            {**base["expert_hits"], "8": 1},  # out of range
            {**{k: v for k, v in base["expert_hits"].items() if k != "0"}, "01": 100},  # non-canonical key
            {**{k: v for k, v in base["expert_hits"].items() if k != "0"}, "": 100},  # empty key
            {**{k: v for k, v in base["expert_hits"].items() if k != "0"}, "a": 100},  # non-numeric key
            {**{k: v for k, v in base["expert_hits"].items() if k != "0"}, "-1": 100},  # negative key
            {**base["expert_hits"], "0": -1},
            {**base["expert_hits"], "0": True},
            {**base["expert_hits"], "0": 1.0},
            {**base["expert_hits"], "0": 10**400},
            {**base["expert_hits"], "0\x01": 1},
        ]
        for hits in bad_maps:
            with self.subTest(hits=hits):
                entry = dict(base)
                entry["expert_hits"] = hits
                with self.assertRaises(ValueError):
                    _plan([entry])
        with self.assertRaises(ValueError):
            _plan([_layer([1, 2, 3], expert_bytes=0)])

    def test_expert_sigs_validation(self) -> None:
        base = _merge_layer()
        sigs = dict(base["expert_sigs"])  # type: ignore[arg-type]
        bad: list[object] = [
            {k: v for k, v in sigs.items() if k != "2"},  # partial coverage
            {**sigs, "2": [1.0]},  # ragged
            {**sigs, "2": []},  # empty vector
            {**sigs, "2": "1,0"},  # not a list
            {**sigs, "2": [1.0, float("nan")]},
            {**sigs, "2": [1.0, float("inf")]},
            {**sigs, "2": [1.0, 1e13]},
            {**sigs, "2": [1.0, 10**400]},
            {**sigs, "2": [1.0, True]},
            {**sigs, "2": [1.0, "0.5"]},
            {**sigs, "01": [1.0, 0.0]},
            [[1.0, 0.0]] * 4,  # not a mapping
        ]
        for value in bad:
            with self.subTest(sigs=value):
                entry = dict(base)
                entry["expert_sigs"] = value
                with self.assertRaises(ValueError):
                    _plan([entry], target_keep_ratio=0.5)

    def test_layer_container_validation(self) -> None:
        with self.assertRaises(ValueError):
            _plan([])
        with self.assertRaises(ValueError):
            _plan({"layers": []})
        with self.assertRaises(ValueError):
            _plan({})
        with self.assertRaises(ValueError):
            _plan("layers")
        with self.assertRaises(ValueError):
            _plan({"layers": [_dead_layer()], "extra": 1})
        with self.assertRaises(ValueError):
            _plan([_dead_layer(), _dead_layer()])  # duplicate layer index
        entry = dict(_dead_layer())
        entry["experts_hits"] = entry["expert_hits"]  # unknown key
        with self.assertRaises(ValueError):
            _plan([entry])
        with self.assertRaises(ValueError):
            _plan(["not-an-object"])
        with self.assertRaises(ValueError):
            _plan([_dead_layer(), dict(_dead_layer(), layer="0")])

    def test_huge_but_bounded_byte_geometry_is_exact(self) -> None:
        huge = _layer([1, 1], top_k=1, expert_bytes=mp.MAX_INT64, shared_bytes=mp.MAX_INT64)
        doc = _plan([huge], target_keep_ratio=0.5)
        self.assertEqual(doc["layers"][0]["bytes_saved"], mp.MAX_INT64)
        self.assertEqual(doc["layers"][0]["compression_ratio"], 1.5)
        self.assertEqual(json.loads(json.dumps(doc, allow_nan=False))["layers"][0]["bytes_saved"], mp.MAX_INT64)


class TestHardenedJsonLoading(unittest.TestCase):
    def test_duplicate_json_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "dup.json", '{"layers": [], "layers": [{"layer": 0}]}')
            with self.assertRaises(ValueError) as ctx:
                mp.load_json_document(path, "trace")
            self.assertIn("duplicate", str(ctx.exception))

    def test_utf8_bom_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "bom.json", b"\xef\xbb\xbf{}")
            with self.assertRaises(ValueError) as ctx:
                mp.load_json_document(path, "trace")
            self.assertIn("BOM", str(ctx.exception))

    def test_non_finite_json_numbers_rejected(self) -> None:
        for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e400}', '{"x": 1' + "0" * 5000 + "}"):
            with self.subTest(text=text[:20]):
                with tempfile.TemporaryDirectory() as tmp:
                    path = _write(tmp, "bad.json", text)
                    with self.assertRaises(ValueError):
                        mp.load_json_document(path, "trace")

    def test_control_chars_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "ctl.json", '{"layers": [{"layer": 0, "expert_hits": {"0\x01": 1}}]}')
            with self.assertRaises(ValueError):
                mp.load_json_document(path, "trace")
            doc = mp.load_json_document(_write(tmp, "esc.json", '{"layers": [{"layer": 0, "expert_hits": {"0\\u0001": 1}}]}'), "trace")
            with self.assertRaises(ValueError):
                _plan(doc)

    def test_deep_nesting_recursion_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "deep.json", '{"layers": ' + "[" * 50000 + "]" * 50000 + "}")
            with self.assertRaises(ValueError):
                mp.load_json_document(path, "trace")

    def test_invalid_json_and_non_utf8_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                mp.load_json_document(_write(tmp, "a.json", "{not json"), "trace")
            with self.assertRaises(ValueError):
                mp.load_json_document(_write(tmp, "b.json", b"\xff\xfe{}"), "trace")
            with self.assertRaises(ValueError):
                mp.load_json_document(Path(tmp) / "missing.json", "trace")
            with self.assertRaises(ValueError):
                mp.load_json_document(b"bytes.json", "trace")  # type: ignore[arg-type]

    def test_valid_document_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "ok.json", {"layers": [_dead_layer()]})
            doc = mp.load_json_document(path, "trace")
            self.assertEqual(_plan(doc)["layers"][0]["experts_kept"], 6)


class TestHealingExportPlan(unittest.TestCase):
    def _plan_doc(self, kld: float | None = None) -> dict[str, object]:
        return _plan([_dead_layer(), _merge_layer()], target_keep_ratio=0.5, kld_measured=kld)

    def _export(
        self,
        tmp: str,
        plan: object | None = None,
        kld: float | None = 0.01,
        base: object = "base.gguf",
        out: object = "out.gguf",
        raw: bool = False,
    ) -> dict[str, object]:
        if raw:
            base_path, out_path = base, out
        else:
            base_path, out_path = os.path.join(tmp, base), os.path.join(tmp, out)  # type: ignore[arg-type]
        return mp.build_healing_export_plan(
            self._plan_doc(kld) if plan is None else plan,
            base_gguf_path=base_path,
            out_gguf_path=out_path,
        )

    def test_export_plan_deterministic_plain_argv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc_a = self._export(tmp, kld=0.01)
            doc_b = self._export(tmp, kld=0.01)
        self.assertEqual(json.dumps(doc_a, sort_keys=True), json.dumps(doc_b, sort_keys=True))
        self.assertEqual(doc_a["kind"], mp.EXPORT_PLAN_KIND)
        self.assertFalse(doc_a["shell"])
        self.assertTrue(doc_a["promotable"])
        self.assertEqual(doc_a["promotion"], mp.VERDICT_PASS)
        self.assertEqual(doc_a["promotion_blockers"], [])
        self.assertEqual(doc_a["base_gguf"], os.path.join(tmp, "base.gguf"))
        self.assertEqual(doc_a["out_gguf"], os.path.join(tmp, "out.gguf"))
        self.assertEqual(doc_a["backup_gguf"], os.path.join(tmp, "base.gguf") + ".mo02.bak")
        self.assertEqual(doc_a["intermediate_gguf"], os.path.join(tmp, "out.gguf") + ".mo02.partial")
        self.assertEqual(doc_a["summary"]["experts"], 12)
        self.assertEqual(len(doc_a["recipes"]), 2)
        ids = [s["id"] for s in doc_a["steps"]]
        self.assertEqual(ids, ["backup_base", "apply_prune_merge_and_heal_router", "measure_kld", "measure_niah", "finalize_export", "verify_export"])
        for step in doc_a["steps"]:
            if step["argv"] is not None:
                self.assertTrue(all(isinstance(tok, str) for tok in step["argv"]))
                self.assertFalse(any(";" in tok or "|" in tok for tok in step["argv"]))
        self.assertIsNone(doc_a["steps"][1]["argv"])
        self.assertTrue(doc_a["steps"][1]["manual"])
        self.assertEqual(doc_a["steps"][0]["argv"], ["cp", "--", doc_a["base_gguf"], doc_a["backup_gguf"]])
        self.assertEqual(doc_a["steps"][4]["argv"], ["mv", "--", doc_a["intermediate_gguf"], doc_a["out_gguf"]])
        self.assertIn("--kl-divergence-base", doc_a["steps"][2]["argv"])
        self.assertNotIn(doc_a["base_gguf"], doc_a["steps"][4]["argv"][1:])

    def test_export_hold_is_never_promotable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = self._export(tmp, kld=None)
        self.assertFalse(doc["promotable"])
        self.assertEqual(doc["promotion"], mp.VERDICT_HOLD)
        self.assertTrue(doc["promotion_blockers"])
        self.assertFalse(doc["quality_gate"]["promotable"])

    def test_export_fail_kld_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                self._export(tmp, kld=0.5)
            self.assertIn("FAIL_KLD_EXCEEDED", str(ctx.exception))

    def test_export_self_overwrite_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "base.gguf").write_bytes(b"gguf")
            with self.assertRaises(ValueError) as ctx:
                self._export(tmp, out="base.gguf")
            self.assertIn("self-overwrite", str(ctx.exception))
            with self.assertRaises(ValueError):
                self._export(tmp, out="./base.gguf")
            with self.assertRaises(ValueError):
                self._export(tmp, out="base.gguf.mo02.bak")
            with self.assertRaises(ValueError):
                self._export(tmp, base=".", out="out.gguf")
            (Path(tmp) / "adir").mkdir()
            with self.assertRaises(ValueError):
                self._export(tmp, out="adir")

    def test_export_traversal_dash_and_control_chars_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ("../x.gguf", "a/../b.gguf", "..", "-x.gguf", "x\x01.gguf", "x\n.gguf", " x.gguf", "x.gguf ", "a\\b.gguf", "", "out.gguf\x7f", "out.gguf/", "/"):
                with self.subTest(out=bad):
                    with self.assertRaises(ValueError):
                        self._export(tmp, out=bad, raw=True)
                    with self.assertRaises(ValueError):
                        self._export(tmp, base=bad, raw=True)
            for bad in (b"base.gguf", True, 42, None):
                with self.subTest(base=bad):
                    with self.assertRaises(ValueError):
                        self._export(tmp, base=bad, raw=True)  # type: ignore[arg-type]

    def test_export_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(Path(tmp) / "real.gguf", Path(tmp) / "link.gguf")
            with self.assertRaises(ValueError) as ctx:
                self._export(tmp, out="link.gguf")
            self.assertIn("symlink", str(ctx.exception))
            (Path(tmp) / "realdir").mkdir()
            os.symlink(Path(tmp) / "realdir", Path(tmp) / "dirlink")
            with self.assertRaises(ValueError):
                self._export(tmp, out="dirlink/x.gguf")
            os.symlink(Path(tmp) / "nowhere.gguf", Path(tmp) / "dangling.gguf")
            with self.assertRaises(ValueError):
                self._export(tmp, base="dangling.gguf")

    def test_export_derived_paths_checked_for_symlink_dir_and_samefile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.gguf"
            out = Path(tmp) / "out.gguf"
            bak = Path(tmp) / "base.gguf.mo02.bak"
            part = Path(tmp) / "out.gguf.mo02.partial"
            base.write_bytes(b"base")
            target = Path(tmp) / "target.gguf"
            target.write_bytes(b"target")

            os.symlink(target, bak)
            with self.assertRaises(ValueError):
                self._export(tmp)
            bak.unlink()

            os.symlink(target, part)
            with self.assertRaises(ValueError):
                self._export(tmp)
            part.unlink()

            bak.mkdir()
            with self.assertRaises(ValueError):
                self._export(tmp)
            bak.rmdir()

            part.mkdir()
            with self.assertRaises(ValueError):
                self._export(tmp)
            part.rmdir()

            os.link(base, bak)
            with self.assertRaises(ValueError):
                self._export(tmp)
            bak.unlink()

            os.link(base, part)
            with self.assertRaises(ValueError):
                self._export(tmp)
            part.unlink()

            out.write_bytes(b"out")
            os.link(out, part)
            with self.assertRaises(ValueError):
                self._export(tmp)
            part.unlink()

            bak.write_bytes(b"bak")
            os.link(bak, part)
            with self.assertRaises(ValueError):
                self._export(tmp)
            part.unlink()
            bak.unlink()

            os.link(out, bak)
            with self.assertRaises(ValueError):
                self._export(tmp)

    def test_export_rejects_malformed_plan_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_plan = self._plan_doc()
            missing_renorm_layer = {k: v for k, v in base_plan["layers"][0].items() if k != "router_renormalization"}  # type: ignore[index]
            dup_layer = [base_plan["layers"][0], dict(base_plan["layers"][0])]  # type: ignore[index]
            neg_layer_comp = dict(base_plan["layers"][0], compression_ratio=-1.0)  # type: ignore[index]
            zero_layer_comp = dict(base_plan["layers"][0], compression_ratio=0.0)  # type: ignore[index]
            for bad in (
                [],
                "plan",
                {"schema": "other", "layers": []},
                {**base_plan, "layers": []},
                {**base_plan, "layers": [{"layer": 0}]},
                {**base_plan, "layers": [missing_renorm_layer]},
                {**base_plan, "layers": [dict(missing_renorm_layer, router_renormalization=[])]},
                {**base_plan, "layers": dup_layer},
                {**base_plan, "layers": [neg_layer_comp]},
                {**base_plan, "layers": [zero_layer_comp]},
                {**base_plan, "quality_gate": {"verdict": "MAYBE"}},
                {**base_plan, "quality_gate": {"verdict": "PASS"}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": 0.9, "kld_max": 0.05, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": None, "kld_max": 0.05, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": 0.01, "kld_max": 0.05, "promotable": False}},
                {**base_plan, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": 0.9, "kld_max": 0.05, "promotable": False}},
                {**base_plan, "quality_gate": {"verdict": "HOLD_UNVERIFIED", "kld_measured": None, "kld_max": 0.05, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": 0.05, "promotable": False}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": 0.05, "promotable": "yes"}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": 0.0, "kld_max": 0.0, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": -0.01, "kld_max": 0.05, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": float("nan"), "kld_max": 0.05, "promotable": True}},
                {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": 0.01, "kld_max": float("inf"), "promotable": True}},
                {**base_plan, "totals": {"experts": -1}},
                {k: v for k, v in base_plan.items() if k != "totals"},
                {**base_plan, "totals": {**base_plan["totals"], "compression_ratio": {}}},  # type: ignore[arg-type]
                {**base_plan, "totals": {**base_plan["totals"], "compression_ratio": {"ram": 0.0, "vram": 0.0}}},  # type: ignore[arg-type]
                {**base_plan, "totals": {**base_plan["totals"], "compression_ratio": {"ram": -1.5, "vram": -1.5}}},  # type: ignore[arg-type]
                {**base_plan, "totals": {**base_plan["totals"], "compression_ratio": {"ram": -1.0, "vram": 1.2}}},  # type: ignore[arg-type]
            ):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        self._export(tmp, plan=bad)

            # Valid PASS gate with omitted promotable is recomputed cleanly.
            valid_no_prom = {**base_plan, "quality_gate": {"verdict": "PASS", "kld_measured": -0.0, "kld_max": 0.05}}
            doc = self._export(tmp, plan=valid_no_prom)
            self.assertTrue(doc["promotable"])
            self.assertGreater(math.copysign(1.0, doc["quality_gate"]["kld_measured"]), 0.0)

    def test_export_plan_from_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = json.loads(json.dumps(self._plan_doc(kld=0.02)))
            doc = self._export(tmp, plan=plan)
        self.assertTrue(doc["promotable"])
        self.assertEqual(doc["summary"]["experts_kept"], 6)


class TestCli(unittest.TestCase):
    def test_cli_plan_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer(), _merge_layer()]})
            proc = _run_cli("plan", "--trace", str(trace), "--target-keep-ratio", "0.5", "--kld-measured", "0.01", "--json")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["schema"], mp.SCHEMA)
            self.assertEqual(doc["totals"]["experts_kept"], 6)
            self.assertEqual(doc["quality_gate"]["verdict"], mp.VERDICT_PASS)
            self.assertEqual(proc.stderr, "")

    def test_cli_plan_text_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            proc = _run_cli("plan", "--trace", str(trace))
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("schema: " + mp.SCHEMA, proc.stdout)
        self.assertIn("layer 0: experts 8 -> 6", proc.stdout)
        self.assertIn("quality gate: " + mp.VERDICT_HOLD, proc.stdout)

    def test_cli_export_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            plan_path = Path(tmp) / "plan.json"
            plan = _run_cli("plan", "--trace", str(trace), "--kld-measured", "0.02", "--json")
            self.assertEqual(plan.returncode, 0, msg=plan.stderr)
            plan_path.write_text(plan.stdout, encoding="ascii")
            proc = _run_cli(
                "export", "--plan", str(plan_path), "--base-gguf", str(Path(tmp) / "base.gguf"),
                "--out-gguf", str(Path(tmp) / "out.gguf"), "--json",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["kind"], mp.EXPORT_PLAN_KIND)
            self.assertTrue(doc["promotable"])
            self.assertEqual(doc["steps"][4]["argv"][0], "mv")
            text = _run_cli(
                "export", "--plan", str(plan_path), "--base-gguf", str(Path(tmp) / "base.gguf"),
                "--out-gguf", str(Path(tmp) / "out.gguf"),
            )
            self.assertEqual(text.returncode, 0, msg=text.stderr)
            self.assertIn("promotion: PASS promotable=True", text.stdout)
            self.assertIn("measure_kld", text.stdout)

    def test_cli_exit_2_one_line_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in (
                ("empty.json", {"layers": []}),
                ("bom.json", b"\xef\xbb\xbf{}"),
                ("dup.json", '{"layers": [], "layers": []}'),
                ("bad.json", "{not json"),
                ("nan.json", '{"layers": [{"layer": 0, "n_experts": 1, "top_k": 1, "expert_bytes": 1, "expert_hits": {"0": NaN}}]}'),
            ):
                with self.subTest(name=name):
                    path = _write(tmp, name, payload)
                    proc = _run_cli("plan", "--trace", str(path), "--json")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    lines = proc.stderr.strip().splitlines()
                    self.assertEqual(len(lines), 1, msg=proc.stderr)
                    self.assertTrue(lines[0].startswith("ERROR: "), msg=proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
            proc = _run_cli("plan", "--trace", str(Path(tmp) / "missing.json"), "--json")
            self.assertEqual(proc.returncode, 2)
            self.assertIn("ERROR: cannot read trace file", proc.stderr)

    def test_cli_invalid_numeric_flags_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            for flags in (
                ("--target-keep-ratio", "nan"),
                ("--target-keep-ratio", "0"),
                ("--merge-sim-threshold", "inf"),
                ("--kld-measured", "nan"),
                ("--kld-measured", "-1"),
                ("--kld-max", "0"),
                ("--kld-max", "1e400"),
                ("--min-experts-per-layer", "0"),
            ):
                with self.subTest(flags=flags):
                    proc = _run_cli("plan", "--trace", str(trace), *flags, "--json")
                    self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                    self.assertTrue(proc.stderr.startswith("ERROR: "))
                    self.assertEqual(proc.stdout, "")

    def test_cli_export_rejects_self_overwrite_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            plan = _run_cli("plan", "--trace", str(trace), "--kld-measured", "0.01", "--json")
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(plan.stdout, encoding="ascii")
            proc = _run_cli("export", "--plan", str(plan_path), "--base-gguf", "same.gguf", "--out-gguf", "same.gguf", "--json")
            self.assertEqual(proc.returncode, 2)
            self.assertIn("self-overwrite", proc.stderr)
            self.assertEqual(proc.stdout, "")
            hold = _run_cli("plan", "--trace", str(trace), "--json")
            hold_path = Path(tmp) / "hold.json"
            hold_path.write_text(hold.stdout, encoding="ascii")
            proc = _run_cli("export", "--plan", str(hold_path), "--base-gguf", "a.gguf", "--out-gguf", "b.gguf", "--json")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(json.loads(proc.stdout)["promotable"])

    def test_cli_export_missing_renorm_and_forged_gate_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            plan = _run_cli("plan", "--trace", str(trace), "--kld-measured", "0.01", "--json")
            self.assertEqual(plan.returncode, 0, msg=plan.stderr)
            valid = json.loads(plan.stdout)

            missing_renorm = json.loads(plan.stdout)
            del missing_renorm["layers"][0]["router_renormalization"]
            forged_gate = json.loads(plan.stdout)
            forged_gate["quality_gate"]["kld_measured"] = 0.9

            for name, payload in (("missing_renorm.json", missing_renorm), ("forged_gate.json", forged_gate)):
                with self.subTest(name=name):
                    path = _write(tmp, name, payload)
                    proc = _run_cli("export", "--plan", str(path), "--base-gguf", "a.gguf", "--out-gguf", "b.gguf", "--json")
                    self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertTrue(proc.stderr.startswith("ERROR: "), msg=proc.stderr)
                    self.assertNotIn("Traceback", proc.stderr)
            self.assertEqual(valid["quality_gate"]["verdict"], mp.VERDICT_PASS)

    def test_cli_script_path_entrypoint_and_in_process_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = _write(tmp, "trace.json", {"layers": [_dead_layer()]})
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/sandrune/moe_pruner.py"), "plan", "--trace", str(trace), "--json"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["schema"], mp.SCHEMA)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = mp.main(["plan", "--trace", str(trace), "--kld-max", "0"])
            self.assertEqual(code, 2)
            self.assertTrue(err.getvalue().startswith("ERROR: kld_max"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = mp.main(["plan", "--trace", str(trace), "--kld-measured", "0.02"])
            self.assertEqual(code, 0)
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
        body = text.lower().replace("deepselect expander routing are falsified", "")
        self.assertNotIn("deepselect", body)
        test_src = (REPO_ROOT / "tools/sandrune/tests/test_moe_pruner.py").read_bytes()
        self.assertTrue(all(b < 128 for b in test_src))


if __name__ == "__main__":
    unittest.main(verbosity=2)
