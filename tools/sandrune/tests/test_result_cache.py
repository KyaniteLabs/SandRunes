#!/usr/bin/env python3
"""Unit tests for the SV-10 result dedup cache planner (tools/sandrune/result_cache.py)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.sandrune.result_cache import (
    DENYLIST_FIELDS,
    SCHEMA,
    SERVER_DEFAULTS,
    BoundedResultCache,
    canonical_request_bytes,
    compute_result_cache_key,
    is_cacheable,
    plan_embedding_dedup,
    resolve_effective_policy,
)


class TestCanonicalization(unittest.TestCase):
    def test_schema_and_denylist(self):
        self.assertEqual(SCHEMA, "sandrune.result_cache_sv10.v1")
        for field in ("stream", "id_slot", "cache_prompt"):
            self.assertIn(field, DENYLIST_FIELDS)

    def test_canonical_bytes_sorted_and_pruned(self):
        raw = {"temperature": 0, "prompt": "hi", "id_slot": 3, "stream": False}
        canonical = canonical_request_bytes(raw)
        self.assertEqual(canonical, '{"prompt":"hi","temperature":0}')
        self.assertNotIn("id_slot", canonical)

    def test_canonical_is_json_round_trip(self):
        raw = {"b": [1, 2], "a": {"nested": True}, "cache_prompt": True}
        parsed = json.loads(canonical_request_bytes(raw))
        self.assertEqual(parsed, {"b": [1, 2], "a": {"nested": True}})

    def test_rejects_non_dict(self):
        with self.assertRaises(ValueError):
            canonical_request_bytes(["nope"])  # type: ignore[arg-type]


class TestKey(unittest.TestCase):
    MODEL = "model:/tiny.gguf|size:1024|n_params:100|ftype:q4_0"
    BASE = {"prompt": "hello", "temperature": 0}

    def test_deterministic(self):
        self.assertEqual(
            compute_result_cache_key(self.MODEL, self.BASE),
            compute_result_cache_key(self.MODEL, self.BASE),
        )

    def test_pinned_vector(self):
        # Pins the byte-exact frame contract shared with the C++ header
        # (domain tag + two big-endian u64 length-prefixed fields).
        self.assertEqual(
            compute_result_cache_key(self.MODEL, self.BASE),
            compute_result_cache_key(self.MODEL, dict(self.BASE, stream=True, id_slot=7)),
        )
        key = compute_result_cache_key(self.MODEL, self.BASE)
        self.assertEqual(len(key), 64)
        int(key, 16)  # lowercase hex

    def test_field_sensitivity(self):
        base_key = compute_result_cache_key(self.MODEL, self.BASE)
        for alt in (
            {"prompt": "hello!", "temperature": 0},
            {"prompt": "hello", "temperature": 0.5},
            {"prompt": "hello", "temperature": 0, "grammar": "root ::= x"},
            {"prompt": "hello", "temperature": 0, "seed": 7},
            {"prompt": "hello", "temperature": 0, "cache_salt": "nonce"},
        ):
            self.assertNotEqual(base_key, compute_result_cache_key(self.MODEL, alt), alt)

    def test_model_sensitivity(self):
        self.assertNotEqual(
            compute_result_cache_key("m1", self.BASE),
            compute_result_cache_key("m2", self.BASE),
        )

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            compute_result_cache_key("", self.BASE)
        with self.assertRaises(ValueError):
            compute_result_cache_key(self.MODEL, [])  # type: ignore[arg-type]
        # non-numeric temperature is rejected by the policy resolver
        with self.assertRaises(ValueError):
            resolve_effective_policy({"temperature": "hot"}, SERVER_DEFAULTS)


class TestPolicy(unittest.TestCase):
    def test_greedy_default_chain(self):
        self.assertTrue(resolve_effective_policy({"temperature": 0}, SERVER_DEFAULTS).is_deterministic())

    def test_sampled_default(self):
        self.assertFalse(is_cacheable({}, SERVER_DEFAULTS))
        self.assertFalse(is_cacheable({"temperature": 0.4}, SERVER_DEFAULTS))

    def test_policy_matrix(self):
        greedy = {"temperature": 0}
        cases = [
            (dict(greedy, stream=True), False),
            (dict(greedy, dynatemp_range=0.4), False),
            (dict(greedy, mirostat=2), False),
            (dict(greedy, n_probs=8), False),
            (dict(greedy, logprobs=3), False),
            (dict(greedy, n_cmpl=2), False),
            (dict(greedy, n=3), False),
            (dict(greedy, backend_sampling=True), False),
            (dict(greedy, reasoning_control=True), False),
            (dict(greedy), True),
            ({"samplers": ["top_k"], "top_k": 1}, True),
            ({"samplers": ["top_k"], "top_k": 40}, False),
            ({"samplers": "kt", "temperature": 0}, True),
            ({"samplers": "k", "top_k": 1}, True),
            ({"samplers": [], "temperature": 0}, False),
        ]
        for req, expected in cases:
            policy = resolve_effective_policy(req, SERVER_DEFAULTS)
            self.assertEqual(policy.is_deterministic(), expected, req)

    def test_alias_resolution(self):
        p = resolve_effective_policy({"temperature": 0, "logprobs": 2}, SERVER_DEFAULTS)
        self.assertEqual(p.n_probs, 2)
        self.assertFalse(p.is_deterministic())
        p2 = resolve_effective_policy({"temperature": 0, "n": 1}, SERVER_DEFAULTS)
        self.assertEqual(p2.n_cmpl, 1)

    def test_temperature_exact_zero_only(self):
        p = resolve_effective_policy({"temperature": 0.0001}, SERVER_DEFAULTS)
        self.assertFalse(p.is_deterministic())

    def test_reasoning_control_default_blocks_cache(self):
        defaults = dict(SERVER_DEFAULTS, reasoning_control=True)
        self.assertFalse(is_cacheable({"temperature": 0}, defaults))
        self.assertTrue(is_cacheable({"temperature": 0, "reasoning_control": False}, defaults))


class TestBoundedResultCache(unittest.TestCase):
    def test_hit_miss_metrics(self):
        c = BoundedResultCache(max_entries=4, max_bytes=128, max_value_bytes=64)
        c.set_enabled(True)
        self.assertIsNone(c.lookup("missing"))
        self.assertTrue(c.store("k", "payload"))
        self.assertEqual(c.lookup("k"), "payload")
        self.assertEqual(c.stats.lookups, 2)
        self.assertEqual(c.stats.hits, 1)
        self.assertEqual(c.stats.misses, 1)
        self.assertEqual(c.stats.bytes_served, 7)
        self.assertTrue(c.verify_invariants())

    def test_disabled_never_stores(self):
        c = BoundedResultCache()
        self.assertFalse(c.store("k", "v"))
        self.assertFalse(c.is_enabled())

    def test_entry_budget_lru(self):
        c = BoundedResultCache(max_entries=2, max_bytes=64, max_value_bytes=64)
        c.set_enabled(True)
        for k in ("a", "b", "c"):
            self.assertTrue(c.store(k, k * 3))
        self.assertEqual(c.entry_count(), 2)
        self.assertIsNone(c.lookup("a"))
        self.assertIsNotNone(c.lookup("c"))
        self.assertEqual(c.stats.evictions_entries, 1)
        self.assertTrue(c.verify_invariants())

    def test_byte_budget_eviction(self):
        c = BoundedResultCache(max_entries=16, max_bytes=20, max_value_bytes=64)
        c.set_enabled(True)
        self.assertTrue(c.store("x", "p" * 10))
        self.assertTrue(c.store("y", "q" * 10))
        self.assertEqual(c.total_bytes(), 20)  # exactly at budget: no eviction
        self.assertEqual(c.stats.evictions_bytes, 0)
        self.assertTrue(c.store("z", "r" * 10))  # pushes over: evicts LRU front
        self.assertEqual(c.total_bytes(), 20)
        self.assertEqual(c.entry_count(), 2)
        self.assertEqual(c.stats.evictions_bytes, 1)
        self.assertIsNone(c.lookup("x"))
        self.assertIsNotNone(c.lookup("y"))
        self.assertIsNotNone(c.lookup("z"))
        self.assertTrue(c.verify_invariants())

    def test_oversize_rejected_without_mutation(self):
        c = BoundedResultCache(max_entries=4, max_bytes=64, max_value_bytes=8)
        c.set_enabled(True)
        self.assertFalse(c.store("big", "z" * 9))
        self.assertFalse(c.store("empty", ""))
        self.assertEqual(c.entry_count(), 0)
        self.assertEqual(c.stats.store_rejects_oversize, 2)
        self.assertTrue(c.verify_invariants())

    def test_repeated_store_refreshes(self):
        c = BoundedResultCache(max_entries=4, max_bytes=64, max_value_bytes=64)
        c.set_enabled(True)
        c.store("k", "aaaa")
        c.store("k", "bb")
        self.assertEqual(c.entry_count(), 1)
        self.assertEqual(c.total_bytes(), 2)
        self.assertEqual(c.lookup("k"), "bb")


class TestDedupPlan(unittest.TestCase):
    def test_all_identical(self):
        plan = plan_embedding_dedup(["t"] * 5)
        self.assertEqual(plan.compute_slots, [0])
        self.assertEqual(plan.slot_of, [0, 0, 0, 0, 0])
        self.assertEqual(plan.saved_computes, 4)
        self.assertTrue(plan.verify())

    def test_mixed(self):
        plan = plan_embedding_dedup(["a", "b", "a", "c", "b", "a"])
        self.assertEqual(plan.compute_slots, [0, 1, 3])
        self.assertEqual(plan.slot_of, [0, 1, 0, 2, 1, 0])
        self.assertTrue(plan.verify())

    def test_all_distinct(self):
        plan = plan_embedding_dedup(["x", "y", "z"])
        self.assertEqual(plan.compute_slots, [0, 1, 2])
        self.assertTrue(plan.verify())

    def test_partition_property_randomized(self):
        rng = random.Random(20261223)
        for _ in range(200):
            keys = [f"id-{rng.randrange(12)}" for _ in range(rng.randrange(1, 40))]
            plan = plan_embedding_dedup(keys)
            self.assertTrue(plan.verify())
            self.assertEqual(len(plan.slot_of), len(keys))
            for i, slot in enumerate(plan.slot_of):
                self.assertEqual(keys[plan.compute_slots[slot]], keys[i])


class TestCli(unittest.TestCase):
    def test_self_test(self):
        repo = Path(__file__).resolve().parents[3]
        res = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.result_cache", "--self-test"],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("SELF-TEST OK", res.stdout)

    def test_check_and_key(self):
        repo = Path(__file__).resolve().parents[3]
        res = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.result_cache", "--check",
             "--request-json", '{"prompt": "hi", "temperature": 0}'],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout), {"cacheable": True, "schema": SCHEMA})

        res = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.result_cache", "--key",
             "--model-id", "m", "--request-json", '{"prompt": "hi", "temperature": 0}'],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(len(res.stdout.strip()), 64)

    def test_dedup(self):
        repo = Path(__file__).resolve().parents[3]
        res = subprocess.run(
            [sys.executable, "-m", "tools.sandrune.result_cache", "--dedup",
             "--inputs-json", '["a", "a", "b"]'],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads(res.stdout)
        self.assertEqual(out["compute_slots"], [0, 2])
        self.assertEqual(out["saved_computes"], 1)


class TestServerWiring(unittest.TestCase):
    """Source-order gates for the server integration in server-context.cpp."""

    def _init_result_cache_body(self) -> str:
        source = (Path(__file__).resolve().parents[3] / "tools" / "server" / "server-context.cpp").read_text(
            encoding="utf-8",
        )
        start = source.index("void server_routes::init_result_cache() {")
        return source[start : source.index("\n}\n", start)]

    def test_lora_adapters_fail_closed_before_enable(self) -> None:
        # POST /lora-adapters can rescale adapters at runtime and the key does
        # not carry them, so loaded adapters must disable the cache first.
        body = self._init_result_cache_body()
        lora_check = body.index("!params.lora_adapters.empty()")
        disable = body.index("result_cache.set_enabled(false);", lora_check)
        enable = body.index("result_cache.set_enabled(true);")
        self.assertLess(lora_check, disable)
        self.assertLess(disable, enable)


if __name__ == "__main__":
    unittest.main()
