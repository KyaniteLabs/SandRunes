#!/usr/bin/env python3
"""Unit tests for the SV-10 result dedup cache planner (tools/sandrune/result_cache.py)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune.result_cache import (
    DENYLIST_FIELDS, SCHEMA, SERVER_DEFAULTS, BoundedResultCache,
    canonical_request_bytes, compute_result_cache_key, is_cacheable,
    plan_embedding_dedup, resolve_effective_policy,
)


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.result_cache", *args], cwd=_ts.REPO_ROOT, capture_output=True, text=True)


class TestResultCache(unittest.TestCase):
    MODEL = "model:/tiny.gguf|size:1024|n_params:100|ftype:q4_0"
    BASE = {"prompt": "hello", "temperature": 0}

    def test_canonicalization_and_keys(self):
        self.assertEqual(SCHEMA, "sandrune.result_cache_sv10.v1")
        for f in ("stream", "id_slot", "cache_prompt"):
            self.assertIn(f, DENYLIST_FIELDS)
        c = canonical_request_bytes({"temperature": 0, "prompt": "hi", "id_slot": 3, "stream": False})
        self.assertEqual(c, '{"prompt":"hi","temperature":0}')
        self.assertNotIn("id_slot", c)
        self.assertEqual(json.loads(canonical_request_bytes({"b": [1, 2], "a": {"nested": True}, "cache_prompt": True})), {"b": [1, 2], "a": {"nested": True}})
        with self.assertRaises(ValueError):
            canonical_request_bytes(["nope"])  # type: ignore[arg-type]

        key = compute_result_cache_key(self.MODEL, self.BASE)
        self.assertEqual(key, compute_result_cache_key(self.MODEL, {**self.BASE, "stream": True, "id_slot": 7}))
        self.assertEqual(len(key), 64)
        int(key, 16)
        for alt in ({"prompt": "hello!", "temperature": 0}, {"prompt": "hello", "temperature": 0.5}, {"prompt": "hello", "temperature": 0, "grammar": "root ::= x"}, {"prompt": "hello", "temperature": 0, "seed": 7}, {"prompt": "hello", "temperature": 0, "cache_salt": "nonce"}):
            self.assertNotEqual(key, compute_result_cache_key(self.MODEL, alt), alt)
        self.assertNotEqual(compute_result_cache_key("m1", self.BASE), compute_result_cache_key("m2", self.BASE))
        for fn in (lambda: compute_result_cache_key("", self.BASE), lambda: compute_result_cache_key(self.MODEL, []), lambda: resolve_effective_policy({"temperature": "hot"}, SERVER_DEFAULTS)):
            with self.assertRaises(ValueError):
                fn()

    def test_policy_matrix(self):
        self.assertTrue(resolve_effective_policy({"temperature": 0}, SERVER_DEFAULTS).is_deterministic())
        self.assertFalse(is_cacheable({}, SERVER_DEFAULTS) or is_cacheable({"temperature": 0.4}, SERVER_DEFAULTS))
        g = {"temperature": 0}
        for req, exp in (
            ({**g, "stream": True}, False), ({**g, "dynatemp_range": 0.4}, False), ({**g, "mirostat": 2}, False),
            ({**g, "n_probs": 8}, False), ({**g, "logprobs": 3}, False), ({**g, "n_cmpl": 2}, False),
            ({**g, "n": 3}, False), ({**g, "backend_sampling": True}, False), ({**g, "reasoning_control": True}, False),
            (g, True), ({"samplers": ["top_k"], "top_k": 1}, True), ({"samplers": ["top_k"], "top_k": 40}, False),
            ({"samplers": "kt", "temperature": 0}, True), ({"samplers": "k", "top_k": 1}, True), ({"samplers": [], "temperature": 0}, False),
        ):
            self.assertEqual(resolve_effective_policy(req, SERVER_DEFAULTS).is_deterministic(), exp, req)
        p = resolve_effective_policy({"temperature": 0, "logprobs": 2}, SERVER_DEFAULTS)
        self.assertEqual((p.n_probs, p.is_deterministic()), (2, False))
        self.assertEqual(resolve_effective_policy({"temperature": 0, "n": 1}, SERVER_DEFAULTS).n_cmpl, 1)
        self.assertFalse(resolve_effective_policy({"temperature": 0.0001}, SERVER_DEFAULTS).is_deterministic())
        defs = {**SERVER_DEFAULTS, "reasoning_control": True}
        self.assertFalse(is_cacheable({"temperature": 0}, defs))
        self.assertTrue(is_cacheable({"temperature": 0, "reasoning_control": False}, defs))

    def test_bounded_cache_and_dedup(self):
        c0 = BoundedResultCache()
        self.assertEqual((c0.store("k", "v"), c0.is_enabled()), (False, False))
        c = BoundedResultCache(max_entries=4, max_bytes=128, max_value_bytes=64)
        c.set_enabled(True)
        self.assertEqual((c.lookup("missing"), c.store("k", "payload"), c.lookup("k"), c.stats.lookups, c.stats.hits, c.stats.misses, c.stats.bytes_served, c.verify_invariants()), (None, True, "payload", 2, 1, 1, 7, True))

        ce = BoundedResultCache(max_entries=2, max_bytes=64, max_value_bytes=64)
        ce.set_enabled(True)
        for k in ("a", "b", "c"):
            self.assertTrue(ce.store(k, k * 3))
        self.assertEqual((ce.entry_count(), ce.lookup("a"), ce.stats.evictions_entries, ce.verify_invariants()), (2, None, 1, True))
        self.assertIsNotNone(ce.lookup("c"))

        cb = BoundedResultCache(max_entries=16, max_bytes=20, max_value_bytes=64)
        cb.set_enabled(True)
        self.assertTrue(cb.store("x", "p" * 10) and cb.store("y", "q" * 10))
        self.assertEqual((cb.total_bytes(), cb.stats.evictions_bytes), (20, 0))
        self.assertTrue(cb.store("z", "r" * 10))
        self.assertEqual((cb.total_bytes(), cb.entry_count(), cb.stats.evictions_bytes, cb.lookup("x"), cb.verify_invariants()), (20, 2, 1, None, True))
        self.assertTrue(cb.lookup("y") is not None and cb.lookup("z") is not None)

        co = BoundedResultCache(max_entries=4, max_bytes=64, max_value_bytes=8)
        co.set_enabled(True)
        self.assertEqual((co.store("big", "z" * 9), co.store("empty", ""), co.entry_count(), co.stats.store_rejects_oversize, co.verify_invariants()), (False, False, 0, 2, True))

        cr = BoundedResultCache(max_entries=4, max_bytes=64, max_value_bytes=64)
        cr.set_enabled(True)
        cr.store("k", "aaaa")
        cr.store("k", "bb")
        self.assertEqual((cr.entry_count(), cr.total_bytes(), cr.lookup("k")), (1, 2, "bb"))

        for keys, cs, so, sc in (
            (["t"] * 5, [0], [0, 0, 0, 0, 0], 4),
            (["a", "b", "a", "c", "b", "a"], [0, 1, 3], [0, 1, 0, 2, 1, 0], 3),
            (["x", "y", "z"], [0, 1, 2], [0, 1, 2], 0),
        ):
            pl = plan_embedding_dedup(keys)
            self.assertEqual((pl.compute_slots, pl.slot_of, pl.saved_computes, pl.verify()), (cs, so, sc, True))
        rng = random.Random(20261223)
        for _ in range(200):
            keys = [f"id-{rng.randrange(12)}" for _ in range(rng.randrange(1, 40))]
            pl = plan_embedding_dedup(keys)
            self.assertTrue(pl.verify() and len(pl.slot_of) == len(keys))
            for i, slot in enumerate(pl.slot_of):
                self.assertEqual(keys[pl.compute_slots[slot]], keys[i])

    def test_cli_and_server_wiring(self):
        r1 = _cli("--self-test")
        self.assertTrue(r1.returncode == 0 and "SELF-TEST OK" in r1.stdout, r1.stderr)
        r2 = _cli("--check", "--request-json", '{"prompt": "hi", "temperature": 0}')
        self.assertEqual((r2.returncode, json.loads(r2.stdout)), (0, {"cacheable": True, "schema": SCHEMA}), r2.stderr)
        r3 = _cli("--key", "--model-id", "m", "--request-json", '{"prompt": "hi", "temperature": 0}')
        self.assertEqual((r3.returncode, len(r3.stdout.strip())), (0, 64), r3.stderr)
        r4 = _cli("--dedup", "--inputs-json", '["a", "a", "b"]')
        out = json.loads(r4.stdout)
        self.assertEqual((r4.returncode, out["compute_slots"], out["saved_computes"]), (0, [0, 2], 1), r4.stderr)

        src = (_ts.REPO_ROOT / "tools" / "server" / "server-context.cpp").read_text(encoding="utf-8")
        st = src.index("void server_routes::init_result_cache() {")
        body = src[st : src.index("\n}\n", st)]
        lora = body.index("!params.lora_adapters.empty()")
        dis = body.index("result_cache.set_enabled(false);", lora)
        en = body.index("result_cache.set_enabled(true);")
        self.assertTrue(lora < dis < en)


if __name__ == "__main__":
    unittest.main()
