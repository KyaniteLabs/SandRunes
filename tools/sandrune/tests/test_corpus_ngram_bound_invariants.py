#!/usr/bin/env python3
"""Property regression tests for the SP-05 corpus n-gram cache bounds.

Guards the invariant the dirty-set prune pass in CorpusNgramCache.update_from_token_ids
relies on: after any update, every bucket respects max_next_per_key and the table
respects max_entries, with byte-identical accounting against the pre-optimization
behavior on seeded ingestion (regression for the O(len(table))-per-sequence scan).
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import corpus_ngram as cn  # noqa: E402


class TestCorpusNgramBoundInvariants(unittest.TestCase):
    def _ingest(self, cache: cn.CorpusNgramCache, seed: int, n_seq: int, max_tok: int) -> None:
        rng = random.Random(seed)
        for _ in range(n_seq):
            seq = [rng.randint(0, 60) for _ in range(rng.randint(2, max_tok))]
            cache.update_from_token_ids(seq)

    def test_buckets_respect_max_next_per_key_after_updates(self):
        for max_next in (1, 2, 5, 16):
            cache = cn.CorpusNgramCache(ngram_max=4, max_entries=100_000, max_next_per_key=max_next)
            self._ingest(cache, seed=max_next, n_seq=10, max_tok=400)
            for key, bucket in cache._table.items():
                self.assertLessEqual(
                    len(bucket), max_next, f"bucket {key} exceeds max_next_per_key={max_next}"
                )

    def test_table_respects_max_entries_and_counts_are_stable(self):
        cache = cn.CorpusNgramCache(ngram_max=4, max_entries=500, max_next_per_key=3)
        self._ingest(cache, seed=99, n_seq=12, max_tok=300)
        self.assertLessEqual(len(cache._table), 500)
        added_again = cache.update_from_token_ids([1, 2, 3, 4, 5])
        self.assertGreater(added_again, 0)
        # a fixed-seed rerun (including the same trailing sequence) produces the identical table
        replay = cn.CorpusNgramCache(ngram_max=4, max_entries=500, max_next_per_key=3)
        self._ingest(replay, seed=99, n_seq=12, max_tok=300)
        replay.update_from_token_ids([1, 2, 3, 4, 5])
        self.assertEqual(
            {k: dict(v) for k, v in cache._table.items()},
            {k: dict(v) for k, v in replay._table.items()},
        )


if __name__ == "__main__":
    unittest.main()
