#!/usr/bin/env python3
"""Property regression tests for the SP-05 corpus n-gram cache bounds."""

from __future__ import annotations

import random
import unittest

try:
    from . import _test_support as _ts  # noqa: F401
except ImportError:
    import _test_support as _ts  # noqa: F401
import corpus_ngram as cn  # noqa: E402


class TestCorpusNgramBoundInvariants(unittest.TestCase):
    def _ingest(self, cache: cn.CorpusNgramCache, seed: int, n_seq: int, max_tok: int) -> None:
        rng = random.Random(seed)
        for _ in range(n_seq):
            cache.update_from_token_ids([rng.randint(0, 60) for _ in range(rng.randint(2, max_tok))])

    def test_buckets_and_table_bounds_stable(self):
        for max_next in (1, 2, 5, 16):
            cache = cn.CorpusNgramCache(ngram_max=4, max_entries=100_000, max_next_per_key=max_next)
            self._ingest(cache, seed=max_next, n_seq=10, max_tok=400)
            for key, bucket in cache._table.items():
                self.assertLessEqual(len(bucket), max_next, f"bucket {key} exceeds max_next_per_key={max_next}")

        cache, replay = (cn.CorpusNgramCache(ngram_max=4, max_entries=500, max_next_per_key=3) for _ in range(2))
        self._ingest(cache, seed=99, n_seq=12, max_tok=300)
        self.assertLessEqual(len(cache._table), 500)
        self.assertGreater(cache.update_from_token_ids([1, 2, 3, 4, 5]), 0)
        self._ingest(replay, seed=99, n_seq=12, max_tok=300)
        replay.update_from_token_ids([1, 2, 3, 4, 5])
        self.assertEqual({k: dict(v) for k, v in cache._table.items()}, {k: dict(v) for k, v in replay._table.items()})


if __name__ == "__main__":
    unittest.main()
