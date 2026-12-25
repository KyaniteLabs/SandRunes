#!/usr/bin/env python3
"""Live llama-server E2E tests for real KV-01 radix prefix sharing and KV-04 eviction."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import test_server_wave1_runtime as _srv  # noqa: E402
from tests import _test_support as _ts  # noqa: E402


def _make_shared_prefix_tokens(port: int, min_prefix_len: int = 24) -> tuple[list[int], list[int], list[int]]:
    toks = _srv.tokenize(port, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 10)
    if len(toks) < min_prefix_len + 8:
        raise RuntimeError(f"failed to tokenize shared prefix: len={len(toks)}")
    s1, s2 = toks[min_prefix_len:min_prefix_len + 4], toks[min_prefix_len + 4:min_prefix_len + 8]
    if s1 == s2:
        s2 = list(reversed(s1))
    return toks[:min_prefix_len], s1, s2


class TestServerRealKvRuntime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    model_path: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = _srv.require_build_dir("live llama-server real KV runtime tests")
        cls.server_bin = cls.build_dir / "bin" / "llama-server"
        override = os.environ.get("SANDRUNE_TEST_MODEL", "").strip()
        if override:
            mp = Path(override).resolve()
            if not mp.is_file():
                raise RuntimeError(f"SANDRUNE_TEST_MODEL does not exist: {mp}")
            cls.model_path = mp
            return
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_realkv_")
        cls.model_path = _srv.dump_server_fixtures(cls.build_dir, Path(cls.tmpdir.name), cls._clean_env())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        return _srv.clean_server_env(cls.build_dir, _srv.ENV_KEYS, extra)

    def _base_args(self, n_ctx: int = 256, n_parallel: int = 2, extra: list[str] | None = None) -> list[str]:
        if self.model_path is None:
            self.fail("model path not initialized")
        return ["-m", str(self.model_path), "-ngl", "0", "-c", str(n_ctx), "-np", str(n_parallel),
                "-t", "2", "--no-ui", "--cors-origins", "localhost", *(extra or [])]

    def _run_radix_case(self, extra_args: list[str] | None = None) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(extra=extra_args), self._clean_env({"SANDRUNE_RADIX_PREFIX": "1"}), port):
            st, props0 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertTrue(sm0["enabled_flags"]["radix_prefix"])
            self.assertEqual(sm0["counters"]["radix_kv_copied_tokens"], 0)
            prefix, s1, s2 = _make_shared_prefix_tokens(port, 24)
            for slot, suf in ((0, s1), (1, s2)):
                st, res = _srv.http_json(port, "/completion", {"prompt": prefix + suf, "n_predict": 2, "temperature": 0.0, "id_slot": slot, "cache_prompt": True})
                self.assertEqual(st, 200, f"slot {slot} failed: {res!r}")
            self.assertGreaterEqual(int(res.get("timings", {}).get("cache_n", 0)), len(prefix))
            st, props1 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(props1["sandrune_multipliers"]["counters"]["radix_kv_copied_tokens"]), len(prefix))

    def test_radix_default_off_no_cross_slot_copy(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env(), port):
            st, props0 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertFalse(sm0["enabled_flags"]["radix_prefix"])
            self.assertFalse(sm0["enabled_flags"]["kv_evict"])
            self.assertEqual(sm0["counters"]["radix_kv_copied_tokens"], 0)
            self.assertEqual(sm0["counters"]["kv_evict_blocks_evicted"], 0)
            prefix, s1, s2 = _make_shared_prefix_tokens(port, 24)
            for slot, suf in ((0, s1), (1, s2)):
                st, res = _srv.http_json(port, "/completion", {"prompt": prefix + suf, "n_predict": 2, "temperature": 0.0, "id_slot": slot, "cache_prompt": True})
                self.assertEqual(st, 200, f"slot {slot} failed: {res!r}")
            self.assertEqual(int(res.get("timings", {}).get("cache_n", 0)), 0)
            st, props1 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            self.assertEqual(props1["sandrune_multipliers"]["counters"]["radix_kv_copied_tokens"], 0)

    def test_radix_cross_slot_kv_copy_non_unified(self) -> None:
        self._run_radix_case()

    def test_radix_cross_slot_kv_copy_unified(self) -> None:
        self._run_radix_case(extra_args=["--kv-unified"])

    def test_kv_evict_sink_recent_on_context_shift(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(n_parallel=1, extra=["--context-shift"]), self._clean_env({"SANDRUNE_KV_EVICT": "1"}), port):
            st, props0 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertTrue(sm0["enabled_flags"]["kv_evict"])
            self.assertEqual(sm0["counters"]["kv_evict_blocks_evicted"], 0)
            base_tokens, _, _ = _make_shared_prefix_tokens(port, 64)
            st, res = _srv.http_json(port, "/completion", {"prompt": (base_tokens * 4)[:240], "n_predict": 32, "ignore_eos": True, "temperature": 0.0, "id_slot": 0})
            self.assertEqual(st, 200, f"kv_evict completion failed: {res!r}")
            st, props1 = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(props1["sandrune_multipliers"]["counters"]["kv_evict_blocks_evicted"]), 1)


if __name__ == "__main__":
    unittest.main()
