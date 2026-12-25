#!/usr/bin/env python3
"""Live llama-server E2E tests for Wave 4 Lane 4A KV runtime enforcement."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import test_server_wave1_runtime as _srv  # noqa: E402
from tests import _test_support as _ts  # noqa: E402


class TestServerWave4KvRuntime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    model_path: Path | None = None
    tmpdir_path: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = _srv.require_build_dir("live llama-server Wave 4 KV runtime tests")
        cls.server_bin = cls.build_dir / "bin" / "llama-server"
        override = os.environ.get("SANDRUNE_TEST_MODEL", "").strip()
        if override:
            mp = Path(override).resolve()
            if not mp.is_file():
                raise RuntimeError(f"SANDRUNE_TEST_MODEL does not exist: {mp}")
            cls.model_path = mp
            return
        cls.tmpdir_path = Path(tempfile.mkdtemp(prefix="srv_w4_")).resolve(strict=True)
        cls.model_path = _srv.dump_server_fixtures(cls.build_dir, cls.tmpdir_path, cls._clean_env())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir_path is not None and cls.tmpdir_path.exists():
            shutil.rmtree(cls.tmpdir_path, ignore_errors=True)
            cls.tmpdir_path = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        return _srv.clean_server_env(cls.build_dir, _srv.ENV_KEYS, extra)

    def _base_args(self, n_ctx: int = 256) -> list[str]:
        if self.model_path is None:
            self.fail("model path not initialized")
        return ["-m", str(self.model_path), "-ngl", "0", "-c", str(n_ctx), "-np", "1",
                "-t", "2", "--no-ui", "--cors-origins", "localhost"]

    def test_default_off_counters_zero(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env(), port):
            st, res = _srv.http_json(port, "/completion", {"prompt": "alpha beta gamma delta epsilon", "n_predict": 4, "temperature": 0.0})
            self.assertEqual(st, 200, res)
            st, props = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            for key in ("block_sparse_attn", "kv_head_alloc", "mla_latent", "kv_crosslayer"):
                self.assertFalse(sm["enabled_flags"][key], key)
                self.assertFalse(sm["plans"][key]["active"], key)
            for key in ("block_sparse_evals", "block_sparse_pages_selected", "block_sparse_pages_skipped",
                        "block_sparse_pages_pruned", "kv_head_alloc_updates", "kv_head_alloc_est_saved_bytes",
                        "mla_latent_evals", "mla_latent_est_saved_bytes", "kv_crosslayer_evals",
                        "kv_crosslayer_est_saved_bytes"):
                self.assertEqual(sm["counters"][key], 0, key)

    def test_block_sparse_attn_eval_and_prune(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        for prune, env_extra in ((False, {"SANDRUNE_BLOCK_SPARSE_ATTN": "1"}),
                                 (True, {"SANDRUNE_BLOCK_SPARSE_ATTN": "1", "SANDRUNE_BLOCK_SPARSE_PRUNE": "1"})):
            with self.subTest(prune=prune):
                port = _ts.pick_free_port()
                with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env(env_extra), port):
                    toks = _srv.tokenize(port, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 18)[:160]
                    st, res = _srv.http_json(port, "/completion", {"prompt": toks, "n_predict": 4, "temperature": 0.0})
                    self.assertEqual(st, 200, res)
                    st, props = _srv.http_json(port, "/props")
                    self.assertEqual(st, 200)
                    sm = props["sandrune_multipliers"]
                    self.assertGreaterEqual(sm["counters"]["block_sparse_evals"], 1)
                    self.assertGreaterEqual(sm["counters"]["block_sparse_pages_skipped"], 1)
                    if not prune:
                        self.assertTrue(sm["enabled_flags"]["block_sparse_attn"])
                        self.assertTrue(sm["plans"]["block_sparse_attn"]["active"])
                        self.assertGreaterEqual(sm["counters"]["block_sparse_pages_selected"], 1)
                        self.assertEqual(sm["counters"]["block_sparse_pages_pruned"], 0)
                        self.assertGreater(sm["plans"]["block_sparse_attn"]["last_total_pages"], 0)
                        self.assertGreater(sm["plans"]["block_sparse_attn"]["last_skipped_pages"], 0)
                    else:
                        self.assertTrue(sm["plans"]["block_sparse_attn"]["prune_enabled"])
                        self.assertGreaterEqual(sm["counters"]["block_sparse_pages_pruned"], 1)

    def test_block_sparse_prune_requires_attn_flag(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(_ts.pick_free_port()), *self._base_args()]
        proc = subprocess.run(cmd, env=self._clean_env({"SANDRUNE_BLOCK_SPARSE_PRUNE": "1"}), capture_output=True, text=True, timeout=30.0)
        self.assertNotEqual(proc.returncode, 0, "expected startup failure when prune=1 without attn=1")

    def test_kv_head_alloc_live_updates(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env({"SANDRUNE_KV_HEAD_ALLOC": "1"}), port):
            toks = _srv.tokenize(port, "the quick brown fox jumps over the lazy dog " * 6)[:32]
            st, res = _srv.http_json(port, "/completion", {"prompt": toks, "n_predict": 4, "temperature": 0.0})
            self.assertEqual(st, 200, res)
            st, props = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            plan = sm["plans"]["kv_head_alloc"]
            self.assertTrue(sm["enabled_flags"]["kv_head_alloc"])
            self.assertTrue(plan["active"])
            self.assertGreaterEqual(sm["counters"]["kv_head_alloc_updates"], 1)
            self.assertGreaterEqual(plan["n_tokens_observed"], 8)
            self.assertIsInstance(plan["recommended_types"], list)
            self.assertEqual(len(plan["recommended_types"]), plan["n_heads"])
            if plan["quantized_aligned"]:
                self.assertGreater(sm["counters"]["kv_head_alloc_est_saved_bytes"], 0)
                self.assertEqual(plan["status"], "OK")
                for entry in plan["recommended_types"]:
                    self.assertIn(entry["k"], ("F16", "Q8_0", "IQ4_NL", "Q4_0"))
                    self.assertIn(entry["v"], ("F16", "Q8_0", "IQ4_NL", "Q4_0"))

    def test_mla_latent_and_kv_crosslayer_live_accounting(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env({"SANDRUNE_MLA_LATENT": "1", "SANDRUNE_KV_CROSSLAYER": "1"}), port):
            toks = _srv.tokenize(port, "one two three four five six seven eight " * 6)[:40]
            st, res = _srv.http_json(port, "/completion", {"prompt": toks, "n_predict": 4, "temperature": 0.0})
            self.assertEqual(st, 200, res)
            st, props = _srv.http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]

            mla = sm["plans"]["mla_latent"]
            self.assertTrue(sm["enabled_flags"]["mla_latent"])
            self.assertTrue(mla["active"])
            self.assertGreaterEqual(sm["counters"]["mla_latent_evals"], 1)
            self.assertGreater(mla["active_seq_len"], 0)
            if not mla["eligible"]:
                self.assertEqual(mla["status"], "ineligible")
                self.assertEqual(sm["counters"]["mla_latent_est_saved_bytes"], 0)
                self.assertTrue(mla["reason"])
            else:
                self.assertEqual(mla["status"], "ok")
                self.assertGreater(sm["counters"]["mla_latent_est_saved_bytes"], 0)

            cl = sm["plans"]["kv_crosslayer"]
            self.assertTrue(sm["enabled_flags"]["kv_crosslayer"])
            self.assertTrue(cl["active"])
            self.assertEqual(cl["status"], "ok")
            self.assertGreaterEqual(sm["counters"]["kv_crosslayer_evals"], 1)
            self.assertGreater(sm["counters"]["kv_crosslayer_est_saved_bytes"], 0)
            self.assertGreater(cl["active_seq_len"], 0)
            self.assertGreater(cl["active_saved_kv_bytes"], 0)
            self.assertGreater(cl["active_standard_kv_bytes"], cl["active_shared_kv_bytes"])


if __name__ == "__main__":
    unittest.main()
