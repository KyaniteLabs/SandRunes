#!/usr/bin/env python3
"""Live llama-server E2E tests for Tier 1-3 prefix/KV/spec scheduler wiring."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import test_server_wave1_runtime as _srv  # noqa: E402
from tests import _test_support as _ts  # noqa: E402

TIER_ENV_KEYS = (
    "SANDRUNE_RADIX_PREFIX", "SANDRUNE_CACHE_SCHED", "SANDRUNE_PREFIX_SNAPSHOTS",
    "SANDRUNE_PREFIX_INDEX_DIR", "SANDRUNE_SPEC_SCHED", "SANDRUNE_KV_HEAD_ALLOC",
    "SANDRUNE_KV_EVICT", "SANDRUNE_BLOCK_SPARSE_ATTN", "SANDRUNE_MLA_LATENT",
    "SANDRUNE_KV_CROSSLAYER",
)


class TestServerTier13Wiring(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    fixtures: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = _srv.require_build_dir("live llama-server Tier 1-3 wiring tests", require_fixture=True)
        cls.server_bin = cls.build_dir / "bin" / "llama-server"
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_t13_")
        cls.fixtures = Path(cls.tmpdir.name).resolve(strict=True)
        _srv.dump_server_fixtures(cls.build_dir, cls.fixtures, cls._clean_env())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        return _srv.clean_server_env(cls.build_dir, TIER_ENV_KEYS, extra)

    def _base_args(self) -> list[str]:
        if self.fixtures is None:
            self.fail("fixtures directory not initialized")
        return ["-m", str(self.fixtures / "mcpm5.gguf"), "-ngl", "0", "-c", "64", "-np", "1",
                "-t", "2", "--no-ui", "--cors-origins", "localhost"]

    def _expect_startup_fail(self, env_extra: dict[str, str], timeout: float = 30.0) -> str:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(_ts.pick_free_port()), *self._base_args()]
        proc = subprocess.run(cmd, env=self._clean_env(env_extra), capture_output=True, text=True, timeout=timeout)
        self.assertGreater(proc.returncode, 0, f"expected clean exit for env={env_extra!r}, rc={proc.returncode}")
        return proc.stdout + "\n" + proc.stderr

    def test_default_off_props(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, self._base_args(), self._clean_env(), port):
            st, props = _srv.http_json(port, "/props", timeout=30.0)
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            for name, val in sm["enabled_flags"].items():
                self.assertEqual(val, "UNCONFIGURED") if name == "fsm_phase" else self.assertFalse(val, f"flag {name}")
            for name, plan in sm["plans"].items():
                self.assertFalse(plan["active"], f"plan {name}")
            for name, count in sm["counters"].items():
                self.assertEqual(count, 0, f"counter {name}")

    def test_fail_closed_invalid_envs(self) -> None:
        if self.fixtures is None:
            self.fail("fixtures directory not initialized")
        bad_envs = [
            {"SANDRUNE_RADIX_PREFIX": ""}, {"SANDRUNE_PREFIX_INDEX_DIR": ""},
            {"SANDRUNE_RADIX_PREFIX": "true"}, {"SANDRUNE_CACHE_SCHED": "2"},
            {"SANDRUNE_SPEC_SCHED": "yes"}, {"SANDRUNE_KV_CROSSLAYER": "-1"},
            {"SANDRUNE_PREFIX_INDEX_DIR": "/tmp/bad\tdir"}, {"SANDRUNE_PREFIX_INDEX_DIR": "/tmp/../tmp"},
            {"SANDRUNE_PREFIX_INDEX_DIR": str(self.fixtures / "mcpm5.gguf")},
            {"SANDRUNE_PREFIX_INDEX_DIR": str(self.fixtures / "does_not_exist")},
        ]
        real_dir = self.fixtures / "idx_real_for_link"
        (real_dir / "nested").mkdir(parents=True, exist_ok=True)
        link_dir = self.fixtures / "idx_symlink"
        if not link_dir.exists() and not link_dir.is_symlink():
            link_dir.symlink_to(real_dir)
        bad_envs += [
            {"SANDRUNE_PREFIX_INDEX_DIR": str(link_dir)},
            {"SANDRUNE_PREFIX_INDEX_DIR": f"{link_dir}/"},
            {"SANDRUNE_PREFIX_INDEX_DIR": str(link_dir / "nested")},
        ]
        leaf_dir = self.fixtures / "idx_leaf_symlink"
        leaf_dir.mkdir(exist_ok=True)
        leaf_target = leaf_dir / "real.bin"
        leaf_target.write_bytes(b"placeholder")
        leaf_link = leaf_dir / "prefix-index.bin"
        if not leaf_link.exists() and not leaf_link.is_symlink():
            leaf_link.symlink_to(leaf_target)
        bad_envs.append({"SANDRUNE_PREFIX_INDEX_DIR": str(leaf_dir)})
        for dname, fname, payload in (("idx_corrupt", "prefix-index.bin", b"NOT_A_VALID_INDEX"), ("idx_corrupt_meta", "prefix-index.meta", b"NOT_A_VALID_SIDECAR")):
            d = self.fixtures / dname
            d.mkdir(exist_ok=True)
            (d / fname).write_bytes(payload)
            bad_envs.append({"SANDRUNE_PREFIX_INDEX_DIR": str(d)})
        for env_extra in bad_envs:
            with self.subTest(env=env_extra):
                self._expect_startup_fail(env_extra)
        if hasattr(os, "mkfifo"):
            for dname, fname in (("idx_fifo", "prefix-index.bin"), ("idx_meta_fifo", "prefix-index.meta")):
                d = self.fixtures / dname
                d.mkdir(exist_ok=True)
                p = d / fname
                if not p.exists():
                    os.mkfifo(p)
                self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(d)}, timeout=10.0)

    def test_opt_in_enabled_and_prefix_index_persistence(self) -> None:
        if self.server_bin is None or self.fixtures is None:
            self.fail("test fixtures not initialized")
        idx_dir, save_dir = self.fixtures / "idx_live", self.fixtures / "slots_live"
        idx_dir.mkdir(exist_ok=True)
        save_dir.mkdir(exist_ok=True)
        env_extra = {
            "SANDRUNE_RADIX_PREFIX": "1", "SANDRUNE_CACHE_SCHED": "1",
            "SANDRUNE_PREFIX_SNAPSHOTS": "1", "SANDRUNE_PREFIX_INDEX_DIR": str(idx_dir),
            "SANDRUNE_SPEC_SCHED": "1", "SANDRUNE_KV_HEAD_ALLOC": "1",
            "SANDRUNE_KV_EVICT": "1", "SANDRUNE_BLOCK_SPARSE_ATTN": "1",
            "SANDRUNE_KV_CROSSLAYER": "1",
        }
        launch_args = [*self._base_args(), "--slot-save-path", f"{save_dir}/"]
        port1 = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, launch_args, self._clean_env(env_extra), port1):
            st, props = _srv.http_json(port1, "/props", timeout=30.0)
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            for key in ("radix_prefix", "cache_sched", "prefix_snapshots", "prefix_index",
                        "spec_sched", "kv_head_alloc", "kv_evict", "block_sparse_attn", "kv_crosslayer"):
                self.assertTrue(sm["enabled_flags"][key], key)
            self.assertFalse(sm["enabled_flags"]["mla_latent"])
            self.assertTrue(sm["plans"]["kv_crosslayer"]["active"])
            self.assertGreaterEqual(sm["plans"]["kv_crosslayer"]["n_layers"], 2)
            self.assertTrue((idx_dir / "prefix-index.bin").is_file())

            stop_poll = threading.Event()
            poll_errors: list[str] = []
            poll_count = [0]

            def _poller() -> None:
                while not stop_poll.is_set():
                    try:
                        stp, p = _srv.http_json(port1, "/props", timeout=5.0)
                        if stp != 200 or "sandrune_multipliers" not in p:
                            poll_errors.append(f"bad /props status={stp}")
                        elif not all(isinstance(p["sandrune_multipliers"].get(k), dict) for k in ("enabled_flags", "plans", "counters")):
                            poll_errors.append("missing/bad sandrune_multipliers section")
                        poll_count[0] += 1
                    except Exception as exc:  # noqa: silent-swallow
                        poll_errors.append(str(exc))

            poller = threading.Thread(target=_poller, daemon=True)
            poller.start()
            try:
                st, _ = _srv.http_json(port1, "/completion", {"prompt": "hello world testing prefix index", "n_predict": 2, "temperature": 0.0, "id_slot": 0}, timeout=30.0)
                self.assertEqual(st, 200)
            finally:
                stop_poll.set()
                poller.join(timeout=5.0)
            self.assertEqual(poll_errors, [])
            self.assertGreaterEqual(poll_count[0], 1)

            st, save_res = _srv.http_json(port1, "/slots/0?action=save", {"filename": "t13.slot"}, timeout=30.0)
            self.assertEqual(st, 200, repr(save_res))
            self.assertTrue((idx_dir / "prefix-index.meta").is_file())
            self.assertGreaterEqual(_srv.http_json(port1, "/props", timeout=30.0)[1]["sandrune_multipliers"]["counters"]["prefix_index_entries"], 1)
            self.assertEqual(_srv.http_json(port1, "/slots/0?action=erase", {}, timeout=30.0)[0], 200)
            self.assertEqual(_srv.http_json(port1, "/slots/0?action=restore", {"filename": "t13.slot"}, timeout=30.0)[0], 200)
            self.assertGreaterEqual(_srv.http_json(port1, "/props", timeout=30.0)[1]["sandrune_multipliers"]["counters"]["prefix_index_hits"], 1)

        port2 = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, launch_args, self._clean_env(env_extra), port2):
            c2 = _srv.http_json(port2, "/props", timeout=30.0)[1]["sandrune_multipliers"]["counters"]
            self.assertGreaterEqual(c2["prefix_index_entries"], 1)
            self.assertEqual(c2["prefix_index_hits"], 0)
            self.assertEqual(_srv.http_json(port2, "/slots/0?action=restore", {"filename": "t13.slot"}, timeout=30.0)[0], 200)
            self.assertGreaterEqual(_srv.http_json(port2, "/props", timeout=30.0)[1]["sandrune_multipliers"]["counters"]["prefix_index_hits"], 1)

        # Flip one bit in the last token before the SHA-256 trailer and re-sign; hit must stay 0.
        meta_path = idx_dir / "prefix-index.meta"
        raw_meta = bytearray(meta_path.read_bytes())
        raw_meta[-33] ^= 0x01
        raw_meta[-32:] = hashlib.sha256(bytes(raw_meta[:-32])).digest()
        meta_path.write_bytes(bytes(raw_meta))
        self.assertEqual(raw_meta[:8], b"SRPM0001")

        port3 = _ts.pick_free_port()
        with _srv.LiveServer(self.server_bin, launch_args, self._clean_env(env_extra), port3):
            self.assertEqual(_srv.http_json(port3, "/slots/0?action=restore", {"filename": "t13.slot"}, timeout=30.0)[0], 200)
            self.assertEqual(_srv.http_json(port3, "/props", timeout=30.0)[1]["sandrune_multipliers"]["counters"]["prefix_index_hits"], 0)


if __name__ == "__main__":
    unittest.main()
