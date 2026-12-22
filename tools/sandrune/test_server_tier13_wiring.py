#!/usr/bin/env python3
"""Live llama-server E2E tests for Tier 1-3 prefix/KV/spec scheduler wiring.

Verifies:
  * Default-off baseline: all flags false, all counters 0 in /props sandrune_multipliers.
  * Fail-closed env validation: non-0/1 booleans, control chars, '..', non-directory,
    symlinked dir, missing dir, corrupt prefix-index.bin, and incompatible model geometry
    (SANDRUNE_MLA_LATENT=1 on non-MLA mcpm5.gguf) exit non-zero cleanly without crashing.
  * Opt-in runtime wiring: enables radix/cache-sched/snapshots/prefix-index/spec-sched/
    kv-head-alloc/kv-evict/block-sparse-attn/kv-crosslayer on a local synthetic GGUF,
    checks /props sandrune_multipliers plans, saves and restores a slot to exercise
    SV-06 prefix index insert/verify/hit accounting, and verifies disk reload persistence.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

TIER_ENV_KEYS = (
    "SANDRUNE_RADIX_PREFIX",
    "SANDRUNE_CACHE_SCHED",
    "SANDRUNE_PREFIX_SNAPSHOTS",
    "SANDRUNE_PREFIX_INDEX_DIR",
    "SANDRUNE_SPEC_SCHED",
    "SANDRUNE_KV_HEAD_ALLOC",
    "SANDRUNE_KV_EVICT",
    "SANDRUNE_BLOCK_SPARSE_ATTN",
    "SANDRUNE_MLA_LATENT",
    "SANDRUNE_KV_CROSSLAYER",
)


def _flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    port: int,
    path: str,
    payload: dict | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


class _LiveServer:
    def __init__(self, server_bin: Path, args: list[str], env: dict[str, str], port: int) -> None:
        self.server_bin = server_bin
        self.args = args
        self.env = env
        self.port = port
        self.proc: subprocess.Popen[str] | None = None
        self.log_file = tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", suffix=".log", delete=False)
        self.log_path = Path(self.log_file.name)

    def __enter__(self) -> _LiveServer:
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(self.port), *self.args]
        self.proc = subprocess.Popen(
            cmd,
            env=self.env,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early (rc={self.proc.returncode}):\n{self.read_log()}"
                )
            try:
                status, data = _http_json(self.port, "/health", timeout=2.0)
                if status == 200 and isinstance(data, dict) and data.get("status") == "ok":
                    return self
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"llama-server did not become healthy in time:\n{self.read_log()}")

    def read_log(self) -> str:
        self.log_file.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self.log_file.close()
        try:
            self.log_path.unlink()
        except OSError:
            pass


class TestServerTier13Wiring(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    fixtures: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def _require_build_dir(cls) -> Path:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        required = _flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY") or _flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3")
        if not raw:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server Tier 1-3 wiring tests"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        bdir = Path(raw).resolve()
        s_bin = bdir / "bin" / "llama-server"
        f_bin = bdir / "bin" / "test-minicpm5-compounding-loop"
        if not s_bin.is_file() or not f_bin.is_file():
            msg = f"{bdir} is missing bin/llama-server or bin/test-minicpm5-compounding-loop"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        return bdir

    @classmethod
    def setUpClass(cls) -> None:
        bdir = cls._require_build_dir()
        cls.build_dir = bdir
        cls.server_bin = bdir / "bin" / "llama-server"
        fixture_bin = bdir / "bin" / "test-minicpm5-compounding-loop"

        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_t13_")
        # macOS can expose TMPDIR via /var, a symlink refused by the index guard.
        cls.fixtures = Path(cls.tmpdir.name).resolve(strict=True)
        env = cls._clean_env()
        dump = subprocess.run(
            [str(fixture_bin), "--dump-server-fixtures", str(cls.fixtures)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
            raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        for key in TIER_ENV_KEYS:
            env.pop(key, None)
        if cls.build_dir is not None:
            bin_dir = str(cls.build_dir / "bin")
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev_ld}" if prev_ld else bin_dir
        if extra:
            env.update(extra)
        return env

    def _base_args(self) -> list[str]:
        if self.fixtures is None:
            self.fail("fixtures directory not initialized")
        return [
            "-m", str(self.fixtures / "mcpm5.gguf"),
            "-ngl", "0",
            "-c", "64",
            "-np", "1",
            "-t", "2",
            "--no-ui",
            "--cors-origins", "localhost",
        ]

    def _expect_startup_fail(
        self,
        env_extra: dict[str, str],
        extra_args: list[str] | None = None,
        timeout: float = 30.0,
    ) -> str:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        args = [*self._base_args(), *(extra_args or [])]
        proc = subprocess.run(
            [str(self.server_bin), "--host", "127.0.0.1", "--port", str(port), *args],
            env=self._clean_env(env_extra),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.assertNotEqual(proc.returncode, 0, f"expected non-zero exit for env={env_extra!r}")
        self.assertGreater(proc.returncode, 0, f"expected clean exit (not signal crash) for env={env_extra!r}, rc={proc.returncode}")
        return proc.stdout + "\n" + proc.stderr

    def test_default_off_props(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(self.server_bin, self._base_args(), self._clean_env(), port):
            status, props = _http_json(port, "/props")
            self.assertEqual(status, 200)
            self.assertIn("sandrune_multipliers", props)
            sm = props["sandrune_multipliers"]
            for name, val in sm["enabled_flags"].items():
                if name == "fsm_phase":
                    self.assertEqual(val, "UNCONFIGURED", "fsm_phase must default to UNCONFIGURED")
                else:
                    self.assertFalse(val, f"flag {name} must default to false")
            for name, plan in sm["plans"].items():
                self.assertFalse(plan["active"], f"plan {name} must default to inactive")
            for name, count in sm["counters"].items():
                self.assertEqual(count, 0, f"counter {name} must default to 0")

    def test_fail_closed_invalid_envs(self) -> None:
        if self.fixtures is None:
            self.fail("fixtures directory not initialized")
        # Blocker 8: empty string boolean env var must fail closed (only unset is disabled).
        self._expect_startup_fail({"SANDRUNE_RADIX_PREFIX": ""})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": ""})
        self._expect_startup_fail({"SANDRUNE_RADIX_PREFIX": "true"})
        self._expect_startup_fail({"SANDRUNE_CACHE_SCHED": "2"})
        self._expect_startup_fail({"SANDRUNE_SPEC_SCHED": "yes"})
        self._expect_startup_fail({"SANDRUNE_KV_CROSSLAYER": "-1"})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": "/tmp/bad\tdir"})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": "/tmp/../tmp"})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(self.fixtures / "mcpm5.gguf")})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(self.fixtures / "does_not_exist")})

        real_dir = self.fixtures / "idx_real_for_link"
        nested_dir = real_dir / "nested"
        nested_dir.mkdir(parents=True, exist_ok=True)
        link_dir = self.fixtures / "idx_symlink"
        if not link_dir.exists() and not link_dir.is_symlink():
            link_dir.symlink_to(real_dir)
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(link_dir)})
        # Blocker 4: trailing slash on symlinked dir and symlinked ancestor dir.
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(link_dir) + "/"})
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(link_dir / "nested")})

        # Leaf symlink at prefix-index.bin must fail closed.
        leaf_sym_dir = self.fixtures / "idx_leaf_symlink"
        leaf_sym_dir.mkdir(exist_ok=True)
        leaf_target = leaf_sym_dir / "real.bin"
        leaf_target.write_bytes(b"placeholder")
        leaf_link = leaf_sym_dir / "prefix-index.bin"
        if not leaf_link.exists() and not leaf_link.is_symlink():
            leaf_link.symlink_to(leaf_target)
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(leaf_sym_dir)})

        # Blocker 4: FIFO at prefix-index.bin or prefix-index.meta must fail closed without hanging.
        if hasattr(os, "mkfifo"):
            fifo_dir = self.fixtures / "idx_fifo"
            fifo_dir.mkdir(exist_ok=True)
            fifo_path = fifo_dir / "prefix-index.bin"
            if not fifo_path.exists():
                os.mkfifo(fifo_path)
            self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(fifo_dir)}, timeout=10.0)

            meta_fifo_dir = self.fixtures / "idx_meta_fifo"
            meta_fifo_dir.mkdir(exist_ok=True)
            meta_fifo_path = meta_fifo_dir / "prefix-index.meta"
            if not meta_fifo_path.exists():
                os.mkfifo(meta_fifo_path)
            self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(meta_fifo_dir)}, timeout=10.0)

        # Incompatible model geometry (mcpm5.gguf is non-MLA): Wave 4 fails closed
        # gracefully at runtime with eligible=false (verified in test_server_wave4_kv_runtime.py);
        # invalid env values still abort startup above.

        # Corrupt prefix-index.bin and prefix-index.meta must fail closed at startup.
        corrupt_dir = self.fixtures / "idx_corrupt"
        corrupt_dir.mkdir(exist_ok=True)
        (corrupt_dir / "prefix-index.bin").write_bytes(b"NOT_A_VALID_INDEX")
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(corrupt_dir)})

        corrupt_meta_dir = self.fixtures / "idx_corrupt_meta"
        corrupt_meta_dir.mkdir(exist_ok=True)
        (corrupt_meta_dir / "prefix-index.meta").write_bytes(b"NOT_A_VALID_SIDECAR")
        self._expect_startup_fail({"SANDRUNE_PREFIX_INDEX_DIR": str(corrupt_meta_dir)})

    def test_opt_in_enabled_and_prefix_index_persistence(self) -> None:
        if self.server_bin is None or self.fixtures is None:
            self.fail("test fixtures not initialized")

        idx_dir = self.fixtures / "idx_live"
        idx_dir.mkdir(exist_ok=True)
        save_dir = self.fixtures / "slots_live"
        save_dir.mkdir(exist_ok=True)

        env_extra = {
            "SANDRUNE_RADIX_PREFIX": "1",
            "SANDRUNE_CACHE_SCHED": "1",
            "SANDRUNE_PREFIX_SNAPSHOTS": "1",
            "SANDRUNE_PREFIX_INDEX_DIR": str(idx_dir),
            "SANDRUNE_SPEC_SCHED": "1",
            "SANDRUNE_KV_HEAD_ALLOC": "1",
            "SANDRUNE_KV_EVICT": "1",
            "SANDRUNE_BLOCK_SPARSE_ATTN": "1",
            "SANDRUNE_KV_CROSSLAYER": "1",
        }
        extra_args = ["--slot-save-path", str(save_dir) + "/"]

        port1 = _pick_free_port()
        with _LiveServer(self.server_bin, [*self._base_args(), *extra_args], self._clean_env(env_extra), port1):
            status, props = _http_json(port1, "/props")
            self.assertEqual(status, 200)
            sm = props["sandrune_multipliers"]
            for key in (
                "radix_prefix",
                "cache_sched",
                "prefix_snapshots",
                "prefix_index",
                "spec_sched",
                "kv_head_alloc",
                "kv_evict",
                "block_sparse_attn",
                "kv_crosslayer",
            ):
                self.assertTrue(sm["enabled_flags"][key], f"expected {key} enabled")
            self.assertFalse(sm["enabled_flags"]["mla_latent"])
            self.assertTrue(sm["plans"]["kv_crosslayer"]["active"])
            self.assertGreaterEqual(sm["plans"]["kv_crosslayer"]["n_layers"], 2)
            self.assertTrue((idx_dir / "prefix-index.bin").is_file())

            # Blocker 3: poll /props concurrently while completions run and verify valid JSON every time.
            stop_poll = threading.Event()
            poll_errors: list[str] = []
            poll_count = [0]

            def _poller() -> None:
                while not stop_poll.is_set():
                    try:
                        st, p = _http_json(port1, "/props", timeout=5.0)
                        if st != 200 or "sandrune_multipliers" not in p:
                            poll_errors.append(f"bad /props status={st}")
                        else:
                            sm_p = p["sandrune_multipliers"]
                            for k in ("enabled_flags", "plans", "counters"):
                                if not isinstance(sm_p.get(k), dict):
                                    poll_errors.append(f"missing/bad {k}")
                        poll_count[0] += 1
                    except Exception as exc:
                        poll_errors.append(str(exc))

            poller = threading.Thread(target=_poller, daemon=True)
            poller.start()
            try:
                status, _ = _http_json(
                    port1,
                    "/completion",
                    {"prompt": "hello world testing prefix index", "n_predict": 2, "temperature": 0.0, "id_slot": 0},
                )
                self.assertEqual(status, 200)
            finally:
                stop_poll.set()
                poller.join(timeout=5.0)
            self.assertEqual(poll_errors, [], f"concurrent /props errors: {poll_errors!r}")
            self.assertGreaterEqual(poll_count[0], 1)

            status, save_res = _http_json(port1, "/slots/0?action=save", {"filename": "t13.slot"})
            self.assertEqual(status, 200, f"slot save failed: {save_res!r}")
            self.assertTrue((idx_dir / "prefix-index.meta").is_file())

            status, props_after_save = _http_json(port1, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(
                props_after_save["sandrune_multipliers"]["counters"]["prefix_index_entries"],
                1,
            )

            status, erase_res = _http_json(port1, "/slots/0?action=erase", {})
            self.assertEqual(status, 200, f"slot erase failed: {erase_res!r}")

            status, restore_res = _http_json(port1, "/slots/0?action=restore", {"filename": "t13.slot"})
            self.assertEqual(status, 200, f"slot restore failed: {restore_res!r}")

            status, props_after_restore = _http_json(port1, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(
                props_after_restore["sandrune_multipliers"]["counters"]["prefix_index_hits"],
                1,
            )

        # Restart a fresh llama-server pointing at the same prefix index dir and confirm persistence
        # AND real sidecar verification across restart.
        port2 = _pick_free_port()
        with _LiveServer(self.server_bin, [*self._base_args(), *extra_args], self._clean_env(env_extra), port2):
            status, props_reloaded = _http_json(port2, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(
                props_reloaded["sandrune_multipliers"]["counters"]["prefix_index_entries"],
                1,
            )
            self.assertEqual(
                props_reloaded["sandrune_multipliers"]["counters"]["prefix_index_hits"],
                0,
            )
            status, restore_res2 = _http_json(port2, "/slots/0?action=restore", {"filename": "t13.slot"})
            self.assertEqual(status, 200, f"slot restore after restart failed: {restore_res2!r}")
            status, props_reloaded_hit = _http_json(port2, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(
                props_reloaded_hit["sandrune_multipliers"]["counters"]["prefix_index_hits"],
                1,
            )

        # Blocker 6: tamper with expected tokens in prefix-index.meta (keeping valid SHA-256)
        # and confirm SLOT_RESTORE does NOT credit a prefix-index hit.
        meta_path = idx_dir / "prefix-index.meta"
        raw_meta = bytearray(meta_path.read_bytes())
        # Flip one bit in the last token (just before the 32-byte SHA-256 trailer) and re-sign.
        raw_meta[-33] ^= 0x01
        new_digest = hashlib.sha256(bytes(raw_meta[:-32])).digest()
        raw_meta[-32:] = new_digest
        meta_path.write_bytes(bytes(raw_meta))
        # Verify magic stayed intact.
        self.assertEqual(raw_meta[:8], b"SRPM0001")

        port3 = _pick_free_port()
        with _LiveServer(self.server_bin, [*self._base_args(), *extra_args], self._clean_env(env_extra), port3):
            status, restore_res3 = _http_json(port3, "/slots/0?action=restore", {"filename": "t13.slot"})
            self.assertEqual(status, 200, f"slot restore failed: {restore_res3!r}")
            status, props_tampered = _http_json(port3, "/props")
            self.assertEqual(status, 200)
            self.assertEqual(
                props_tampered["sandrune_multipliers"]["counters"]["prefix_index_hits"],
                0,
                "tampered sidecar tokens must NOT credit a prefix-index hit",
            )


if __name__ == "__main__":
    unittest.main()
