#!/usr/bin/env python3
"""Live llama-server E2E tests for Wave 1 Lane 1A runtime enforcement."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
from tests import _test_support as _ts  # noqa: E402

ENV_KEYS = (
    "SANDRUNE_RADIX_PREFIX", "SANDRUNE_CACHE_SCHED", "SANDRUNE_PREFIX_SNAPSHOTS",
    "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB", "SANDRUNE_PREFIX_INDEX_DIR", "SANDRUNE_SPEC_SCHED",
    "SANDRUNE_KV_HEAD_ALLOC", "SANDRUNE_KV_EVICT", "SANDRUNE_BLOCK_SPARSE_ATTN",
    "SANDRUNE_BLOCK_SPARSE_PRUNE", "SANDRUNE_MLA_LATENT", "SANDRUNE_KV_CROSSLAYER",
    "SANDRUNE_PRO_KV",
)


def http_json(port: int, path: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, dict]:
    method = "POST" if payload is not None else "GET"
    status, body, _ = _ts.http_json(port, path, method=method, body=payload, timeout=timeout)
    return status, body if isinstance(body, dict) else {"raw": body}


def tokenize(port: int, text: str) -> list[int]:
    status, data = http_json(port, "/tokenize", {"content": text, "add_special": True})
    if status != 200 or not isinstance(data.get("tokens"), list) or not data["tokens"]:
        raise RuntimeError(f"tokenize failed: status={status} data={data!r}")
    return [int(t) for t in data["tokens"]]


def require_build_dir(label: str, *, require_fixture: bool = False) -> Path:
    raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
    required = _ts.flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY") or _ts.flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3")
    if not raw:
        msg = f"Set SANDRUNE_TEST_BUILD_DIR to run {label}"
        raise RuntimeError(msg) if required else unittest.SkipTest(msg)
    bdir = Path(raw).resolve()
    needed = ("llama-server", "test-minicpm5-compounding-loop") if require_fixture else ("llama-server",)
    if not all((bdir / "bin" / n).is_file() for n in needed):
        msg = f"{bdir} is missing bin/{', bin/'.join(needed)}"
        raise RuntimeError(msg) if required else unittest.SkipTest(msg)
    return bdir


def clean_server_env(
    build_dir: Path | None,
    strip_keys: tuple[str, ...] = ENV_KEYS,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    for key in strip_keys:
        env.pop(key, None)
    if build_dir is not None:
        bin_dir = str(build_dir / "bin")
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    if extra:
        env.update(extra)
    return env


def dump_server_fixtures(build_dir: Path, fixtures: Path, env: dict[str, str]) -> Path:
    fixture_bin = build_dir / "bin" / "test-minicpm5-compounding-loop"
    if not fixture_bin.is_file():
        raise unittest.SkipTest(f"{build_dir} is missing bin/test-minicpm5-compounding-loop")
    dump = subprocess.run(
        [str(fixture_bin), "--dump-server-fixtures", str(fixtures)],
        env=env, capture_output=True, text=True, timeout=120.0,
    )
    if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
        raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")
    return fixtures / "mcpm5.gguf"


class LiveServer:
    def __init__(self, server_bin: Path, args: list[str], env: dict[str, str], port: int, timeout: float = 60.0) -> None:
        self.server_bin, self.args, self.env, self.port, self.timeout = server_bin, args, env, port, timeout
        self.proc: subprocess.Popen[str] | None = None
        self.log_file = tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", suffix=".log", delete=False)
        self.log_path = Path(self.log_file.name)

    def __enter__(self) -> LiveServer:
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(self.port), *self.args]
        self.proc = subprocess.Popen(cmd, env=self.env, stdout=self.log_file, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={self.proc.returncode}):\n{self.read_log()}")
            try:
                status, data = http_json(self.port, "/health", timeout=2.0)
                if status == 200 and isinstance(data, dict) and data.get("status") == "ok":
                    return self
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"llama-server did not become healthy in time:\n{self.read_log()}")

    def read_log(self) -> str:
        self.log_file.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def __exit__(self, *_: object) -> None:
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


def make_distinct_prefixes(port: int, prefix_len: int = 40) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    toks_a = tokenize(port, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 12)
    toks_b = tokenize(port, "one two three four five six seven eight nine ten eleven twelve " * 12)
    if len(toks_a) < prefix_len + 12 or len(toks_b) < prefix_len + 12:
        raise RuntimeError(f"not enough tokens: a={len(toks_a)} b={len(toks_b)}")
    off = 0
    while off + prefix_len + 12 <= len(toks_b) and toks_b[off] == toks_a[0]:
        off += 1
    suf_a1, suf_a2 = toks_a[prefix_len:prefix_len + 4], toks_a[prefix_len + 4:prefix_len + 8]
    if suf_a1 == suf_a2:
        suf_a2 = list(reversed(suf_a1))
    return toks_a[:prefix_len], suf_a1, suf_a2, toks_b[off:off + prefix_len], toks_b[off + prefix_len:off + prefix_len + 4]


class TestServerWave1Runtime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    fixtures: Path | None = None
    model_path: Path | None = None
    tmpdir_path: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = require_build_dir("live llama-server Wave 1 runtime tests")
        cls.server_bin = cls.build_dir / "bin" / "llama-server"
        cls.tmpdir_path = Path(tempfile.mkdtemp(prefix="srv_w1_")).resolve(strict=True)
        cls.fixtures = cls.tmpdir_path
        override = os.environ.get("SANDRUNE_TEST_MODEL", "").strip()
        if override:
            mp = Path(override).resolve()
            if not mp.is_file():
                raise RuntimeError(f"SANDRUNE_TEST_MODEL does not exist: {mp}")
            cls.model_path = mp
        else:
            cls.model_path = dump_server_fixtures(cls.build_dir, cls.fixtures, cls._clean_env())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir_path is not None and cls.tmpdir_path.exists():
            shutil.rmtree(cls.tmpdir_path, ignore_errors=True)
            cls.tmpdir_path = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        return clean_server_env(cls.build_dir, ENV_KEYS, extra)

    def _base_args(self, n_ctx: int = 256, n_parallel: int = 1, extra: list[str] | None = None) -> list[str]:
        if self.model_path is None:
            self.fail("model path not initialized")
        return ["-m", str(self.model_path), "-ngl", "0", "-c", str(n_ctx), "-np", str(n_parallel),
                "-t", "2", "--no-ui", "--cors-origins", "localhost", *(extra or [])]

    def _expect_startup_fail(self, env_extra: dict[str, str], timeout: float = 30.0) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(_ts.pick_free_port()), *self._base_args()]
        proc = subprocess.run(cmd, env=self._clean_env(env_extra), capture_output=True, text=True, timeout=timeout)
        self.assertGreater(proc.returncode, 0, f"expected clean non-zero exit for {env_extra!r}, rc={proc.returncode}")

    def test_default_off_new_counters_zero(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with LiveServer(self.server_bin, self._base_args(), self._clean_env(), port):
            status, props = http_json(port, "/props")
            self.assertEqual(status, 200)
            counters = props["sandrune_multipliers"]["counters"]
            for key in ("snapshot_restored_tokens", "prefix_index_restored_tokens", "spec_sched_tokens_clamped"):
                self.assertEqual(counters[key], 0)
            for name, val in counters.items():
                self.assertEqual(val, 0, f"counter {name} must default to 0")

    def test_sv06_prefix_index_autosave_and_restart_restore(self) -> None:
        if self.server_bin is None or self.fixtures is None:
            self.fail("fixtures not initialized")
        idx_dir = self.fixtures / "sv06_auto_idx"
        idx_dir.mkdir(exist_ok=True)
        env = self._clean_env({"SANDRUNE_PREFIX_INDEX_DIR": str(idx_dir)})
        args = self._base_args(extra=["--cache-ram", "0"])

        port1 = _ts.pick_free_port()
        with LiveServer(self.server_bin, args, env, port1):
            prefix_a, suf_a1, suf_a2, _, _ = make_distinct_prefixes(port1, 40)
            st, r1 = http_json(port1, "/completion", {"prompt": prefix_a + suf_a1, "n_predict": 2, "temperature": 0.0, "id_slot": 0, "cache_prompt": True})
            self.assertEqual(st, 200, f"server1 warm failed: {r1!r}")
            st, p1 = http_json(port1, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(p1["sandrune_multipliers"]["counters"]["prefix_index_entries"]), 1)
            self.assertGreaterEqual(len(list(idx_dir.glob("*.kvbin"))), 1)

        port2 = _ts.pick_free_port()
        with LiveServer(self.server_bin, args, env, port2):
            st, p2_pre = http_json(port2, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(p2_pre["sandrune_multipliers"]["counters"]["prefix_index_entries"]), 1)
            self.assertEqual(int(p2_pre["sandrune_multipliers"]["counters"]["prefix_index_restored_tokens"]), 0)
            st, r2 = http_json(port2, "/completion", {"prompt": prefix_a + suf_a2, "n_predict": 2, "temperature": 0.0, "id_slot": 0, "cache_prompt": True})
            self.assertEqual(st, 200, f"server2 restore failed: {r2!r}")
            self.assertGreaterEqual(int(r2.get("timings", {}).get("cache_n", 0)), 32)
            st, p2_post = http_json(port2, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(p2_post["sandrune_multipliers"]["counters"]["prefix_index_restored_tokens"]), 32)

    def test_kv08_snapshot_capture_overwrite_and_restore(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _ts.pick_free_port()
        with LiveServer(self.server_bin, self._base_args(extra=["--cache-ram", "0"]), self._clean_env({"SANDRUNE_PREFIX_SNAPSHOTS": "1"}), port):
            prefix_a, suf_a1, suf_a2, prefix_b, suf_b1 = make_distinct_prefixes(port, 40)
            for label, prompt in (("prompt A", prefix_a + suf_a1), ("prompt B", prefix_b + suf_b1)):
                st, res = http_json(port, "/completion", {"prompt": prompt, "n_predict": 2, "temperature": 0.0, "id_slot": 0, "cache_prompt": True})
                self.assertEqual(st, 200, f"{label} failed: {res!r}")
                if label == "prompt A":
                    st, pa = http_json(port, "/props")
                    self.assertEqual(st, 200)
                    self.assertGreaterEqual(int(pa["sandrune_multipliers"]["counters"]["snapshot_count"]), 1)
            st, res_a2 = http_json(port, "/completion", {"prompt": prefix_a + suf_a2, "n_predict": 2, "temperature": 0.0, "id_slot": 0, "cache_prompt": True})
            self.assertEqual(st, 200, f"prompt A' failed: {res_a2!r}")
            self.assertGreaterEqual(int(res_a2.get("timings", {}).get("cache_n", 0)), 32)
            st, p_after = http_json(port, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(p_after["sandrune_multipliers"]["counters"]["snapshot_restored_tokens"]), 32)

    def test_kv08_invalid_max_mib_fails_closed(self) -> None:
        for bad in ("", "0", "abc"):
            with self.subTest(max_mib=bad):
                self._expect_startup_fail({"SANDRUNE_PREFIX_SNAPSHOTS": "1", "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB": bad})

    def test_sv02_cache_sched_multi_slot_routing(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        args = self._base_args(n_ctx=512, n_parallel=2, extra=["--slot-prompt-similarity", "0.0", "--cache-ram", "0"])
        port = _ts.pick_free_port()
        with LiveServer(self.server_bin, args, self._clean_env({"SANDRUNE_CACHE_SCHED": "1"}), port):
            px, sx1, _, py, sy1 = make_distinct_prefixes(port, 40)
            for slot, prompt in ((0, px + sx1), (1, py + sy1)):
                st, r = http_json(port, "/completion", {"prompt": prompt, "n_predict": 2, "temperature": 0.0, "id_slot": slot, "cache_prompt": True})
                self.assertEqual(st, 200, f"warm slot {slot} failed: {r!r}")
            for slot, prompt in ((0, px + list(reversed(sx1))), (1, py + list(reversed(sy1)))):
                st, r = http_json(port, "/completion", {"prompt": prompt, "n_predict": 2, "temperature": 0.0, "cache_prompt": True})
                self.assertEqual(st, 200, f"route slot {slot} failed: {r!r}")
                self.assertEqual(r.get("id_slot"), slot)
                self.assertGreater(int(r.get("timings", {}).get("cache_n", 0)), 0)
            st, props = http_json(port, "/props")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(int(props["sandrune_multipliers"]["counters"]["cache_sched_hits"]), 2)

    def test_sv05_spec_sched_batches_and_clamp(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        args = self._base_args(extra=["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "4", "--spec-ngram-simple-min-hits", "1"])
        port = _ts.pick_free_port()
        with LiveServer(self.server_bin, args, self._clean_env({"SANDRUNE_SPEC_SCHED": "1"}), port):
            toks = tokenize(port, "a b c d " * 5)
            st, res = http_json(port, "/completion", {"prompt": toks, "n_predict": 10, "temperature": 0.0, "ignore_eos": True})
            self.assertEqual(st, 200, f"SV-05 completion failed: {res!r}")
            st, props = http_json(port, "/props")
            self.assertEqual(st, 200)
            counters = props["sandrune_multipliers"]["counters"]
            self.assertGreaterEqual(int(counters["spec_sched_batches"]), 1)
            self.assertGreaterEqual(int(counters["spec_sched_tokens_clamped"]), 1)


if __name__ == "__main__":
    unittest.main()
