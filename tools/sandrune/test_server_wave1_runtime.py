#!/usr/bin/env python3
"""Live llama-server E2E tests for Wave 1 Lane 1A runtime enforcement.

Verifies:
  * Default-off baseline: all new counters (snapshot_restored_tokens,
    prefix_index_restored_tokens, spec_sched_tokens_clamped) are 0.
  * SV-06 (SANDRUNE_PREFIX_INDEX_DIR): warm prefix in server #1 -> restart
    cold server #2 pointing at the same dir -> first request gets
    cache_n >= 32 and prefix_index_restored_tokens >= 32.
  * KV-08 (SANDRUNE_PREFIX_SNAPSHOTS=1): -np 1 --cache-ram 0, warm prompt A ->
    overwrite slot 0 with unrelated prompt B -> send prompt A' sharing A's
    prefix -> slot 0 restores in-RAM snapshot with cache_n >= 32 and
    snapshot_restored_tokens >= 32.
  * SV-02 (SANDRUNE_CACHE_SCHED=1): -np 2 --slot-prompt-similarity 0.0,
    warm slot 0 with prefix X and slot 1 with prefix Y -> send requests
    without id_slot sharing X and Y -> routed to matching slot with cache_n > 0
    and cache_sched_hits >= 2.
  * SV-05 (SANDRUNE_SPEC_SCHED=1): speculative drafting active reports
    spec_sched_batches >= 1 and enforces per-step draft cap without crashing.
  * Fail-closed env validation for SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ENV_KEYS = (
    "SANDRUNE_RADIX_PREFIX",
    "SANDRUNE_CACHE_SCHED",
    "SANDRUNE_PREFIX_SNAPSHOTS",
    "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB",
    "SANDRUNE_PREFIX_INDEX_DIR",
    "SANDRUNE_SPEC_SCHED",
    "SANDRUNE_KV_HEAD_ALLOC",
    "SANDRUNE_KV_EVICT",
    "SANDRUNE_BLOCK_SPARSE_ATTN",
    "SANDRUNE_MLA_LATENT",
    "SANDRUNE_KV_CROSSLAYER",
    "SANDRUNE_PRO_KV",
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
    timeout: float = 60.0,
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


def _tokenize(port: int, text: str) -> list[int]:
    status, data = _http_json(port, "/tokenize", {"content": text, "add_special": True})
    if status != 200 or not isinstance(data.get("tokens"), list) or len(data["tokens"]) == 0:
        raise RuntimeError(f"tokenize failed: status={status} data={data!r}")
    return [int(t) for t in data["tokens"]]


def _make_distinct_prefixes(port: int, prefix_len: int = 40) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    toks_a = _tokenize(port, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 12)
    toks_b = _tokenize(port, "one two three four five six seven eight nine ten eleven twelve " * 12)
    if len(toks_a) < prefix_len + 12 or len(toks_b) < prefix_len + 12:
        raise RuntimeError(f"not enough tokens: a={len(toks_a)} b={len(toks_b)}")
    # Ensure distinct leading tokens so unrelated prompts have LCP == 0.
    offset_b = 0
    while offset_b + prefix_len + 12 <= len(toks_b) and toks_b[offset_b] == toks_a[0]:
        offset_b += 1
    prefix_a = toks_a[:prefix_len]
    suffix_a1 = toks_a[prefix_len:prefix_len + 4]
    suffix_a2 = toks_a[prefix_len + 4:prefix_len + 8]
    if suffix_a1 == suffix_a2:
        suffix_a2 = list(reversed(suffix_a1))

    prefix_b = toks_b[offset_b:offset_b + prefix_len]
    suffix_b1 = toks_b[offset_b + prefix_len:offset_b + prefix_len + 4]
    return prefix_a, suffix_a1, suffix_a2, prefix_b, suffix_b1


class TestServerWave1Runtime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    fixtures: Path | None = None
    model_path: Path | None = None
    tmpdir_path: Path | None = None

    @classmethod
    def _require_build_dir(cls) -> Path:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        required = _flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY") or _flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3")
        if not raw:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server Wave 1 runtime tests"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        bdir = Path(raw).resolve()
        s_bin = bdir / "bin" / "llama-server"
        if not s_bin.is_file():
            msg = f"{bdir} is missing bin/llama-server"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        return bdir

    @classmethod
    def setUpClass(cls) -> None:
        bdir = cls._require_build_dir()
        cls.build_dir = bdir
        cls.server_bin = bdir / "bin" / "llama-server"

        override_model = os.environ.get("SANDRUNE_TEST_MODEL", "").strip()
        cls.tmpdir_path = Path(tempfile.mkdtemp(prefix="srv_w1_")).resolve(strict=True)
        cls.fixtures = cls.tmpdir_path

        if override_model:
            mp = Path(override_model).resolve()
            if not mp.is_file():
                raise RuntimeError(f"SANDRUNE_TEST_MODEL does not exist: {mp}")
            cls.model_path = mp
            return

        fixture_bin = bdir / "bin" / "test-minicpm5-compounding-loop"
        if not fixture_bin.is_file():
            raise unittest.SkipTest(f"{bdir} is missing bin/test-minicpm5-compounding-loop")

        dump = subprocess.run(
            [str(fixture_bin), "--dump-server-fixtures", str(cls.fixtures)],
            env=cls._clean_env(),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
            raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")
        cls.model_path = cls.fixtures / "mcpm5.gguf"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir_path is not None and cls.tmpdir_path.exists():
            shutil.rmtree(cls.tmpdir_path, ignore_errors=True)
            cls.tmpdir_path = None

    @classmethod
    def _clean_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        for key in ENV_KEYS:
            env.pop(key, None)
        if cls.build_dir is not None:
            bin_dir = str(cls.build_dir / "bin")
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev_ld}" if prev_ld else bin_dir
        if extra:
            env.update(extra)
        return env

    def _base_args(self, n_ctx: int = 256, n_parallel: int = 1, extra: list[str] | None = None) -> list[str]:
        if self.model_path is None:
            self.fail("model path not initialized")
        return [
            "-m", str(self.model_path),
            "-ngl", "0",
            "-c", str(n_ctx),
            "-np", str(n_parallel),
            "-t", "2",
            "--no-ui",
            "--cors-origins", "localhost",
            *(extra or []),
        ]

    def _expect_startup_fail(self, env_extra: dict[str, str], timeout: float = 30.0) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        proc = subprocess.run(
            [str(self.server_bin), "--host", "127.0.0.1", "--port", str(port), *self._base_args()],
            env=self._clean_env(env_extra),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.assertGreater(proc.returncode, 0, f"expected clean non-zero exit for {env_extra!r}, rc={proc.returncode}")

    def test_default_off_new_counters_zero(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256, n_parallel=1), self._clean_env(), port):
            status, props = _http_json(port, "/props")
            self.assertEqual(status, 200)
            counters = props["sandrune_multipliers"]["counters"]
            self.assertEqual(counters["snapshot_restored_tokens"], 0)
            self.assertEqual(counters["prefix_index_restored_tokens"], 0)
            self.assertEqual(counters["spec_sched_tokens_clamped"], 0)
            for name, val in counters.items():
                self.assertEqual(val, 0, f"counter {name} must default to 0")

    def test_sv06_prefix_index_autosave_and_restart_restore(self) -> None:
        if self.server_bin is None or self.fixtures is None:
            self.fail("fixtures not initialized")
        idx_dir = self.fixtures / "sv06_auto_idx"
        idx_dir.mkdir(exist_ok=True)
        env_extra = {"SANDRUNE_PREFIX_INDEX_DIR": str(idx_dir)}
        args = self._base_args(n_ctx=256, n_parallel=1, extra=["--cache-ram", "0"])

        port1 = _pick_free_port()
        with _LiveServer(self.server_bin, args, self._clean_env(env_extra), port1):
            prefix_a, suffix_a1, suffix_a2, _, _ = _make_distinct_prefixes(port1, prefix_len=40)
            status, res1 = _http_json(
                port1,
                "/completion",
                {
                    "prompt": prefix_a + suffix_a1,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"server1 warm failed: {res1!r}")
            status, props1 = _http_json(port1, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(
                int(props1["sandrune_multipliers"]["counters"]["prefix_index_entries"]),
                1,
                f"expected SV-06 auto-save entry in server1: {props1['sandrune_multipliers']!r}",
            )
            kvbins = list(idx_dir.glob("*.kvbin"))
            self.assertGreaterEqual(len(kvbins), 1, "expected at least one .kvbin file")

        # Fresh server process pointing at the same SANDRUNE_PREFIX_INDEX_DIR.
        port2 = _pick_free_port()
        with _LiveServer(self.server_bin, args, self._clean_env(env_extra), port2):
            status, props2_before = _http_json(port2, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(int(props2_before["sandrune_multipliers"]["counters"]["prefix_index_entries"]), 1)
            self.assertEqual(int(props2_before["sandrune_multipliers"]["counters"]["prefix_index_restored_tokens"]), 0)

            status, res2 = _http_json(
                port2,
                "/completion",
                {
                    "prompt": prefix_a + suffix_a2,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"server2 restore failed: {res2!r}")
            cache_n = int(res2.get("timings", {}).get("cache_n", 0))
            self.assertGreaterEqual(cache_n, 32, f"expected SV-06 cache_n >= 32, got {cache_n}: {res2!r}")

            status, props2_after = _http_json(port2, "/props")
            self.assertEqual(status, 200)
            restored = int(props2_after["sandrune_multipliers"]["counters"]["prefix_index_restored_tokens"])
            self.assertGreaterEqual(restored, 32, f"expected prefix_index_restored_tokens >= 32, got {restored}")

    def test_kv08_snapshot_capture_overwrite_and_restore(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        env_extra = {"SANDRUNE_PREFIX_SNAPSHOTS": "1"}
        args = self._base_args(n_ctx=256, n_parallel=1, extra=["--cache-ram", "0"])

        port = _pick_free_port()
        with _LiveServer(self.server_bin, args, self._clean_env(env_extra), port):
            prefix_a, suffix_a1, suffix_a2, prefix_b, suffix_b1 = _make_distinct_prefixes(port, prefix_len=40)

            # Warm prompt A (snapshot captured on completion).
            status, res_a1 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix_a + suffix_a1,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"prompt A failed: {res_a1!r}")

            status, props_a = _http_json(port, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(int(props_a["sandrune_multipliers"]["counters"]["snapshot_count"]), 1)

            # Overwrite slot 0 with unrelated prompt B.
            status, res_b = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix_b + suffix_b1,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"prompt B failed: {res_b!r}")

            # Send prompt A' sharing A's prefix -> must restore from KV-08 RAM snapshot.
            status, res_a2 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix_a + suffix_a2,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"prompt A' failed: {res_a2!r}")
            cache_n = int(res_a2.get("timings", {}).get("cache_n", 0))
            self.assertGreaterEqual(cache_n, 32, f"expected KV-08 cache_n >= 32, got {cache_n}: {res_a2!r}")

            status, props_after = _http_json(port, "/props")
            self.assertEqual(status, 200)
            restored = int(props_after["sandrune_multipliers"]["counters"]["snapshot_restored_tokens"])
            self.assertGreaterEqual(restored, 32, f"expected snapshot_restored_tokens >= 32, got {restored}")

    def test_kv08_invalid_max_mib_fails_closed(self) -> None:
        self._expect_startup_fail({"SANDRUNE_PREFIX_SNAPSHOTS": "1", "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB": ""})
        self._expect_startup_fail({"SANDRUNE_PREFIX_SNAPSHOTS": "1", "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB": "0"})
        self._expect_startup_fail({"SANDRUNE_PREFIX_SNAPSHOTS": "1", "SANDRUNE_PREFIX_SNAPSHOT_MAX_MIB": "abc"})

    def test_sv02_cache_sched_multi_slot_routing(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        env_extra = {"SANDRUNE_CACHE_SCHED": "1"}
        args = self._base_args(
            n_ctx=512,
            n_parallel=2,
            extra=["--slot-prompt-similarity", "0.0", "--cache-ram", "0"],
        )

        port = _pick_free_port()
        with _LiveServer(self.server_bin, args, self._clean_env(env_extra), port):
            prefix_x, suffix_x1, _, prefix_y, suffix_y1 = _make_distinct_prefixes(port, prefix_len=40)
            suffix_x2 = list(reversed(suffix_x1))
            suffix_y2 = list(reversed(suffix_y1))

            # Warm slot 0 with prefix X and slot 1 with prefix Y.
            status, r0 = _http_json(
                port,
                "/completion",
                {"prompt": prefix_x + suffix_x1, "n_predict": 2, "temperature": 0.0, "id_slot": 0, "cache_prompt": True},
            )
            self.assertEqual(status, 200, f"warm slot 0 failed: {r0!r}")
            status, r1 = _http_json(
                port,
                "/completion",
                {"prompt": prefix_y + suffix_y1, "n_predict": 2, "temperature": 0.0, "id_slot": 1, "cache_prompt": True},
            )
            self.assertEqual(status, 200, f"warm slot 1 failed: {r1!r}")

            # Send requests WITHOUT id_slot and verify each routes to its matching slot with cache_n > 0.
            status, rx = _http_json(
                port,
                "/completion",
                {"prompt": prefix_x + suffix_x2, "n_predict": 2, "temperature": 0.0, "cache_prompt": True},
            )
            self.assertEqual(status, 200, f"route X failed: {rx!r}")
            self.assertEqual(rx.get("id_slot"), 0, f"expected prefix X routed to slot 0, got {rx.get('id_slot')}")
            self.assertGreater(int(rx.get("timings", {}).get("cache_n", 0)), 0)

            status, ry = _http_json(
                port,
                "/completion",
                {"prompt": prefix_y + suffix_y2, "n_predict": 2, "temperature": 0.0, "cache_prompt": True},
            )
            self.assertEqual(status, 200, f"route Y failed: {ry!r}")
            self.assertEqual(ry.get("id_slot"), 1, f"expected prefix Y routed to slot 1, got {ry.get('id_slot')}")
            self.assertGreater(int(ry.get("timings", {}).get("cache_n", 0)), 0)

            status, props = _http_json(port, "/props")
            self.assertEqual(status, 200)
            self.assertGreaterEqual(int(props["sandrune_multipliers"]["counters"]["cache_sched_hits"]), 2)

    def test_sv05_spec_sched_batches_and_clamp(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        env_extra = {"SANDRUNE_SPEC_SCHED": "1"}
        args = self._base_args(
            n_ctx=256,
            n_parallel=1,
            extra=["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "4", "--spec-ngram-simple-min-hits", "1"],
        )

        port = _pick_free_port()
        with _LiveServer(self.server_bin, args, self._clean_env(env_extra), port):
            prompt_tokens = _tokenize(port, "a b c d a b c d a b c d a b c d a b c d ")
            status, res = _http_json(
                port,
                "/completion",
                {"prompt": prompt_tokens, "n_predict": 10, "temperature": 0.0, "ignore_eos": True},
            )
            self.assertEqual(status, 200, f"SV-05 completion failed: {res!r}")

            status, props = _http_json(port, "/props")
            self.assertEqual(status, 200)
            counters = props["sandrune_multipliers"]["counters"]
            self.assertGreaterEqual(
                int(counters["spec_sched_batches"]),
                1,
                f"expected spec_sched_batches >= 1, got {counters!r}",
            )
            self.assertGreaterEqual(
                int(counters["spec_sched_tokens_clamped"]),
                1,
                f"expected spec_sched_tokens_clamped >= 1, got {counters!r}",
            )


if __name__ == "__main__":
    unittest.main()
