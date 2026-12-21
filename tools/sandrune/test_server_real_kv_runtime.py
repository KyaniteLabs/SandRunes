#!/usr/bin/env python3
"""Live llama-server E2E tests for real KV-01 radix prefix sharing and KV-04 eviction.

Verifies:
  * Default-off baseline (-np 2): cold slot 1 does NOT copy KV from slot 0,
    radix_kv_copied_tokens == 0, kv_evict_blocks_evicted == 0.
  * SANDRUNE_RADIX_PREFIX=1 (-np 2, non-unified KV): request 2 on cold slot 1
    copies the shared prefix (>= 16 tokens) from slot 0 via llama_memory_seq_cp
    with radix_kv_copied_tokens >= lcp and timings.cache_n >= lcp.
  * SANDRUNE_RADIX_PREFIX=1 (-np 2, --kv-unified): same-stream seq_cp shares
    KV prefix cells directly with radix_kv_copied_tokens >= lcp and cache_n >= lcp.
  * SANDRUNE_KV_EVICT=1 (--context-shift -c 64 -np 1): generating past n_ctx
    triggers sink + recent-window block eviction with kv_evict_blocks_evicted >= 1.
"""

from __future__ import annotations

import json
import os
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


def _make_shared_prefix_tokens(port: int, min_prefix_len: int = 24) -> tuple[list[int], list[int], list[int]]:
    base_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    status, data = _http_json(port, "/tokenize", {"content": base_text * 10, "add_special": True})
    if status != 200 or not isinstance(data.get("tokens"), list) or len(data["tokens"]) < min_prefix_len + 8:
        raise RuntimeError(f"failed to tokenize shared prefix: status={status} data={data!r}")
    toks = [int(t) for t in data["tokens"]]
    prefix = toks[:min_prefix_len]
    tail = toks[min_prefix_len:]
    suffix1 = tail[:4]
    suffix2 = tail[4:8]
    if suffix1 == suffix2:
        suffix2 = list(reversed(suffix1))
    return prefix, suffix1, suffix2


class TestServerRealKvRuntime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    model_path: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def _require_build_dir(cls) -> Path:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        required = _flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY") or _flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3")
        if not raw:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server real KV runtime tests"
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
        if override_model:
            mp = Path(override_model).resolve()
            if not mp.is_file():
                raise RuntimeError(f"SANDRUNE_TEST_MODEL does not exist: {mp}")
            cls.model_path = mp
            return

        fixture_bin = bdir / "bin" / "test-minicpm5-compounding-loop"
        if not fixture_bin.is_file():
            raise unittest.SkipTest(f"{bdir} is missing bin/test-minicpm5-compounding-loop")

        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_realkv_")
        fixtures = Path(cls.tmpdir.name)
        dump = subprocess.run(
            [str(fixture_bin), "--dump-server-fixtures", str(fixtures)],
            env=cls._clean_env(),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
            raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")
        cls.model_path = fixtures / "mcpm5.gguf"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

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

    def _base_args(self, n_ctx: int = 256, n_parallel: int = 2, extra: list[str] | None = None) -> list[str]:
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

    def _run_radix_case(self, extra_args: list[str] | None = None) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(
            self.server_bin,
            self._base_args(n_ctx=256, n_parallel=2, extra=extra_args),
            self._clean_env({"SANDRUNE_RADIX_PREFIX": "1"}),
            port,
        ):
            status, props0 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertTrue(sm0["enabled_flags"]["radix_prefix"])
            self.assertEqual(sm0["counters"]["radix_kv_copied_tokens"], 0)

            prefix, suffix1, suffix2 = _make_shared_prefix_tokens(port, min_prefix_len=24)
            lcp = len(prefix)

            status, res1 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix + suffix1,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"req1 failed: {res1!r}")

            status, res2 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix + suffix2,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 1,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"req2 failed: {res2!r}")

            cache_n = int(res2.get("timings", {}).get("cache_n", 0))
            self.assertGreaterEqual(cache_n, lcp, f"expected cold slot 1 cache_n >= {lcp}, got {cache_n}: {res2!r}")

            status, props1 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            copied = int(props1["sandrune_multipliers"]["counters"]["radix_kv_copied_tokens"])
            self.assertGreaterEqual(
                copied,
                lcp,
                f"expected radix_kv_copied_tokens >= {lcp}, got {copied}",
            )

    def test_radix_default_off_no_cross_slot_copy(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(
            self.server_bin,
            self._base_args(n_ctx=256, n_parallel=2),
            self._clean_env(),
            port,
        ):
            status, props0 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertFalse(sm0["enabled_flags"]["radix_prefix"])
            self.assertFalse(sm0["enabled_flags"]["kv_evict"])
            self.assertEqual(sm0["counters"]["radix_kv_copied_tokens"], 0)
            self.assertEqual(sm0["counters"]["kv_evict_blocks_evicted"], 0)

            prefix, suffix1, suffix2 = _make_shared_prefix_tokens(port, min_prefix_len=24)
            status, res1 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix + suffix1,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 0,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"req1 failed: {res1!r}")

            status, res2 = _http_json(
                port,
                "/completion",
                {
                    "prompt": prefix + suffix2,
                    "n_predict": 2,
                    "temperature": 0.0,
                    "id_slot": 1,
                    "cache_prompt": True,
                },
            )
            self.assertEqual(status, 200, f"req2 failed: {res2!r}")
            cache_n = int(res2.get("timings", {}).get("cache_n", 0))
            self.assertEqual(cache_n, 0, f"default-off must not cross-slot share KV, got cache_n={cache_n}")

            status, props1 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            self.assertEqual(props1["sandrune_multipliers"]["counters"]["radix_kv_copied_tokens"], 0)

    def test_radix_cross_slot_kv_copy_non_unified(self) -> None:
        self._run_radix_case()

    def test_radix_cross_slot_kv_copy_unified(self) -> None:
        self._run_radix_case(extra_args=["--kv-unified"])

    def test_kv_evict_sink_recent_on_context_shift(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(
            self.server_bin,
            self._base_args(n_ctx=256, n_parallel=1, extra=["--context-shift"]),
            self._clean_env({"SANDRUNE_KV_EVICT": "1"}),
            port,
        ):
            status, props0 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            sm0 = props0["sandrune_multipliers"]
            self.assertTrue(sm0["enabled_flags"]["kv_evict"])
            self.assertEqual(sm0["counters"]["kv_evict_blocks_evicted"], 0)

            base_tokens, _, _ = _make_shared_prefix_tokens(port, min_prefix_len=64)
            prompt_tokens = (base_tokens * 4)[:240]
            status, res = _http_json(
                port,
                "/completion",
                {
                    "prompt": prompt_tokens,
                    "n_predict": 32,
                    "ignore_eos": True,
                    "temperature": 0.0,
                    "id_slot": 0,
                },
            )
            self.assertEqual(status, 200, f"kv_evict completion failed: {res!r}")

            status, props1 = _http_json(port, "/props")
            self.assertEqual(status, 200)
            evicted = int(props1["sandrune_multipliers"]["counters"]["kv_evict_blocks_evicted"])
            self.assertGreaterEqual(
                evicted,
                1,
                f"expected kv_evict_blocks_evicted >= 1 after context shift overflow, got {evicted}",
            )


if __name__ == "__main__":
    unittest.main()
