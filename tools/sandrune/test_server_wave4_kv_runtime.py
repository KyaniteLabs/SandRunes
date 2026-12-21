#!/usr/bin/env python3
"""Live llama-server E2E tests for Wave 4 Lane 4A KV runtime enforcement.

Verifies:
  * Default-off baseline: all new Wave 4 counters are 0 and plans disabled.
  * KV-05 (SANDRUNE_BLOCK_SPARSE_ATTN=1): live requests increment
    block_sparse_evals >= 1 and report selected/skipped page counts in /props.
  * KV-05 active prune (SANDRUNE_BLOCK_SPARSE_ATTN=1 +
    SANDRUNE_BLOCK_SPARSE_PRUNE=1): long prompt exceeding page budget compacts
    cold middle pages with block_sparse_pages_pruned >= 1.
  * KV-03 (SANDRUNE_KV_HEAD_ALLOC=1): live requests increment
    kv_head_alloc_updates >= 1 and report live per-head recommendations and
    byte savings in /props.
  * KV-07 (SANDRUNE_MLA_LATENT=1): non-MLA models fail closed cleanly with
    eligible=False without crashing, and live requests increment
    mla_latent_evals >= 1.
  * KV-13 (SANDRUNE_KV_CROSSLAYER=1): live requests increment
    kv_crosslayer_evals >= 1 and report active per-slot byte savings.
  * Fail-closed env validation for SANDRUNE_BLOCK_SPARSE_PRUNE.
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
    "SANDRUNE_BLOCK_SPARSE_PRUNE",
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


class TestServerWave4KvRuntime(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    model_path: Path | None = None
    tmpdir_path: Path | None = None

    @classmethod
    def _require_build_dir(cls) -> Path:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        required = _flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY") or _flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3")
        if not raw:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server Wave 4 KV runtime tests"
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

        cls.tmpdir_path = Path(tempfile.mkdtemp(prefix="srv_w4_")).resolve(strict=True)
        dump = subprocess.run(
            [str(fixture_bin), "--dump-server-fixtures", str(cls.tmpdir_path)],
            env=cls._clean_env(),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
            raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")
        cls.model_path = cls.tmpdir_path / "mcpm5.gguf"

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

    def test_default_off_counters_zero(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256), self._clean_env(), port):
            st, res = _http_json(
                port,
                "/completion",
                {"prompt": "alpha beta gamma delta epsilon", "n_predict": 4, "temperature": 0.0},
            )
            self.assertEqual(st, 200, res)
            st, props = _http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            for key in ("block_sparse_attn", "kv_head_alloc", "mla_latent", "kv_crosslayer"):
                self.assertFalse(sm["enabled_flags"][key], f"expected {key} disabled")
                self.assertFalse(sm["plans"][key]["active"], f"expected plan {key} inactive")
            counters = sm["counters"]
            for key in (
                "block_sparse_evals",
                "block_sparse_pages_selected",
                "block_sparse_pages_skipped",
                "block_sparse_pages_pruned",
                "kv_head_alloc_updates",
                "kv_head_alloc_est_saved_bytes",
                "mla_latent_evals",
                "mla_latent_est_saved_bytes",
                "kv_crosslayer_evals",
                "kv_crosslayer_est_saved_bytes",
            ):
                self.assertEqual(counters[key], 0, f"expected {key} == 0 when default off")

    def test_block_sparse_attn_eval_and_prune(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        env = self._clean_env({"SANDRUNE_BLOCK_SPARSE_ATTN": "1"})
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256), env, port):
            toks = _tokenize(port, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 18)
            prompt_toks = toks[:160]
            st, res = _http_json(
                port,
                "/completion",
                {"prompt": prompt_toks, "n_predict": 4, "temperature": 0.0},
            )
            self.assertEqual(st, 200, res)
            st, props = _http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            self.assertTrue(sm["enabled_flags"]["block_sparse_attn"])
            self.assertTrue(sm["plans"]["block_sparse_attn"]["active"])
            self.assertGreaterEqual(sm["counters"]["block_sparse_evals"], 1)
            self.assertGreaterEqual(sm["counters"]["block_sparse_pages_selected"], 1)
            self.assertGreaterEqual(sm["counters"]["block_sparse_pages_skipped"], 1)
            self.assertEqual(sm["counters"]["block_sparse_pages_pruned"], 0)
            self.assertGreater(sm["plans"]["block_sparse_attn"]["last_total_pages"], 0)
            self.assertGreater(sm["plans"]["block_sparse_attn"]["last_skipped_pages"], 0)

        # Opt-in active pruning must compact cold middle pages cleanly.
        port_p = _pick_free_port()
        env_p = self._clean_env({
            "SANDRUNE_BLOCK_SPARSE_ATTN": "1",
            "SANDRUNE_BLOCK_SPARSE_PRUNE": "1",
        })
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256), env_p, port_p):
            toks = _tokenize(port_p, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 18)
            prompt_toks = toks[:160]
            st, res = _http_json(
                port_p,
                "/completion",
                {"prompt": prompt_toks, "n_predict": 4, "temperature": 0.0},
            )
            self.assertEqual(st, 200, res)
            st, props = _http_json(port_p, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]
            self.assertTrue(sm["plans"]["block_sparse_attn"]["prune_enabled"])
            self.assertGreaterEqual(sm["counters"]["block_sparse_evals"], 1)
            self.assertGreaterEqual(sm["counters"]["block_sparse_pages_skipped"], 1)
            self.assertGreaterEqual(sm["counters"]["block_sparse_pages_pruned"], 1)

    def test_block_sparse_prune_requires_attn_flag(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        cmd = [str(self.server_bin), "--host", "127.0.0.1", "--port", str(port), *self._base_args(n_ctx=256)]
        proc = subprocess.run(
            cmd,
            env=self._clean_env({"SANDRUNE_BLOCK_SPARSE_PRUNE": "1"}),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        self.assertNotEqual(proc.returncode, 0, "expected startup failure when prune=1 without attn=1")

    def test_kv_head_alloc_live_updates(self) -> None:
        if self.server_bin is None:
            self.fail("server binary not initialized")
        port = _pick_free_port()
        env = self._clean_env({"SANDRUNE_KV_HEAD_ALLOC": "1"})
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256), env, port):
            toks = _tokenize(port, "the quick brown fox jumps over the lazy dog " * 6)
            st, res = _http_json(
                port,
                "/completion",
                {"prompt": toks[:32], "n_predict": 4, "temperature": 0.0},
            )
            self.assertEqual(st, 200, res)
            st, props = _http_json(port, "/props")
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
        port = _pick_free_port()
        env = self._clean_env({
            "SANDRUNE_MLA_LATENT": "1",
            "SANDRUNE_KV_CROSSLAYER": "1",
        })
        with _LiveServer(self.server_bin, self._base_args(n_ctx=256), env, port):
            toks = _tokenize(port, "one two three four five six seven eight " * 6)
            st, res = _http_json(
                port,
                "/completion",
                {"prompt": toks[:40], "n_predict": 4, "temperature": 0.0},
            )
            self.assertEqual(st, 200, res)
            st, props = _http_json(port, "/props")
            self.assertEqual(st, 200)
            sm = props["sandrune_multipliers"]

            # KV-07: mcpm5/standard non-MLA models must fail closed as eligible=False without crashing.
            mla_plan = sm["plans"]["mla_latent"]
            self.assertTrue(sm["enabled_flags"]["mla_latent"])
            self.assertTrue(mla_plan["active"])
            self.assertGreaterEqual(sm["counters"]["mla_latent_evals"], 1)
            self.assertGreater(mla_plan["active_seq_len"], 0)
            if not mla_plan["eligible"]:
                self.assertEqual(mla_plan["status"], "ineligible")
                self.assertEqual(sm["counters"]["mla_latent_est_saved_bytes"], 0)
                self.assertTrue(mla_plan["reason"])
            else:
                self.assertEqual(mla_plan["status"], "ok")
                self.assertGreater(sm["counters"]["mla_latent_est_saved_bytes"], 0)

            # KV-13: active per-slot YOCO/hybrid-SWA accounting.
            cl_plan = sm["plans"]["kv_crosslayer"]
            self.assertTrue(sm["enabled_flags"]["kv_crosslayer"])
            self.assertTrue(cl_plan["active"])
            self.assertEqual(cl_plan["status"], "ok")
            self.assertGreaterEqual(sm["counters"]["kv_crosslayer_evals"], 1)
            self.assertGreater(sm["counters"]["kv_crosslayer_est_saved_bytes"], 0)
            self.assertGreater(cl_plan["active_seq_len"], 0)
            self.assertGreater(cl_plan["active_saved_kv_bytes"], 0)
            self.assertGreater(cl_plan["active_standard_kv_bytes"], cl_plan["active_shared_kv_bytes"])


if __name__ == "__main__":
    unittest.main()
