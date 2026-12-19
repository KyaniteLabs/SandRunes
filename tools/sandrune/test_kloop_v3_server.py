#!/usr/bin/env python3
"""Live llama-server end-to-end regression tests for MiniCPM5 .kloop v3 auto routing.

Set SANDRUNE_TEST_BUILD_DIR to a build directory containing bin/llama-server and
bin/test-minicpm5-compounding-loop to execute all live server tests.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(
    port: int,
    path: str,
    payload: dict | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict | list]:
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return exc.code, parsed


class _LiveServer:
    def __init__(
        self,
        server_bin: Path,
        args: list[str],
        env: dict[str, str],
        port: int,
    ) -> None:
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
        deadline = time.monotonic() + 45.0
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


class TestKloopV3Server(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    fixture_bin: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    fixtures: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        raw_bdir = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        if not raw_bdir:
            return
        bdir = Path(raw_bdir).resolve()
        s_bin = bdir / "bin" / "llama-server"
        f_bin = bdir / "bin" / "test-minicpm5-compounding-loop"
        if not s_bin.is_file() or not f_bin.is_file():
            return
        cls.build_dir = bdir
        cls.server_bin = s_bin
        cls.fixture_bin = f_bin
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="kloop_v3_srv_")
        cls.fixtures = Path(cls.tmpdir.name)
        env = cls._base_env()
        proc = subprocess.run(
            [str(f_bin), "--dump-server-fixtures", str(cls.fixtures)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        if "Wrote server fixtures" not in proc.stdout:
            raise RuntimeError(f"unexpected fixture output: {proc.stdout}\n{proc.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    @classmethod
    def _base_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        for k in (
            "MINICPM5_LOOP_ADAPTER",
            "MINICPM5_LOOP_PASS_SPEC",
            "MINICPM5_LOOP_PLAN_IDX",
            "MINICPM5_LOOP_PASSES",
            "MINICPM5_LOOP_REPULSION_BETA",
            "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB",
        ):
            env.pop(k, None)
        if cls.build_dir is not None:
            bin_dir = str(cls.build_dir / "bin")
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev_ld}" if prev_ld else bin_dir
        if extra:
            env.update(extra)
        return env

    def _ngl_str(self) -> str:
        return os.environ.get("SANDRUNE_TEST_NGL", "0").strip() or "0"

    def _require_bins(self) -> tuple[Path, Path]:
        if self.server_bin is None or self.fixtures is None:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server .kloop v3 tests"
            # CI fail-closed guard: never let all 10 live tests silently skip on the runner.
            if os.environ.get("SANDRUNE_CI_REQUIRE_KLOOP_V3", "").strip().lower() in ("1", "true", "yes"):
                self.fail(msg)
            self.skipTest(msg)
        return self.server_bin, self.fixtures

    def _run_expect_startup_fail(self, args: list[str], env_extra: dict[str, str]) -> tuple[int, str]:
        s_bin, _ = self._require_bins()
        port = _pick_free_port()
        cmd = [str(s_bin), "--host", "127.0.0.1", "--port", str(port), *args]
        proc = subprocess.run(
            cmd,
            env=self._base_env(env_extra),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        return proc.returncode, proc.stdout + "\n" + proc.stderr

    def test_p0_1_and_p2_9_auto_startup_without_pooling_and_props_matches_slots(self) -> None:
        s_bin, fx = self._require_bins()
        for np_val in (1, 2):
            with self.subTest(n_parallel=np_val):
                port = _pick_free_port()
                env = self._base_env({
                    "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
                    "MINICPM5_LOOP_PASS_SPEC": "auto",
                })
                args = [
                    "-m", str(fx / "mcpm5.gguf"),
                    "-ngl", self._ngl_str(),
                    "-c", "64",
                    "-np", str(np_val),
                    "-t", "2",
                ]
                with _LiveServer(s_bin, args, env, port) as srv:
                    st_p, props = _http_json(port, "/props")
                    st_s, slots = _http_json(port, "/slots")
                    self.assertEqual(st_p, 200)
                    self.assertEqual(st_s, 200)
                    self.assertIsInstance(props, dict)
                    self.assertIsInstance(slots, list)
                    self.assertEqual(len(slots), 3 * np_val)
                    self.assertEqual(props["total_slots"], len(slots))
                    log = srv.read_log()
                    self.assertIn("auto pool warmup completed and cleared", log)

    def test_p1_2_alternating_tiers_greedy_completion(self) -> None:
        s_bin, fx = self._require_bins()
        # 1) Alternating medium (1-tok -> plan 1) and hard (4-tok -> plan 2)
        for bundle_name, label in (("v3_auto_hard.kloop", "medium_hard"), ("v3_auto_easy.kloop", "medium_easy")):
            with self.subTest(bundle=label):
                port = _pick_free_port()
                env = self._base_env({
                    "MINICPM5_LOOP_ADAPTER": str(fx / bundle_name),
                    "MINICPM5_LOOP_PASS_SPEC": "auto",
                })
                args = [
                    "-m", str(fx / "mcpm5.gguf"),
                    "-ngl", self._ngl_str(),
                    "-c", "64",
                    "-np", "1",
                    "-t", "2",
                ]
                with _LiveServer(s_bin, args, env, port) as srv:
                    short_outputs: list[list[int]] = []
                    long_outputs: list[list[int]] = []
                    for _ in range(3):
                        # U == 1 -> medium (plan 1)
                        st_m, res_m = _http_json(port, "/completion", {
                            "prompt": [5],
                            "n_predict": 6,
                            "temperature": 0.0,
                            "return_tokens": True,
                            "cache_prompt": False,
                        })
                        self.assertEqual(st_m, 200, f"medium failed: {res_m}\n{srv.read_log()}")
                        self.assertIsInstance(res_m, dict)
                        toks_m = res_m.get("tokens", [])
                        self.assertGreater(len(toks_m), 0)
                        short_outputs.append(toks_m)

                        # U == 4 -> hard (plan 2) or easy (plan 0)
                        st_l, res_l = _http_json(port, "/completion", {
                            "prompt": [1, 5, 7, 9],
                            "n_predict": 6,
                            "temperature": 0.0,
                            "return_tokens": True,
                            "cache_prompt": False,
                        })
                        self.assertEqual(st_l, 200, f"long failed: {res_l}\n{srv.read_log()}")
                        self.assertIsInstance(res_l, dict)
                        toks_l = res_l.get("tokens", [])
                        self.assertGreater(len(toks_l), 0)
                        long_outputs.append(toks_l)

                    # Greedy outputs must be deterministic across repeated alternating requests
                    self.assertEqual(short_outputs[0], short_outputs[1])
                    self.assertEqual(short_outputs[1], short_outputs[2])
                    self.assertEqual(long_outputs[0], long_outputs[1])
                    self.assertEqual(long_outputs[1], long_outputs[2])

    def test_p1_3_ngram_speculation_rejected_fail_closed(self) -> None:
        _, fx = self._require_bins()
        rc, out = self._run_expect_startup_fail(
            [
                "-m", str(fx / "mcpm5.gguf"),
                "-ngl", "0",
                "-c", "64",
                "-np", "1",
                "--spec-type", "ngram-simple",
            ],
            {
                "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
                "MINICPM5_LOOP_PASS_SPEC": "auto",
            },
        )
        self.assertNotEqual(rc, 0, f"ngram-simple must fail closed at startup:\n{out}")
        self.assertGreater(rc, 0, f"expected clean non-signal exit, got {rc}:\n{out}")
        self.assertIn("speculative", out.lower())

    def test_p1_4_missing_lora_rejected_at_startup_across_all_modes(self) -> None:
        _, fx = self._require_bins()
        missing_lora = str(fx / "does_not_exist.gguf")
        modes: list[tuple[str, dict[str, str]]] = [
            ("stock", {}),
            ("v2", {"MINICPM5_LOOP_ADAPTER": str(fx / "v2.kloop")}),
            ("v3_fixed", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_fixed.kloop"), "MINICPM5_LOOP_PASS_SPEC": "fixed"}),
            ("v3_tier0", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "tier=0"}),
            ("v3_auto", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"}),
        ]
        for name, env_extra in modes:
            with self.subTest(mode=name):
                rc, out = self._run_expect_startup_fail(
                    [
                        "-m", str(fx / "mcpm5.gguf"),
                        "-ngl", "0",
                        "-c", "64",
                        "-np", "1",
                        "--lora", missing_lora,
                    ],
                    env_extra,
                )
                self.assertNotEqual(rc, 0, f"{name}: missing LoRA must fail startup:\n{out}")
                self.assertGreater(rc, 0, f"{name}: expected clean exit (not crash/SIGSEGV), got {rc}:\n{out}")

    def test_p1_7_plan_idx_env_pins_single_plan_not_auto(self) -> None:
        s_bin, fx = self._require_bins()
        port = _pick_free_port()
        env = self._base_env({
            "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
            "MINICPM5_LOOP_PLAN_IDX": "0",
        })
        args = [
            "-m", str(fx / "mcpm5.gguf"),
            "-ngl", self._ngl_str(),
            "-c", "64",
            "-np", "1",
            "-t", "2",
        ]
        with _LiveServer(s_bin, args, env, port) as srv:
            st_p, props = _http_json(port, "/props")
            st_s, slots = _http_json(port, "/slots")
            self.assertEqual(st_p, 200)
            self.assertEqual(st_s, 200)
            self.assertIsInstance(slots, list)
            # Pinned single plan -> 1 slot (not 3 auto-pool slots!)
            self.assertEqual(len(slots), 1)
            self.assertEqual(props["total_slots"], 1)
            st_c, res_c = _http_json(port, "/completion", {
                "prompt": [5],
                "n_predict": 4,
                "temperature": 0.0,
            })
            self.assertEqual(st_c, 200, f"pinned plan completion failed: {res_c}")
            log = srv.read_log()
            self.assertNotIn("auto pool admitted", log)

    def test_p2_8_deferred_concurrent_tasks_never_reprobed(self) -> None:
        s_bin, fx = self._require_bins()
        port = _pick_free_port()
        env = self._base_env({
            "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto_hard.kloop"),
            "MINICPM5_LOOP_PASS_SPEC": "auto",
        })
        args = [
            "-m", str(fx / "mcpm5.gguf"),
            "-ngl", self._ngl_str(),
            "-c", "64",
            "-np", "1",
            "-t", "2",
        ]
        with _LiveServer(s_bin, args, env, port) as srv:
            def send_one(idx: int) -> tuple[int, dict | list]:
                return _http_json(port, "/completion", {
                    "prompt": [1, 5, 7, 9 + idx],
                    "n_predict": 12,
                    "temperature": 0.0,
                    "cache_prompt": False,
                }, timeout=60.0)

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(send_one, i) for i in range(4)]
                results = [f.result() for f in futs]

            for st, res in results:
                self.assertEqual(st, 200, f"concurrent completion failed: {res}")

            log = srv.read_log()
            probe_lines = re.findall(r"minicpm5 \.kloop v3 probe #(\d+):", log)
            self.assertEqual(len(probe_lines), 4, f"expected exactly 4 probes for 4 tasks, got {len(probe_lines)}:\n{log}")

    def test_p2_9_pool_budget_exceeded_fails_closed(self) -> None:
        _, fx = self._require_bins()
        rc, out = self._run_expect_startup_fail(
            [
                "-m", str(fx / "mcpm5.gguf"),
                "-ngl", "0",
                "-c", "64",
                "-np", "1",
            ],
            {
                "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
                "MINICPM5_LOOP_PASS_SPEC": "auto",
                "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB": "1",
            },
        )
        self.assertNotEqual(rc, 0, f"tiny budget must fail closed:\n{out}")
        self.assertGreater(rc, 0, f"expected clean exit, got {rc}:\n{out}")
        self.assertIn("budget", out.lower())

    def test_pass3_p1_quantized_v_cache_with_fa_on_in_auto_mode(self) -> None:
        s_bin, fx = self._require_bins()
        port = _pick_free_port()
        env = self._base_env({
            "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto_h32.kloop"),
            "MINICPM5_LOOP_PASS_SPEC": "auto",
        })
        args = [
            "-m", str(fx / "mcpm5_h32.gguf"),
            "-ngl", self._ngl_str(),
            "-c", "64",
            "-np", "1",
            "-t", "2",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
        ]
        with _LiveServer(s_bin, args, env, port) as srv:
            st_p, props = _http_json(port, "/props")
            self.assertEqual(st_p, 200)
            self.assertEqual(props["total_slots"], 3)
            st_c, res_c = _http_json(port, "/completion", {
                "prompt": [1, 5, 7, 9],
                "n_predict": 4,
                "temperature": 0.0,
                "cache_prompt": False,
            })
            self.assertEqual(st_c, 200, f"auto + -fa on -ctv q8_0 failed: {res_c}\n{srv.read_log()}")

    def test_pass3_p2_budget_env_strict_unsigned_and_overflow_rejection(self) -> None:
        _, fx = self._require_bins()
        bad_budgets = ["-1", "0", "abc", "   ", "12abc", "+10", "17592186044416", "999999999999999999999999"]
        for raw in bad_budgets:
            with self.subTest(budget=raw):
                rc, out = self._run_expect_startup_fail(
                    [
                        "-m", str(fx / "mcpm5.gguf"),
                        "-ngl", "0",
                        "-c", "64",
                        "-np", "1",
                    ],
                    {
                        "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
                        "MINICPM5_LOOP_PASS_SPEC": "auto",
                        "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB": raw,
                    },
                )
                self.assertNotEqual(rc, 0, f"budget={raw!r} must fail closed:\n{out}")
                self.assertGreater(rc, 0, f"budget={raw!r}: expected clean exit, got {rc}:\n{out}")
                self.assertIn("SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB", out)

    def test_pass3_p2_fit_on_pool_aware_in_auto_mode(self) -> None:
        s_bin, fx = self._require_bins()
        port = _pick_free_port()
        env = self._base_env({
            "MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"),
            "MINICPM5_LOOP_PASS_SPEC": "auto",
        })
        args = [
            "-m", str(fx / "mcpm5.gguf"),
            "-ngl", self._ngl_str(),
            "--fit", "on",
            "-c", "64",
            "-np", "1",
            "-t", "2",
        ]
        with _LiveServer(s_bin, args, env, port) as srv:
            st_p, props = _http_json(port, "/props")
            self.assertEqual(st_p, 200)
            self.assertEqual(props["total_slots"], 3)
            st_c, res_c = _http_json(port, "/completion", {
                "prompt": [1, 5, 7, 9],
                "n_predict": 4,
                "temperature": 0.0,
                "cache_prompt": False,
            })
            self.assertEqual(st_c, 200, f"auto + --fit on completion failed: {res_c}\n{srv.read_log()}")
            log = srv.read_log()
            self.assertNotIn("failed to create llama_context", log)
            self.assertNotIn("failed to fit params", log.lower())
            self.assertNotIn("requires an explicit plan", log)


if __name__ == "__main__":
    unittest.main()
