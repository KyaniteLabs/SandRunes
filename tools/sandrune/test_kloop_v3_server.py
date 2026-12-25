#!/usr/bin/env python3
"""Live llama-server end-to-end regression tests for MiniCPM5 .kloop v3 auto routing."""

from __future__ import annotations

import concurrent.futures
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import test_server_wave1_runtime as _srv  # noqa: E402
from tests import _test_support as _ts  # noqa: E402

KLOOP_ENV_KEYS = (
    "MINICPM5_LOOP_ADAPTER", "MINICPM5_LOOP_PASS_SPEC", "MINICPM5_LOOP_PLAN_IDX",
    "MINICPM5_LOOP_PASSES", "MINICPM5_LOOP_REPULSION_BETA", "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB",
)


class TestKloopV3Server(unittest.TestCase):
    build_dir: Path | None = None
    server_bin: Path | None = None
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    fixtures: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        if not raw:
            return
        bdir = Path(raw).resolve()
        s_bin, f_bin = bdir / "bin" / "llama-server", bdir / "bin" / "test-minicpm5-compounding-loop"
        if not s_bin.is_file() or not f_bin.is_file():
            return
        cls.build_dir, cls.server_bin = bdir, s_bin
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="kloop_v3_srv_")
        cls.fixtures = Path(cls.tmpdir.name)
        _srv.dump_server_fixtures(bdir, cls.fixtures, cls._base_env())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    @classmethod
    def _base_env(cls, extra: dict[str, str] | None = None) -> dict[str, str]:
        return _srv.clean_server_env(cls.build_dir, KLOOP_ENV_KEYS, extra)

    def _ngl_str(self) -> str:
        return os.environ.get("SANDRUNE_TEST_NGL", "0").strip() or "0"

    def _require_bins(self) -> tuple[Path, Path]:
        if self.server_bin is None or self.fixtures is None:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server .kloop v3 tests"
            if _ts.flag_enabled("SANDRUNE_CI_REQUIRE_KLOOP_V3"):
                self.fail(msg)
            self.skipTest(msg)
        return self.server_bin, self.fixtures

    def _run_expect_startup_fail(self, args: list[str], env_extra: dict[str, str]) -> tuple[int, str]:
        s_bin, _ = self._require_bins()
        cmd = [str(s_bin), "--host", "127.0.0.1", "--port", str(_ts.pick_free_port()), *args]
        proc = subprocess.run(cmd, env=self._base_env(env_extra), capture_output=True, text=True, timeout=30.0)
        return proc.returncode, proc.stdout + "\n" + proc.stderr

    def test_p0_1_and_p2_9_auto_startup_without_pooling_and_props_matches_slots(self) -> None:
        s_bin, fx = self._require_bins()
        for np_val in (1, 2):
            with self.subTest(n_parallel=np_val):
                port = _ts.pick_free_port()
                env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"})
                args = ["-m", str(fx / "mcpm5.gguf"), "-ngl", self._ngl_str(), "-c", "64", "-np", str(np_val), "-t", "2"]
                with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
                    st_p, props = _srv.http_json(port, "/props", timeout=30.0)
                    st_s, slots, _ = _ts.http_json(port, "/slots", timeout=30.0)
                    self.assertEqual((st_p, st_s), (200, 200))
                    self.assertIsInstance(props, dict)
                    self.assertIsInstance(slots, list)
                    self.assertEqual(len(slots), 3 * np_val)
                    self.assertEqual(props["total_slots"], len(slots))
                    self.assertIn("auto pool warmup completed and cleared", srv.read_log())

    def test_p1_2_alternating_tiers_greedy_completion(self) -> None:
        s_bin, fx = self._require_bins()
        for bundle_name, label in (("v3_auto_hard.kloop", "medium_hard"), ("v3_auto_easy.kloop", "medium_easy")):
            with self.subTest(bundle=label):
                port = _ts.pick_free_port()
                env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / bundle_name), "MINICPM5_LOOP_PASS_SPEC": "auto"})
                args = ["-m", str(fx / "mcpm5.gguf"), "-ngl", self._ngl_str(), "-c", "64", "-np", "1", "-t", "2"]
                with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
                    short_out, long_out = [], []
                    for _ in range(3):
                        for dst, prompt, tag in ((short_out, [5], "medium"), (long_out, [1, 5, 7, 9], "long")):
                            st, res = _srv.http_json(port, "/completion", {"prompt": prompt, "n_predict": 6, "temperature": 0.0, "return_tokens": True, "cache_prompt": False}, timeout=30.0)
                            self.assertEqual(st, 200, f"{tag} failed: {res}\n{srv.read_log()}")
                            toks = res.get("tokens", [])
                            self.assertGreater(len(toks), 0)
                            dst.append(toks)
                    self.assertEqual(short_out[0], short_out[1])
                    self.assertEqual(short_out[1], short_out[2])
                    self.assertEqual(long_out[0], long_out[1])
                    self.assertEqual(long_out[1], long_out[2])

    def test_p1_3_ngram_speculation_rejected_fail_closed(self) -> None:
        _, fx = self._require_bins()
        rc, out = self._run_expect_startup_fail(
            ["-m", str(fx / "mcpm5.gguf"), "-ngl", "0", "-c", "64", "-np", "1", "--spec-type", "ngram-simple"],
            {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"},
        )
        self.assertGreater(rc, 0, f"ngram-simple must fail closed cleanly, got {rc}:\n{out}")
        self.assertIn("speculative", out.lower())

    def test_p1_4_missing_lora_rejected_at_startup_across_all_modes(self) -> None:
        _, fx = self._require_bins()
        missing = str(fx / "does_not_exist.gguf")
        modes = (
            ("stock", {}),
            ("v2", {"MINICPM5_LOOP_ADAPTER": str(fx / "v2.kloop")}),
            ("v3_fixed", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_fixed.kloop"), "MINICPM5_LOOP_PASS_SPEC": "fixed"}),
            ("v3_tier0", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "tier=0"}),
            ("v3_auto", {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"}),
        )
        for name, env_extra in modes:
            with self.subTest(mode=name):
                rc, out = self._run_expect_startup_fail(
                    ["-m", str(fx / "mcpm5.gguf"), "-ngl", "0", "-c", "64", "-np", "1", "--lora", missing], env_extra,
                )
                self.assertGreater(rc, 0, f"{name}: missing LoRA must fail cleanly, got {rc}:\n{out}")

    def test_p1_7_plan_idx_env_pins_single_plan_not_auto(self) -> None:
        s_bin, fx = self._require_bins()
        port = _ts.pick_free_port()
        env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PLAN_IDX": "0"})
        args = ["-m", str(fx / "mcpm5.gguf"), "-ngl", self._ngl_str(), "-c", "64", "-np", "1", "-t", "2"]
        with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
            st_p, props = _srv.http_json(port, "/props", timeout=30.0)
            st_s, slots, _ = _ts.http_json(port, "/slots", timeout=30.0)
            self.assertEqual((st_p, st_s), (200, 200))
            self.assertEqual((len(slots), props["total_slots"]), (1, 1))
            st_c, res_c = _srv.http_json(port, "/completion", {"prompt": [5], "n_predict": 4, "temperature": 0.0}, timeout=30.0)
            self.assertEqual(st_c, 200, f"pinned plan completion failed: {res_c}")
            self.assertNotIn("auto pool admitted", srv.read_log())

    def test_p2_8_deferred_concurrent_tasks_never_reprobed(self) -> None:
        s_bin, fx = self._require_bins()
        port = _ts.pick_free_port()
        env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto_hard.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"})
        args = ["-m", str(fx / "mcpm5.gguf"), "-ngl", self._ngl_str(), "-c", "64", "-np", "1", "-t", "2"]
        with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_srv.http_json, port, "/completion", {"prompt": [1, 5, 7, 9 + i], "n_predict": 12, "temperature": 0.0, "cache_prompt": False}, 60.0) for i in range(4)]
                results = [f.result() for f in futs]
            for st, res in results:
                self.assertEqual(st, 200, f"concurrent completion failed: {res}")
            log = srv.read_log()
            self.assertEqual(len(re.findall(r"minicpm5 \.kloop v3 probe #(\d+):", log)), 4)

    def test_p2_9_pool_budget_exceeded_fails_closed(self) -> None:
        _, fx = self._require_bins()
        rc, out = self._run_expect_startup_fail(
            ["-m", str(fx / "mcpm5.gguf"), "-ngl", "0", "-c", "64", "-np", "1"],
            {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto", "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB": "1"},
        )
        self.assertGreater(rc, 0, f"tiny budget must fail cleanly, got {rc}:\n{out}")
        self.assertIn("budget", out.lower())

    def test_pass3_p1_quantized_v_cache_with_fa_on_in_auto_mode(self) -> None:
        s_bin, fx = self._require_bins()
        port = _ts.pick_free_port()
        env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto_h32.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"})
        args = ["-m", str(fx / "mcpm5_h32.gguf"), "-ngl", self._ngl_str(), "-c", "64", "-np", "1", "-t", "2", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
        with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
            st_p, props = _srv.http_json(port, "/props", timeout=30.0)
            self.assertEqual((st_p, props["total_slots"]), (200, 3))
            st_c, res_c = _srv.http_json(port, "/completion", {"prompt": [1, 5, 7, 9], "n_predict": 4, "temperature": 0.0, "cache_prompt": False}, timeout=30.0)
            self.assertEqual(st_c, 200, f"auto + -fa on -ctv q8_0 failed: {res_c}\n{srv.read_log()}")

    def test_pass3_p2_budget_env_strict_unsigned_and_overflow_rejection(self) -> None:
        _, fx = self._require_bins()
        for raw in ("-1", "0", "abc", "   ", "12abc", "+10", "17592186044416", "999999999999999999999999"):
            with self.subTest(budget=raw):
                rc, out = self._run_expect_startup_fail(
                    ["-m", str(fx / "mcpm5.gguf"), "-ngl", "0", "-c", "64", "-np", "1"],
                    {"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto", "SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB": raw},
                )
                self.assertGreater(rc, 0, f"budget={raw!r}: expected clean exit, got {rc}:\n{out}")
                self.assertIn("SANDRUNE_KLOOP_AUTO_POOL_BUDGET_MB", out)

    def test_pass3_p2_fit_on_pool_aware_in_auto_mode(self) -> None:
        s_bin, fx = self._require_bins()
        port = _ts.pick_free_port()
        env = self._base_env({"MINICPM5_LOOP_ADAPTER": str(fx / "v3_auto.kloop"), "MINICPM5_LOOP_PASS_SPEC": "auto"})
        args = ["-m", str(fx / "mcpm5.gguf"), "-ngl", self._ngl_str(), "--fit", "on", "-c", "64", "-np", "1", "-t", "2"]
        with _srv.LiveServer(s_bin, args, env, port, timeout=45.0) as srv:
            st_p, props = _srv.http_json(port, "/props", timeout=30.0)
            self.assertEqual((st_p, props["total_slots"]), (200, 3))
            st_c, res_c = _srv.http_json(port, "/completion", {"prompt": [1, 5, 7, 9], "n_predict": 4, "temperature": 0.0, "cache_prompt": False}, timeout=30.0)
            self.assertEqual(st_c, 200, f"auto + --fit on completion failed: {res_c}\n{srv.read_log()}")
            log = srv.read_log()
            for bad in ("failed to create llama_context", "failed to fit params", "requires an explicit plan"):
                self.assertNotIn(bad, log.lower() if "fit" in bad else log)


if __name__ == "__main__":
    unittest.main()
