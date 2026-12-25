#!/usr/bin/env python3
"""Unit tests for SandRunes standardized fleet benchmark runner and renderer."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_matrix as bm  # noqa: E402


SAMPLE_LLAMA_BENCH_JSON = """
[vulkan] Found 1 Vulkan devices: [AMD Custom GPU 0405]
[
  {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 215.42, "stddev_ts": 1.15},
  {"n_prompt": 0, "n_gen": 64, "n_depth": 0, "avg_ts": 28.91, "stddev_ts": 0.24}
]
"""


class TestBenchMatrix(unittest.TestCase):
    def test_parse_llama_bench_json_with_bracketed_prefix_logs(self) -> None:
        m = bm.parse_llama_bench_json(SAMPLE_LLAMA_BENCH_JSON)
        self.assertEqual(m["pp512"]["avg_ts"], 215.42)
        self.assertEqual(m["pp512"]["stddev_ts"], 1.15)
        self.assertEqual(m["tg64"]["avg_ts"], 28.91)
        self.assertEqual(m["tg64"]["stddev_ts"], 0.24)

    def test_parse_llama_bench_json_rejects_corrupt_empty_or_missing_keys(self) -> None:
        for bad in (
            "",
            "no json here",
            "[]",
            '[{"foo": 1}]',
            '[{"n_prompt": 0, "n_gen": 0, "avg_ts": 10.0}]',
            '[{"n_prompt": 512, "n_gen": 0, "avg_ts": -1.0}]',
        ):
            with self.assertRaises(ValueError, msg=f"should reject: {bad!r}"):
                bm.parse_llama_bench_json(bad)

    def test_build_bench_command_platform_load_mode_and_validation(self) -> None:
        cmd_linux = bm.build_bench_command(
            bench_bin="/usr/bin/llama-bench",
            model_path="/models/Qwen4-35B-A3B.gguf",
            device="Vulkan0",
            pp=512,
            tg=64,
            reps=3,
            depth=4096,
            kv_type="iq4_nl",
            load_mode="auto",
            platform_name="linux",
        )
        self.assertIn("-lm", cmd_linux)
        self.assertEqual(cmd_linux[cmd_linux.index("-lm") + 1], "dio")
        self.assertIn("-dev", cmd_linux)
        self.assertIn("-ctk", cmd_linux)
        self.assertIn("iq4_nl", cmd_linux)

        cmd_mac = bm.build_bench_command(
            bench_bin="/usr/bin/llama-bench",
            model_path="/models/Qwen4-35B-A3B.gguf",
            device="MTL0",
            pp=512,
            tg=64,
            reps=3,
            load_mode="auto",
            platform_name="darwin",
        )
        self.assertNotIn("-lm", cmd_mac)

        cmd_win = bm.build_bench_command(
            bench_bin="llama-bench.exe",
            model_path="C:\\models\\Qwen4.gguf",
            device="Vulkan0",
            pp=512,
            tg=64,
            reps=3,
            load_mode="auto",
            platform_name="win32",
        )
        self.assertNotIn("-lm", cmd_win)

        with self.assertRaises(ValueError):
            bm.build_bench_command(bench_bin="b", model_path="m", device=None, pp=0, tg=64, reps=3)
        with self.assertRaises(ValueError):
            bm.build_bench_command(bench_bin="b", model_path="m", device=None, pp=512, tg=64, reps=3, depth=-1)

    def test_apply_lib_dir_cross_platform(self) -> None:
        e_lin = bm.apply_lib_dir({"LD_LIBRARY_PATH": "/old"}, "/new", platform_name="linux")
        self.assertEqual(e_lin["LD_LIBRARY_PATH"], "/new:/old")
        e_mac = bm.apply_lib_dir({"DYLD_LIBRARY_PATH": "/old"}, "/new", platform_name="darwin")
        self.assertEqual(e_mac["DYLD_LIBRARY_PATH"], "/new:/old")
        e_win = bm.apply_lib_dir({"PATH": "C:\\old"}, "C:\\new", platform_name="win32")
        self.assertEqual(e_win["PATH"], "C:\\new;C:\\old")

    def test_build_sampling_smoke_command_uses_single_turn_and_official_flags(self) -> None:
        cmd, spec = bm.build_sampling_smoke_command(
            cli_bin="/usr/bin/llama-cli",
            model_path="/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf",
            device="Vulkan0",
            prompt="Hello",
            n_predict=64,
            ctx=4096,
            kv_type="iq4_nl",
            mode="thinking",
        )
        self.assertIsNotNone(spec)
        self.assertIn("--single-turn", cmd)
        self.assertIn("--min-p", cmd)
        self.assertEqual(cmd[cmd.index("--min-p") + 1], "0")
        self.assertIn("--presence-penalty", cmd)
        self.assertEqual(cmd[cmd.index("--presence-penalty") + 1], "0")
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning") + 1], "on")

    def test_run_bench_entry_with_smoke_and_failure_modes(self) -> None:
        ok_bench = subprocess.CompletedProcess(args=[], returncode=0, stdout=SAMPLE_LLAMA_BENCH_JSON, stderr="")
        ok_cli = subprocess.CompletedProcess(args=[], returncode=0, stdout="def is_prime(n): return n > 1", stderr="")

        with mock.patch("subprocess.run", side_effect=[ok_bench, ok_cli]) as m_run:
            entry = bm.run_bench_entry(
                bench_bin="/bin/llama-bench",
                cli_bin="/bin/llama-cli",
                model_path="/models/Qwen4-35B-A3B-IQ2_XXS.gguf",
                device="Vulkan0",
                pp=512,
                tg=64,
                reps=3,
            )
        self.assertEqual(m_run.call_count, 2)
        self.assertTrue(entry["smoke"]["ran"])
        self.assertTrue(entry["smoke"]["ok"])
        self.assertIn("is_prime", entry["smoke"]["output_preview"])

        # Missing binary wrapped cleanly
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("nope")):
            with self.assertRaises(RuntimeError) as ctx:
                bm.run_bench_entry(
                    bench_bin="/missing/llama-bench",
                    model_path="/models/a.gguf",
                    device="auto",
                    pp=512,
                    tg=64,
                    reps=3,
                )
        self.assertIn("not found", str(ctx.exception))

        # Timeout wrapped cleanly
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["b"], timeout=5)):
            with self.assertRaises(RuntimeError) as ctx:
                bm.run_bench_entry(
                    bench_bin="/bin/llama-bench",
                    model_path="/models/a.gguf",
                    device="auto",
                    pp=512,
                    tg=64,
                    reps=3,
                    timeout_s=5,
                )
        self.assertIn("timed out", str(ctx.exception))

        # Missing expected pp/tg key rejected
        partial_bench = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout='[{"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0, "stddev_ts": 1.0}]',
            stderr="",
        )
        with mock.patch("subprocess.run", return_value=partial_bench):
            with self.assertRaises(RuntimeError) as ctx:
                bm.run_bench_entry(
                    bench_bin="/bin/llama-bench",
                    model_path="/models/a.gguf",
                    device="auto",
                    pp=512,
                    tg=64,
                    reps=3,
                )
        self.assertIn("missing expected keys", str(ctx.exception))

        # Empty smoke output fails cleanly
        empty_cli = subprocess.CompletedProcess(args=[], returncode=0, stdout="   ", stderr="")
        with mock.patch("subprocess.run", side_effect=[ok_bench, empty_cli]):
            with self.assertRaises(RuntimeError) as ctx:
                bm.run_bench_entry(
                    bench_bin="/bin/llama-bench",
                    cli_bin="/bin/llama-cli",
                    model_path="/models/a.gguf",
                    device="auto",
                    pp=512,
                    tg=64,
                    reps=3,
                )
        self.assertIn("smoke failed", str(ctx.exception))

    def test_cli_run_render_validation_and_escaping(self) -> None:
        ok_bench = subprocess.CompletedProcess(args=[], returncode=0, stdout=SAMPLE_LLAMA_BENCH_JSON, stderr="")
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "rec.json"
            with mock.patch("subprocess.run", return_value=ok_bench):
                rc = bm.main([
                    "run",
                    "--bench-bin", "/bin/llama-bench",
                    "--machine-id", "deck",
                    "--machine-label", "Steam | Deck",
                    "--out-json", str(out_json),
                    "/models/MiniCPM5-15B-IQ4_XS.gguf",
                ])
            self.assertEqual(rc, 0)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], bm.SCHEMA_VERSION)
            self.assertEqual(saved["results"][0]["smoke"]["ran"], False)

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_r = bm.main(["render", "--include-sampling", str(out_json)])
            self.assertEqual(rc_r, 0)
            md = buf.getvalue()
            self.assertIn("Steam \\| Deck", md)
            self.assertIn("Prompt (`pp512`)", md)
            self.assertIn("Generation (`tg64`)", md)
            self.assertIn("skipped", md)
            self.assertTrue(md.isascii())

            # sampling-table subcommand works
            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                self.assertEqual(bm.main(["sampling-table"]), 0)
            self.assertIn("Qwen4", buf2.getvalue())

        # Reject invalid CLI dimensions cleanly
        for bad_argv in (
            ["run", "--bench-bin", "b", "--machine-id", "m", "--depths", "", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--depths", "-1", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--pp", "0", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--reps", "0", "m.gguf"],
        ):
            with self.assertRaises(SystemExit) as se:
                bm.main(bad_argv)
            self.assertNotEqual(se.exception.code, 0)

        # Reject bad schema or NaN in render
        with self.assertRaises(ValueError):
            bm.render_receipts_markdown([{"schema": "bad.v0", "results": [{}]}])
        with self.assertRaises(ValueError):
            bm.render_receipts_markdown([{
                "schema": bm.SCHEMA_VERSION,
                "results": [{
                    "model_file": "a.gguf", "pp": 512, "tg": 64,
                    "metrics": {"pp512": {"avg_ts": float("nan"), "stddev_ts": 0.0}},
                }],
            }])


if __name__ == "__main__":
    unittest.main()
