#!/usr/bin/env python3
"""Unit tests for SandRunes standardized fleet benchmark runner and renderer."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from . import _test_support as _ts  # noqa: F401
except ImportError:
    import _test_support as _ts  # noqa: F401
import bench_matrix as bm  # noqa: E402

SAMPLE_LLAMA_BENCH_JSON = """
[vulkan] Found 1 Vulkan devices: [AMD Custom GPU 0405]
[
  {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 215.42, "stddev_ts": 1.15},
  {"n_prompt": 0, "n_gen": 64, "n_depth": 0, "avg_ts": 28.91, "stddev_ts": 0.24}
]
"""


class TestBenchMatrix(unittest.TestCase):
    def test_parse_command_env_and_smoke(self) -> None:
        m = bm.parse_llama_bench_json(SAMPLE_LLAMA_BENCH_JSON)
        self.assertEqual((m["pp512"]["avg_ts"], m["pp512"]["stddev_ts"], m["tg64"]["avg_ts"], m["tg64"]["stddev_ts"]), (215.42, 1.15, 28.91, 0.24))
        for bad in ("", "no json here", "[]", '[{"foo": 1}]', '[{"n_prompt": 0, "n_gen": 0, "avg_ts": 10.0}]', '[{"n_prompt": 512, "n_gen": 0, "avg_ts": -1.0}]'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bm.parse_llama_bench_json(bad)

        cmd_l = bm.build_bench_command(bench_bin="/usr/bin/llama-bench", model_path="/models/Qwen4-35B-A3B.gguf", device="Vulkan0", pp=512, tg=64, reps=3, depth=4096, kv_type="iq4_nl", load_mode="auto", platform_name="linux")
        self.assertTrue("-lm" in cmd_l and cmd_l[cmd_l.index("-lm") + 1] == "dio" and "-dev" in cmd_l and "-ctk" in cmd_l and "iq4_nl" in cmd_l)
        for plat, bbin, mpath, dev in (("darwin", "/usr/bin/llama-bench", "/models/Qwen4-35B-A3B.gguf", "MTL0"), ("win32", "llama-bench.exe", "C:\\models\\Qwen4.gguf", "Vulkan0")):
            self.assertNotIn("-lm", bm.build_bench_command(bench_bin=bbin, model_path=mpath, device=dev, pp=512, tg=64, reps=3, load_mode="auto", platform_name=plat))
        for kw in (dict(pp=0, depth=0), dict(pp=512, depth=-1)):
            with self.assertRaises(ValueError):
                bm.build_bench_command(bench_bin="b", model_path="m", device=None, tg=64, reps=3, **kw)

        for plat, key, old, new, exp in (
            ("linux", "LD_LIBRARY_PATH", "/old", "/new", "/new:/old"),
            ("darwin", "DYLD_LIBRARY_PATH", "/old", "/new", "/new:/old"),
            ("win32", "PATH", "C:\\old", "C:\\new", "C:\\new;C:\\old"),
        ):
            self.assertEqual(bm.apply_lib_dir({key: old}, new, platform_name=plat)[key], exp)

        cmd_s, spec = bm.build_sampling_smoke_command(cli_bin="/usr/bin/llama-cli", model_path="/models/Qwen4-35B-A3B-12GB-IQ2XXS-192E-00001-of-00002.gguf", device="Vulkan0", prompt="Hello", n_predict=64, ctx=4096, kv_type="iq4_nl", mode="thinking")
        self.assertTrue(spec is not None and "--single-turn" in cmd_s and cmd_s[cmd_s.index("--min-p") + 1] == "0" and cmd_s[cmd_s.index("--presence-penalty") + 1] == "0" and cmd_s[cmd_s.index("--reasoning") + 1] == "on")

    def test_run_bench_entry_and_cli_render(self) -> None:
        ok_bench = subprocess.CompletedProcess(args=[], returncode=0, stdout=SAMPLE_LLAMA_BENCH_JSON, stderr="")
        ok_cli = subprocess.CompletedProcess(args=[], returncode=0, stdout="def is_prime(n): return n > 1", stderr="")
        with mock.patch("subprocess.run", side_effect=[ok_bench, ok_cli]) as m_run:
            ent = bm.run_bench_entry(bench_bin="/bin/llama-bench", cli_bin="/bin/llama-cli", model_path="/models/Qwen4-35B-A3B-IQ2_XXS.gguf", device="Vulkan0", pp=512, tg=64, reps=3)
        self.assertTrue(m_run.call_count == 2 and ent["smoke"]["ran"] and ent["smoke"]["ok"] and "is_prime" in ent["smoke"]["output_preview"])

        fail_cases = (
            (dict(side_effect=FileNotFoundError("nope")), dict(bench_bin="/missing/llama-bench", cli_bin=None), "not found"),
            (dict(side_effect=subprocess.TimeoutExpired(cmd=["b"], timeout=5)), dict(bench_bin="/bin/llama-bench", cli_bin=None, timeout_s=5), "timed out"),
            (dict(return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout='[{"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0, "stddev_ts": 1.0}]', stderr="")), dict(bench_bin="/bin/llama-bench", cli_bin=None), "missing expected keys"),
            (dict(side_effect=[ok_bench, subprocess.CompletedProcess(args=[], returncode=0, stdout="   ", stderr="")]), dict(bench_bin="/bin/llama-bench", cli_bin="/bin/llama-cli"), "smoke failed"),
        )
        for pkw, ekw, needle in fail_cases:
            with self.subTest(needle=needle), mock.patch("subprocess.run", **pkw):
                with self.assertRaises(RuntimeError) as ctx:
                    bm.run_bench_entry(model_path="/models/a.gguf", device="auto", pp=512, tg=64, reps=3, **ekw)
                self.assertIn(needle, str(ctx.exception))

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "rec.json"
            with mock.patch("subprocess.run", return_value=ok_bench):
                rc = bm.main(["run", "--bench-bin", "/bin/llama-bench", "--machine-id", "deck", "--machine-label", "Steam | Deck", "--out-json", str(out_json), "/models/MiniCPM5-15B-IQ4_XS.gguf"])
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual((rc, saved["schema"], saved["results"][0]["smoke"]["ran"]), (0, bm.SCHEMA_VERSION, False))
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_r = bm.main(["render", "--include-sampling", str(out_json)])
            md = buf.getvalue()
            self.assertTrue(rc_r == 0 and "Steam \\| Deck" in md and "Prompt (`pp512`)" in md and "Generation (`tg64`)" in md and "skipped" in md and md.isascii())
            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                self.assertEqual(bm.main(["sampling-table"]), 0)
            self.assertIn("Qwen4", buf2.getvalue())

        for bad_argv in (
            ["run", "--bench-bin", "b", "--machine-id", "m", "--depths", "", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--depths", "-1", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--pp", "0", "m.gguf"],
            ["run", "--bench-bin", "b", "--machine-id", "m", "--reps", "0", "m.gguf"],
        ):
            with self.subTest(argv=bad_argv), self.assertRaises(SystemExit) as se:
                bm.main(bad_argv)
            self.assertNotEqual(se.exception.code, 0)
        for bad_rec in ([{"schema": "bad.v0", "results": [{}]}], [{"schema": bm.SCHEMA_VERSION, "results": [{"model_file": "a.gguf", "pp": 512, "tg": 64, "metrics": {"pp512": {"avg_ts": float("nan"), "stddev_ts": 0.0}}}]}]):
            with self.assertRaises(ValueError):
                bm.render_receipts_markdown(bad_rec)


if __name__ == "__main__":
    unittest.main()
