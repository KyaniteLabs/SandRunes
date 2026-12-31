#!/usr/bin/env python3
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/sandrune"))
sys.path.insert(0, str(REPO / "tools/sandrune/packaging"))

import bench_rigor_gate as brg  # noqa: E402
import run_release_rigor_bench as prod  # noqa: E402
import release_preflight  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class TestRunReleaseRigorBench(unittest.TestCase):
    def test_gguf_active_weight_bytes_skips_embedding_when_output_exists(self):
        header = b"GGUF" + struct.pack("<IQQ", 3, 3, 0)
        infos = b""
        rows = b""
        expected = 0
        for name, dims, gtype, nblocks in (
            ("token_embd.weight", [256, 4], 12, 1),
            ("blk.0.ffn.weight", [256, 4], 12, 4),
            ("output.weight", [256, 4], 12, 4),
        ):
            infos += _gguf_str(name) + struct.pack("<I2QIQ", len(dims), dims[0], dims[1], gtype, 0)
            rows += b"\x00" * (144 * nblocks)
            if name != "token_embd.weight":
                expected += 144 * nblocks
        header += infos
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            p.write_bytes(header + rows)
            self.assertEqual(prod.gguf_active_weight_bytes(p), expected)

    def test_grade_output_ignores_prompt_digits(self):
        prompt = "What is 17*3 mod 20? Answer:"
        self.assertTrue(prod.grade_output(prompt + " 51", prompt, 51))
        self.assertTrue(prod.grade_output(prompt + " 51 [end of text]\n", prompt, 51))
        self.assertTrue(prod.grade_output(prompt + " 51\nQ:", prompt, 51))
        self.assertFalse(prod.grade_output(prompt + " 17 then 51", prompt, 51))
        self.assertFalse(prod.grade_output(prompt + " 17", prompt, 51))

    def test_summarize_task_pair_refuses_zero_solved(self):
        runs = [{"ok": False, "wall_s": 1.0, "compute_s": 0.5, "out_tokens": 5, "gen_tps": 10.0}] * 2
        with self.assertRaises(ValueError):
            prod.summarize_task_pair(runs)

    def test_failures_and_startup_are_charged_to_solved_tasks(self):
        attempt = {"ok": True, "wall_s": 4.0, "compute_s": 0.5, "out_tokens": 5, "gen_tps": 10.0}
        both = prod.summarize_task_pair([attempt, attempt])
        one = prod.summarize_task_pair([attempt, dict(attempt, ok=False)])
        self.assertEqual(both["sec_per_solved_task"], 4.0)
        self.assertEqual(one["sec_per_solved_task"], 8.0)
        self.assertEqual(one["solved_tasks_per_sec"], 0.125)
        self.assertEqual(one["tokens_per_solved_task"], 10)

    def test_mixed_pair_is_not_a_successful_task(self):
        candidate_answers = iter(("42", "42", "17"))  # Pilot, first attempt, second attempt.

        def completion(argv, cwd, timeout_s):
            output = next(candidate_answers) if Path(argv[0]).parent.name == "candidate" else "42"
            return output, "", 2.0

        with mock.patch.object(prod, "TASK_SPECS", [("Compute 17 + 25.", 42)]), \
                mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "parse_perf", return_value=(1, 10.0, 0.5)), \
                mock.patch.object(prod, "run_proc", side_effect=completion):
            result = prod.run_task_cell(model=Path("q4.gguf"), bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO)
        self.assertEqual(result["baseline_passed"], 1)
        self.assertEqual(result["candidate_passed"], 0)
        self.assertEqual(result["pairs"]["candidate"]["sec_per_solved_task"], [4.0])

    def test_failed_process_check_cannot_certify_an_idle_host(self):
        with mock.patch.object(prod.subprocess, "run", return_value=mock.Mock(returncode=2, stdout="")):
            with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                prod.external_load_clean()

    def _repack_cell(self, *, bypass=False):
        candidate_runs = 0

        def bench(argv, cwd, timeout_s):
            nonlocal candidate_runs
            self.assertIn("--verbose", argv)
            row = {"n_prompt": 0, "n_gen": 64, "n_gpu_layers": 0, "avg_ts": 30}
            log = "repack: repack tensor blk.0.weight with q2_K_8x4\n"
            if Path(argv[0]).parent.name == "candidate":
                candidate_runs += 1
                if candidate_runs % 2 == 0:
                    layout = "q4_K_8x4" if bypass else "q2_K_8x8"
                    log = f"repack: repack tensor blk.0.weight with {layout}\n"
            return json.dumps([row]), log, 2.5

        with mock.patch.object(prod.platform, "machine", return_value="arm64"), \
                mock.patch.object(prod, "external_load_clean", return_value=True), \
                mock.patch.object(prod, "run_proc", side_effect=bench):
            return prod.run_bench_cell(
                cell_id="q2", task="tg64", metric="tg64_tps", model=Path("q2.gguf"),
                model_rel="models/q2.gguf", quant="Q2_K", ngl=0, n_prompt=0, n_gen=64,
                extra_tags=["decode", "q2_k"], binary_name="llama-bench",
                bins={arm: Path(arm) for arm in prod.ARMS}, cwd=REPO,
            )

    def test_baseline_repacking_and_candidate_tokens_do_not_prove_repacking(self):
        with self.assertRaisesRegex(RuntimeError, "no ARM Q2_K"):
            self._repack_cell(bypass=True)

    def test_build_suite_passes_rigor_and_publication_contract(self):
        shas = {
            "upstream_stock": "1" * 40, "prior_release": "2" * 40, "candidate": "3" * 40,
        }
        cell_specs = []
        for idx, (task, metric) in enumerate((("tg64", "tg64_tps"), ("pp512", "pp512_tps"))):
            base = 20.0 if task == "tg64" else 200.0
            pairs = {
                "upstream_stock": [base * (1.0 + 0.01 * i) for i in range(12)],
                "prior_release": [base * (1.0 + 0.01 * i) for i in range(12)],
                "candidate": [base * (1.03 + 0.01 * i) for i in range(12)],
            }
            cell_specs.append({
                "cell_id": f"c{idx}", "task": task, "metric": metric, "pairs": pairs,
                "exercised_tags": ["metal"], "platform": "apple_m1", "backend": "Metal",
                "model_path": "models/q4.gguf", "quant": "Q4_K_M", "ctx": 8192,
                "tail_flags": ["-m", "models/q4.gguf", "-r", "1"], "binary_name": "llama-bench",
                "host_unconfounded": True, "runtime_counter_proof": {}, "raw_observations": [],
            })
        cell_specs.append(self._repack_cell())
        tpairs = {
            arm: {"tg_tps": [(20.0 + (0.5 if arm == "candidate" else 0.0)) + 0.05 * i for i in range(12)],
                  "sec_per_solved_task": [s for s in sec],
                  "solved_tasks_per_sec": [1.0 / s for s in sec],
                  "tokens_per_solved_task": [(30.0 - (0.5 if arm == "candidate" else 0.0)) + 0.02 * i for i in range(12)]}
            for arm in prod.ARMS
            for sec in [[(2.0 - (0.06 if arm == "candidate" else 0.0)) + 0.005 * i for i in range(12)]]
        }
        tcell = {
            "cell_id": "task", "platform": "apple_m1", "backend": "Metal", "ctx": 8192,
            "usable_ctx_tokens": 4096, "n_tasks": 12, "baseline_passed": 12, "candidate_passed": 12,
            "exercised_tags": ["metal", "task_arena"], "host_unconfounded": True,
            "pairs": tpairs, "raw_tasks": [], "metric_definition": "test", "tail_flags_no_prompt": ["-m", "models/q4.gguf"], "first_prompt": "p",
        }
        suite = prod.build_suite(
            cell_specs=cell_specs, task_cell_spec=tcell, active_bytes_q4=2.0e9, active_bytes_q2=1.0e9,
            pin_peak_gbs=68.25, stream_roof_gbs=52.0, model_sha_q4="a" * 64, model_sha_q2="b" * 64,
            model_path_q4="models/q4.gguf", model_path_q2="models/q2.gguf", shas=shas,
        )
        self.assertEqual(suite["cells"][0]["runtime_counter_proof"], {})
        self.assertNotIn("runtime_counter_proof", suite["cells"][-1])
        self.assertEqual(suite["cells"][2]["runtime_counter_proof"], {"q2_k_arm_repack": [1] * 12})
        suite["waived_surfaces"] = []
        res = brg.validate_suite(suite, mode="release")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(release_preflight._publication_errors(suite, shas["candidate"], shas["prior_release"]), [])


if __name__ == "__main__":
    unittest.main()
