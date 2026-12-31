#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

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
        self.assertFalse(prod.grade_output(prompt + " 17", prompt, 51))

    def test_summarize_task_pair_refuses_zero_solved(self):
        runs = [{"ok": False, "wall_s": 1.0, "compute_s": 0.5, "out_tokens": 5, "gen_tps": 10.0}] * 2
        with self.assertRaises(ValueError):
            prod.summarize_task_pair(runs)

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
                "host_unconfounded": True, "proof_counts": [384] * 12, "raw_observations": [],
            })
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
            "exercised_tags": ["metal", "cpu_arm", "q2_k"], "host_unconfounded": True, "proof_counts": [120] * 12,
            "pairs": tpairs, "raw_tasks": [], "metric_definition": "test", "tail_flags_no_prompt": ["-m", "models/q4.gguf"], "first_prompt": "p",
        }
        suite = prod.build_suite(
            cell_specs=cell_specs, task_cell_spec=tcell, active_bytes_q4=2.0e9, active_bytes_q2=1.0e9,
            pin_peak_gbs=68.25, stream_roof_gbs=52.0, model_sha_q4="a" * 64, model_sha_q2="b" * 64,
            model_path_q4="models/q4.gguf", model_path_q2="models/q2.gguf", shas=shas,
        )
        suite["waived_surfaces"] = []
        res = brg.validate_suite(suite, mode="release")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(release_preflight._publication_errors(suite, shas["candidate"], shas["prior_release"]), [])


if __name__ == "__main__":
    unittest.main()
