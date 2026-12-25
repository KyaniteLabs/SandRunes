#!/usr/bin/env python3
"""Unit tests for tools/sandrune/drafter_train.py (SP-13)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.sandrune import drafter_train as dt

REPO_ROOT = Path(__file__).resolve().parents[3]


class TestDrafterTrainingPlan(unittest.TestCase):
    def _base_plan(self, family: str = "draft-mtp", **overrides):
        kwargs = {
            "dataset_path": "data/distill.jsonl",
            "out_dir": "out/drafter",
            "hidden_size": 1024,
            "vocab_size": 32000,
            "n_draft_heads": 4,
            "seq_len": 2048,
            "lr": 3e-4,
            "epochs": 2,
            "seed": 42,
            "vram_budget_gib": 16.0,
        }
        kwargs.update(overrides)
        return dt.build_drafter_training_plan("models/target.gguf", family, **kwargs)

    def test_all_six_drafter_families_supported(self):
        expected = {
            "draft-mtp",
            "draft-eagle3",
            "draft-dflash",
            "draft-dflash2",
            "draft-dspark",
            "draft-lilicorr",
        }
        self.assertEqual(set(dt.SUPPORTED_DRAFTER_FAMILIES), expected)
        for family in sorted(expected):
            plan = self._base_plan(family=family)
            self.assertEqual(plan["schema"], dt.SCHEMA)
            self.assertEqual(plan["drafter_family"], family)
            self.assertEqual(plan["export_gguf"], f"out/drafter/{family}.gguf")
            self.assertEqual(len(plan["steps"]), 3)
            self.assertEqual([s["name"] for s in plan["steps"]], ["harvest", "train", "export"])
            for step in plan["steps"]:
                self.assertIs(step["shell"], False)
                self.assertIsInstance(step["argv"], list)
                self.assertTrue(all(isinstance(a, str) for a in step["argv"]))
            params = plan["parameter_counts"]
            self.assertEqual(
                params["total_trainable_params"],
                params["head_params"] + params["extra_module_params"] + params["lora_params"],
            )
            self.assertTrue(plan["memory"]["fits_budget"])

    def test_plan_determinism_and_strict_json(self):
        p1 = self._base_plan(family="draft-eagle3")
        p2 = self._base_plan(family="draft-eagle3")
        s1 = json.dumps(p1, sort_keys=True, ensure_ascii=True, allow_nan=False)
        s2 = json.dumps(p2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        self.assertEqual(s1, s2)
        self.assertEqual(p1["recipe_sha256"], p2["recipe_sha256"])

    def test_exact_parameter_counts_by_family(self):
        h, v, k = 128, 1024, 3
        mtp = self._base_plan(family="draft-mtp", hidden_size=h, vocab_size=v, n_draft_heads=k)
        self.assertEqual(
            mtp["parameter_counts"]["total_trainable_params"],
            k * (5 * h * h + h) + 16 * (h + v),
        )
        eagle3 = self._base_plan(family="draft-eagle3", hidden_size=h, vocab_size=v, n_draft_heads=k)
        self.assertEqual(
            eagle3["parameter_counts"]["total_trainable_params"],
            3 * h * h + k * (8 * h * h + 2 * h) + 32 * (h + v),
        )
        dflash = self._base_plan(family="draft-dflash", hidden_size=h, vocab_size=v, n_draft_heads=k)
        dflash2 = self._base_plan(family="draft-dflash2", hidden_size=h, vocab_size=v, n_draft_heads=k)
        dspark = self._base_plan(family="draft-dspark", hidden_size=h, vocab_size=v, n_draft_heads=k)
        lilicorr = self._base_plan(family="draft-lilicorr", hidden_size=h, vocab_size=v, n_draft_heads=k)
        self.assertGreater(
            dflash2["parameter_counts"]["total_trainable_params"],
            dflash["parameter_counts"]["total_trainable_params"],
        )
        self.assertEqual(
            dspark["parameter_counts"]["extra_module_params"],
            k * (2 * h * h + h),
        )
        self.assertEqual(
            lilicorr["parameter_counts"]["extra_module_params"],
            k * (2 * h * h + h),
        )

    def test_vram_microbatch_scaling_and_accumulation(self):
        small = self._base_plan(hidden_size=512, vocab_size=16000, seq_len=1024, vram_budget_gib=2.0)
        large = self._base_plan(hidden_size=512, vocab_size=16000, seq_len=1024, vram_budget_gib=64.0)
        self.assertGreaterEqual(large["memory"]["microbatch_size"], small["memory"]["microbatch_size"])
        self.assertLessEqual(large["memory"]["grad_accum_steps"], small["memory"]["grad_accum_steps"])
        for plan in (small, large):
            mem = plan["memory"]
            self.assertEqual(mem["effective_batch_size"], mem["microbatch_size"] * mem["grad_accum_steps"])
            self.assertLessEqual(mem["peak_estimated_bytes"], mem["budget_bytes"])

    def test_vram_infeasible_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "infeasible"):
            self._base_plan(hidden_size=4096, vocab_size=128000, seq_len=8192, vram_budget_gib=0.5)

    def test_target_logit_cache_estimate_math(self):
        plan = self._base_plan(vocab_size=32000, seq_len=1024)
        cache = plan["target_logit_cache"]
        self.assertEqual(cache["cache_top_k"], 128)
        self.assertEqual(cache["bytes_per_token_topk"], 128 * 6)
        self.assertEqual(cache["bytes_per_token_full"], 32000 * 2)
        self.assertEqual(cache["bytes_per_sequence_topk"], 1024 * 128 * 6)
        self.assertGreater(cache["compression_ratio"], 80.0)

    def test_unsupported_family_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported drafter_family"):
            self._base_plan(family="draft-unknown")

    def test_path_traversal_leading_dash_and_control_chars_rejected(self):
        bad_paths = [
            "../secret.gguf",
            "models/../../etc/passwd",
            "models\\..\\evil.gguf",
            "-rf",
            " -bad",
            "models/bad\x00.gguf",
            "models/bad\nname.gguf",
            "models/bad\x1bname.gguf",
            "   ",
            "",
        ]
        for bad in bad_paths:
            with self.subTest(bad_path=bad):
                with self.assertRaises(ValueError):
                    dt.build_drafter_training_plan(
                        bad,
                        "draft-mtp",
                        dataset_path="data/in.jsonl",
                        out_dir="out/d",
                        hidden_size=256,
                        vocab_size=1000,
                    )
                with self.assertRaises(ValueError):
                    self._base_plan(dataset_path=bad)
                with self.assertRaises(ValueError):
                    self._base_plan(out_dir=bad)

    def test_plan_rejects_bool_nan_inf_and_huge_ints(self):
        for bad_int in (True, False, 0, -1, 10**400, 1.5, "128"):
            with self.subTest(bad_hidden=repr(bad_int)[:24]):
                with self.assertRaises(ValueError):
                    self._base_plan(hidden_size=bad_int)
        for bad_seed in (True, False, -1, 1 << 32, 10**400):
            with self.subTest(bad_seed=repr(bad_seed)[:24]):
                with self.assertRaises(ValueError):
                    self._base_plan(seed=bad_seed)
        for bad_float in (True, False, 0.0, -1e-4, float("nan"), float("inf"), float("-inf"), 10**400, 2.0):
            with self.subTest(bad_lr=repr(bad_float)[:24]):
                with self.assertRaises(ValueError):
                    self._base_plan(lr=bad_float)
        for bad_vram in (True, False, 0.0, -8.0, float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(bad_vram=repr(bad_vram)[:24]):
                with self.assertRaises(ValueError):
                    self._base_plan(vram_budget_gib=bad_vram)


class TestEvaluateDrafterCheckpoint(unittest.TestCase):
    def test_per_position_acceptance_and_speedup_math(self):
        traces = [
            # matches 4/4
            {"draft_tokens": [1, 2, 3, 4], "target_tokens": [1, 2, 3, 4]},
            # matches 2/4 (token 3 mismatches; token 4 matches but is past mismatch)
            {"draft_tokens": [1, 2, 9, 4], "target_tokens": [1, 2, 3, 4]},
            # matches 1/4
            {"draft_tokens": [1, 8, 3, 4], "target_tokens": [1, 2, 3, 4]},
            # matches 0/4
            {"draft_tokens": [7, 2, 3, 4], "target_tokens": [1, 2, 3, 4]},
        ]
        res = dt.evaluate_drafter_checkpoint(
            traces,
            n_max=4,
            min_accept_rate=0.40,
            max_kl=0.50,
            draft_overhead=0.25,
        )
        self.assertEqual(res["schema"], dt.SCHEMA)
        self.assertEqual(res["per_position_accept_rate"], {
            "alpha_1": 0.75,
            "alpha_2": 0.50,
            "alpha_3": 0.25,
            "alpha_4": 0.25,
        })
        self.assertEqual(res["total_accepted_tokens"], 7)
        self.assertEqual(res["total_drafted_tokens"], 16)
        self.assertAlmostEqual(res["mean_accepted_tokens"], 1.75)
        self.assertAlmostEqual(res["mean_tokens_per_step"], 2.75)
        self.assertAlmostEqual(res["accept_rate"], 7 / 16)
        self.assertAlmostEqual(res["estimated_speedup"], 2.75 / 1.25)
        self.assertIsNone(res["mean_kl"])
        self.assertEqual(res["kl_gate_status"], "skipped_no_probs")
        self.assertEqual(res["verdict"], "SHIP")

    def test_ship_and_reject_gate_on_accept_rate_and_kl(self):
        good_traces = [
            {
                "draft_tokens": [10, 20, 30, 40],
                "target_tokens": [10, 20, 30, 40],
                "draft_probs": [0.8, 0.7, 0.6, 0.9],
                "target_probs": [0.8, 0.7, 0.6, 0.9],
            }
        ]
        ship = dt.evaluate_drafter_checkpoint(good_traces, n_max=4, min_accept_rate=0.55, max_kl=0.50)
        self.assertEqual(ship["verdict"], "SHIP")
        self.assertEqual(ship["kl_gate_status"], "pass")
        self.assertEqual(ship["mean_kl"], 0.0)

        low_accept = dt.evaluate_drafter_checkpoint(
            [
                {
                    "draft_tokens": [1, 2, 3, 4],
                    "target_tokens": [9, 2, 3, 4],
                    "draft_probs": [0.5, 0.5, 0.5, 0.5],
                    "target_probs": [0.5, 0.5, 0.5, 0.5],
                }
            ],
            n_max=4,
            min_accept_rate=0.55,
            max_kl=0.50,
        )
        self.assertEqual(low_accept["verdict"], "REJECT")
        self.assertTrue(any("accept_rate" in r for r in low_accept["gate_reasons"]))

        high_kl = dt.evaluate_drafter_checkpoint(
            [
                {
                    "draft_tokens": [1, 2, 3, 4],
                    "target_tokens": [1, 2, 3, 4],
                    "draft_probs": [0.1, 0.1, 0.1, 0.1],
                    "target_probs": [0.9, 0.9, 0.9, 0.9],
                }
            ],
            n_max=4,
            min_accept_rate=0.55,
            max_kl=0.50,
        )
        expected_kl = 0.9 * math.log(9.0) + 0.1 * math.log(1.0 / 9.0)
        self.assertAlmostEqual(high_kl["mean_kl"], expected_kl, places=6)
        self.assertEqual(high_kl["kl_gate_status"], "fail")
        self.assertEqual(high_kl["verdict"], "REJECT")

    def test_bernoulli_kl_catches_overconfident_draft(self):
        # draft_prob=0.8 vs target_prob=0.2 must produce positive KL (> 0.50 -> REJECT)
        res = dt.evaluate_drafter_checkpoint(
            [
                {
                    "draft_tokens": [1, 2],
                    "target_tokens": [1, 2],
                    "draft_probs": [0.8, 0.8],
                    "target_probs": [0.2, 0.2],
                }
            ],
            n_max=2,
            min_accept_rate=0.5,
            max_kl=0.5,
        )
        self.assertGreater(res["mean_kl"], 0.8)
        self.assertEqual(res["verdict"], "REJECT")

    def test_empty_and_mismatched_traces_rejected(self):
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint([])
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint("not-a-list")
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint([{"draft_tokens": [], "target_tokens": []}])
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint([{"draft_tokens": [1, 2], "target_tokens": [1]}])
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint([{"draft_tokens": [1, 2, 3], "target_tokens": [1, 2, 3]}], n_max=2)
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint(
                [{"draft_tokens": [1, 2], "target_tokens": [1, 2], "draft_probs": [0.5, 0.5]}]
            )
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint(
                [
                    {"draft_tokens": [1], "target_tokens": [1], "draft_probs": [0.5], "target_probs": [0.5]},
                    {"draft_tokens": [1], "target_tokens": [1]},
                ]
            )
        with self.assertRaises(ValueError):
            dt.evaluate_drafter_checkpoint(
                [
                    {
                        "draft_tokens": [1, 2],
                        "target_tokens": [1, 2],
                        "draft_probs": [0.5],
                        "target_probs": [0.5, 0.5],
                    }
                ]
            )

    def test_eval_rejects_bool_nan_inf_and_overflow(self):
        for bad_tok in (True, False, -1, 1.5, 10**400):
            with self.subTest(bad_tok=repr(bad_tok)[:24]):
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint([{"draft_tokens": [bad_tok], "target_tokens": [0]}])
        for bad_prob in (True, False, -0.01, 1.01, float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(bad_prob=repr(bad_prob)[:24]):
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint(
                        [
                            {
                                "draft_tokens": [1],
                                "target_tokens": [1],
                                "draft_probs": [bad_prob],
                                "target_probs": [0.5],
                            }
                        ]
                    )
        for bad_param in (True, False, float("nan"), float("inf"), 10**400):
            with self.subTest(bad_min=repr(bad_param)[:24]):
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint(
                        [{"draft_tokens": [1], "target_tokens": [1]}],
                        min_accept_rate=bad_param,
                    )
            with self.subTest(bad_max_kl=repr(bad_param)[:24]):
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint(
                        [{"draft_tokens": [1], "target_tokens": [1]}],
                        max_kl=bad_param,
                    )

    def test_json_parse_constant_rejects_nan_and_infinity(self):
        for bad_json in ('{"traces":[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[NaN],"target_probs":[0.5]}]}',
                         '[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[Infinity],"target_probs":[0.5]}]',
                         '[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[-Infinity],"target_probs":[0.5]}]'):
            with self.subTest(bad_json=bad_json[:40]):
                with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                    dt._loads_strict_json(bad_json)


class TestDrafterTrainCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.drafter_train", *args],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
        )

    def test_cli_plan_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "plan.json"
            proc = self._run_cli(
                "plan",
                "--target-model", "models/qwen.gguf",
                "--drafter-family", "draft-dflash2",
                "--dataset-path", "data/train.jsonl",
                "--out-dir", "out/dflash2",
                "--hidden-size", "1024",
                "--vocab-size", "32000",
                "--vram-budget-gib", "16.0",
                "--out", str(out_path),
                "--json",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["schema"], dt.SCHEMA)
            self.assertEqual(payload["drafter_family"], "draft-dflash2")
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), payload)

    def test_cli_eval_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces_file = Path(tmp) / "traces.json"
            traces_file.write_text(
                json.dumps(
                    [
                        {
                            "draft_tokens": [1, 2, 3, 4],
                            "target_tokens": [1, 2, 3, 4],
                            "draft_probs": [0.9, 0.8, 0.7, 0.6],
                            "target_probs": [0.9, 0.8, 0.7, 0.6],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            proc = self._run_cli("eval", "--traces-file", str(traces_file), "--n-max", "4", "--json")
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["verdict"], "SHIP")
            self.assertEqual(payload["mean_kl"], 0.0)

    def test_cli_invalid_inputs_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            nan_file = Path(tmp) / "nan.json"
            nan_file.write_text(
                '[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[NaN],"target_probs":[0.5]}]',
                encoding="utf-8",
            )
            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
            huge_int_file = Path(tmp) / "huge.json"
            huge_int_file.write_text(
                '[{"draft_tokens":[' + ("1" + "0" * 400) + '],"target_tokens":[1]}]',
                encoding="utf-8",
            )
            cases = [
                ("plan", "--target-model=-rf", "--drafter-family", "draft-mtp",
                 "--dataset-path", "data/a.jsonl", "--out-dir", "out/a",
                 "--hidden-size", "128", "--vocab-size", "1024"),
                ("plan", "--target-model", "m.gguf", "--drafter-family", "draft-mtp",
                 "--dataset-path", "data/a.jsonl", "--out-dir", "out/a",
                 "--hidden-size", "128", "--vocab-size", "1024", "--lr", "nan"),
                ("plan", "--target-model", "m.gguf", "--drafter-family", "draft-mtp",
                 "--dataset-path", "data/a.jsonl", "--out-dir", "out/a",
                 "--hidden-size", "128", "--vocab-size", "1024", "--vram-budget-gib", "1e400"),
                ("plan", "--target-model", "m.gguf", "--drafter-family", "draft-mtp",
                 "--dataset-path", "data/a.jsonl", "--out-dir", "out/a",
                 "--hidden-size", "1" + "0" * 400, "--vocab-size", "1024"),
                ("eval", "--traces-file", str(nan_file)),
                ("eval", "--traces-file", str(bad_utf8)),
                ("eval", "--traces-file", str(huge_int_file)),
                ("eval", "--traces-file", str(Path(tmp) / "missing.json")),
            ]
            for args in cases:
                with self.subTest(args=args[:4]):
                    proc = self._run_cli(*args)
                    self.assertEqual(proc.returncode, 2, msg=f"stdout={proc.stdout} stderr={proc.stderr}")
                    self.assertTrue(proc.stderr.startswith("ERROR:"), msg=proc.stderr)

    def test_cli_eval_rejects_symlink_traces_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_file = Path(tmp) / "real.json"
            real_file.write_text('[{"draft_tokens":[1],"target_tokens":[1]}]', encoding="utf-8")
            link = Path(tmp) / "link.json"
            link.symlink_to(real_file)
            proc = self._run_cli("eval", "--traces-file", str(link))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("ERROR:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
