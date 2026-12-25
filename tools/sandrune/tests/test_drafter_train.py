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

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))
from tools.sandrune import drafter_train as dt  # noqa: E402


class TestDrafterTrainingPlan(unittest.TestCase):
    def _base_plan(self, family: str = "draft-mtp", **overrides):
        kwargs = {"dataset_path": "data/distill.jsonl", "out_dir": "out/drafter", "hidden_size": 1024, "vocab_size": 32000, "n_draft_heads": 4, "seq_len": 2048, "lr": 3e-4, "epochs": 2, "seed": 42, "vram_budget_gib": 16.0}
        kwargs.update(overrides)
        return dt.build_drafter_training_plan("models/target.gguf", family, **kwargs)

    def test_families_determinism_params_vram_and_cache(self):
        expected = {"draft-mtp", "draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark", "draft-lilicorr"}
        self.assertEqual(set(dt.SUPPORTED_DRAFTER_FAMILIES), expected)
        for family in sorted(expected):
            plan = self._base_plan(family=family)
            self.assertEqual((plan["schema"], plan["drafter_family"], plan["export_gguf"], [s["name"] for s in plan["steps"]]),
                             (dt.SCHEMA, family, f"out/drafter/{family}.gguf", ["harvest", "train", "export"]))
            for step in plan["steps"]:
                self.assertTrue(step["shell"] is False and isinstance(step["argv"], list) and all(isinstance(a, str) for a in step["argv"]))
            pc = plan["parameter_counts"]
            self.assertEqual(pc["total_trainable_params"], pc["head_params"] + pc["extra_module_params"] + pc["lora_params"])
            self.assertTrue(plan["memory"]["fits_budget"])

        p1, p2 = self._base_plan(family="draft-eagle3"), self._base_plan(family="draft-eagle3")
        self.assertEqual(json.dumps(p1, sort_keys=True, ensure_ascii=True, allow_nan=False), json.dumps(p2, sort_keys=True, ensure_ascii=True, allow_nan=False))
        self.assertEqual(p1["recipe_sha256"], p2["recipe_sha256"])

        h, v, k = 128, 1024, 3
        self.assertEqual(self._base_plan("draft-mtp", hidden_size=h, vocab_size=v, n_draft_heads=k)["parameter_counts"]["total_trainable_params"], k * (5 * h * h + h) + 16 * (h + v))
        self.assertEqual(self._base_plan("draft-eagle3", hidden_size=h, vocab_size=v, n_draft_heads=k)["parameter_counts"]["total_trainable_params"], 3 * h * h + k * (8 * h * h + 2 * h) + 32 * (h + v))
        self.assertGreater(self._base_plan("draft-dflash2", hidden_size=h, vocab_size=v, n_draft_heads=k)["parameter_counts"]["total_trainable_params"],
                           self._base_plan("draft-dflash", hidden_size=h, vocab_size=v, n_draft_heads=k)["parameter_counts"]["total_trainable_params"])
        for fam in ("draft-dspark", "draft-lilicorr"):
            self.assertEqual(self._base_plan(fam, hidden_size=h, vocab_size=v, n_draft_heads=k)["parameter_counts"]["extra_module_params"], k * (2 * h * h + h))

        small = self._base_plan(hidden_size=512, vocab_size=16000, seq_len=1024, vram_budget_gib=2.0)
        large = self._base_plan(hidden_size=512, vocab_size=16000, seq_len=1024, vram_budget_gib=64.0)
        self.assertTrue(large["memory"]["microbatch_size"] >= small["memory"]["microbatch_size"] and large["memory"]["grad_accum_steps"] <= small["memory"]["grad_accum_steps"])
        for plan in (small, large):
            mem = plan["memory"]
            self.assertTrue(mem["effective_batch_size"] == mem["microbatch_size"] * mem["grad_accum_steps"] and mem["peak_estimated_bytes"] <= mem["budget_bytes"])

        cache = self._base_plan(vocab_size=32000, seq_len=1024)["target_logit_cache"]
        self.assertEqual((cache["cache_top_k"], cache["bytes_per_token_topk"], cache["bytes_per_token_full"], cache["bytes_per_sequence_topk"]), (128, 128 * 6, 32000 * 2, 1024 * 128 * 6))
        self.assertGreater(cache["compression_ratio"], 80.0)

    def test_plan_rejections(self):
        with self.assertRaisesRegex(ValueError, "infeasible"):
            self._base_plan(hidden_size=4096, vocab_size=128000, seq_len=8192, vram_budget_gib=0.5)
        with self.assertRaisesRegex(ValueError, "unsupported drafter_family"):
            self._base_plan(family="draft-unknown")
        for bad in ("../secret.gguf", "models/../../etc/passwd", "models\\..\\evil.gguf", "-rf", " -bad", "models/bad\x00.gguf", "models/bad\nname.gguf", "models/bad\x1bname.gguf", "   ", ""):
            with self.subTest(bad_path=bad):
                with self.assertRaises(ValueError):
                    dt.build_drafter_training_plan(bad, "draft-mtp", dataset_path="data/in.jsonl", out_dir="out/d", hidden_size=256, vocab_size=1000)
                with self.assertRaises(ValueError):
                    self._base_plan(dataset_path=bad)
                with self.assertRaises(ValueError):
                    self._base_plan(out_dir=bad)
        for field, vals in (
            ("hidden_size", (True, False, 0, -1, 10**400, 1.5, "128")),
            ("seed", (True, False, -1, 1 << 32, 10**400)),
            ("lr", (True, False, 0.0, -1e-4, float("nan"), float("inf"), float("-inf"), 10**400, 2.0)),
            ("vram_budget_gib", (True, False, 0.0, -8.0, float("nan"), float("inf"), float("-inf"), 10**400)),
        ):
            for val in vals:
                with self.subTest(field=field, val=repr(val)[:24]), self.assertRaises(ValueError):
                    self._base_plan(**{field: val})


class TestEvaluateDrafterCheckpoint(unittest.TestCase):
    def test_acceptance_kl_gates_and_rejections(self):
        traces = [
            {"draft_tokens": [1, 2, 3, 4], "target_tokens": [1, 2, 3, 4]},
            {"draft_tokens": [1, 2, 9, 4], "target_tokens": [1, 2, 3, 4]},
            {"draft_tokens": [1, 8, 3, 4], "target_tokens": [1, 2, 3, 4]},
            {"draft_tokens": [7, 2, 3, 4], "target_tokens": [1, 2, 3, 4]},
        ]
        res = dt.evaluate_drafter_checkpoint(traces, n_max=4, min_accept_rate=0.40, max_kl=0.50, draft_overhead=0.25)
        self.assertEqual((res["schema"], res["per_position_accept_rate"], res["total_accepted_tokens"], res["total_drafted_tokens"], res["mean_kl"], res["kl_gate_status"], res["verdict"]),
                         (dt.SCHEMA, {"alpha_1": 0.75, "alpha_2": 0.50, "alpha_3": 0.25, "alpha_4": 0.25}, 7, 16, None, "skipped_no_probs", "SHIP"))
        for k, v in (("mean_accepted_tokens", 1.75), ("mean_tokens_per_step", 2.75), ("accept_rate", 7 / 16), ("estimated_speedup", 2.75 / 1.25)):
            self.assertAlmostEqual(res[k], v)

        ship = dt.evaluate_drafter_checkpoint([{"draft_tokens": [10, 20, 30, 40], "target_tokens": [10, 20, 30, 40], "draft_probs": [0.8, 0.7, 0.6, 0.9], "target_probs": [0.8, 0.7, 0.6, 0.9]}], n_max=4, min_accept_rate=0.55, max_kl=0.50)
        self.assertEqual((ship["verdict"], ship["kl_gate_status"], ship["mean_kl"]), ("SHIP", "pass", 0.0))

        low = dt.evaluate_drafter_checkpoint([{"draft_tokens": [1, 2, 3, 4], "target_tokens": [9, 2, 3, 4], "draft_probs": [0.5] * 4, "target_probs": [0.5] * 4}], n_max=4, min_accept_rate=0.55, max_kl=0.50)
        self.assertTrue(low["verdict"] == "REJECT" and any("accept_rate" in r for r in low["gate_reasons"]))

        hkl = dt.evaluate_drafter_checkpoint([{"draft_tokens": [1, 2, 3, 4], "target_tokens": [1, 2, 3, 4], "draft_probs": [0.1] * 4, "target_probs": [0.9] * 4}], n_max=4, min_accept_rate=0.55, max_kl=0.50)
        self.assertAlmostEqual(hkl["mean_kl"], 0.9 * math.log(9.0) + 0.1 * math.log(1.0 / 9.0), places=6)
        self.assertEqual((hkl["kl_gate_status"], hkl["verdict"]), ("fail", "REJECT"))

        ov = dt.evaluate_drafter_checkpoint([{"draft_tokens": [1, 2], "target_tokens": [1, 2], "draft_probs": [0.8, 0.8], "target_probs": [0.2, 0.2]}], n_max=2, min_accept_rate=0.5, max_kl=0.5)
        self.assertTrue(ov["mean_kl"] > 0.8 and ov["verdict"] == "REJECT")

        for bad_args in (([], {}), ("not-a-list", {}), ([{"draft_tokens": [], "target_tokens": []}], {}),
                         ([{"draft_tokens": [1, 2], "target_tokens": [1]}], {}),
                         ([{"draft_tokens": [1, 2, 3], "target_tokens": [1, 2, 3]}], {"n_max": 2}),
                         ([{"draft_tokens": [1, 2], "target_tokens": [1, 2], "draft_probs": [0.5, 0.5]}], {}),
                         ([{"draft_tokens": [1], "target_tokens": [1], "draft_probs": [0.5], "target_probs": [0.5]}, {"draft_tokens": [1], "target_tokens": [1]}], {}),
                         ([{"draft_tokens": [1, 2], "target_tokens": [1, 2], "draft_probs": [0.5], "target_probs": [0.5, 0.5]}], {})):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                dt.evaluate_drafter_checkpoint(bad_args[0], **bad_args[1])

        for bad_tok in (True, False, -1, 1.5, 10**400):
            with self.subTest(bad_tok=repr(bad_tok)[:24]), self.assertRaises(ValueError):
                dt.evaluate_drafter_checkpoint([{"draft_tokens": [bad_tok], "target_tokens": [0]}])
        for bad_prob in (True, False, -0.01, 1.01, float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(bad_prob=repr(bad_prob)[:24]), self.assertRaises(ValueError):
                dt.evaluate_drafter_checkpoint([{"draft_tokens": [1], "target_tokens": [1], "draft_probs": [bad_prob], "target_probs": [0.5]}])
        for bad_p in (True, False, float("nan"), float("inf"), 10**400):
            with self.subTest(bad_param=repr(bad_p)[:24]):
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint([{"draft_tokens": [1], "target_tokens": [1]}], min_accept_rate=bad_p)
                with self.assertRaises(ValueError):
                    dt.evaluate_drafter_checkpoint([{"draft_tokens": [1], "target_tokens": [1]}], max_kl=bad_p)
        for bad_json in ('{"traces":[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[NaN],"target_probs":[0.5]}]}',
                         '[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[Infinity],"target_probs":[0.5]}]',
                         '[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[-Infinity],"target_probs":[0.5]}]'):
            with self.subTest(bad_json=bad_json[:40]), self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                dt._loads_strict_json(bad_json)


class TestDrafterTrainCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "tools.sandrune.drafter_train", *args], cwd=_ts.REPO_ROOT, text=True, capture_output=True)

    def test_cli_roundtrips_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            out_path = tdir / "plan.json"
            p = self._run_cli("plan", "--target-model", "models/qwen.gguf", "--drafter-family", "draft-dflash2", "--dataset-path", "data/train.jsonl", "--out-dir", "out/dflash2", "--hidden-size", "1024", "--vocab-size", "32000", "--vram-budget-gib", "16.0", "--out", str(out_path), "--json")
            pl = json.loads(p.stdout)
            self.assertEqual((p.returncode, pl["schema"], pl["drafter_family"], json.loads(out_path.read_text(encoding="utf-8"))), (0, dt.SCHEMA, "draft-dflash2", pl), p.stderr)

            tr = tdir / "traces.json"
            tr.write_text(json.dumps([{"draft_tokens": [1, 2, 3, 4], "target_tokens": [1, 2, 3, 4], "draft_probs": [0.9, 0.8, 0.7, 0.6], "target_probs": [0.9, 0.8, 0.7, 0.6]}]), encoding="utf-8")
            pe = self._run_cli("eval", "--traces-file", str(tr), "--n-max", "4", "--json")
            self.assertEqual((pe.returncode, json.loads(pe.stdout)["verdict"], json.loads(pe.stdout)["mean_kl"]), (0, "SHIP", 0.0), pe.stderr)

            nan_f = tdir / "nan.json"
            nan_f.write_text('[{"draft_tokens":[1],"target_tokens":[1],"draft_probs":[NaN],"target_probs":[0.5]}]', encoding="utf-8")
            bad_u = tdir / "bad_utf8.json"
            bad_u.write_bytes(b"\xff\xfe\x00\x01")
            huge_f = tdir / "huge.json"
            huge_f.write_text('[{"draft_tokens":[' + ("1" + "0" * 400) + '],"target_tokens":[1]}]', encoding="utf-8")
            link = tdir / "link.json"
            link.symlink_to(tr)

            base = ("plan", "--target-model", "m.gguf", "--drafter-family", "draft-mtp", "--dataset-path", "data/a.jsonl", "--out-dir", "out/a", "--hidden-size", "128", "--vocab-size", "1024")
            for args in (
                ("plan", "--target-model=-rf", "--drafter-family", "draft-mtp", "--dataset-path", "data/a.jsonl", "--out-dir", "out/a", "--hidden-size", "128", "--vocab-size", "1024"),
                (*base, "--lr", "nan"), (*base, "--vram-budget-gib", "1e400"),
                ("plan", "--target-model", "m.gguf", "--drafter-family", "draft-mtp", "--dataset-path", "data/a.jsonl", "--out-dir", "out/a", "--hidden-size", "1" + "0" * 400, "--vocab-size", "1024"),
                ("eval", "--traces-file", str(nan_f)), ("eval", "--traces-file", str(bad_u)),
                ("eval", "--traces-file", str(huge_f)), ("eval", "--traces-file", str(tdir / "missing.json")),
                ("eval", "--traces-file", str(link)),
            ):
                with self.subTest(args=args[:4]):
                    err = self._run_cli(*args)
                    self.assertTrue(err.returncode == 2 and err.stderr.startswith("ERROR:"), f"stdout={err.stdout} stderr={err.stderr}")


if __name__ == "__main__":
    unittest.main()
