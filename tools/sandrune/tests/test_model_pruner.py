#!/usr/bin/env python3
"""Tests for QT-10 offline model pruning planner (model_pruner.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import model_pruner as mp


def _cli(payload: str, extra_args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write(payload)
        path = fh.name
    try:
        return subprocess.run([sys.executable, "-m", "tools.sandrune.model_pruner", "--in", path, *(extra_args or [])], cwd=_ts.REPO_ROOT, capture_output=True, text=True)
    finally:
        os.unlink(path)


def _cli_path(path: str, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.model_pruner", "--in", path], cwd=_ts.REPO_ROOT, capture_output=True, text=True, timeout=timeout)


class TestDepthPruning(unittest.TestCase):
    IMP = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.5]

    def test_core_depth_pruning(self):
        plan = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.8)
        self.assertEqual((plan["dropped_layers"], len(plan["kept_layers"]), plan["schema"]), ([3, 5], 8, mp.SCHEMA))
        low = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.01)
        self.assertTrue({0, 1, 8, 9}.issubset(low["kept_layers"]) and len(low["kept_layers"]) >= 4)
        imps = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0]
        a, b = mp.plan_depth_pruning(imps, target_keep_ratio=0.5), mp.plan_depth_pruning(imps, target_keep_ratio=0.5)
        self.assertEqual((a["dropped_layers"], b["dropped_layers"]), ([2, 3, 4, 5], [2, 3, 4, 5]))
        full = mp.plan_depth_pruning(self.IMP, target_keep_ratio=1.0)
        self.assertEqual((full["dropped_layers"], full["compression_ratio"], full["est_speedup"], full["healing_steps_recommended"]), ([], 1.0, 1.0, 0))
        half = mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.5)
        self.assertTrue(half["compression_ratio"] >= 1.0 and half["est_speedup"] >= 1.0)
        self.assertEqual(mp.plan_depth_pruning([1.0, 0.0, 0.0, 0.0, 1.0], target_keep_ratio=0.75)["retained_importance_ratio"], 1.0)
        self.assertEqual(mp.plan_depth_pruning([0.0] * 6, target_keep_ratio=0.5)["retained_importance_ratio"], 1.0)
        self.assertEqual(mp.plan_depth_pruning(self.IMP, kld_measured=0.01)["kld_gate"], "PASS")
        self.assertEqual(mp.plan_depth_pruning(self.IMP, kld_measured=0.9)["kld_gate"], "FAIL_KLD_EXCEEDED")
        self.assertEqual(mp.plan_depth_pruning(self.IMP)["kld_gate"], "HOLD_UNVERIFIED")
        hold, fail, ok = half, mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.5, kld_measured=1.0), mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.5, kld_measured=0.0)
        nd = len(hold["dropped_layers"])
        self.assertEqual((ok["healing_steps_recommended"], hold["healing_steps_recommended"], fail["healing_steps_recommended"]), (100 * nd, 100 * nd + 200, 100 * nd + 1000))
        z = mp.plan_depth_pruning([0.2, 0.9, 0.1, 0.4], target_keep_ratio=0.1, protect_first=0, protect_last=0)
        self.assertEqual((z["kept_layers"], z["dropped_layers"], z["est_speedup"]), ([1], [0, 2, 3], 4.0))

    def test_depth_validation_errors(self):
        for fn in (
            lambda: mp.plan_depth_pruning([0.5] * 3, protect_first=2, protect_last=2),
            lambda: mp.plan_depth_pruning(self.IMP, protect_first=-1),
            lambda: mp.plan_depth_pruning(self.IMP, protect_last=True),
            lambda: mp.plan_depth_pruning([]),
            lambda: mp.plan_depth_pruning([True, 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([float("nan"), 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([float("inf"), 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([float("-inf"), 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([10**400, 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([1e20, 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning([-0.1, 0.5, 0.5, 0.5]),
            lambda: mp.plan_depth_pruning(self.IMP, layer_bytes=0),
            lambda: mp.plan_depth_pruning(self.IMP, shared_bytes=True),
            lambda: mp.plan_depth_pruning(self.IMP, target_keep_ratio=0.0),
            lambda: mp.plan_depth_pruning(self.IMP, target_keep_ratio=1.5),
            lambda: mp.plan_depth_pruning(self.IMP, kld_max=-0.1),
        ):
            with self.assertRaises(mp.PruneError):
                fn()
        with self.assertRaisesRegex(mp.PruneError, "non-negative"):
            mp.plan_depth_pruning(self.IMP, kld_measured=-0.5)


class TestWidthPruning(unittest.TestCase):
    IMP = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4]

    def test_width_pruning_and_validation(self):
        p75 = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.75)
        self.assertEqual((len(p75["kept_heads"]), len(p75["dropped_heads"]), p75["gqa_valid"]), (4, 4, True))
        p50 = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.5)
        self.assertEqual((len(p50["dropped_heads"]), len(p50["kept_heads"]) % 4), (4, 0))
        self.assertAlmostEqual(p50["head_reduction_ratio"], 0.5)
        pmin = mp.plan_width_pruning(self.IMP, n_kv_heads=4, target_head_keep_ratio=0.01)
        self.assertEqual((len(pmin["kept_heads"]), pmin["gqa_valid"]), (4, True))
        pfull = mp.plan_width_pruning(self.IMP, n_kv_heads=2, target_head_keep_ratio=1.0)
        self.assertEqual((pfull["dropped_heads"], pfull["head_reduction_ratio"]), ([], 0.0))
        a = mp.plan_width_pruning([0.5] * 8, n_kv_heads=2, target_head_keep_ratio=0.5)
        b = mp.plan_width_pruning([0.5] * 8, n_kv_heads=2, target_head_keep_ratio=0.5)
        self.assertEqual(a["dropped_heads"], b["dropped_heads"])
        for fn in (
            lambda: mp.plan_width_pruning([0.5] * 7, n_kv_heads=2),
            lambda: mp.plan_width_pruning(self.IMP, n_kv_heads=0),
            lambda: mp.plan_width_pruning(self.IMP, n_kv_heads=-2),
            lambda: mp.plan_width_pruning(self.IMP, n_kv_heads=True),
            lambda: mp.plan_width_pruning(self.IMP, n_kv_heads=1.5),
            lambda: mp.plan_width_pruning([float("nan")] * 8, n_kv_heads=4),
            lambda: mp.plan_width_pruning([1e30] * 8, n_kv_heads=4),
            lambda: mp.plan_width_pruning([0.5] * 8, n_kv_heads=4, target_head_keep_ratio=0.0),
        ):
            with self.assertRaises(mp.PruneError):
                fn()


class TestJsonAndCli(unittest.TestCase):
    def test_load_and_dump_strict(self):
        for bad in ('{"layer_importances": [0.5, 0.5], "layer_importances": [0.5]}', "[" * 200000 + "]" * 200000, '{"foo": 1}'):
            with self.assertRaises(mp.PruneError):
                mp.load_plan(bad)
        for bad in ('{"layer_importances": [1e400, 0.5]}', '{"layer_importances": [NaN, 0.5]}', '{"layer_importances": [Infinity, 0.5]}', '{"layer_importances": [-Infinity, 0.5]}'):
            with self.assertRaises(ValueError):
                mp.load_plan(bad)
        with self.assertRaises(ValueError):
            mp.dumps_strict({"x": float("nan")})

    def test_cli_roundtrips_and_errors(self):
        pd_in = json.dumps({"layer_importances": [0.9, 0.1, 0.8, 0.2, 0.7, 0.6]})
        r1 = _cli(pd_in, ["--json"])
        self.assertEqual(r1.returncode, 0, r1.stderr)
        p1 = json.loads(r1.stdout)
        self.assertEqual((p1["schema"], p1["kld_gate"], p1["dropped_layers"], p1["kept_layers"]), (mp.SCHEMA, "HOLD_UNVERIFIED", [2, 3], [0, 1, 4, 5]))
        rh = _cli(pd_in)
        self.assertEqual(rh.returncode, 0, rh.stderr)
        self.assertIn("depth pruning", rh.stdout)
        rw = _cli(json.dumps({"head_importances": [0.9, 0.1, 0.8, 0.2], "n_kv_heads": 2}), ["--json"])
        self.assertEqual(rw.returncode, 0, rw.stderr)
        pw = json.loads(rw.stdout)
        self.assertEqual((pw["kept_heads"], pw["gqa_valid"]), ([0, 2], True))
        rz = _cli(json.dumps({"layer_importances": [0.2, 0.9, 0.1, 0.4], "target_keep_ratio": 0.1, "protect_first": 0, "protect_last": 0}), ["--json"])
        self.assertEqual(rz.returncode, 0, rz.stderr)
        pz = json.loads(rz.stdout)
        self.assertEqual((pz["kept_layers"], pz["dropped_layers"], pz["est_speedup"]), ([1], [0, 2, 3], 4.0))

        for payload, needle, args, load_check in (
            ("not json at all", None, [], False),
            ('{"layer_importances": [0.5], "layer_importances": [0.6]}', "duplicate", [], False),
            (json.dumps({"layer_importances": [0.9, 0.5, 0.5, 0.8], "head_importances": [0.9, 0.1, 0.8, 0.2], "n_kv_heads": 2}), "not both", [], True),
            (json.dumps({"layer_importances": [0.9, 0.5, 0.5, 0.8], "target_keep_rato": 0.75}), "target_keep_rato", [], True),
            (json.dumps({"head_importances": [0.9, 0.1, 0.8, 0.2], "n_kv_heads": 2, "target_head_keep_rato": 0.5}), "target_head_keep_rato", [], True),
            (json.dumps({"layer_importances": [0.9, 0.5, 0.4, 0.3, 0.5, 0.8], "kld_measured": -0.5}), "non-negative", ["--json"], False),
        ):
            if load_check:
                with self.assertRaisesRegex(mp.PruneError, needle):
                    mp.load_plan(payload)
            pr = _cli(payload, args)
            self.assertEqual(pr.returncode, 2)
            self.assertTrue(pr.stderr.startswith("ERROR: "))
            if needle:
                self.assertIn(needle, pr.stderr)
            if not args:
                self.assertEqual(pr.stdout, "")

        rm = _cli_path("/nonexistent.json")
        self.assertEqual(rm.returncode, 2)
        self.assertTrue(rm.stderr.startswith("ERROR: "))
        with tempfile.TemporaryDirectory() as td:
            target, link, fifo = os.path.join(td, "real.json"), os.path.join(td, "link.json"), os.path.join(td, "pipe.json")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"layer_importances": [0.9, 0.5, 0.5, 0.8]}))
            os.symlink(target, link)
            rs = _cli_path(link)
            self.assertEqual((rs.returncode, rs.stdout), (2, ""))
            self.assertTrue(rs.stderr.startswith("ERROR: "))
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)
                rf = _cli_path(fifo, timeout=5)
                self.assertEqual(rf.returncode, 2)
                self.assertTrue(rf.stderr.startswith("ERROR: ") and "regular file" in rf.stderr)
            rd = _cli_path(td)
            self.assertEqual(rd.returncode, 2)
            self.assertTrue(rd.stderr.startswith("ERROR: ") and "regular file" in rd.stderr)


class TestSlimQVocabPruning(unittest.TestCase):
    # Mini BPE merge DAG:
    # Base atoms: 0..5 ("a","b","c","d","e","f"), special: 6, CJK atom: 7..8
    # Merges:
    #   (0, 1) -> 9  ("ab")
    #   (9, 2) -> 10 ("abc")
    #   (3, 4) -> 11 ("de")
    #   (10, 11) -> 12 ("abcde")
    #   (7, 8) -> 13 (CJK merged token)
    MERGES = [
        (0, 1, 9),
        (9, 2, 10),
        (3, 4, 11),
        (10, 11, 12),
        (7, 8, 13),
    ]

    def test_bpe_closure_transitive_and_mutation_rejection(self):
        # Keeping only deep merged token 12 must transitively pull in {0, 1, 2, 3, 4, 9, 10, 11, 12}
        res = mp.compute_bpe_closure(self.MERGES, [12], required_token_ids=[6], vocab_size=14)
        self.assertTrue(res["closure_valid"])
        self.assertEqual(res["closed_token_ids"], [0, 1, 2, 3, 4, 6, 9, 10, 11, 12])
        self.assertEqual(res["closure_added_ids"], [0, 1, 2, 3, 4, 9, 10, 11])
        self.assertEqual(res["kept_merges"], [[0, 1, 9], [9, 2, 10], [3, 4, 11], [10, 11, 12]])
        self.assertNotIn(13, res["closed_token_ids"])

        # Remapped merges stay strictly valid and closed in compact 0..K-1 ID space
        remapped_check = mp.validate_bpe_closure(
            res["remapped_merges"],
            list(range(len(res["closed_token_ids"]))),
            vocab_size=len(res["closed_token_ids"]),
            strict=True,
        )
        self.assertTrue(remapped_check["valid"])
        self.assertEqual(remapped_check["checked_merges"], 4)

        # Mutation test: removing ANY constituent merge parent from closed_token_ids MUST fail validation
        for parent in (0, 1, 2, 3, 4, 9, 10, 11):
            mutated = [tid for tid in res["closed_token_ids"] if tid != parent]
            report = mp.validate_bpe_closure(self.MERGES, mutated, vocab_size=14, strict=False)
            self.assertFalse(report["valid"], f"removing constituent parent {parent} should fail closure")
            self.assertTrue(any(parent in v["missing_parents"] for v in report["violations"]))
            with self.assertRaisesRegex(mp.PruneError, "BPE closure violated"):
                mp.validate_bpe_closure(self.MERGES, mutated, vocab_size=14, strict=True)

        # Mapping form of merges is also accepted
        mapping_res = mp.compute_bpe_closure({m: (l, r) for l, r, m in self.MERGES}, [10], vocab_size=14)
        self.assertEqual(mapping_res["closed_token_ids"], [0, 1, 2, 9, 10])

    def test_script_selection_and_zero_dequant_row_splicing(self):
        vocab = ["a", "b", "c", "d", "e", "f", "<|endoftext|>", "\u4e2d", "\u6587", "ab", "abc", "de", "abcde", "\u4e2d\u6587"]
        latin_ids = mp.select_tokens_by_script(vocab, allowed_scripts=("latin", "ascii", "common"))
        self.assertNotIn(7, latin_ids)
        self.assertNotIn(8, latin_ids)
        self.assertNotIn(13, latin_ids)
        self.assertIn(6, latin_ids)

        # Zero-dequant raw-block row splicing for Q4_K (QK=256, blk_bytes=144) with n_embd=512 (2 blocks/row = 288 B/row)
        n_embd, n_vocab = 512, 14
        row_nbytes = (n_embd // 256) * 144
        raw = b"".join(bytes([(tid * 17 + b) % 256 for b in range(row_nbytes)]) for tid in range(n_vocab))
        plan = mp.plan_vocab_pruning(
            merges=self.MERGES,
            keep_token_ids=[12],
            required_token_ids=[6],
            n_embd=n_embd,
            n_vocab=n_vocab,
            ggml_type="q4_k",
            tied_embeddings=True,
        )
        self.assertEqual(plan["schema"], mp.VOCAB_PRUNE_SCHEMA)
        self.assertTrue(plan["lossless_bpe_closure"])
        self.assertEqual(plan["splicing"]["pruned_vocab"], 10)
        self.assertEqual(plan["splicing"]["saved_total_bytes"], 4 * row_nbytes)
        self.assertTrue(plan["splicing"]["zero_dequant_eligible"])

        spliced = mp.splice_quantized_rows(
            raw,
            n_embd=n_embd,
            n_vocab=n_vocab,
            kept_token_ids=plan["closure"]["kept_token_ids"],
            ggml_type="q4_k",
        )
        self.assertEqual(len(spliced), 10 * row_nbytes)
        for new_idx, old_id in enumerate(plan["closure"]["kept_token_ids"]):
            expected_row = raw[old_id * row_nbytes:(old_id + 1) * row_nbytes]
            actual_row = spliced[new_idx * row_nbytes:(new_idx + 1) * row_nbytes]
            self.assertEqual(actual_row, expected_row)

        # Untied embeddings slice both token_embd.weight and output.weight
        untied = mp.plan_vocab_row_splicing(
            n_embd=512,
            n_vocab=14,
            kept_token_ids=[0, 1, 2, 6],
            ggml_type="q4_k",
            tied_embeddings=False,
            output_ggml_type="q6_k",
        )
        self.assertEqual([t["name"] for t in untied["tensors"]], ["token_embd.weight", "output.weight"])
        self.assertEqual(untied["saved_total_bytes"], 10 * (2 * 144 + 2 * 210))

        # CLI roundtrip for vocab pruning
        rv = _cli(json.dumps({
            "merges": self.MERGES,
            "keep_token_ids": [12],
            "required_token_ids": [6],
            "n_embd": 512,
            "n_vocab": 14,
            "ggml_type": "q4_k",
        }), ["--json"])
        self.assertEqual(rv.returncode, 0, rv.stderr)
        pv = json.loads(rv.stdout)
        self.assertEqual(pv["closure"]["kept_token_ids"], [0, 1, 2, 3, 4, 6, 9, 10, 11, 12])

    def test_vocab_pruning_fail_closed_validation(self):
        for fn in (
            # Non-block-aligned n_embd for Q4_K (QK=256)
            lambda: mp.plan_vocab_row_splicing(n_embd=300, n_vocab=10, kept_token_ids=[0, 1], ggml_type="q4_k"),
            # Cycle in BPE merge graph
            lambda: mp.compute_bpe_closure([(0, 1, 2), (2, 3, 0)], [2]),
            # Self-merge
            lambda: mp.compute_bpe_closure([(0, 1, 0)], [0]),
            # Conflicting merge parents
            lambda: mp.compute_bpe_closure([(0, 1, 2), (3, 4, 2)], [2]),
            # Out-of-range token ID
            lambda: mp.compute_bpe_closure([(0, 1, 2)], [99], vocab_size=10),
            # Wrong raw_tensor byte length
            lambda: mp.splice_quantized_rows(b"\x00" * 16, n_embd=256, n_vocab=4, kept_token_ids=[0, 1], ggml_type="q4_k"),
            # Duplicate kept_token_ids
            lambda: mp.plan_vocab_row_splicing(n_embd=256, n_vocab=4, kept_token_ids=[0, 0], ggml_type="q4_k"),
        ):
            with self.assertRaises(mp.PruneError):
                fn()


if __name__ == "__main__":
    unittest.main()
