#!/usr/bin/env python3
"""Tests for SP-14 multi-arch MTP planner (sandrune.mtp_planner_sp14.v1)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.sandrune import mtp_planner as mp  # noqa: E402

BASE_KW = dict(
    hidden_size=7168,
    vocab_size=129280,
    n_mtp_heads=2,
    weight_dtype="q8_0",
    share_embed=True,
    share_lm_head=True,
    share_compute_buf=True,
    vram_free_bytes=10**12,
)


def plan(**over):
    kw = dict(BASE_KW)
    kw.update(over)
    return mp.plan_mtp_attachment("deepseek2", **kw)


def valid_meta(arch="deepseek2"):
    return {
        "%s.mtp.num_heads" % arch: 1,
        "%s.mtp.enorm" % arch: "f32",
        "%s.mtp.hnorm" % arch: "f32",
        "%s.mtp.eh_proj" % arch: "f16",
        "%s.hidden_size" % arch: 7168,
        "%s.vocab_size" % arch: 129280,
    }


class TestSharingSavings(unittest.TestCase):
    def test_shared_embed_and_lm_head_save_bytes(self):
        shared = plan()
        unshared = plan(share_embed=False, share_lm_head=False)
        self.assertLess(
            shared["bytes"]["extra_weight_bytes"], unshared["bytes"]["extra_weight_bytes"]
        )

    def test_shared_compute_buf_zeroes_kv(self):
        shared = plan()
        unshared = plan(share_compute_buf=False)
        self.assertEqual(shared["bytes"]["extra_kv_bytes"], 0)
        self.assertGreater(unshared["bytes"]["extra_kv_bytes"], 0)

    def test_total_equals_weight_plus_kv(self):
        r = plan()
        b = r["bytes"]
        self.assertEqual(
            b["total_extra_bytes"], b["extra_weight_bytes"] + b["extra_kv_bytes"]
        )

    def test_vram_headroom_nonnegative(self):
        r = plan(vram_free_bytes=plan()["bytes"]["total_extra_bytes"])
        self.assertGreaterEqual(r["bytes"]["vram_headroom_bytes"], 0)

    def test_receipt_is_strict_json(self):
        r = plan()
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertEqual(r["schema"], mp.SCHEMA)


class TestMultiArch(unittest.TestCase):
    def test_all_known_archs_plan(self):
        for arch in ("qwen4", "qwen3", "deepseek2", "llama", "mistral", "gemma3", "minicpm5"):
            spec = mp.ARCH_SPECS[arch]
            r = mp.plan_mtp_attachment(
                arch,
                hidden_size=spec["hidden_size"],
                vocab_size=spec["vocab_size"],
                share_embed=spec["shared_embed_compatible"],
                share_lm_head=spec["shared_lm_head_compatible"],
                vram_free_bytes=10**12,
            )
            self.assertEqual(r["arch"], arch)

    def test_draft_vocab_limit_for_big_vocab(self):
        r = mp.plan_mtp_attachment(
            "gemma3", hidden_size=3840, vocab_size=262208, vram_free_bytes=10**12
        )
        self.assertTrue(any(f.startswith("--draft-vocab-limit") for f in r["serve_flags"]))
        r2 = mp.plan_mtp_attachment(
            "mistral",
            hidden_size=4096,
            vocab_size=32768,
            share_embed=False,
            share_lm_head=False,
            vram_free_bytes=10**12,
        )
        self.assertFalse(any(f.startswith("--draft-vocab-limit") for f in r2["serve_flags"]))

    def test_serve_flags_present(self):
        r = plan()
        self.assertIn("--spec-type draft-mtp", r["serve_flags"])
        self.assertIn("--draft-max 2", r["serve_flags"])

    def test_sharing_guards_reject_unsafe_arch(self):
        spec = mp.ARCH_SPECS["llama"]
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment(
                "llama",
                hidden_size=spec["hidden_size"],
                vocab_size=spec["vocab_size"],
                share_embed=True,
                vram_free_bytes=10**12,
            )
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment(
                "mistral",
                hidden_size=4096,
                vocab_size=32768,
                share_lm_head=True,
                vram_free_bytes=10**12,
            )

    def test_native_mtp_flag_matches_catalog(self):
        self.assertTrue(mp.ARCH_SPECS["qwen4"]["native_mtp_supported"])
        self.assertFalse(mp.ARCH_SPECS["llama"]["native_mtp_supported"])


class TestMetadataValidation(unittest.TestCase):
    def test_valid_metadata_passes(self):
        r = mp.validate_mtp_metadata(valid_meta(), "deepseek2")
        self.assertTrue(r["ok"])

    def test_missing_keys_fails_closed(self):
        meta = {"deepseek2.hidden_size": 7168}
        with self.assertRaises(ValueError):
            mp.validate_mtp_metadata(meta, "deepseek2")

    def test_mismatched_vocab_fails_closed(self):
        meta = valid_meta()
        meta["deepseek2.vocab_size"] = 100
        with self.assertRaises(ValueError):
            mp.validate_mtp_metadata(meta, "deepseek2")

    def test_mismatched_hidden_fails_closed(self):
        meta = valid_meta()
        meta["deepseek2.hidden_size"] = 4096
        with self.assertRaises(ValueError):
            mp.validate_mtp_metadata(meta, "deepseek2")

    def test_bad_head_count_fails_closed(self):
        meta = valid_meta()
        meta["deepseek2.mtp.num_heads"] = 0
        with self.assertRaises(ValueError):
            mp.validate_mtp_metadata(meta, "deepseek2")


class TestHardening(unittest.TestCase):
    def test_infeasible_vram_raises(self):
        with self.assertRaises(ValueError) as ctx:
            plan(vram_free_bytes=100)
        self.assertIn("INFEASIBLE_MTP_VRAM", str(ctx.exception))

    def test_unknown_arch_rejected(self):
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment("gpt4", hidden_size=1, vocab_size=1, vram_free_bytes=10**12)

    def test_bool_rejected(self):
        with self.assertRaises(ValueError):
            plan(hidden_size=True)
        with self.assertRaises(ValueError):
            plan(vram_free_bytes=True)

    def test_nan_inf_rejected(self):
        with self.assertRaises(ValueError):
            plan(vram_free_bytes=float("nan"))
        with self.assertRaises(ValueError):
            plan(vram_free_bytes=float("inf"))

    def test_overflow_10_400_rejected(self):
        with self.assertRaises(OverflowError):
            plan(vram_free_bytes=10**400)

    def test_nonpositive_dims_rejected(self):
        with self.assertRaises(ValueError):
            plan(hidden_size=0)
        with self.assertRaises(ValueError):
            plan(vocab_size=-5)
        with self.assertRaises(ValueError):
            plan(n_mtp_heads=0)
        with self.assertRaises(ValueError):
            plan(vram_free_bytes=0)

    def test_control_char_in_arch_rejected(self):
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment(
                "deepseek2\n", hidden_size=1, vocab_size=1, vram_free_bytes=10**12
            )

    def test_unknown_dtype_rejected(self):
        with self.assertRaises(ValueError):
            plan(weight_dtype="q9_9")


class TestCLI(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "tools.sandrune.mtp_planner", *args],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        )

    def test_cli_plan_json_roundtrip(self):
        spec = mp.ARCH_SPECS["deepseek2"]
        proc = self._run(
            "plan",
            "--arch", "deepseek2",
            "--hidden-size", str(spec["hidden_size"]),
            "--vocab-size", str(spec["vocab_size"]),
            "--vram-free-bytes", "1000000000000",
            "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        r = json.loads(proc.stdout)
        self.assertEqual(r["schema"], mp.SCHEMA)
        self.assertIn("--spec-type draft-mtp", r["serve_flags"])

    def test_cli_validate_json_roundtrip(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(valid_meta(), fh)
            path = fh.name
        try:
            proc = self._run("validate", "--arch", "deepseek2", "--meta", path, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["ok"])
        finally:
            os.unlink(path)

    def test_cli_exit2_on_bad_meta(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"deepseek2.vocab_size": 1}, fh)
            path = fh.name
        try:
            proc = self._run("validate", "--arch", "deepseek2", "--meta", path)
            self.assertEqual(proc.returncode, 2)
            self.assertTrue(proc.stderr.startswith("ERROR:"))
        finally:
            os.unlink(path)

    def test_cli_exit2_on_missing_file(self):
        proc = self._run("validate", "--arch", "deepseek2", "--meta", "/nonexistent/x.json")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("ERROR:"))

    def test_cli_exit2_on_nan_json_constant(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write('{"deepseek2.hidden_size": NaN}')
            path = fh.name
        try:
            proc = self._run("validate", "--arch", "deepseek2", "--meta", path)
            self.assertEqual(proc.returncode, 2)
        finally:
            os.unlink(path)

    def test_cli_exit2_on_infeasible_vram(self):
        spec = mp.ARCH_SPECS["deepseek2"]
        proc = self._run(
            "plan",
            "--arch", "deepseek2",
            "--hidden-size", str(spec["hidden_size"]),
            "--vocab-size", str(spec["vocab_size"]),
            "--vram-free-bytes", "10",
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("INFEASIBLE_MTP_VRAM", proc.stderr)


if __name__ == "__main__":
    unittest.main()
