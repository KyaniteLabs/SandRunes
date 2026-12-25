#!/usr/bin/env python3
"""Tests for SP-14 multi-arch MTP planner (sandrune.mtp_planner_sp14.v1)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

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

    def test_non_dict_meta_rejected(self):
        for bad in ([], "not a dict", None, 42):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    mp.validate_mtp_metadata(bad, "deepseek2")

    def test_strict_meta_int_and_value_checks(self):
        for key in ("deepseek2.mtp.num_heads", "deepseek2.hidden_size", "deepseek2.vocab_size"):
            for bad_val in (None, 1.0, "1", [], {}, True, False, 10**400, 0, -1):
                meta = valid_meta()
                meta[key] = bad_val
                with self.subTest(key=key, bad_val=repr(bad_val)[:30]):
                    with self.assertRaises(ValueError):
                        mp.validate_mtp_metadata(meta, "deepseek2")

        for key in ("deepseek2.mtp.enorm", "deepseek2.mtp.hnorm", "deepseek2.mtp.eh_proj"):
            for bad_val in (None, "", "   ", 123, [], {}, "f32\n", "f16\x00", "f32\x7f"):
                meta = valid_meta()
                meta[key] = bad_val
                with self.subTest(key=key, bad_val=repr(bad_val)):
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
        with self.assertRaises(ValueError) as ctx:
            plan(vram_free_bytes=10**400)
        self.assertNotIsInstance(ctx.exception, OverflowError)
        with self.assertRaises(ValueError):
            plan(hidden_size=10**400)
        # Valid finite float 1e308 is accepted.
        r = plan(vram_free_bytes=1e308)
        self.assertEqual(r["arch"], "deepseek2")

    def test_strict_plan_types_rejected(self):
        for kw in (
            {"hidden_size": 7168.0},
            {"hidden_size": "7168"},
            {"vocab_size": 129280.0},
            {"vocab_size": "129280"},
            {"n_mtp_heads": 2.0},
            {"n_mtp_heads": "2"},
            {"n_mtp_heads": True},
            {"vram_free_bytes": "1000000000000"},
            {"vram_free_bytes": None},
            {"share_embed": 1},
            {"share_lm_head": "true"},
            {"share_compute_buf": 0},
            {"weight_dtype": 123},
        ):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    plan(**kw)

    def test_head_bytes_scaled_by_weight_dtype_bpe(self):
        hidden_i = 7168
        heads_i = 2
        for dtype, bpe in mp.WEIGHT_BYTES_PER_ELEM.items():
            r = plan(weight_dtype=dtype, share_embed=True, share_lm_head=True, share_compute_buf=True)
            expected_head = heads_i * ((4 * hidden_i * hidden_i + 8 * hidden_i * hidden_i) * bpe + (2 * hidden_i) * 4.0)
            expected_eh_proj = 2 * hidden_i * hidden_i * bpe
            expected_norms = 2 * hidden_i * 4.0
            expected_total = int(expected_head + expected_eh_proj + expected_norms)
            with self.subTest(dtype=dtype):
                self.assertEqual(r["bytes"]["extra_weight_bytes"], expected_total)
                self.assertEqual(r["bytes"]["total_extra_bytes"], expected_total)
        f32_bytes = plan(weight_dtype="f32")["bytes"]["extra_weight_bytes"]
        q4_bytes = plan(weight_dtype="q4_0")["bytes"]["extra_weight_bytes"]
        self.assertGreater(f32_bytes, q4_bytes)

    def test_get_arch_spec_returns_copy_and_requires_str(self):
        spec = mp.get_arch_spec("deepseek2")
        spec["hidden_size"] = 999
        self.assertEqual(mp.ARCH_SPECS["deepseek2"]["hidden_size"], 7168)
        for bad in (None, 123, ["deepseek2"]):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    mp.get_arch_spec(bad)

    def test_read_json_strict_hardening(self):
        bad_payloads = [
            b'{"deepseek2.hidden_size": 7168, "deepseek2.hidden_size": 7168}',
            b'{"deepseek2.hidden_size": 1e400}',
            b'{"deepseek2.hidden_size": ' + b'1' + b'0' * 400 + b'}',
            b'{"deepseek2.hidden_size": NaN}',
            b'\xef\xbb\xbf' + json.dumps(valid_meta()).encode("utf-8"),
            b'[1, 2, 3]',
        ]
        for raw in bad_payloads:
            with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
                fh.write(raw)
                path = fh.name
            try:
                with self.subTest(raw=raw[:50]):
                    with self.assertRaises(ValueError):
                        mp._read_json_strict(path)
            finally:
                os.unlink(path)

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
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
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

        proc_txt = self._run(
            "plan",
            "--arch", "deepseek2",
            "--hidden-size", str(spec["hidden_size"]),
            "--vocab-size", str(spec["vocab_size"]),
            "--vram-free-bytes", "1000000000000",
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        self.assertIn("arch: deepseek2", proc_txt.stdout)
        self.assertIn("serve_flags: --spec-type draft-mtp", proc_txt.stdout)
        with self.assertRaises(ValueError):
            json.loads(proc_txt.stdout)

    def test_cli_validate_json_roundtrip(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(valid_meta(), fh)
            path = fh.name
        try:
            proc = self._run("validate", "--arch", "deepseek2", "--meta", path, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["ok"])
            proc_txt = self._run("validate", "--arch", "deepseek2", "--meta", path)
            self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
            self.assertIn("arch: deepseek2 ok=True", proc_txt.stdout)
        finally:
            os.unlink(path)

    def test_cli_exit2_on_non_dict_meta(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write("[1, 2, 3]")
            path = fh.name
        try:
            proc = self._run("validate", "--arch", "deepseek2", "--meta", path)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertTrue(proc.stderr.startswith("ERROR:"))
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
