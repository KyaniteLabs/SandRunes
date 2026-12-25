#!/usr/bin/env python3
"""Tests for SP-14 multi-arch MTP planner (sandrune.mtp_planner_sp14.v1)."""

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

from tools.sandrune import mtp_planner as mp  # noqa: E402

BASE_KW = dict(hidden_size=7168, vocab_size=129280, n_mtp_heads=2, weight_dtype="q8_0", share_embed=True, share_lm_head=True, share_compute_buf=True, vram_free_bytes=10**12)


def plan(**over):
    return mp.plan_mtp_attachment("deepseek2", **{**BASE_KW, **over})


def valid_meta(arch="deepseek2"):
    return {f"{arch}.mtp.num_heads": 1, f"{arch}.mtp.enorm": "f32", f"{arch}.mtp.hnorm": "f32", f"{arch}.mtp.eh_proj": "f16", f"{arch}.hidden_size": 7168, f"{arch}.vocab_size": 129280}


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "tools.sandrune.mtp_planner", *args], capture_output=True, text=True, cwd=_ts.REPO_ROOT)


class TestMtpPlanner(unittest.TestCase):
    def test_sharing_savings_and_receipt(self):
        shared = plan()
        unshared = plan(share_embed=False, share_lm_head=False)
        self.assertLess(shared["bytes"]["extra_weight_bytes"], unshared["bytes"]["extra_weight_bytes"])
        self.assertEqual(shared["bytes"]["extra_kv_bytes"], 0)
        self.assertGreater(plan(share_compute_buf=False)["bytes"]["extra_kv_bytes"], 0)
        b = shared["bytes"]
        self.assertEqual(b["total_extra_bytes"], b["extra_weight_bytes"] + b["extra_kv_bytes"])
        self.assertGreaterEqual(plan(vram_free_bytes=b["total_extra_bytes"])["bytes"]["vram_headroom_bytes"], 0)
        self.assertEqual((json.loads(json.dumps(shared, allow_nan=False)), shared["schema"]), (shared, mp.SCHEMA))

    def test_multi_arch_and_flags(self):
        for arch in ("qwen4", "qwen3", "deepseek2", "llama", "mistral", "gemma3", "minicpm5"):
            spec = mp.ARCH_SPECS[arch]
            r = mp.plan_mtp_attachment(arch, hidden_size=spec["hidden_size"], vocab_size=spec["vocab_size"], share_embed=spec["shared_embed_compatible"], share_lm_head=spec["shared_lm_head_compatible"], vram_free_bytes=10**12)
            self.assertEqual(r["arch"], arch)
        big = mp.plan_mtp_attachment("gemma3", hidden_size=3840, vocab_size=262208, vram_free_bytes=10**12)
        small = mp.plan_mtp_attachment("mistral", hidden_size=4096, vocab_size=32768, share_embed=False, share_lm_head=False, vram_free_bytes=10**12)
        self.assertTrue(any(f.startswith("--draft-vocab-limit") for f in big["serve_flags"]))
        self.assertFalse(any(f.startswith("--draft-vocab-limit") for f in small["serve_flags"]))
        flags = plan()["serve_flags"]
        self.assertIn("--spec-type draft-mtp", flags)
        self.assertIn("--draft-max 2", flags)
        self.assertTrue(mp.ARCH_SPECS["qwen4"]["native_mtp_supported"])
        self.assertFalse(mp.ARCH_SPECS["llama"]["native_mtp_supported"])
        llama = mp.ARCH_SPECS["llama"]
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment("llama", hidden_size=llama["hidden_size"], vocab_size=llama["vocab_size"], share_embed=True, vram_free_bytes=10**12)
        with self.assertRaises(ValueError):
            mp.plan_mtp_attachment("mistral", hidden_size=4096, vocab_size=32768, share_lm_head=True, vram_free_bytes=10**12)

    def test_metadata_validation(self):
        self.assertTrue(mp.validate_mtp_metadata(valid_meta(), "deepseek2")["ok"])
        for bad in ({"deepseek2.hidden_size": 7168}, {**valid_meta(), "deepseek2.vocab_size": 100}, {**valid_meta(), "deepseek2.hidden_size": 4096}, {**valid_meta(), "deepseek2.mtp.num_heads": 0}, [], "not a dict", None, 42):
            with self.subTest(bad=repr(bad)[:40]):
                with self.assertRaises(ValueError):
                    mp.validate_mtp_metadata(bad, "deepseek2")
        for key in ("deepseek2.mtp.num_heads", "deepseek2.hidden_size", "deepseek2.vocab_size"):
            for bad_val in (None, 1.0, "1", [], {}, True, False, 10**400, 0, -1):
                with self.subTest(key=key, bad_val=repr(bad_val)[:30]):
                    with self.assertRaises(ValueError):
                        mp.validate_mtp_metadata({**valid_meta(), key: bad_val}, "deepseek2")
        for key in ("deepseek2.mtp.enorm", "deepseek2.mtp.hnorm", "deepseek2.mtp.eh_proj"):
            for bad_val in (None, "", "   ", 123, [], {}, "f32\n", "f16\x00", "f32\x7f"):
                with self.subTest(key=key, bad_val=repr(bad_val)):
                    with self.assertRaises(ValueError):
                        mp.validate_mtp_metadata({**valid_meta(), key: bad_val}, "deepseek2")

    def test_hardening_and_weight_scaling(self):
        with self.assertRaises(ValueError) as ctx:
            plan(vram_free_bytes=100)
        self.assertIn("INFEASIBLE_MTP_VRAM", str(ctx.exception))
        with self.assertRaises(ValueError) as octx:
            plan(vram_free_bytes=10**400)
        self.assertNotIsInstance(octx.exception, OverflowError)
        self.assertEqual(plan(vram_free_bytes=1e308)["arch"], "deepseek2")
        for fn in (
            lambda: mp.plan_mtp_attachment("gpt4", hidden_size=1, vocab_size=1, vram_free_bytes=10**12),
            lambda: mp.plan_mtp_attachment("deepseek2\n", hidden_size=1, vocab_size=1, vram_free_bytes=10**12),
            lambda: plan(hidden_size=True),
            lambda: plan(vram_free_bytes=True),
            lambda: plan(vram_free_bytes=float("nan")),
            lambda: plan(vram_free_bytes=float("inf")),
            lambda: plan(hidden_size=10**400),
            lambda: plan(hidden_size=0),
            lambda: plan(vocab_size=-5),
            lambda: plan(n_mtp_heads=0),
            lambda: plan(vram_free_bytes=0),
            lambda: plan(weight_dtype="q9_9"),
        ):
            with self.assertRaises(ValueError):
                fn()
        for kw in ({"hidden_size": 7168.0}, {"hidden_size": "7168"}, {"vocab_size": 129280.0}, {"vocab_size": "129280"}, {"n_mtp_heads": 2.0}, {"n_mtp_heads": "2"}, {"n_mtp_heads": True}, {"vram_free_bytes": "1000000000000"}, {"vram_free_bytes": None}, {"share_embed": 1}, {"share_lm_head": "true"}, {"share_compute_buf": 0}, {"weight_dtype": 123}):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    plan(**kw)
        h, heads = 7168, 2
        for dtype, bpe in mp.WEIGHT_BYTES_PER_ELEM.items():
            r = plan(weight_dtype=dtype, share_embed=True, share_lm_head=True, share_compute_buf=True)
            exp = int(heads * ((4 * h * h + 8 * h * h) * bpe + (2 * h) * 4.0) + 2 * h * h * bpe + 2 * h * 4.0)
            with self.subTest(dtype=dtype):
                self.assertEqual((r["bytes"]["extra_weight_bytes"], r["bytes"]["total_extra_bytes"]), (exp, exp))
        self.assertGreater(plan(weight_dtype="f32")["bytes"]["extra_weight_bytes"], plan(weight_dtype="q4_0")["bytes"]["extra_weight_bytes"])
        spec = mp.get_arch_spec("deepseek2")
        spec["hidden_size"] = 999
        self.assertEqual(mp.ARCH_SPECS["deepseek2"]["hidden_size"], 7168)
        for bad in (None, 123, ["deepseek2"]):
            with self.assertRaises(ValueError):
                mp.get_arch_spec(bad)
        for raw in (b'{"deepseek2.hidden_size": 7168, "deepseek2.hidden_size": 7168}', b'{"deepseek2.hidden_size": 1e400}', b'{"deepseek2.hidden_size": 1' + b"0" * 400 + b"}", b'{"deepseek2.hidden_size": NaN}', b"\xef\xbb\xbf" + json.dumps(valid_meta()).encode("utf-8"), b"[1, 2, 3]"):
            with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
                fh.write(raw)
                path = fh.name
            try:
                with self.subTest(raw=raw[:50]):
                    with self.assertRaises(ValueError):
                        mp._read_json_strict(path)
            finally:
                os.unlink(path)

    def test_cli_roundtrip_and_errors(self):
        spec = mp.ARCH_SPECS["deepseek2"]
        p_json = _cli("plan", "--arch", "deepseek2", "--hidden-size", str(spec["hidden_size"]), "--vocab-size", str(spec["vocab_size"]), "--vram-free-bytes", "1000000000000", "--json")
        self.assertEqual(p_json.returncode, 0, p_json.stderr)
        r = json.loads(p_json.stdout)
        self.assertEqual(r["schema"], mp.SCHEMA)
        self.assertIn("--spec-type draft-mtp", r["serve_flags"])
        p_txt = _cli("plan", "--arch", "deepseek2", "--hidden-size", str(spec["hidden_size"]), "--vocab-size", str(spec["vocab_size"]), "--vram-free-bytes", "1000000000000")
        self.assertEqual(p_txt.returncode, 0, p_txt.stderr)
        self.assertIn("arch: deepseek2", p_txt.stdout)
        self.assertIn("serve_flags: --spec-type draft-mtp", p_txt.stdout)
        with self.assertRaises(ValueError):
            json.loads(p_txt.stdout)
        p_inf = _cli("plan", "--arch", "deepseek2", "--hidden-size", str(spec["hidden_size"]), "--vocab-size", str(spec["vocab_size"]), "--vram-free-bytes", "10")
        self.assertEqual(p_inf.returncode, 2)
        self.assertIn("INFEASIBLE_MTP_VRAM", p_inf.stderr)
        p_miss = _cli("validate", "--arch", "deepseek2", "--meta", "/nonexistent/x.json")
        self.assertEqual(p_miss.returncode, 2)
        self.assertTrue(p_miss.stderr.startswith("ERROR:"))
        with tempfile.TemporaryDirectory() as td:
            ok_p = os.path.join(td, "ok.json")
            with open(ok_p, "w", encoding="utf-8") as fh:
                json.dump(valid_meta(), fh)
            pv = _cli("validate", "--arch", "deepseek2", "--meta", ok_p, "--json")
            self.assertEqual(pv.returncode, 0, pv.stderr)
            self.assertTrue(json.loads(pv.stdout)["ok"])
            pt = _cli("validate", "--arch", "deepseek2", "--meta", ok_p)
            self.assertEqual(pt.returncode, 0, pt.stderr)
            self.assertIn("arch: deepseek2 ok=True", pt.stdout)
            for name, body in (("arr.json", "[1, 2, 3]"), ("bad.json", json.dumps({"deepseek2.vocab_size": 1})), ("nan.json", '{"deepseek2.hidden_size": NaN}')):
                bp = os.path.join(td, name)
                with open(bp, "w", encoding="utf-8") as fh:
                    fh.write(body)
                pr = _cli("validate", "--arch", "deepseek2", "--meta", bp)
                self.assertEqual(pr.returncode, 2)
                self.assertNotIn("Traceback", pr.stderr)
                if name != "nan.json":
                    self.assertTrue(pr.stderr.startswith("ERROR:"))


if __name__ == "__main__":
    unittest.main()
