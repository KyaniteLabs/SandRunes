#!/usr/bin/env python3
"""Unit tests for v0.9.1 inference-optimisation levers in SandRunes."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import model_recommender as mr  # noqa: E402
import roofline_ceiling as rc  # noqa: E402
import serve_recipes as sr  # noqa: E402

MUSE_SERVE_META = [
    ("general.architecture", 8, "muse_glimmer"), ("muse_glimmer.block_count", 4, 52),
    ("muse_glimmer.embedding_length", 4, 6656), ("muse_glimmer.attention.head_count", 4, 52),
    ("muse_glimmer.attention.head_count_kv", 4, 4), ("muse_glimmer.attention.key_length", 4, 128),
    ("muse_glimmer.attention.value_length", 4, 128), ("muse_glimmer.attention.sliding_window", 4, 1024),
    ("muse_glimmer.full_attention_interval", 4, 4),
]
MUSE_META_DICT = {k: v for k, _t, v in MUSE_SERVE_META}
LARGE_META = {
    "general.architecture": "llama", "llama.block_count": 64, "llama.embedding_length": 8192,
    "llama.attention.head_count": 64, "llama.attention.head_count_kv": 8,
    "llama.attention.key_length": 128, "llama.attention.value_length": 128,
}
PASS_Q = {"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.97}
FAIL_Q = {"kld": 0.90, "ppl_delta_pct": 0.2, "niah": 0.97}


def _load_cli():
    return _ts.load_cli_module("sandrune_cli_levers_test")


def _write_gguf(path: Path, *, meta: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int]]) -> None:
    kv = {k: (vt, v) for k, vt, v in meta}
    ts = [(name, dims, gtype, 0) for name, dims, gtype in tensors]
    buf = bytearray(b"GGUF" + __import__("struct").pack("<IQQ", 3, len(ts), len(kv)))
    for k, (vt, v) in kv.items():
        buf += _ts.pack_gguf_str(k) + __import__("struct").pack("<I", vt) + _ts.pack_gguf_value(vt, v)
    off = 0
    for name, dims, gtype in tensors:
        buf += _ts.pack_gguf_str(name) + __import__("struct").pack("<I", len(dims))
        for d in dims:
            buf += __import__("struct").pack("<Q", d)
        buf += __import__("struct").pack("<IQ", gtype, off)
        off += rc._tensor_nbytes(dims, gtype)
    path.write_bytes(bytes(buf))


def _spec_cfg(**over) -> dict:
    cfg = {"ctx": 8192, "kv_type": "f16", "w_scale": 1.0, "spec": {"n_draft": 4, "acceptance": 0.65, "draft_body_gib": 1.60, "draft_head_gib": 0.70, "draft_vocab": 32768, "draft_params_b": 0.8, "draft_sync_ms": 0.5, "draft_kv_mb": 24.0}}
    cfg.update(over)
    return cfg


def _make_fake_srv(root: Path) -> dict[str, str]:
    bd = root / "bin"
    bd.mkdir(exist_ok=True)
    srv = bd / "llama-server"
    srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    srv.chmod(0o755)
    return {"SANDRUNE_BIN_DIR": str(bd)}


class TestInferenceOptimisationLevers(unittest.TestCase):
    def test_exact_gguf_tensor_ceiling_dense_moe_ple_and_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, dp = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf", root / "Muse-Glimmer-1.5-DFlash2.gguf"
            _write_gguf(mp, meta=MUSE_SERVE_META, tensors=[("blk.0.attn_q.weight", (4096, 4096), 12), ("output.weight", (4096, 131072), 14), ("v.blk.0.attn.weight", (1024, 1024), 1)])
            _write_gguf(dp, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (4096, 4096), 1)])
            res = rc.compute_gguf_ceiling(mp, bw_gbs=120.0, ctx=8192, kv_type="auto", draft_path=dp, accept_len=4.0)
            self.assertEqual((res["arch"], res["n_vocab"], res["kv_type"]), ("muse_glimmer", 131072, "f16"))
            self.assertTrue(res["kv_full_gib"] < 0.35 and res["vision_gb"] > 0.0 and res["decode_ceiling_tps"] is not None and res["speculative"]["shared_lm_head"])
            rp = rc.compute_gguf_ceiling(mp, bw_gbs=120.0, ctx=8192, kv_type="auto", draft_path=dp, accept_len=4.0, draft_vocab_limit=32768)
            self.assertTrue(rp["speculative"]["draft_step_gb"] < res["speculative"]["draft_step_gb"] and rp["speculative"]["spec_ceiling_tps"] > res["speculative"]["spec_ceiling_tps"])

            qp, qdp = root / "qwen4-ple.gguf", root / "dflash.gguf"
            _write_gguf(qp, meta=[("general.architecture", 8, "qwen4"), ("qwen4.block_count", 4, 4), ("qwen4.embedding_length", 4, 2048), ("qwen4.attention.head_count", 4, 16), ("qwen4.attention.head_count_kv", 4, 4), ("qwen4.attention.key_length", 4, 128), ("qwen4.attention.value_length", 4, 128), ("qwen4.expert_count", 4, 8), ("qwen4.expert_used_count", 4, 2)],
                        tensors=[("blk.0.attn_q.weight", (4096, 4096), 12), ("token_embd_norm.weight", (2048,), 0), ("token_embd_proj.weight", (2048, 256), 1), ("blk.0.ffn_gate_exps.weight", (2048, 512, 8), 12), ("output.weight", (2048, 131072), 14), ("token_embd.weight", (2048, 131072), 12), ("per_layer_token_embd.weight", (4096, 262144), 1), ("blk.0.per_layer_token_embd.weight", (1024, 131072), 1), ("aux.token_embd.weight", (512, 131072), 1)])
            _write_gguf(qdp, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (2048, 2048), 1)])
            qr = rc.compute_gguf_ceiling(qp, bw_gbs=120.0, ctx=8192, kv_type="q8_0", draft_path=qdp, accept_len=3.0)
            self.assertEqual((qr["dense_gb"], qr["ple_embd_gb"]), (round((9_437_184 + 8_192 + 1_048_576) / 1e9, 3), round((2_147_483_648 + 268_435_456 + 134_217_728) / 1e9, 3)))
            self.assertTrue(qr["bytes_per_token_gb"] < 0.5 and qr["decode_ceiling_tps"] > 200.0 and qr["speculative"]["bytes_per_emitted_token_gb"] < 0.5)

    def test_kv_auto_abba_wired_limit_and_cli_ceiling(self) -> None:
        kv, gib, rsn = rc.recommend_serve_kv_type(MUSE_META_DICT, 11.82, 16384, 18.0, requested_kv="auto")
        self.assertTrue(kv == "f16" and rsn == "auto_tiny_kv_f16" and gib < 0.60)
        kv2, gib2, rsn2 = rc.recommend_serve_kv_type(LARGE_META, 20.0, 32768, 48.0, requested_kv="auto")
        self.assertTrue(kv2 == "q8_0" and rsn2 == "auto_q8_0" and gib2 > 0.50)
        hw = mr.build_hardware_profile(vk={"device": "Apple M4", "driver": "Metal", "coopmat": True}, mem={"total": 24.0, "available": 20.0}, vram_guard={"backend": "none", "free_gib": None, "total_gib": None}, platform_name="darwin")
        picks = [c for c in mr.recommend_models(hw, task="coding", min_tps=5.0, ctx=8192, kv_type="auto", top=10)["recommendations"] if c.get("model_id") == "muse-glimmer-1.5-30b" or "muse-glimmer-1.5" in str(c.get("name", "")).lower()]
        self.assertTrue(picks and picks[0]["kv_type"] == "f16")

        win = rc.evaluate_abba_dominance({"pp512": 100.0, "tg64": 20.0}, {"pp512": 100.5, "tg64": 23.0}, {"pp512": 99.8, "tg64": 23.4}, {"pp512": 100.2, "tg64": 20.4})
        self.assertTrue(win["verdict"] == "PASS_WIN" and win["metrics"]["tg64"]["status"] == "WIN" and win["metrics"]["tg64"]["beats_both_controls"])
        hold = rc.evaluate_abba_dominance({"tg64": 24.0}, {"tg64": 23.0}, {"tg64": 23.2}, {"tg64": 20.0})
        self.assertTrue(hold["verdict"] == "HOLD_NO_DOMINANCE" and not hold["metrics"]["tg64"]["beats_both_controls"])
        fail = rc.evaluate_abba_dominance({"pp512": 100.0, "tg64": 20.0}, {"pp512": 94.0, "tg64": 22.0}, {"pp512": 95.0, "tg64": 22.5}, {"pp512": 100.0, "tg64": 20.1})
        self.assertTrue(fail["verdict"] == "FAIL_REGRESSION" and fail["metrics"]["pp512"]["status"] == "REGRESSION")

        with mock.patch.object(rc.sys, "platform", "darwin"):
            with mock.patch.object(rc.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout="0\n")):
                i1 = rc.get_macos_iogpu_wired_limit(16.0)
            self.assertEqual((i1["configured_mb"], i1["is_default"], i1["effective_gib"], i1["recommended_max_mb"]), (0, True, 12.0, 14336))
            with mock.patch.object(rc.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout="14336\n")):
                i2 = rc.get_macos_iogpu_wired_limit(16.0)
            self.assertEqual((i2["is_default"], i2["effective_gib"]), (False, 14.0))
        with mock.patch.object(rc.sys, "platform", "linux"):
            self.assertIsNone(rc.get_macos_iogpu_wired_limit(16.0))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, dp = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf", root / "Muse-DFlash2.gguf"
            _write_gguf(mp, meta=MUSE_SERVE_META, tensors=[("blk.0.attn_q.weight", (4096, 4096), 12), ("output.weight", (4096, 65536), 14)])
            _write_gguf(dp, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (4096, 4096), 1)])
            p = _ts.run_cli(["ceiling", str(mp), "--draft-model", str(dp), "--draft-vocab-limit", "16384", "--bw-gbs", "120", "--json"])
            pl = json.loads(p.stdout)
            self.assertEqual((p.returncode, pl["kv_type"], pl["speculative"]["draft_vocab_limit"]), (0, "f16", 16384), p.stderr)
            pb = _ts.run_cli(["serve", str(mp), "--alias", "muse-test", "--draft-vocab-limit", "32768", "--dry-run"])
            self.assertTrue(pb.returncode != 0 and "--draft-vocab-limit requires --draft-model" in pb.stderr)
            env = _make_fake_srv(root)
            po = _ts.run_cli(["serve", str(mp), "--alias", "muse-test", "--draft-model", str(dp), "--draft-vocab-limit", "32768", "--dry-run"], env=env)
            self.assertTrue(po.returncode == 0 and "SANDRUNE_DRAFT_VOCAB_LIMIT=32768" in po.stdout and '"-ctk" "f16" "-ctv" "f16"' in po.stdout, po.stderr)
            pe = _ts.run_cli(["serve", str(mp), "--alias", "muse-test", "--draft-model", str(dp), "--spec-type", "draft-eagle3", "--draft-vocab-limit", "16384", "--dry-run"], env=env)
            self.assertTrue(pe.returncode == 0 and "SANDRUNE_DRAFT_VOCAB_LIMIT=16384" in pe.stdout and '"--spec-type" "draft-eagle3"' in pe.stdout, pe.stderr)


class TestServePlannersAndCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name).resolve()
        cls.model, cls.moe_model, cls.draft, cls.policy = root / "Muse-Glimmer-1.5-30B-IQ3_S.gguf", root / "moe.gguf", root / "draft.gguf", root / "kv.skvp"
        tensors = [("blk.0.attn_q.weight", (4096, 4096), 12), ("output.weight", (4096, 65536), 14)]
        _write_gguf(cls.model, meta=MUSE_SERVE_META, tensors=tensors)
        _write_gguf(cls.moe_model, meta=MUSE_SERVE_META + [("muse_glimmer.expert_count", 4, 64)], tensors=tensors)
        _write_gguf(cls.draft, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (4096, 4096), 1)])
        cls.policy.write_bytes(b"SKVP")
        cls.env = _make_fake_srv(root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _serve(self, *extra: str, model: Path | None = None, env_override: dict[str, str] | None = None):
        return _ts.run_cli(["serve", str(model or self.model), "--alias", "t", "--dry-run", *extra], env={**self.env, **(env_override or {})})

    @staticmethod
    def _argv(proc) -> list[str]:
        return [t.strip('"') for t in next(ln for ln in proc.stdout.splitlines() if ln.startswith("ExecStart="))[10:].split(" ")]

    def test_pure_serve_planners(self) -> None:
        self.assertEqual((rc.plan_serve_parallel(16384, 1), rc.plan_serve_parallel(16384, 16), rc.plan_serve_parallel(2048, 8)), (1, 16, 8))
        for bad in (0, -1, 17):
            with self.assertRaises(ValueError):
                rc.plan_serve_parallel(16384, bad)
        with self.assertRaisesRegex(ValueError, "per slot"):
            rc.plan_serve_parallel(1024, 8)
        self.assertEqual(rc.plan_serve_cache_ram(40.0, "auto"), (2048, "auto_bounded"))
        self.assertEqual(rc.plan_serve_cache_ram(1.5, "auto"), (768, "auto_bounded"))
        self.assertEqual(rc.plan_serve_cache_ram(1.5, None)[1], "auto_bounded")
        self.assertEqual(rc.plan_serve_cache_ram(0.4, "auto"), (0, "auto_off_no_headroom"))
        self.assertEqual(rc.plan_serve_cache_ram(-3.0, "auto"), (0, "auto_off_no_headroom"))
        self.assertEqual((rc.plan_serve_cache_ram(0.0, 0), rc.plan_serve_cache_ram(2.0, "512")), ((0, "explicit_off"), (512, "explicit")))
        for args, pat in (((1.0, -1), "unbounded"), ((1.0, 2048), "exceeds the safe headroom"), ((1.0, "lots"), ".")):
            with self.assertRaisesRegex(ValueError, pat):
                rc.plan_serve_cache_ram(*args)
        self.assertAlmostEqual(rc.serve_headroom_gib(10.0, 0.5, 12.0), 1.0, places=6)
        self.assertLess(rc.serve_headroom_gib(12.0, 0.5, 12.0), 0.0)
        self.assertAlmostEqual(rc.serve_headroom_gib(30.0, 5.0, 16.0, host_only_budget=True), 13.5, places=6)
        base = rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16")
        self.assertEqual(rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16", n_seq=1), base)
        self.assertGreater(rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16", n_seq=4, ubatch=128), base * 0.9)
        self.assertGreater(rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16", n_seq=8, ubatch=128), rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16", n_seq=2, ubatch=128))
        self.assertEqual(rc.estimate_gguf_kv_gib(MUSE_META_DICT, 2048, "f16", n_seq=16), rc.estimate_gguf_kv_gib(MUSE_META_DICT, 2048, "f16", n_seq=32))
        self.assertEqual(rc.recommend_serve_kv_type(MUSE_META_DICT, 11.0, 16384, 18.0, requested_kv="auto", n_seq=16, ubatch=1024)[0], "q8_0")

    def test_serve_cli_flags_cors_and_invalid_inputs(self) -> None:
        pd = self._serve()
        self.assertEqual(pd.returncode, 0, pd.stderr)
        argv = self._argv(pd)
        for fl, val in (("-np", "1"), ("-ub", "512"), ("-fa", "on"), ("--load-mode", "mmap" if sys.platform == "darwin" else "dio"), ("--cors-origins", "localhost")):
            self.assertEqual(argv[argv.index(fl) + 1], val, fl)
        for fl in ("--jinja", "--no-ui", "--no-context-shift"):
            self.assertIn(fl, argv)
        self.assertNotIn("--context-shift", argv)
        cache = int(argv[argv.index("--cache-ram") + 1])
        self.assertTrue(0 <= cache <= rc.SERVE_CACHE_RAM_AUTO_CAP_MIB and f"INFO: prompt cache --cache-ram {cache} MiB" in pd.stderr and "slots=1" in pd.stderr)

        pf = self._serve("--parallel", "4", "--ctx", "16384", "--batch-size", "1024", "--ubatch-size", "256", "--cache-ram", "64", "--cache-reuse", "256", "--cache-idle-slots", "--ctx-checkpoints", "8", "--ctx-overflow", "shift", "--kv-policy", str(self.policy), "--draft-model", str(self.draft), "--spec-draft-n-max", "15", "--spec-draft-n-min", "2", "--spec-draft-p-min", "0.5", "--spec-draft-ubatch", "64", "--spec-draft-threads", "4")
        af = self._argv(pf)
        for fl, val in (("-np", "4"), ("-b", "1024"), ("-ub", "256"), ("--cache-ram", "64"), ("--cache-reuse", "256"), ("--ctx-checkpoints", "8"), ("--spec-draft-n-max", "15"), ("--spec-draft-n-min", "2"), ("--spec-draft-p-min", "0.5"), ("--spec-draft-n-ubatch", "64"), ("--spec-draft-threads", "4")):
            self.assertEqual(af[af.index(fl) + 1], val, fl)
        self.assertTrue("--cache-idle-slots" in af and "--context-shift" in af and "--no-context-shift" not in af and f"SANDRUNE_KV_POLICY={self.policy}" in pf.stdout and "ctx/slot=4096" in pf.stderr)

        for label, extra, env_ov, exp_ctk, err_in in (
            ("legacy", ("--ctx", "32768"), None, "q8_0", None),
            ("off", ("--ctx", "32768"), {"SANDRUNE_KV_AUTO_POLICY": "0"}, "q8_0", None),
            ("on", ("--ctx", "32768"), {"SANDRUNE_KV_AUTO_POLICY": json.dumps(PASS_Q)}, None, "KV policy plan: auto -> "),
            ("fail", ("--ctx", "32768"), {"SANDRUNE_KV_AUTO_POLICY": json.dumps(FAIL_Q)}, "f16", "(auto_quality_gate_f16)"),
            ("explicit", ("--ctx", "32768", "--kv-type", "q4_0"), {"SANDRUNE_KV_AUTO_POLICY": json.dumps(PASS_Q)}, "q4_0", "WARN: explicit --kv-type q4_0 wins"),
        ):
            p = self._serve(*extra, env_override=env_ov)
            self.assertEqual(p.returncode, 0, p.stderr)
            av = self._argv(p)
            if exp_ctk:
                self.assertEqual(av[av.index("-ctk") + 1], exp_ctk, label)
            else:
                self.assertIn(av[av.index("-ctk") + 1], ("q8_0", "q4_0", "iq4_nl") if sys.platform == "darwin" else ("sph3_kv", "iq4_nl"))
                self.assertEqual(av[av.index("-ctv") + 1], av[av.index("-ctk") + 1])
                self.assertTrue("quality gate: PASS" in p.stderr and "INFO: KV-16 auto-policy" in p.stderr)
            if err_in:
                self.assertIn(err_in, p.stderr)
            else:
                self.assertNotIn("KV policy plan:", p.stderr)
        pb = self._serve("--ctx", "32768", env_override={"SANDRUNE_KV_AUTO_POLICY": "1"})
        self.assertTrue(pb.returncode != 0 and "ERROR: SANDRUNE_KV_AUTO_POLICY must be 0/off or a JSON quality budget" in pb.stderr)

        self.assertIn("--context-shift", self._argv(self._serve("--ctx-shift")))
        self.assertIn("conflicts", self._serve("--ctx-shift", "--ctx-overflow", "error").stderr)
        pm = self._argv(self._serve("--cache-ram", "64", "--no-cache-idle-slots", "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.25", model=self.moe_model))
        self.assertTrue("--no-cache-idle-slots" in pm and pm[pm.index("--moe-cache-mib") + 1] == "512" and pm[pm.index("--moe-cache-cpu-share") + 1] == "0.25")

        for host in ("127.0.0.1", "127.0.0.2", "::1", "localhost"):
            self.assertEqual((av := self._argv(self._serve("--host", host)))[av.index("--cors-origins") + 1], "localhost")
        self.assertEqual((av := self._argv(self._serve("--cors-origins", "https://a.example,https://b.example")))[av.index("--cors-origins") + 1], "https://a.example,https://b.example")
        self.assertNotIn("--cors-origins", self._argv(self._serve("--host", "0.0.0.0")))

        bad_cases = (
            (("--cache-ram", "-1"), "unbounded"), (("--cache-ram", "lots"), "invalid --cache-ram"),
            (("--cache-ram", "999999999"), "exceeds the safe headroom"), (("--parallel", "0"), "invalid --parallel"),
            (("--parallel", "17"), "invalid --parallel"), (("--parallel", "4", "--ctx", "512"), "per slot"),
            (("--batch-size", "0"), "invalid --batch-size"), (("--ubatch-size", "1024", "--batch-size", "512"), "must be <="),
            (("--cache-reuse", "-5"), "invalid --cache-reuse"), (("--ctx-checkpoints", "65"), "invalid --ctx-checkpoints"),
            (("--cache-ram", "0", "--cache-idle-slots"), "requires a prompt cache"), (("--spec-draft-n-max", "8"), "require --draft-model"),
            (("--spec-draft-n-min", "9", "--spec-draft-n-max", "8", "--draft-model", str(self.draft)), "must be <="),
            (("--spec-draft-p-min", "1.5", "--draft-model", str(self.draft)), "invalid --spec-draft-p-min"),
            (("--moe-cache-mib", "64"), "requires a MoE GGUF"), (("--moe-cache-cpu-share", "2.0", "--moe-cache-mib", "1"), "invalid --moe-cache-cpu-share"),
            (("--kv-policy", "/nonexistent/policy.skvp"), "ERROR"), (("--cors-origins", "bad\x1bcors"), "control characters"),
            (("--cors-origins", "   "), "--cors-origins must not be empty"),
        )
        for extra, needle in bad_cases:
            with self.subTest(extra=extra):
                pr = self._serve(*extra)
                self.assertTrue(pr.returncode != 0 and needle in pr.stderr, f"{extra}: {pr.returncode} {pr.stderr}")

    def _run_in_process(self, *, total_gib: float, **over) -> tuple[str, str]:
        cli = _load_cli()
        ns = argparse.Namespace(model=str(self.model), alias="t", device="auto", host="127.0.0.1", port=8080, ctx=16384, kv_type="auto", mmproj=None, draft_model=None, draft_vocab_limit=None, spec_type=None, moe_k=None, moe_k_schedule=None, loop=None, loop_plan=None, loop_passes=None, loop_repulsion_beta=None, engram=None, sampling="off", profile="ac", coopmat=False, force=False, dry_run=True, start=False, foreground=False, share=False, share_scope="tailnet", share_token=None, share_name=None, parallel=1, batch_size=None, ubatch_size=None, cache_ram="auto", cache_reuse=None, cache_idle_slots=None, ctx_checkpoints=None, ctx_overflow=None, ctx_shift=False, kv_policy=None, moe_cache_mib=None, moe_cache_cpu_share=None, spec_draft_n_max=None, spec_draft_n_min=None, spec_draft_p_min=None, spec_draft_ubatch=None, spec_draft_threads=None, **{})
        for k, v in over.items():
            setattr(ns, k, v)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": self.env["SANDRUNE_BIN_DIR"]}), mock.patch.object(cli, "get_mem_info_gib", return_value={"total": total_gib, "available": total_gib, "swap_total": 0.0, "swap_free": 0.0}), mock.patch.object(cli, "get_vulkan_summary", return_value={"device": "Apple M1 Pro", "driver": "test", "all_devices": [], "selected_id": None, "coopmat": False}), mock.patch.object(cli, "get_live_vram_guard_gib", return_value={"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": []}), mock.patch.object(cli, "get_macsmc_telemetry", return_value={"ac_online": True, "system_w": None, "heatpipe_w": None, "fan_rpms": [], "source": "none"}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.cmd_serve(ns)
        return out.getvalue(), err.getvalue()

    def test_uma_fit_guard_slot_isolation_and_metal_env(self) -> None:
        self.assertIn('"--cache-ram" "2048"', self._run_in_process(total_gib=16.0)[0])
        c4 = int(self._run_in_process(total_gib=4.0)[0].split('"--cache-ram" "')[1].split('"')[0])
        self.assertTrue(c4 < 2048 and c4 % 64 == 0)
        with self.assertRaisesRegex(SystemExit, "exceeds the safe headroom"):
            self._run_in_process(total_gib=4.0, cache_ram="4096")
        with self.assertRaisesRegex(SystemExit, "safe budget"):
            self._run_in_process(total_gib=4.0, ctx=1048576, parallel=16, kv_type="f16")
        with self.assertRaises(SystemExit):
            self._run_in_process(total_gib=4.0, ctx=1048576, ubatch_size=4096, kv_type="f16")
        out, err = self._run_in_process(total_gib=16.0, parallel=4, ctx=8192)
        self.assertTrue('"-np" "4"' in out and '"-c" "8192"' in out and "ctx/slot=2048" in err)

        cli = _load_cli()
        for plat, extra, exp in (("darwin", {}, "1"), ("darwin", {"AGX_RELAX_CDM_CTXSTORE_TIMEOUT": "0"}, "0"), ("linux", {}, None)):
            with mock.patch.object(cli, "sys", types.SimpleNamespace(platform=plat)), mock.patch.object(cli, "_configure_vulkan_driver_env", side_effect=lambda env, **kw: env), mock.patch.object(cli, "_append_darwin_vulkan_lib_dirs", lambda env: None), mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(cli.sandrune_env(TOOLS_DIR, extra=extra, coopmat=False, allow_env_coopmat=True).get("AGX_RELAX_CDM_CTXSTORE_TIMEOUT"), exp)


class TestRoofGatesLedgerAndKvPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.anchor = rc.load_device_anchors()["m1pro_hk_0x6f"]
        cls.model = rc.load_model_catalog()["muse_glimmer_1p5_30b_iq3_s"]

    def test_coupled_roof_model_and_anchors(self) -> None:
        res = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16"})
        self.assertTrue(res["mode"] == "decode" and res["coupled_roof_tps"] >= res["serial_floor_tps"] and res["step_ms"] <= res["serial_step_ms"])
        self.assertAlmostEqual(sum(res["component_ms"].values()), res["serial_step_ms"], places=2)
        half = rc.evaluate_roof(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16", "w_scale": 0.5})
        self.assertAlmostEqual(half["component_ms"]["W"], res["component_ms"]["W"] / 2.0, places=3)
        self.assertAlmostEqual(half["component_ms"]["K"], res["component_ms"]["K"], places=6)
        self.assertAlmostEqual(half["component_ms"]["A"], res["component_ms"]["A"], places=6)

        spec = rc.evaluate_roof(self.anchor, self.model, _spec_cfg())
        self.assertTrue(spec["mode"] == "speculate" and spec["verify_tokens"] == 5 and spec["draft_bytes_per_emitted_gb"] > 0 and spec["target_bytes_per_emitted_gb"] > 0 and spec["accept_len"] <= 5.0)
        self.assertAlmostEqual(spec["component_ms"]["K"] / res["component_ms"]["K"], 5.0, places=2)
        s2 = rc.evaluate_roof(self.anchor, self.model, _spec_cfg(w_scale=0.5))
        self.assertAlmostEqual(s2["component_ms"]["draft"], spec["component_ms"]["draft"], places=6)
        self.assertAlmostEqual(s2["component_ms"]["W"], spec["component_ms"]["W"] / 2.0, places=3)

        r0, r1 = rc.evaluate_roof(self.anchor, self.model, _spec_cfg(prompt_tokens=8192, gen_tokens=256, prefix_hit=0.0)), rc.evaluate_roof(self.anchor, self.model, _spec_cfg(prompt_tokens=8192, gen_tokens=256, prefix_hit=0.75))
        self.assertTrue(r1["agent_decode_ms"] == r0["agent_decode_ms"] and r1["agent_prefill_ms"] < r0["agent_prefill_ms"] and r1["agent_turn_ms"] < r0["agent_turn_ms"])
        self.assertAlmostEqual(r1["agent_prefill_ms"], r0["agent_prefill_ms"] * 0.25, places=2)
        tracks = rc.evaluate_tracks(self.anchor, self.model, {"ctx": 8192, "kv_type": "f16"}, {"ctx": 8192, "kv_type": "sph3_kv", "w_scale": 0.85})
        self.assertEqual((tracks["lossless"]["track"], tracks["kld_gated"]["track"]), ("lossless", "kld_gated"))
        self.assertNotAlmostEqual(tracks["kld_gated"]["coupled_roof_tps"], tracks["lossless"]["coupled_roof_tps"] + tracks["kld_gated"]["coupled_roof_tps"])
        self.assertAlmostEqual(tracks["kld_gated_speedup_vs_lossless"], tracks["kld_gated"]["coupled_roof_tps"] / tracks["lossless"]["coupled_roof_tps"], places=3)
        self.assertEqual(json.dumps(spec, sort_keys=True), json.dumps(rc.evaluate_roof(self.anchor, self.model, _spec_cfg()), sort_keys=True))
        rep = rc.run_roof_report("m1pro_hk_0x6f", "muse_glimmer_1p5_30b_iq3_s")
        self.assertTrue(rep == rc.run_roof_report("m1pro_hk_0x6f", "muse_glimmer_1p5_30b_iq3_s") and "lossless spec roof" in rep)
        tf = rc.format_kv_quant_tradeoff(self.anchor, self.model, ctxs=(4096,), kv_types=("f16", "q4_0"))
        self.assertTrue(tf == rc.format_kv_quant_tradeoff(self.anchor, self.model, ctxs=(4096,), kv_types=("f16", "q4_0")) and tf.isascii() and "speedup_vs_f16" in tf)

        for fn in (lambda: rc.kv_bytes_per_token(self.model, 8192, "no_such_kv"), lambda: rc.load_device_anchors("/nonexistent/anchors.json"), lambda: rc.parse_device_anchor({"id": "x", "label": "X", "bw_source": "s"}), lambda: rc.parse_device_anchor({"id": "x", "label": "X", "bw_gbs": 10.0, "bw_source": "s", "compute_tflops": 1.0}), lambda: rc.load_device_anchors(required_ids=("no_such_device",)), lambda: rc.parse_model_spec({"id": "m", "name": "M", "arch": "dense"}), lambda: rc.load_model_catalog(required_ids=("no_such_model",))):
            with self.assertRaises(rc.RoofModelError):
                fn()
        with tempfile.TemporaryDirectory() as td:
            bare, full = Path(td) / "bare.gguf", Path(td) / "full.gguf"
            _write_gguf(bare, meta=[("general.architecture", 8, "llama")], tensors=[("token_embd.weight", (4096, 4096), 12)])
            _write_gguf(full, meta=[("general.architecture", 8, "llama"), ("llama.block_count", 4, 32), ("llama.embedding_length", 4, 4096), ("llama.attention.head_count", 4, 32), ("llama.attention.head_count_kv", 4, 8), ("llama.attention.key_length", 4, 128)], tensors=[("token_embd.weight", (4096, 131072), 12)])
            with self.assertRaises(rc.RoofModelError):
                rc.load_model_spec_from_gguf(bare, active_params_b=4.0)
            ms = rc.load_model_spec_from_gguf(full, active_params_b=4.0)
            self.assertEqual((ms.n_layers, ms.n_kv_heads, ms.vocab), (32, 8, 131072))
            with self.assertRaises(rc.RoofModelError):
                rc.load_model_spec_from_gguf(full, active_params_b=None)

    def test_quality_gates_and_abba_ledger(self) -> None:
        self.assertEqual(rc.evaluate_quality_gate("default", kld=0.01, ppl_delta_pct=0.2, niah=0.97)["verdict"], "PASS")
        for m, kw in (("kld", {"kld": 0.9, "ppl_delta_pct": 0.2, "niah": 0.97}), ("ppl", {"kld": 0.01, "ppl_delta_pct": 9.0, "niah": 0.97}), ("niah", {"kld": 0.01, "ppl_delta_pct": 0.2, "niah": 0.1}), ("kld", {"kld": float("nan"), "ppl_delta_pct": 0.1, "niah": 0.95})):
            r = rc.evaluate_quality_gate("default", **kw)
            self.assertTrue(r["verdict"] == "FAIL" and m in r["failures"])
        rm = rc.evaluate_quality_gate("default", kld=0.01, ppl_delta_pct=None, niah=0.97)
        self.assertTrue(rm["verdict"] == "FAIL_MISSING_METRIC" and "ppl_delta_pct" in rm["missing"])
        with self.assertRaises(rc.RoofModelError):
            rc.evaluate_quality_gate("no_such_track", kld=0.0, ppl_delta_pct=0.0, niah=1.0)
        for th in rc.QUALITY_GATE_REGISTRY.values():
            self.assertTrue(th.kld_max > 0.0 and th.ppl_delta_pct_max > 0.0 and 0.0 < th.niah_min <= 1.0)
        self.assertTrue(rc.QUALITY_GATE_REGISTRY_VERSION)

        def mk(**ov):
            return rc.build_abba_receipt(**{"receipt_id": "r1", "baseline_commit": "620cb52|clean", "device": "m1pro_hk_0x6f", "driver": "Honeykrisp 27.0", "model": "muse_glimmer_1p5_30b_iq3_s", "quant": "IQ3_S", "context": 8192, "kv_policy": "f16", "draft_config": {"n_draft": 4, "acceptance": 0.65}, "delta_tps": 3.4, "delta_kld": 0.002, "delta_ram_gib": 0.0, "delta_spills": 0, "stacking_interaction": "independent", "config": {"lever": "dflash2"}, "receipt_path": "receipts/roof_model_receipt.md", **ov})

        rec = mk()
        self.assertEqual(rc.validate_abba_receipt(rec), [])
        for field in rc.ABBA_RECEIPT_FIELDS:
            b = dict(rec)
            b.pop(field)
            self.assertTrue(rc.validate_abba_receipt(b), field)
        with self.assertRaises(rc.RoofModelError):
            mk(stacking_interaction="guessed")
        for kw, exp in (({"delta_tps": 5.0}, "PASS_WIN"), ({"delta_tps": 0.0}, "HOLD_NO_DOMINANCE"), ({"delta_tps": -9.0}, "FAIL_REGRESSION"), ({"delta_tps": 5.0, "quality_gate": {"verdict": "FAIL", "failures": ["kld"]}}, "BLOCKED_QUALITY")):
            self.assertEqual(rc.abba_receipt_verdict(mk(**kw)), exp)
        with tempfile.TemporaryDirectory() as td:
            led = Path(td) / "abba_ledger.jsonl"
            self.assertEqual(rc.load_abba_ledger(led), [])
            bad = mk()
            bad.pop("receipt_path")
            with self.assertRaises(rc.RoofModelError):
                rc.append_abba_receipt(led, bad)
            self.assertFalse(led.exists())
            rc.append_abba_receipt(led, rec)
            with self.assertRaises(rc.RoofModelError):
                rc.append_abba_receipt(led, mk(delta_tps=1.0))
            rc.append_abba_receipt(led, mk(delta_tps=1.0), replace=True)
            rows = rc.load_abba_ledger(led)
            self.assertEqual((len(rows), rows[0]["id"], rows[0]["delta_tps"]), (1, "r1", 1.0))
        sm = rc.stack_multiplier([{"id": "a", "tps_multiplier": 1.5, "stacking_interaction": "independent"}, {"id": "b", "tps_multiplier": 2.0, "stacking_interaction": "independent"}, {"id": "c", "tps_multiplier": 9.9, "stacking_interaction": "subsumed"}])
        self.assertAlmostEqual(sm["stacked_multiplier"], 3.0, places=6)
        self.assertEqual((sm["counted"], sm["subsumed"]), (["a", "b"], ["c"]))
        with self.assertRaises(rc.RoofModelError):
            rc.stack_multiplier([{"id": "d", "tps_multiplier": 1.1, "stacking_interaction": "interacting"}])

    def test_kv_policy_planner_and_skv_artifacts(self) -> None:
        tiny = rc.plan_serve_kv_policy(MUSE_META_DICT, 11.82, 16384, 18.0, requested_kv="auto")
        self.assertTrue(tiny["kv_type"] == "f16" and tiny["reason"] == "auto_tiny_kv_f16" and tiny["kv_gib"] < 0.60)
        for empty in (None, "", "0", "off"):
            self.assertIsNone(rc.parse_kv_auto_policy_env(empty))
        self.assertEqual(rc.parse_kv_auto_policy_env(json.dumps(PASS_Q)), PASS_Q)
        for bad in ("1", "true", "[0.02]", "{not json", '{"kld": 0.02, "kld_v": 1.0}'):
            with self.assertRaises(rc.RoofModelError):
                rc.parse_kv_auto_policy_env(bad)
        self.assertIn(rc.KV_AUTO_POLICY_ENV, _load_cli().SANDRUNE_OVERRIDE_VARS)
        self.assertEqual(rc.KV_AUTO_POLICY_ENV, "SANDRUNE_KV_AUTO_POLICY")

        ok = rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, quality=PASS_Q)
        self.assertTrue(ok["kv_type"] == "sph3_kv" and ok["reason"] == "auto_kld_sph3_kv" and ok["savings_vs_f16_pct"] > 50.0 and ok["quality_gate"]["verdict"] == "PASS" and not ok["selective"])
        self.assertEqual(rc.serve_kv_type_from_plan(ok), ("sph3_kv", ok["kv_gib"]))
        self.assertEqual(rc.serve_kv_type_from_plan(dict(ok, kv_type=rc.SKVP_POLICY_ID, kv_gib=1.5)), ("sph3_kv", 1.5))
        with self.assertRaises(rc.RoofModelError):
            rc.serve_kv_type_from_plan(dict(ok, kv_type="not_a_type"))
        self.assertEqual((rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0)["kv_type"], rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0)["reason"]), ("f16", "auto_no_quality_budget_f16"))
        self.assertEqual((rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, quality=FAIL_Q)["kv_type"], rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, quality=FAIL_Q)["reason"]), ("f16", "auto_quality_gate_f16"))
        pm = rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, quality={"kld": 0.01, "niah": 0.97})
        self.assertEqual((pm["quality_gate"]["verdict"], pm["kv_type"]), ("FAIL_MISSING_METRIC", "f16"))
        self.assertEqual(rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, is_metal=True)["reason"], "auto_metal_lossless_f16")
        self.assertEqual(rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, vendor="metal", quality=PASS_Q)["kv_type"], "q8_0")
        for sph in ("sph3_kv", "sph2_kv"):
            with self.assertRaises(rc.RoofModelError):
                rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, is_metal=True, requested_kv=sph)
        self.assertEqual((rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, vendor="agx", quality=PASS_Q)["kv_type"], rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, vendor="agx", quality=PASS_Q)["reason"]), ("iq4_nl", "auto_agx_no_uniform_sph3"))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "kv.skvp"
            pa = rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, vendor="agx", quality=PASS_Q, skv_generate=True, skv_out=out)
            self.assertTrue(pa["kv_type"] == "skvp" and pa["reason"] == "auto_agx_selective_35b" and pa["selective"] and pa["artifact_verified"] and len(set(pa["per_layer_types"].values())) == 2 and "sph3_kv" in set(pa["per_layer_types"].values()) and pa["env"]["SANDRUNE_KV_POLICY"] == str(out))
            info = rc.verify_skv_artifact(out, LARGE_META)
            self.assertTrue(info["verified"] and info["n_layer"] == 64 and Path(str(info["sidecar"])).is_file())
            raw = bytearray(out.read_bytes())
            raw[-1] ^= 0xFF
            out.write_bytes(bytes(raw))
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(out, LARGE_META)
            rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, vendor="agx", quality=PASS_Q, skv_generate=True, skv_out=out)
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(out, MUSE_META_DICT)
            bare = Path(td) / "bare.skvp"
            bare.write_bytes(b"SKVP")
            self.assertFalse(rc.verify_skv_artifact(bare, LARGE_META)["verified"])
            with self.assertRaises(rc.RoofModelError):
                rc.verify_skv_artifact(bare, LARGE_META, require_sidecar=True)
        with self.assertRaises(rc.RoofModelError):
            rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, requested_kv="skvp")
        blk = rc.plan_serve_kv_policy(LARGE_META, 20.0, 32768, 48.0, requested_kv="sph3_kv", quality=FAIL_Q)
        self.assertEqual((blk["kv_type"], blk["reason"]), ("f16", "explicit_quality_blocked_f16"))
        self.assertAlmostEqual(rc.estimate_policy_kv_gib(MUSE_META_DICT, 16384, {il: "f16" for il in range(52)}), rc.estimate_gguf_kv_gib(MUSE_META_DICT, 16384, "f16"), places=9)
        self.assertEqual((rc.recommend_serve_kv_type(MUSE_META_DICT, 11.82, 16384, 18.0, requested_kv="auto")[0::2], rc.recommend_serve_kv_type(LARGE_META, 20.0, 32768, 48.0, requested_kv="auto")[0::2], rc.recommend_serve_kv_type(LARGE_META, 20.0, 32768, 48.0, requested_kv="auto", lossy_policy="sph3_kv", quality=PASS_Q)[0::2], rc.recommend_serve_kv_type(LARGE_META, 20.0, 32768, 48.0, requested_kv="auto", lossy_policy="sph3_kv", quality=FAIL_Q)[0::2], rc.recommend_serve_kv_type(LARGE_META, 20.0, 32768, 48.0, requested_kv="auto", lossy_policy="sph3_kv", quality=PASS_Q, is_metal=True)[0::2]),
                         (("f16", "auto_tiny_kv_f16"), ("q8_0", "auto_q8_0"), ("sph3_kv", "auto_kld_sph3_kv"), ("f16", "auto_quality_gate_f16"), ("f16", "auto_metal_no_sph_f16")))
        for dev, exp in (("Apple M1 Pro ... Honeykrisp 0x6f", rc.KV_VENDOR_AGX), ("Apple M4 24 GiB Metal/MoltenVK", rc.KV_VENDOR_METAL), ("MTL0", rc.KV_VENDOR_METAL), ("NVIDIA RTX 2060", rc.KV_VENDOR_VULKAN), ("CPU", rc.KV_VENDOR_CPU)):
            self.assertEqual(rc.deduce_kv_vendor(dev), exp)
        self.assertTrue(rc.kv_has_sph(rc.KV_VENDOR_AGX) and not rc.kv_has_sph(rc.KV_VENDOR_METAL))
        txt = rc.format_serve_kv_policy_plan(ok)
        self.assertTrue(txt == rc.format_serve_kv_policy_plan(ok) and txt.isascii() and "predicted KV" in txt and "quality gate" in txt)


class TestServeRecipesAndCli(unittest.TestCase):
    QWEN3_FILE, LFM3_FILE = "Qwen3-4B-Instruct-Q4_K_M.gguf", "LFM3-1.7B-Q4_K_M.gguf"

    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = sr.load_recipe_registry()
        cls._td = tempfile.TemporaryDirectory()
        root = Path(cls._td.name).resolve()
        cls.model = root / cls.QWEN3_FILE
        _write_gguf(cls.model, meta=MUSE_SERVE_META, tensors=[("blk.0.attn_q.weight", (4096, 4096), 12)])
        cls.bin_dir = Path(_make_fake_srv(root)["SANDRUNE_BIN_DIR"])
        cls.cli = _load_cli()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_registry_selection_gates_and_memory(self) -> None:
        self.assertEqual({r.device for r in self.registry.values()}, set(sr.RECIPE_DEVICE_IDS))
        self.assertEqual(set(sr.RECIPE_DEVICE_IDS), {"m1pro_hk_0x6f", "m4_metal", "steamdeck_rdna2", "rtx2060_maxq", "intel_gen9"})
        for did, be in sr.RECIPE_DEVICE_BACKENDS.items():
            self.assertEqual(sr.detect_recipe_device(be), did)
        self.assertIsNone(sr.detect_recipe_device("cpu"))
        for r in self.registry.values():
            self.assertTrue(r.label in sr.RECIPE_LABELS and set(r.receipt_status) == set(sr.LEVER_ORDER) and all(s.split(":", 1)[0].strip() in sr.RECEIPT_STATUSES for s in r.receipt_status.values()))
            self.assertTrue((r.kv_type in ("auto", "f16") and r.quality is None) if r.label == "lossless" else r.kv_type not in ("auto", "f16"))
        for fn, dev, rid, st in ((self.QWEN3_FILE, "m1pro_hk_0x6f", "m1pro-qwen3-4b-q4km-0x6f-f16", "receipted"), ("MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS-Q8Spine-8.0G.gguf", "m4_metal", "m4-minicpm5-15b-iq4xs-f16", "receipted"), ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf", "m4_metal", "m4-qwen4-35b-a3b-iq3xxs-f16", "receipted"), ("Qwen4-35B-A3B-IQ2_XXS-192E.gguf", "steamdeck_rdna2", "steamdeck-qwen4-35b-a3b-iq2xxs-f16", "receipted"), (self.LFM3_FILE, "intel_gen9", "intel-gen9-lfm3-1p7b-q4km-f16", "receipted"), (self.LFM3_FILE, "rtx2060_maxq", "rtx2060-lfm3-1p7b-q4km-f16", "policy")):
            sel = sr.select_recipe(fn, dev, registry=self.registry)
            self.assertEqual((sel.recipe.id, sel.status, sel.recipe.device, sel.device_id, sr.recipe_matches_filename(sel.recipe, fn)), (rid, st, dev, dev, True))
        self.assertEqual((sr.recipe_selection_status(self.registry["rtx2060-lfm3-1p7b-q4km-f16"]), sr.recipe_selection_status(self.registry["m1pro-qwen3-4b-q4km-0x6f-f16"]), set(sr.SELECTION_STATUSES)), ("policy", "receipted", {"receipted", "policy", "fallback"}))

        sel_fb = sr.select_recipe("Totally-Unknown-9B-Q8_0.gguf", "m1pro_hk_0x6f", registry=self.registry)
        self.assertTrue(sel_fb.recipe is None and sel_fb.status == "fallback" and "SV-01" in sel_fb.reason and sr.select_recipe(self.QWEN3_FILE, None, registry=self.registry).status == "fallback")
        pf = sr.plan_serve_recipe(sel_fb, LARGE_META, 4.0, ctx=8192, parallel=1, kv_type="auto", budget_gib=16.0, ctx_fixed=True, model_filename="Totally-Unknown-9B-Q8_0.gguf")
        self.assertTrue(pf["status"] == "fallback" and pf["label"] == "lossless" and not pf["promotable"] and all(row["status"].startswith("fallback:") for row in pf["levers"]) and pf["predicted"]["receipted_tg64_tps"] is None and pf["predicted"]["receipted_pp512_tps"] is None)

        gated = [r for r in self.registry.values() if r.label == "kld_gated"]
        self.assertTrue(gated)
        for r in gated:
            self.assertTrue(sr.evaluate_recipe_gate(r)["verdict"] != "PASS" and not sr.recipe_is_promotable(r))
            with self.assertRaisesRegex(sr.RecipeError, "kld_gated"):
                sr.select_recipe("model.gguf", r.device, mode="explicit", recipe_id=r.id, registry=self.registry)
        sel_g = sr.select_recipe(self.LFM3_FILE, "m1pro_hk_0x6f", registry={r.id: r for r in gated if r.device == "m1pro_hk_0x6f"})
        self.assertTrue(sel_g.recipe is None and sel_g.status == "fallback" and sel_g.gate is not None and sel_g.gate["verdict"] != "PASS")
        base_g = self.registry["m1pro-lfm3-1p7b-q4km-0x6f-iq4nl-kld"]
        ok_g = sr.ServeRecipe(**{**vars(base_g), "quality": sr.QualityReceipt(track="default", kld=0.01, ppl_delta_pct=0.2, niah=0.97, source="unit-test receipt")})
        bad_g = sr.ServeRecipe(**{**vars(base_g), "quality": sr.QualityReceipt(track="default", kld=0.01, ppl_delta_pct=9.0, niah=0.97, source="unit-test receipt")})
        self.assertTrue(sr.evaluate_recipe_gate(ok_g)["verdict"] == "PASS" and sr.recipe_is_promotable(ok_g) and sr.select_recipe(self.LFM3_FILE, "m1pro_hk_0x6f", registry={ok_g.id: ok_g}).status == "receipted")
        self.assertTrue(sr.evaluate_recipe_gate(bad_g)["verdict"] == "FAIL" and not sr.recipe_is_promotable(bad_g))

        for kw in (dict(mode="explicit", recipe_id="nope"), dict(mode="explicit", recipe_id="m1pro-qwen3-4b-q4km-0x6f-f16"), dict(mode="explicit"), dict(mode="sideways")):
            with self.assertRaises(sr.RecipeError):
                sr.select_recipe("m.gguf", "m4_metal" if kw.get("recipe_id") == "m1pro-qwen3-4b-q4km-0x6f-f16" else "m1pro_hk_0x6f", registry=self.registry, **kw)
        b_ok = self.registry["m1pro-qwen3-4b-q4km-0x6f-f16"]
        for bad_reg in ([sr.ServeRecipe(**{**vars(b_ok), "kv_type": "q8_0"})], [sr.ServeRecipe(**{**vars(b_ok), "id": "bogus-device", "device": "no_such_device"})], [b_ok, b_ok]):
            with self.assertRaises(sr.RecipeError):
                sr.load_recipe_registry(bad_reg)

        one, four = sr.plan_recipe_memory(LARGE_META, 4.0, ctx=16384, parallel=1, kv_type="f16", budget_gib=16.0), sr.plan_recipe_memory(LARGE_META, 4.0, ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0)
        self.assertTrue(one["fits"] and not four["fits"] and four["worst_ctx"] == 65536 and four["kv_worst_gib"] > one["kv_worst_gib"] and four["headroom_gib"] < 0.0)
        sel_q = sr.select_recipe(self.QWEN3_FILE, "m1pro_hk_0x6f", registry=self.registry)
        with self.assertRaisesRegex(sr.RecipeError, "worst-case ctx x slots"):
            sr.plan_serve_recipe(sel_q, LARGE_META, 4.0, ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0, ctx_fixed=True)
        sd = sr.plan_serve_recipe(sel_q, LARGE_META, 4.0, ctx=16384, parallel=4, kv_type="f16", budget_gib=16.0, ctx_fixed=False)
        self.assertEqual((sd["ctx"], sd["ctx_reason"], sd["fits"], sd["memory"]["worst_ctx"]), (8192, "stepped_down_from_16384", True, 32768))
        self.assertAlmostEqual(sd["memory"]["kv_worst_gib"], rc.estimate_gguf_kv_gib(LARGE_META, 32768, sd["kv_type"], ubatch=128, n_seq=4), places=3)

        sg = sr.RecipeSelection(base_g, "receipted", "unit test", "m1pro_hk_0x6f", sr.evaluate_recipe_gate(base_g))
        cmn = dict(ctx=16384, parallel=1, budget_gib=16.0, ctx_fixed=True)
        self.assertEqual(sr.plan_serve_recipe(sg, MUSE_META_DICT, 1.0, kv_type="iq4_nl", **cmn)["kv_type"], "f16")
        kept = sr.plan_serve_recipe(sg, MUSE_META_DICT, 1.0, kv_type="iq4_nl", kv_fixed=True, **cmn)
        self.assertTrue(kept["kv_type"] == "iq4_nl" and kept["kv_plan"] is None and "kept" in kept["kv_reason"])
        with self.assertRaises(rc.RoofModelError):
            sr.plan_serve_recipe(sg, MUSE_META_DICT, 1.0, kv_type="sph3_kv", is_metal=True, **cmn)
        self.assertEqual(sr.plan_serve_recipe(sg, MUSE_META_DICT, 1.0, kv_type="sph3_kv", is_metal=True, kv_fixed=True, **cmn)["kv_type"], "sph3_kv")
        fmt = sr.format_recipe_plan(sr.plan_serve_recipe(sel_q, MUSE_META_DICT, 2.3, ctx=32768, parallel=1, kv_type="f16", budget_gib=16.0, ctx_fixed=True, model_filename=self.QWEN3_FILE))
        self.assertTrue(fmt == sr.format_recipe_plan(sr.plan_serve_recipe(sel_q, MUSE_META_DICT, 2.3, ctx=32768, parallel=1, kv_type="f16", budget_gib=16.0, ctx_fixed=True, model_filename=self.QWEN3_FILE)) and fmt.isascii() and "Recipe plan: m1pro-qwen3-4b-q4km-0x6f-f16" in fmt and "predicted: receipted tg64" in fmt and "RAM budget (worst-case ctx x slots" in fmt and "quality gate: none (lossless recipe)" in fmt)
        self.assertEqual((sr.format_recipe_catalog(self.registry), json.dumps(sr.registry_to_dict(self.registry), sort_keys=True)), (sr.format_recipe_catalog(sr.load_recipe_registry()), json.dumps(sr.registry_to_dict(), sort_keys=True)))

    def _serve_main(self, model_path: Path, *extra: str, backend: str = "apple_linux_vk", meta: dict | None = None, is_metal: bool = False, dev: str = "Apple M1 Pro", drv: str = "Honeykrisp 0x6f", total_ram: float = 16.0) -> tuple[list[str], str]:
        stub = mock.Mock(VALID_TASKS=tuple(getattr(self.cli._model_rec, "VALID_TASKS", ("chat", "code"))), build_hardware_profile=mock.Mock(return_value=argparse.Namespace(backend=backend)), lookup_sampling_profile=mock.Mock(return_value=None))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(sys, "argv", ["sandrune", "serve", str(model_path), "--alias", "t", "--foreground", "--dry-run", *extra]))
            st.enter_context(mock.patch.object(self.cli, "_model_rec", stub))
            st.enter_context(mock.patch.object(self.cli, "find_sandrune_bin", return_value=self.bin_dir))
            st.enter_context(mock.patch.object(self.cli, "get_vulkan_summary", return_value={"device": dev, "driver": drv, "all_devices": [], "selected_id": None}))
            st.enter_context(mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": total_ram, "available": total_ram - 4.0}))
            st.enter_context(mock.patch.object(self.cli, "get_live_vram_guard_gib", return_value={"backend": "none", "total_gib": None, "free_gib": None, "active_llm_units": [], "active_llm_pids": []}))
            st.enter_context(mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}))
            st.enter_context(mock.patch.object(self.cli, "read_gguf_metadata", return_value=meta or MUSE_META_DICT))
            st.enter_context(mock.patch.object(self.cli, "find_default_coopmat_icd", return_value=None))
            st.enter_context(mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None))
            st.enter_context(mock.patch.object(self.cli, "_device_is_metal", return_value=is_metal))
            st.enter_context(mock.patch.dict(os.environ, {"SANDRUNE_COOPMAT_ICD": ""}))
            st.enter_context(contextlib.redirect_stdout(out))
            st.enter_context(contextlib.redirect_stderr(err))
            self.cli.main()
        return [t.strip('"') for t in out.getvalue().strip().split(" ")], err.getvalue()

    def test_serve_recipes_cli_sidecar_and_subcommand(self) -> None:
        t0, e0 = self._serve_main(self.model)
        self.assertTrue("Recipe plan:" not in e0 and t0[t0.index("-c") + 1] == "16384" and t0[t0.index("-np") + 1] == "1" and t0[t0.index("-ub") + 1] == "512")
        t1, e1 = self._serve_main(self.model, "--recipe", "auto")
        self.assertTrue("Recipe plan: m1pro-qwen3-4b-q4km-0x6f-f16" in e1 and "status=receipted" in e1 and "RAM budget (worst-case ctx x slots" in e1)
        self.assertEqual((t1[t1.index("-c") + 1], t1[t1.index("-ctk") + 1], t1[t1.index("-ctv") + 1], t1[t1.index("-np") + 1]), ("32768", "f16", "f16", "1"))
        t2, _ = self._serve_main(self.model, "--recipe", "auto", "--ctx", "8192", "--kv-type", "q8_0")
        self.assertEqual((t2[t2.index("-c") + 1], t2[t2.index("-ctk") + 1]), ("8192", "q8_0"))
        with self.assertRaisesRegex(SystemExit, "unknown recipe"):
            self._serve_main(self.model, "--recipe", "no-such-recipe")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            tpl, mc5 = root / "minicpm5_official_chat_template.jinja", root / "MiniCPM5-15B-A2.5B-SH-Agent-IQ4XS.gguf"
            tpl.write_text("{{ messages }}", encoding="utf-8")
            mc5.write_bytes(self.model.read_bytes())
            tr, _ = self._serve_main(self.model, "--chat-template-file", str(tpl), "--reasoning-format", "deepseek", "--reasoning-budget", "1024")
            self.assertEqual((tr[tr.index("--chat-template-file") + 1], tr[tr.index("--reasoning-format") + 1], tr[tr.index("--reasoning-budget") + 1]), (str(tpl), "deepseek", "1024"))
            with self.assertRaisesRegex(SystemExit, "invalid --reasoning-budget"):
                self._serve_main(self.model, "--reasoning-budget", "-2")
            tm, em = self._serve_main(mc5, "--reasoning-budget", "768", backend="apple_metal", is_metal=True, dev="Apple M4", drv="Metal", total_ram=24.0, meta={"general.architecture": "minicpm5_moe", "minicpm5_moe.block_count": 28, "minicpm5_moe.attention.head_count_kv": 2, "minicpm5_moe.attention.key_length": 128})
            self.assertTrue(tm[tm.index("--chat-template-file") + 1] == str(tpl) and tm[tm.index("--reasoning-budget") + 1] == "768" and "auto-attaching sidecar chat template" in em)
        pt = _ts.run_cli(["recipes", "--device", "m4_metal"])
        self.assertTrue(pt.returncode == 0 and "m4-qwen4-35b-a3b-iq3xxs-f16" in pt.stdout and "steamdeck" not in pt.stdout)
        pj = _ts.run_cli(["recipes", "--json"])
        doc = json.loads(pj.stdout)
        self.assertEqual((pj.returncode, doc["schema"], len(doc["recipes"])), (0, sr.RECIPE_SCHEMA_VERSION, len(sr.SERVE_RECIPES)))
        pb = _ts.run_cli(["recipes", "--device", "nope"])
        self.assertTrue(pb.returncode != 0 and "unknown --device" in pb.stderr)

    def test_plural_operator_optout_survives_autoconfig(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("SANDRUNE_", "SANDRUNES_"))}
            env.update(_make_fake_srv(Path(td)))
            for key in ("RESULT_CACHE", "RADIX_PREFIX"):
                with self.subTest(key=key):
                    result = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--dry-run"],
                                         env={**env, "SANDRUNES_" + key: "0"})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn("SANDRUNE_" + key + "=1", result.stdout)
                    self.assertIn("SANDRUNE_" + key + "=0", result.stdout)

    def test_recipe_and_kv_fit_use_actual_launch_microbatch(self) -> None:
        unknown = self.model.with_name("Unknown-Model-Q4_K_M.gguf")
        unknown.write_bytes(self.model.read_bytes())
        for args in ((), ("--batch-size", "256"), ("--ubatch-size", "768")):
            with self.subTest(args=args), mock.patch.object(sr, "plan_serve_recipe", wraps=sr.plan_serve_recipe) as recipe_plan, mock.patch.object(rc, "recommend_serve_kv_type", wraps=rc.recommend_serve_kv_type) as kv_plan:
                argv, _ = self._serve_main(unknown, "--recipe", "auto", *args)
                batch = int(argv[argv.index("-b") + 1])
                ubatch = int(argv[argv.index("-ub") + 1])
                self.assertEqual(recipe_plan.call_args.kwargs["ubatch"], ubatch)
                self.assertEqual(recipe_plan.call_args.kwargs["batch"], batch)
                self.assertEqual(kv_plan.call_args.kwargs.get("ubatch"), ubatch)

    def test_zero_flag_autoconfig_defaults_and_optouts(self) -> None:
        import autoconfig_serve as ac
        # 1. Default serve emits -ub 512, SANDRUNE_RADIX_PREFIX=1, SANDRUNE_RESULT_CACHE=1.
        out_def, _ = self._serve_main(self.model)
        self.assertEqual(out_def[out_def.index("-ub") + 1], "512")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            env_base = _make_fake_srv(root)
            clean_env = {k: v for k, v in os.environ.items() if k not in ("SANDRUNE_RADIX_PREFIX", "SANDRUNE_RESULT_CACHE", "SANDRUNE_SELF_SPEC", "KYANITE_ENGRAM_PATH", "SANDRUNE_MOE_PREFETCH")}
            with mock.patch.dict(os.environ, {**clean_env, **env_base}, clear=True):
                p_def = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_def.returncode, 0, p_def.stderr)
                for needle in ('"-ub" "512"', "SANDRUNE_RADIX_PREFIX=1", "SANDRUNE_RESULT_CACHE=1"):
                    self.assertIn(needle, p_def.stdout)
                # 2. --batch-size 256 without --ubatch-size clamps -ub to 256 cleanly.
                p_b256 = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--batch-size", "256", "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_b256.returncode, 0, p_b256.stderr)
                self.assertIn('"-ub" "256"', p_b256.stdout)
                # 3. dory2 keeps SANDRUNE_SELF_SPEC opt-in (not auto-enabled); explicit --self-spec emits it.
                dory_p = root / "Dory2-4B-Q4_K_M.gguf"
                _write_gguf(dory_p, meta=[("general.architecture", 8, "dory2"), ("dory2.block_count", 4, 24), ("dory2.embedding_length", 4, 2048), ("dory2.attention.head_count", 4, 16), ("dory2.attention.head_count_kv", 4, 4), ("dory2.attention.key_length", 4, 128), ("dory2.attention.value_length", 4, 128)], tensors=[("blk.0.attn_q.weight", (16, 16), 1)])
                p_dory = _ts.run_cli(["serve", str(dory_p), "--alias", "d2", "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_dory.returncode, 0, p_dory.stderr)
                self.assertNotIn("SANDRUNE_SELF_SPEC=1", p_dory.stdout)
                p_dory_opt = _ts.run_cli(["serve", str(dory_p), "--alias", "d2", "--self-spec", "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_dory_opt.returncode, 0, p_dory_opt.stderr)
                self.assertIn("SANDRUNE_SELF_SPEC=1", p_dory_opt.stdout)
                p_dory_off = _ts.run_cli(["serve", str(dory_p), "--alias", "d2", "--spec-type", "none", "--dry-run"], env={**clean_env, **env_base})
                self.assertNotIn("SANDRUNE_SELF_SPEC=1", p_dory_off.stdout)
                draft_p = root / "draft.gguf"
                _write_gguf(draft_p, meta=[("general.architecture", 8, "dflash")], tensors=[("blk.0.attn_q.weight", (16, 16), 1)])
                p_dory_dr = _ts.run_cli(["serve", str(dory_p), "--alias", "d2", "--draft-model", str(draft_p), "--dry-run"], env={**clean_env, **env_base})
                self.assertNotIn("SANDRUNE_SELF_SPEC=1", p_dory_dr.stdout)
                # 3b. Unsloth dflare/dspark_fuse export missing fc.weight and markov_w2.weight is skipped cleanly.
                ink_dir = root / "ink_bad"
                ink_dir.mkdir()
                ink_p = ink_dir / "Inkling-2-Mini-UD-Q4_K_M.gguf"
                _write_gguf(ink_p, meta=[("general.architecture", 8, "inkling2_loop"), ("inkling2_loop.block_count", 4, 24), ("inkling2_loop.embedding_length", 4, 2304), ("inkling2_loop.attention.head_count", 4, 16), ("inkling2_loop.attention.head_count_kv", 4, 8), ("inkling2_loop.attention.key_length", 4, 128), ("inkling2_loop.attention.value_length", 4, 128)], tensors=[("blk.0.attn_q.weight", (16, 16), 1), ("output.weight", (2304, 201024), 1)])
                bad_ds = ink_dir / "dspark-Inkling-2-Mini-BF16.gguf"
                _write_gguf(bad_ds, meta=[("general.architecture", 8, "dflash")], tensors=[("dspark_fuse.weight", (4, 4), 0), ("blk.0.dflare_norm.weight", (2304,), 0), ("markov_w1.weight", (256, 201024), 30), ("blk.0.attn_q.weight", (2304, 3072), 30)])
                bad_res = ac.plan_sidecar_drafter({"arch": "inkling2_loop", "vocab": 201024, "is_moe": True, "model_gib": 8.5, "expert_gib": 5.0}, ink_p, safe_budget_gib=24.0, kv_gib=0.5, host_mem_bw_gbs=500.0)
                self.assertFalse(bad_res["detected"])
                # 4. A nearby sidecar must not leak into a different target.
                import struct
                keng_p = dory_p.with_suffix(".keng")
                data = struct.pack("<4sIIIQQQQ16s", b"KENG", 1, 0, 8, 64, 2, 72, 8, bytes(16)) + b"{}" + bytes(14)
                keng_p.write_bytes(data)
                p_keng = _ts.run_cli(["serve", str(dory_p), "--alias", "d2", "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_keng.returncode, 0, p_keng.stderr)
                self.assertNotIn("KYANITE_ENGRAM_PATH=", p_keng.stdout)
                try:
                    from .keng_fixture import write_keng
                except ImportError:
                    from keng_fixture import write_keng
                # Explicit operator selection remains supported; no sibling
                # lookup can supply the env value on the operator's behalf.
                trusted = root / "operator-selected.keng"
                write_keng(trusted)
                p_explicit = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--engram", str(trusted), "--dry-run"], env={**clean_env, **env_base})
                self.assertEqual(p_explicit.returncode, 0, p_explicit.stderr)
                self.assertIn("--engram", p_explicit.stdout)
                self.assertIn(str(trusted), p_explicit.stdout)
                self.assertNotIn("KYANITE_ENGRAM_PATH=", p_explicit.stdout)
                # 5. Expert offload alone does not configure a MoE cache.
                moe_big = root / "BigMoE.gguf"
                _write_gguf(moe_big, meta=MUSE_SERVE_META + [("muse_glimmer.expert_count", 4, 64)], tensors=[("blk.0.ffn_gate_exps.weight", (4096, 4096, 64), 12), ("output.weight", (4096, 65536), 14)])
                hp = ac.HostProfile(device_id="rtx_test", label="RTX Test", total_ram_gib=32.0, vram_gib=4.0, is_uma=False, vendor="nvidia", bw_gbs=300.0)
                with mock.patch.object(sr, "select_recipe") as select:
                    self.assertEqual(ac._lookup_lossless_recipe_hints(moe_big, hp), {})
                    select.assert_not_called()
                plan_moe = ac.autoconfig_serve(moe_big, host_profile=hp, safe_budget_override_gib=1.0, ctx=2048)
                self.assertNotIn("SANDRUNE_MOE_PREFETCH", plan_moe["env"])
                hints = {"moe_cache_mib": 64, "moe_cache_cpu_share": 0.25}
                with mock.patch.object(ac, "_lookup_lossless_recipe_hints", return_value=hints):
                    full = ac.autoconfig_serve(moe_big, host_profile=hp, safe_budget_override_gib=4.0, ctx=2048)
                    cached = ac.autoconfig_serve(moe_big, host_profile=hp, safe_budget_override_gib=1.0, ctx=2048)
                    uma = ac.autoconfig_serve(moe_big, host_profile=replace(hp, is_uma=True), safe_budget_override_gib=1.0, ctx=2048)
                for plan in (full, uma):
                    self.assertNotIn("--moe-cache-mib", plan["argv"])
                    self.assertNotIn("--moe-cache-cpu-share", plan["argv"])
                    self.assertNotIn("SANDRUNE_MOE_PREFETCH", plan["env"])
                self.assertIn("-cmoe", cached["argv"])
                self.assertIn("--moe-cache-mib", cached["argv"])
                self.assertEqual(cached["env"]["SANDRUNE_MOE_PREFETCH"], "1")
                # 6. Explicit env=0 or --no-autoconfig suppresses auto-env cleanly.
                p_opt = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--dry-run"], env={**clean_env, **env_base, "SANDRUNE_RESULT_CACHE": "0"})
                self.assertNotIn("SANDRUNE_RESULT_CACHE=1", p_opt.stdout)
                p_noac = _ts.run_cli(["serve", str(self.model), "--alias", "zf", "--no-autoconfig", "--dry-run"], env={**clean_env, **env_base})
                self.assertNotIn("SANDRUNE_RADIX_PREFIX=1", p_noac.stdout)
                self.assertNotIn("SANDRUNE_RESULT_CACHE=1", p_noac.stdout)


FAKE_QT_SCRIPT = r'''
import os, sys
from pathlib import Path
role, argv = sys.argv[1], sys.argv[2:]
with open(os.environ["FAKE_QT_LOG"], "a", encoding="utf-8") as fh:
    fh.write(role + " " + " ".join(argv) + "\n")
pos, i = [], 0
while i < len(argv):
    a = argv[i]
    if a in ("--imatrix", "-o", "-m", "-f", "-t", "-c", "--save-all-logits", "--kl-divergence-base"):
        if a == "-o": Path(argv[i + 1]).write_bytes(b"imatrix")
        if a == "--save-all-logits": Path(argv[i + 1]).write_bytes(b"logits")
        i += 2; continue
    if a.startswith("-"): i += 1; continue
    pos.append(a); i += 1
if role == "llama-quantize":
    src = Path(pos[0]).read_bytes(); Path(pos[1]).write_bytes(src[: max(1, len(src) // 2)])
elif role == "llama-perplexity":
    if "--kl-divergence-base" in argv:
        print("Mean    KLD: %10.6f +/- 0.000100" % float(os.environ.get("FAKE_QT_KLD", "0.5")), file=sys.stderr)
        print("Final estimate: PPL = 10.0500 +/- 0.0100", file=sys.stderr)
    else:
        print("Final estimate: PPL = 10.0000 +/- 0.0100", file=sys.stderr)
'''


class TestQt02AndP0Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name).resolve()
        cls.model, cls.data, cls.log = cls.root / "base.f16.gguf", cls.root / "calib.txt", cls.root / "argv.log"
        _write_gguf(cls.model, meta=MUSE_SERVE_META, tensors=[("blk.0.attn_q.weight", (4096, 4096), 12)])
        cls.data.write_text("sand runes on honeykrisp\n" * 64, encoding="utf-8")
        bd, fake_py = cls.root / "bin", cls.root / "fake_llama.py"
        bd.mkdir()
        fake_py.write_text(FAKE_QT_SCRIPT, encoding="utf-8")
        for exe in ("llama-quantize", "llama-imatrix", "llama-perplexity"):
            p = bd / exe
            p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_py}" {exe} "$@"\n', encoding="utf-8")
            p.chmod(0o755)
        cls.env = {"SANDRUNE_BIN_DIR": str(bd), "FAKE_QT_LOG": str(cls.log)}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _qt(self, name: str, *extra: str, kld: float | None = None):
        out = self.root / f"{name}.Q4_K_M.gguf"
        self.log.write_text("", encoding="utf-8")
        env = {**self.env, **({"FAKE_QT_KLD": str(kld)} if kld is not None else {})}
        return _ts.run_cli(["quantize", str(self.model), str(out), *extra], env=env), out

    def _rec(self, out: Path) -> dict:
        return json.loads(Path(f"{out}.qt02.json").read_text(encoding="utf-8"))

    def _log(self, role: str) -> list[str]:
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith(role + " ")]

    def test_qt02_quantize_workflows_and_gates(self) -> None:
        p, out = self._qt("plain")
        r = self._rec(out)
        self.assertTrue(p.returncode == 0 and out.is_file() and "no gate" in p.stdout and self._log("llama-perplexity") == [] and r["accepted"] and r["quality_gate"] is None and r["track"] is None)
        pc, oc = self._qt("calib", "--imatrix-from", str(self.data), "--pure")
        self.assertTrue(pc.returncode == 0 and Path(f"{oc}.imatrix").is_file() and len(self._log("llama-imatrix")) == 1 and f"--imatrix {oc}.imatrix --pure" in self._log("llama-quantize")[0] and self._rec(oc)["type"] == "Q4_K_M")

        led = self.root / "ledger.jsonl"
        pp, op = self._qt("pass", "--kld-gate", "--eval-data", str(self.data), "--niah", "0.95", "--ledger", str(led), "--track", "default", kld=0.01)
        rp = self._rec(op)
        ppl_runs = self._log("llama-perplexity")
        self.assertTrue(pp.returncode == 0 and op.is_file() and "gate PASS" in pp.stdout and len(ppl_runs) == 2 and "--save-all-logits" in ppl_runs[0] and "--kl-divergence-base" in ppl_runs[1] and not Path(f"{op}.base.logits").exists() and rp["accepted"])
        self.assertEqual((rp["quality_gate"]["verdict"], rp["quality_gate"]["kld"], rp["quality_gate"]["registry_version"]), ("PASS", 0.01, rc.QUALITY_GATE_REGISTRY_VERSION))
        self.assertAlmostEqual(rp["measured"]["ppl_base"], 10.0)
        self.assertAlmostEqual(rp["quality_gate"]["ppl_delta_pct"], 0.5)
        rows = rc.load_abba_ledger(led)
        self.assertEqual((len(rows), rows[0]["quant"], rows[0]["quality_gate"]["verdict"], rows[0]["model"]), (1, "Q4_K_M", "PASS", self.model.name))

        pf, of = self._qt("fail", "--kld-gate", "--eval-data", str(self.data), "--niah", "0.95", kld=0.5)
        rf = self._rec(of)
        self.assertTrue(pf.returncode == 3 and not of.exists() and "REJECTED (FAIL)" in pf.stderr and not rf["accepted"] and rf["rejected"] == "FAIL" and rf["quality_gate"]["failures"] == ["kld"])
        pk, ok = self._qt("keep", "--kld-gate", "--kld", "0.9", "--ppl-delta-pct", "0.1", "--niah", "0.95", "--keep-on-fail")
        self.assertTrue(pk.returncode == 3 and ok.is_file() and not self._rec(ok)["accepted"])
        pm, om = self._qt("missing", "--kld-gate", "--eval-data", str(self.data), kld=0.001)
        self.assertTrue(pm.returncode == 3 and not om.exists() and self._rec(om)["quality_gate"]["verdict"] == "FAIL_MISSING_METRIC" and self._rec(om)["quality_gate"]["missing"] == ["niah"])
        pt, ot = self._qt("track", "--kld-gate", "--track", "no_such_track", "--kld", "0.01", "--ppl-delta-pct", "0.1", "--niah", "0.95")
        self.assertTrue(pt.returncode == 3 and self._rec(ot)["rejected"] == "FAIL_UNKNOWN_TRACK" and self._log("llama-perplexity") == [])
        ps, os_ = self._qt("size", "--max-size-gib", "1e-12")
        self.assertTrue(ps.returncode == 3 and not os_.exists() and self._rec(os_)["rejected"] == "FAIL_SIZE")
        self.assertIn("must differ", _ts.run_cli(["quantize", str(self.model), str(self.model)], env=self.env).stderr)
        self.assertEqual(self._qt("exists")[0].returncode, 0)
        self.assertIn("--overwrite", self._qt("exists")[0].stderr)

    def test_p0_ggml_specs_inkling_and_mixed_precision_moe(self) -> None:
        for tid, spec in ((19, (256, 50)), (40, (64, 36)), (41, (128, 18)), (42, (64, 18)), (43, (1, 1)), (44, (128, 50)), (45, (128, 34))):
            self.assertEqual(rc.GGML_TYPE_SPEC[tid], spec)
        entries = [m for m in json.loads((TOOLS_DIR / "model_catalog.json").read_text(encoding="utf-8"))["models"] if m["id"] == "inkling-2-mini"]
        self.assertTrue(len(entries) == 1 and float(entries[0]["total_params_b"]) >= 25.0 and int(entries[0]["n_layers"]) == 48 and float(entries[0]["expected_decode_tps"]["apple_agx_m4"]) <= 35.0)
        kv = rc.estimate_gguf_kv_gib({"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3, "inkling2_loop.embedding_length": 2304, "inkling2_loop.attention.head_count": 16, "inkling2_loop.attention.head_count_kv": 8, "inkling2_loop.attention.key_length": 128, "inkling2_loop.attention.value_length": 128, "inkling2_loop.attention.sliding_window": 1024}, 16384, "q4_0")
        self.assertTrue(0.20 < kv < 0.35)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "Mixed-Spine-Q8-Exps-IQ4XS.gguf"
            _write_gguf(mp, meta=[("general.architecture", 8, "minicpm5_moe"), ("minicpm5_moe.block_count", 4, 28), ("minicpm5_moe.embedding_length", 4, 2048), ("minicpm5_moe.attention.head_count", 4, 32), ("minicpm5_moe.attention.head_count_kv", 4, 2), ("minicpm5_moe.attention.key_length", 4, 128), ("minicpm5_moe.expert_count", 4, 160), ("minicpm5_moe.expert_used_count", 4, 16)], tensors=[("blk.0.ffn_gate.weight", (2048, 8192), 8), ("output.weight", (2048, 130560), 8), ("blk.1.ffn_gate_exps.weight", (2048, 512, 160), 23)])
            ceil = rc.compute_gguf_ceiling(mp, ctx=0)
            sp = rc.load_model_spec_from_gguf(mp, active_params_b=2.5, total_params_b=15.0)
            self.assertIsNotNone(sp.active_weight_gb_exact)
            self.assertAlmostEqual(rc.active_weight_gb(sp), ceil["dense_gb"] + ceil["moe_active_gb"] + ceil["lm_head_gb"], places=6)
            self.assertGreater(sp.lm_head_gib_estimate, 0.2)
            self.assertGreater(rc.active_weight_gb(sp), (sp.active_params_b * 1e9 * rc.model_bits_per_weight(sp) / 8.0) / rc.GB * 5.0)

    def test_headless_nvidia_detection_and_dspark_attach(self) -> None:
        import autoconfig_serve as ac
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "Inkling-2-Mini-UD-Q4_K_M.gguf"
            sidecar = root / "dspark-Inkling-2-Mini-BF16.gguf"
            _write_gguf(
                target,
                meta=[
                    ("general.architecture", 8, "inkling2_loop"),
                    ("inkling2_loop.block_count", 4, 24),
                    ("inkling2_loop.loop.start", 4, 6),
                    ("inkling2_loop.loop.end", 4, 18),
                    ("inkling2_loop.loop.count", 4, 3),
                    ("inkling2_loop.embedding_length", 4, 2304),
                    ("inkling2_loop.attention.head_count", 4, 16),
                    ("inkling2_loop.attention.head_count_kv", 4, 8),
                    ("inkling2_loop.attention.key_length", 4, 128),
                    ("inkling2_loop.attention.value_length", 4, 128),
                    ("inkling2_loop.attention.sliding_window", 4, 1024),
                ],
                tensors=[("blk.0.attn_q.weight", (2304, 2304), 12), ("token_embd.weight", (2304, 65536), 14)],
            )
            _write_gguf(
                sidecar,
                meta=[
                    ("general.architecture", 8, "dflash"),
                    ("dflash.block_size", 4, 4),
                    ("dflash.sample_from_anchor", 7, True),
                    ("dflash.has_confidence_head", 7, False),
                ],
                tensors=[("blk.0.attn_q.weight", (2304, 2304), 12)],
            )
            real_is_file = Path.is_file
            real_exists = Path.exists
            real_is_dir = Path.is_dir
            with (
                mock.patch.object(Path, "is_file", lambda self: False if str(self) == "/sys/class/drm/card0/device/vendor" else real_is_file(self)),
                mock.patch.object(Path, "is_dir", lambda self: False if str(self) == "/proc/driver/nvidia/gpus" else real_is_dir(self)),
                mock.patch.object(Path, "exists", lambda self: True if str(self) == "/dev/nvidiactl" else real_exists(self)),
            ):
                vendor, dev_id, _label, bw, is_uma = ac._detect_linux_silicon("x86_64", 64.0)
            self.assertEqual(vendor, "nvidia")
            self.assertTrue(dev_id.startswith("nvidia_linux_"))
            self.assertEqual(bw, 240.0)
            self.assertFalse(is_uma)
            hp = ac.HostProfile(device_id=dev_id, label="L40S headless", total_ram_gib=64.0, vram_gib=48.0, is_uma=False, vendor=vendor, bw_gbs=bw, os_name="linux", arch="x86_64")
            plan = ac.autoconfig_serve(target, host_profile=hp, safe_budget_override_gib=47.0, ctx=16384)
            sd = plan["policies"]["sidecar_draft"]
            self.assertTrue(sd["detected"], sd)
            self.assertEqual(sd["spec_type"], "draft-dspark")
            self.assertIn("--model-draft", sd["flags"])

            # Discrete VRAM budget routes QT-05 -ot offload even when host RAM is much larger.
            moe_big = root / "BigMoE-Discrete.gguf"
            _write_gguf(
                moe_big,
                meta=MUSE_SERVE_META + [("muse_glimmer.expert_count", 4, 64)],
                tensors=[("blk.0.ffn_gate_exps.weight", (4096, 4096, 64), 12), ("output.weight", (4096, 65536), 14)],
            )
            plan_ot = ac.autoconfig_serve(moe_big, host_profile=hp, safe_budget_override_gib=0.5, ctx=2048)
            self.assertTrue(plan_ot["policies"]["qt05"]["offload_needed"])
            self.assertIn("-ot", plan_ot["policies"]["qt05"]["flags"])

    def test_catalog_roof_sp09_tree_nodes_and_serve_moe_cache_fit(self) -> None:
        models = rc.load_model_catalog()
        anchors = rc.load_device_anchors()
        sf12 = models["selfforge_12b_dense_q4_k_xl"]
        mcpm = models["minicpm_o_5p5_q4_k_m"]
        self.assertEqual((sf12.arch, sf12.vocab, sf12.n_embd, sf12.swa_window), ("dense", 262144, 3840, 1024))
        self.assertEqual((mcpm.arch, mcpm.vocab, mcpm.n_embd), ("moe", 248168, 2048))

        m1 = anchors["m1pro_hk_0x6f"]
        r_sf = rc.evaluate_roof(m1, sf12, {"ctx": 8192, "kv_type": "q8_0"})
        r_mc = rc.evaluate_roof(m1, mcpm, {"ctx": 8192, "kv_type": "q8_0"})
        self.assertTrue(r_sf["large_vocab"] and r_mc["large_vocab"])
        self.assertEqual(r_sf["sp09_guidance"]["recommended_draft_vocab_limit"], 32768)
        self.assertEqual(r_mc["sp09_guidance"]["cli_flags"], ["--draft-vocab-limit", "32768"])

        r_tree_moe = rc.evaluate_roof(m1, mcpm, _spec_cfg(spec={"n_draft": 3, "tree_nodes": 4, "acceptance": 0.65, "draft_body_gib": 0.5, "draft_vocab": 32768}))
        r_tree_dense = rc.evaluate_roof(m1, sf12, _spec_cfg(spec={"n_draft": 6, "tree_nodes": 8, "acceptance": 0.70, "draft_body_gib": 0.43, "draft_vocab": 32768}))
        self.assertEqual((r_tree_moe["verify_tokens"], r_tree_dense["verify_tokens"]), (5, 9))

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "MiniCPM-o-5_5-Q4_K_M.gguf"
            _write_gguf(
                gp,
                meta=[
                    ("general.architecture", 8, "qwen35moe"),
                    ("qwen35moe.block_count", 4, 40),
                    ("qwen35moe.embedding_length", 4, 2048),
                    ("qwen35moe.attention.head_count", 4, 16),
                    ("qwen35moe.attention.head_count_kv", 4, 2),
                    ("qwen35moe.attention.key_length", 4, 256),
                    ("qwen35moe.expert_count", 4, 256),
                    ("qwen35moe.expert_used_count", 4, 8),
                ],
                tensors=[
                    ("blk.0.attn_q.weight", (2048, 2048), 12),
                    ("blk.1.ffn_gate_exps.weight", (2048, 512, 256), 12),
                    ("output.weight", (2048, 248168), 14),
                ],
            )
            ceil = rc.compute_gguf_ceiling(gp, ctx=8192, kv_type="q8_0")
            self.assertTrue(ceil["large_vocab"])
            self.assertEqual(ceil["sp09_guidance"]["env_hint"], "SANDRUNE_DRAFT_VOCAB_LIMIT=32768")

        moe_meta = {
            "general.architecture": "qwen35moe",
            "qwen35moe.block_count": 40,
            "qwen35moe.embedding_length": 2048,
            "qwen35moe.attention.head_count": 16,
            "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256,
            "qwen35moe.expert_count": 256,
            "qwen35moe.expert_used_count": 8,
            "qwen35moe.vocab_size": 248168,
        }
        sel_m1 = sr.select_recipe("MiniCPM-o-5_5-Q4_K_M.gguf", "m1pro_hk_0x6f")
        plan_m1 = sr.plan_serve_recipe(
            sel_m1, moe_meta, 19.71, ctx=8192, parallel=1, kv_type="q8_0", budget_gib=12.0,
            ctx_fixed=False, device_anchor=m1, model_spec=mcpm, model_filename="MiniCPM-o-5_5-Q4_K_M.gguf",
            is_uma=True, host_bw_gbs=166.9,
        )
        self.assertTrue(plan_m1["fits"] and plan_m1["moe_cache_plan"]["moe_cache_fit"])
        self.assertIn("--moe-cache-fit", plan_m1["recommended_flags"])
        self.assertIn("--load-mode", plan_m1["recommended_flags"])
        self.assertGreater(plan_m1["moe_cache_plan"]["partial_ncmoe"], 0)
        self.assertEqual(plan_m1["moe_cache_plan"]["est_device_cache_mib"], 0)
        self.assertTrue(plan_m1["speculative_plan"]["enabled"])

        rtx = anchors["rtx2060_maxq"]
        sel_rtx = sr.select_recipe("MiniCPM-o-5_5-Q4_K_M.gguf", "rtx2060_maxq")
        plan_rtx = sr.plan_serve_recipe(
            sel_rtx, moe_meta, 19.71, ctx=8192, parallel=1, kv_type="q8_0", budget_gib=5.4,
            ctx_fixed=False, device_anchor=rtx, model_spec=mcpm, model_filename="MiniCPM-o-5_5-Q4_K_M.gguf",
            host_ram_gib=16.0, is_uma=False, host_bw_gbs=247.12,
        )
        self.assertTrue(plan_rtx["fits"] and plan_rtx["moe_cache_plan"]["moe_cache_fit"])
        self.assertIn("--moe-cache-fit", plan_rtx["recommended_flags"])
        self.assertIn("--moe-cache-host-mib", plan_rtx["recommended_flags"])

        deck = anchors["steamdeck_rdna2"]
        sel_deck = sr.select_recipe("MiniCPM-o-5_5-Q4_K_M.gguf", "steamdeck_rdna2")
        plan_deck = sr.plan_serve_recipe(
            sel_deck, moe_meta, 19.71, ctx=8192, parallel=1, kv_type="q8_0", budget_gib=11.0,
            ctx_fixed=False, device_anchor=deck, model_spec=mcpm, model_filename="MiniCPM-o-5_5-Q4_K_M.gguf",
            is_uma=True, host_bw_gbs=60.0,
        )
        self.assertTrue(plan_deck["fits"] and plan_deck["moe_cache_plan"]["moe_cache_fit"])
        self.assertFalse(plan_deck["speculative_plan"]["enabled"])
        self.assertEqual(plan_deck["speculative_plan"]["gate"], "type1_bw_wall_below_100gbs")

        plan_lora = sr.plan_serve_recipe(
            sel_m1, moe_meta, 10.30, ctx=8192, parallel=1, kv_type="q8_0", budget_gib=12.0,
            ctx_fixed=False, device_anchor=m1, model_filename="SelfForge-35B-Gen8.2-IQ2_XXS.gguf",
            is_uma=True, host_bw_gbs=166.9, lora_active=True, draft_spec_type="draft-dflash2",
        )
        self.assertFalse(plan_lora["speculative_plan"]["enabled"])
        self.assertTrue(plan_lora["speculative_plan"]["suppressed_lora_mismatch"])
        self.assertTrue(any("9.9%" in a for a in plan_lora["advisories"]))


if __name__ == "__main__":
    unittest.main()
