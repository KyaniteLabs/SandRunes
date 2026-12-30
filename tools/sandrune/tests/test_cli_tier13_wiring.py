#!/usr/bin/env python3
"""E2E CLI tests for Tier 1-3 planner registry and canonical env flag wiring."""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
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

CLI_PATH = TOOLS_DIR / "sandrune"
EXPECTED_PLANNERS = (
    ("quant", "QT-01", 1, "quant_planner"), ("rotate-awq", "QT-03", 1, "rotation_quant"),
    ("moe-place", "MO-04", 1, "moe_placement"), ("drafter-catalog", "SP-08", 1, "drafter_catalog"),
    ("compact", "SV-08", 1, "context_compactor"), ("cascade", "SV-09", 1, "cascade_router"),
    ("autotune-db", "KE-05", 1, "evolve.autotune_db"), ("kloop-adaptive", "MO-08", 2, "kloop_adaptive"),
    ("multigpu", "KE-14", 2, "multigpu_split"), ("disagg", "SV-03", 2, "disagg_pd"),
    ("mesh-parallel", "SV-04", 2, "mesh_parallel"), ("drafter-train", "SP-13", 2, "drafter_train"),
    ("mtp", "SP-14", 2, "mtp_planner"), ("vendor-profiles", "QT-07", 2, "evolve.vendor_matrix_profiles"),
    ("cpu-vec", "KE-11", 2, "cpu_vec_planner"), ("hk-readiness", "TP-06", 2, "hk_coopmat_readiness"),
    ("diffusion", "MO-13", 2, "diffusion_sched"), ("arm-simd", "TP-10", 2, "arm_simd_planner"),
    ("multimodal", "KE-13", 2, "multimodal_planner"), ("act-sparsity", "MO-12", 3, "act_sparsity"),
    ("qat-lowbit", "QT-12", 3, "qat_lowbit"), ("distill", "QT-11", 3, "distill_recipes"),
    ("kv-lowrank", "KV-14", 3, "kv_lowrank_merge"), ("model-prune", "QT-10", 3, "model_pruner"),
    ("moe-prune", "MO-02", 3, "moe_pruner"),
)
SERVE_BOOL_FLAG_ENVS = (
    ("--radix-prefix", "SANDRUNE_RADIX_PREFIX"), ("--cache-sched", "SANDRUNE_CACHE_SCHED"),
    ("--prefix-snapshots", "SANDRUNE_PREFIX_SNAPSHOTS"), ("--spec-sched", "SANDRUNE_SPEC_SCHED"),
    ("--kv-head-alloc", "SANDRUNE_KV_HEAD_ALLOC"), ("--kv-evict", "SANDRUNE_KV_EVICT"),
    ("--block-sparse-attn", "SANDRUNE_BLOCK_SPARSE_ATTN"), ("--mla-latent", "SANDRUNE_MLA_LATENT"),
    ("--kv-crosslayer", "SANDRUNE_KV_CROSSLAYER"), ("--spec-tree", "SANDRUNE_SPEC_TREE"),
    ("--self-spec", "SANDRUNE_SELF_SPEC"), ("--loop-draft", "SANDRUNE_LOOP_DRAFT"),
    ("--vocab-shortlist", "SANDRUNE_VOCAB_SHORTLIST"), ("--dense-early-exit", "SANDRUNE_DENSE_EARLY_EXIT"),
    ("--vk-tc-select", "SANDRUNE_VK_TC_SELECT"), ("--vk-fp8-guard", "SANDRUNE_VK_FP8_GUARD"),
)


def _load_cli():
    return _ts.load_cli_module("sandrune_cli_tier13_test")


def _write_gguf(path: Path, *, arch: str = "qwen3", name: str = "Qwen3-4B", n_layers: int = 36, n_embd: int = 2560, n_heads: int = 20, n_kv_heads: int = 4) -> None:
    meta = {
        "general.architecture": arch, "general.name": name, f"{arch}.block_count": n_layers,
        f"{arch}.context_length": 32768, f"{arch}.embedding_length": n_embd,
        f"{arch}.attention.head_count": n_heads, f"{arch}.attention.head_count_kv": n_kv_heads,
        f"{arch}.attention.key_length": n_embd // n_heads, f"{arch}.attention.value_length": n_embd // n_heads,
    }
    _ts.write_synthetic_gguf(path, metadata=meta, tensors=[("blk.0.attn_q.weight", (16, 16), 1, 512)])


def _make_bins(root: Path, names: tuple[str, ...]) -> Path:
    bd = root / "bin"
    bd.mkdir(parents=True, exist_ok=True)
    for n in names:
        p = bd / n
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    return bd


def _write_kloop_stub(path: Path, version: int, *, q_plans: int = 3, scoring: int = 1, magic: bytes = b"PSP3", claim_len: int | None = None, size: int = 192) -> None:
    buf = bytearray(size)
    buf[0:4] = b"KLOP"
    struct.pack_into("<I", buf, 4, version)
    if version == 3 and size >= 96:
        buf[64:68] = magic
        struct.pack_into("<I", buf, 68, 192)
        struct.pack_into("<Q", buf, 72, size if claim_len is None else claim_len)
        struct.pack_into("<I", buf, 88, q_plans)
        struct.pack_into("<I", buf, 92, scoring)
    path.write_bytes(bytes(buf))


_MOCK_VK = {"device": "Lavapipe", "driver": "llvmpipe", "api": "1.3", "subgroup_size": 4, "all_devices": [], "selected_id": None, "error": None,
            "push_descriptor": False, "int_dot": False, "calibrated_timestamps": False, "pipeline_exec_props": False, "coopmat": False, "external_memory_host": False}


class TestPlanRegistry(unittest.TestCase):
    def test_plan_list_dispatch_and_errors(self) -> None:
        pj = _ts.run_cli(["plan", "list", "--json"])
        data = json.loads(pj.stdout, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
        self.assertEqual((pj.returncode, data["count"], [(p["name"], p["id"], p["tier"], p["module"]) for p in data["planners"]]), (0, 25, list(EXPECTED_PLANNERS)), pj.stderr)
        tc = {1: 0, 2: 0, 3: 0}
        for p in data["planners"]:
            self.assertTrue(isinstance(p["summary"], str) and p["summary"].strip())
            tc[p["tier"]] += 1
        self.assertEqual(tc, {1: 7, 2: 12, 3: 6})

        pt = _ts.run_cli(["plan", "list"])
        self.assertEqual(pt.returncode, 0, pt.stderr)
        for name, pid, tier, mod in EXPECTED_PLANNERS:
            self.assertTrue(name in pt.stdout and pid in pt.stdout and f"T{tier}" in pt.stdout and mod in pt.stdout)
        with tempfile.TemporaryDirectory() as td:
            for name, _, _, _ in EXPECTED_PLANNERS:
                with self.subTest(planner=name):
                    pr = _ts.run_cli(["plan", name, "--help"], cwd=Path(td))
                    self.assertTrue(pr.returncode == 0 and (pr.stdout + pr.stderr).strip() and "Traceback" not in pr.stderr, (name, pr.stderr))

        pr = _ts.run_cli(["plan", "rotate-awq", "--demo", "--json"])
        self.assertTrue(pr.returncode == 0 and json.loads(pr.stdout, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))["gate"]["passed"], pr.stderr)
        bad_q = _ts.run_cli(["plan", "quant"])
        self.assertTrue(bad_q.returncode == 2 and "Traceback" not in bad_q.stderr)
        for bad in ("no-such-planner", "bad\nname", "bad\x07name"):
            pb = _ts.run_cli(["plan", bad])
            self.assertTrue(pb.returncode == 2 and "ERROR:" in pb.stderr and "Traceback" not in pb.stderr)
        eb = io.StringIO()
        with contextlib.redirect_stderr(eb):
            self.assertEqual(_load_cli()._dispatch_plan_argv(["bad\x00name"]), 2)
        self.assertIn("ERROR:", eb.getvalue())
        ph = _ts.run_cli(["plan", "--help"])
        self.assertTrue(ph.returncode == 0 and "sandrunes plan" in ph.stdout and "list [--json]" in ph.stdout)


class TestServeTier13Flags(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name).resolve()
        self.model = self.root / "Qwen3-4B-Q4_K_M.gguf"
        _write_gguf(self.model)
        self.env = {"SANDRUNE_BIN_DIR": str(_make_bins(self.root, ("llama-server", "llama-bench")))}

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_override_vars_serve_env_and_path_guards(self) -> None:
        cli = _load_cli()
        for _fl, en in (*SERVE_BOOL_FLAG_ENVS, ("", "SANDRUNE_PREFIX_INDEX_DIR"), ("", "SANDRUNE_AUTOTUNE_DB")):
            self.assertIn(en, cli.SANDRUNE_OVERRIDE_VARS)
        pd, ad = self.root / "prefix_idx", self.root / "autotune.db"
        proc = _ts.run_cli(["serve", str(self.model), "--alias", "tier13test", "--dry-run", "--prefix-index-dir", str(pd), "--autotune-db", str(ad), *(f for f, _ in SERVE_BOOL_FLAG_ENVS)], env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        if sys.platform == "win32":
            for tok in (f"$env:SANDRUNE_PREFIX_INDEX_DIR = '{pd}'", f"$env:SANDRUNE_AUTOTUNE_DB = '{ad}'", *(f"$env:{en} = '1'" for _, en in SERVE_BOOL_FLAG_ENVS)):
                self.assertIn(tok, out)
        else:
            for tok in (f'Environment="SANDRUNE_PREFIX_INDEX_DIR={pd}"', f'Environment="SANDRUNE_AUTOTUNE_DB={ad}"', *(f'Environment="{en}=1"' for _, en in SERVE_BOOL_FLAG_ENVS), '"--cors-origins" "localhost"', "MemoryHigh=", "MemoryMax=", "MemorySwapMax=256M"):
                self.assertIn(tok, out)

        rd, ld = self.root / "real_idx", self.root / "link_idx"
        rd.mkdir()
        (rd / "child").mkdir()
        ld.symlink_to(rd)
        for val in ("", "   ", f"{self.root}/a/../b", f"{self.root}/a\nb", f"{self.root}/a\x07b", str(ld), f"{ld}/", str(ld / "nested")):
            pr = _ts.run_cli(["serve", str(self.model), "--alias", "t", "--dry-run", "--prefix-index-dir", val], env=self.env)
            self.assertTrue(pr.returncode != 0 and "ERROR:" in pr.stderr and "Traceback" not in pr.stderr, val)
        for bad in (f"{self.root}/a\x00b", str(ld / "child")):
            with self.assertRaisesRegex(SystemExit, "ERROR:"):
                cli._validate_safe_path(bad, "--prefix-index-dir", reject_symlink=True)
        rp = self.root / "real_parent/sub"
        rp.mkdir(parents=True)
        cfg = rp / "cascade.json"
        cfg.write_text("[]", encoding="utf-8")
        sp = self.root / "sym_parent"
        sp.symlink_to(rp.parent)
        self.assertEqual(cli._validate_safe_path(str(cfg), "--cascade-config", reject_symlink=True), str(cfg))
        with self.assertRaisesRegex(SystemExit, "symlink"):
            cli._validate_safe_path(str(sp / "sub/cascade.json"), "--cascade-config", reject_symlink=True)
        self.assertEqual((cli._validate_context_budget_tokens(256), cli._validate_context_budget_tokens(1_000_000)), (256, 1_000_000))
        for bad in (255, 1_000_001, 10**400, True):
            with self.assertRaisesRegex(SystemExit, "ERROR:"):
                cli._validate_context_budget_tokens(bad)
        for val in ("", "   ", f"{self.root}/sub/../db.json", f"{self.root}/bad\rdb.json", f"{self.root}/bad\x1bdb.json"):
            pr = _ts.run_cli(["serve", str(self.model), "--alias", "t", "--dry-run", "--autotune-db", val], env=self.env)
            self.assertTrue(pr.returncode != 0 and "ERROR:" in pr.stderr and "Traceback" not in pr.stderr, val)


class TestRouterChatCodeAdviseQuantizeAndHygiene(unittest.TestCase):
    def test_help_router_chat_code_flags(self) -> None:
        for sub, needles in (("router", ("--cascade-config",)), ("chat", ("--context-budget-tokens",)), ("code", ("--context-budget-tokens",)), ("quantize", ("--mixed-plan", "--rotate-awq"))):
            pr = _ts.run_cli([sub, "--help"])
            self.assertTrue(pr.returncode == 0 and all(n in pr.stdout for n in needles), (sub, pr.stderr))
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as td:
            cfg, lnk = Path(td).resolve() / "cascade.json", Path(td) / "cascade_link.json"
            cfg.write_text("{}", encoding="utf-8")
            lnk.symlink_to(cfg)
            cap: dict[str, str | None] = {}
            rmod = types.SimpleNamespace(serve_router=lambda **_: cap.__setitem__("env", os.environ.get("SANDRUNE_CASCADE_CONFIG")) or 0)
            mmod = types.SimpleNamespace(detect_local_tailnet_ip=lambda: None, generate_share_token=lambda: "tok")
            with mock.patch.object(cli, "_load_mesh_router_module", return_value=rmod), mock.patch.object(cli, "_load_mesh_module", return_value=mmod), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
                cli.cmd_router(argparse.Namespace(host="127.0.0.1", port=8088, tailnet=False, auth_token=None, cascade_config=str(cfg), json=False))
            self.assertEqual(cap["env"], str(cfg))
            for bad in ("", f"{td}/../escape.json", f"{td}/bad\n.json", str(lnk)):
                with mock.patch.object(cli, "_load_mesh_router_module", return_value=rmod), mock.patch.object(cli, "_load_mesh_module", return_value=mmod), self.assertRaisesRegex(SystemExit, "ERROR:"):
                    cli.cmd_router(argparse.Namespace(host="127.0.0.1", port=8088, tailnet=False, auth_token=None, cascade_config=bad, json=False))

        for bad in (255, 0, -1, 1_000_001, 10**400, True):
            with self.assertRaisesRegex(SystemExit, "ERROR:"):
                cli.cmd_chat(argparse.Namespace(prompt="hi", server="http://127.0.0.1:8080", peer=None, model=None, system=None, no_auto_code=False, max_turns=2, timeout=5.0, llm_timeout=None, allow_chat=False, no_mcp=True, session=None, context_budget_tokens=bad, json=False))
            with self.assertRaisesRegex(SystemExit, "ERROR:"):
                cli.cmd_code(argparse.Namespace(sdk=True, source=None, file=None, goal=None, server="http://127.0.0.1:8080", model=None, max_turns=2, timeout=5.0, llm_timeout=None, allow_chat=False, session=None, context_budget_tokens=bad, json=False))
        cap2: dict[str, str | None] = {}
        fcm = types.SimpleNamespace(run_unified_chat_turn=lambda *_, **__: cap2.__setitem__("chat", os.environ.get("SANDRUNE_CONTEXT_BUDGET_TOKENS")) or {"ok": True, "answer": "ok"}, get_sdk_manifest=lambda: cap2.__setitem__("code", os.environ.get("SANDRUNE_CONTEXT_BUDGET_TOKENS")) or {"ok": True}, CODE_MODE_SDK_SPEC="sdk")
        with mock.patch.dict(sys.modules, {"code_mode": fcm}), mock.patch.dict(os.environ, {}, clear=False), contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("SANDRUNE_CONTEXT_BUDGET_TOKENS", None)
            cli.cmd_chat(argparse.Namespace(prompt="hi", server="http://127.0.0.1:8080", peer=None, model=None, system=None, no_auto_code=False, max_turns=2, timeout=5.0, llm_timeout=None, allow_chat=False, no_mcp=True, session=None, context_budget_tokens=2048, json=False))
            cli.cmd_code(argparse.Namespace(sdk=True, source=None, file=None, goal=None, server="http://127.0.0.1:8080", model=None, max_turns=2, timeout=5.0, llm_timeout=None, allow_chat=False, session=None, context_budget_tokens=4096, json=True))
        self.assertEqual((cap2["chat"], cap2["code"]), ("2048", "4096"))

    def test_advise_quantize_and_cli_hygiene(self) -> None:
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model, out_model = root / "Qwen3-4B-Q4_K_M.gguf", root / "out.gguf"
            _write_gguf(model)
            bdir = _make_bins(root, ("llama-quantize",))
            fvk = {"device": "Apple M2 Pro", "driver": "Honeykrisp", "driver_name": "Honeykrisp", "coopmat": True, "int_dot": True, "all_devices": [], "selected_id": "Vulkan0"}
            fmem = {"total": 16.0, "available": 12.0, "swap_total": 0.0, "swap_free": 0.0}
            fgrd = {"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": []}
            b1, b2 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "get_vulkan_summary", return_value=fvk), mock.patch.object(cli, "get_mem_info_gib", return_value=fmem), mock.patch.object(cli, "get_live_vram_guard_gib", return_value=fgrd):
                with contextlib.redirect_stdout(b1):
                    cli.cmd_advise(argparse.Namespace(model=str(model), device="auto", ctx=8192, kv_type="auto"))
                with mock.patch.object(cli, "_load_planner_module", side_effect=ImportError("unavailable")), contextlib.redirect_stdout(b2):
                    cli.cmd_advise(argparse.Namespace(model=str(model), device="auto", ctx=8192, kv_type="auto"))
            self.assertTrue("[DRAFT] SP-08 match:" in b1.getvalue() and "[CPU]   KE-11 hint:" in b1.getvalue() and "SANDRUNES HARDWARE-AWARE MODEL ADVISOR" in b2.getvalue() and "[DRAFT]" not in b2.getvalue() and "[CPU]" not in b2.getvalue())

            sp = root / "qt01_spec.json"
            sp.write_text(json.dumps({"schema": "sandrune.quant_planner_qt01.v1", "quality_track": "default", "budget": {"target_bpw": 8.0}, "model": {"n_embd": 256, "vocab": 1024, "n_layers": 1, "n_kv_heads": 4, "head_dim": 64}, "tensors": [{"name": "token_embd.weight", "shape": [256, 1024], "dtype": "f16"}, {"name": "blk.0.attn_q.weight", "shape": [256, 256], "dtype": "f16"}, {"name": "blk.0.attn_norm.weight", "shape": [256], "dtype": "f32"}]}), encoding="utf-8")
            qargs = argparse.Namespace(model=str(model), out=str(out_model), type="Q4_K_M", imatrix=None, imatrix_from=None, pure=False, leave_output_tensor=False, threads=2, ctx=512, timeout=30.0, overwrite=True, max_size_gib=None, kld_gate=False, track="default", eval_data=None, kld=None, ppl_delta_pct=None, niah=None, receipt=None, ledger=None, keep_on_fail=False, mixed_plan=str(sp), rotate_awq=True)
            eb = io.StringIO()
            with mock.patch.object(cli, "find_sandrune_bin", return_value=bdir), mock.patch.object(cli, "_qt_run", side_effect=lambda cmd, env, what, timeout: (out_model.write_bytes(b"GGUF" + b"\x00" * 128), subprocess.CompletedProcess(cmd, 0, "", ""))[1]), contextlib.redirect_stderr(eb), contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_quantize(qargs)
            rec = json.loads((root / "out.gguf.qt02.json").read_text(encoding="utf-8"))
            self.assertTrue(rec["mixed_plan"] is not None and rec["rotate_awq"] is not None and "QT-01 quant plan" in eb.getvalue() and "QT-03 Rotation + AWQ" in eb.getvalue())
            bad_sp = root / "bad_spec.json"
            bad_sp.write_text('{"schema": "wrong"}', encoding="utf-8")
            with mock.patch.object(cli, "_qt_run") as mr, self.assertRaisesRegex(SystemExit, "ERROR: --mixed-plan"):
                cli.cmd_quantize(argparse.Namespace(**{**vars(qargs), "mixed_plan": str(bad_sp), "rotate_awq": False}))
            mr.assert_not_called()

        raw = CLI_PATH.read_bytes()
        self.assertEqual([i for i, b in enumerate(raw) if b >= 128], [])
        txt = raw.decode("ascii")
        self.assertNotIn("shell=True", txt)
        self.assertEqual([n.lineno for n in ast.walk(ast.parse(txt, filename=str(CLI_PATH))) if isinstance(n, ast.Assert)], [])


class TestServeKloopAdaptive(unittest.TestCase):
    """MO-08 `sandrunes serve --kloop-adaptive`: .kloop v3 tier selection pinned via MINICPM5_LOOP_PASS_SPEC/PLAN_IDX."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _ts.load_cli_module("sandrune_cli_tier13_kloop_adaptive")

    def _serve_dry_run(self, argv: list[str]) -> tuple[object, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(self.cli, "find_sandrune_bin", return_value=Path("/tmp/fake-sandrune-bin")),
            mock.patch.object(self.cli, "get_vulkan_summary", return_value=dict(_MOCK_VK)),
            mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": 32.0, "available": 24.0}),
            mock.patch.object(self.cli, "get_live_vram_guard_gib", return_value={"free_gib": None, "backend": "none", "active_llm_units": [], "active_llm_pids": []}),
            mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}),
            mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None),
            mock.patch.object(self.cli.sys, "platform", "linux"),
            mock.patch.object(self.cli.sys, "argv", ["sandrune", *argv]),
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
        ):
            try:
                self.cli.main()
            except SystemExit as exc:
                return exc.code, out.getvalue(), err.getvalue()
        return 0, out.getvalue(), err.getvalue()

    def _assert_rejected(self, argv: list[str], needle: str) -> None:
        code, out, err = self._serve_dry_run(argv)
        msg = code if isinstance(code, str) else ""
        self.assertTrue(msg.startswith("ERROR:") and needle in msg and "Traceback" not in err and "MINICPM5_LOOP_PASS_SPEC" not in out, (argv, code, err[-400:]))

    def test_kloop_adaptive_selects_v3_tier_and_pins_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            mcpm5 = root / "mcpm5.gguf"
            _write_gguf(mcpm5, arch="minicpm5moe", name="MiniCPM5-MoE", n_layers=4, n_embd=256, n_heads=4, n_kv_heads=2)
            v3_auto, v3_fixed = root / "auto.kloop", root / "fixed.kloop"
            _write_kloop_stub(v3_auto, 3, q_plans=3, scoring=1)
            _write_kloop_stub(v3_fixed, 3, q_plans=1, scoring=0)
            for hint, loop_f, spec, idx in (
                ("chat", v3_auto, "tier=0", "0"), ("summarization:1024", v3_auto, "tier=1", "1"), ("reasoning:4096", v3_auto, "tier=2", "2"),
                ("code:8192", v3_auto, "tier=2", "2"), ("reasoning:4096", v3_fixed, "fixed", "0"),
            ):
                with self.subTest(hint=hint, loop=loop_f.name):
                    code, out, err = self._serve_dry_run(["serve", str(mcpm5), "--alias", "m", "--loop", str(loop_f), "--kloop-adaptive", hint, "--dry-run"])
                    self.assertTrue(code in (0, None), (code, err[-600:]))
                    for tok in (f'Environment="MINICPM5_LOOP_ADAPTER={loop_f}"', f'Environment="MINICPM5_LOOP_PASS_SPEC={spec}"', f'Environment="MINICPM5_LOOP_PLAN_IDX={idx}"'):
                        self.assertIn(tok, out)
                    self.assertNotIn("MINICPM5_LOOP_PASSES", out)
                    self.assertNotIn("MINICPM5_LOOP_PASS_SPEC=auto", out)
                    self.assertTrue("MO-08 kloop-adaptive" in err and f"pass_spec={spec}" in err and "Traceback" not in err, err[-600:])
            # Without --kloop-adaptive/--loop-plan the CLI pins nothing: the runtime defaults to auto on Q=3.
            explicit = self._serve_dry_run(["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--dry-run"])[1]
            self.assertIn('Environment="MINICPM5_LOOP_ADAPTER=', explicit)
            self.assertNotIn("MINICPM5_LOOP_PASS_SPEC", explicit)
            self.assertNotIn("MINICPM5_LOOP_PLAN_IDX", explicit)

            # Ambient v3-forbidden vars are scrubbed in foreground sandrune_env and emit UnsetEnvironment= in systemd units.
            with mock.patch.dict(os.environ, {"MINICPM5_LOOP_PASSES": "4", "MINICPM5_LOOP_PLAN_IDX": "0", "SANDRUNES_KV_POLICY": "bad.skv"}, clear=False):
                fg_env = self.cli.sandrune_env(Path("/tmp/fake-sandrune-bin"), extra={
                    "MINICPM5_LOOP_PASSES": None, "SANDRUNE_KV_POLICY": None, "SANDRUNES_KV_POLICY": None,
                    "MINICPM5_LOOP_ADAPTER": str(v3_auto), "MINICPM5_LOOP_PASS_SPEC": "tier=2", "MINICPM5_LOOP_PLAN_IDX": "2",
                })
                self.assertNotIn("MINICPM5_LOOP_PASSES", fg_env)
                self.assertNotIn("SANDRUNE_KV_POLICY", fg_env)
                self.assertEqual(fg_env["MINICPM5_LOOP_PLAN_IDX"], "2")
                fg_auto = self.cli.sandrune_env(Path("/tmp/fake-sandrune-bin"), extra={
                    "MINICPM5_LOOP_PASSES": None, "MINICPM5_LOOP_PLAN_IDX": None, "MINICPM5_LOOP_PASS_SPEC": None,
                    "MINICPM5_LOOP_ADAPTER": str(v3_auto),
                })
                self.assertNotIn("MINICPM5_LOOP_PLAN_IDX", fg_auto)
                self.assertNotIn("MINICPM5_LOOP_PASSES", fg_auto)
                unit_amb = self._serve_dry_run(["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--kloop-adaptive", "reasoning:4096", "--dry-run"])[1]
                self.assertIn("UnsetEnvironment=", unit_amb)
                self.assertIn("MINICPM5_LOOP_PASSES", unit_amb.split("UnsetEnvironment=", 1)[1])
                self.assertIn('Environment="MINICPM5_LOOP_PLAN_IDX=2"', unit_amb)

    def test_kloop_adaptive_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            mcpm5, other, mmproj = root / "mcpm5.gguf", root / "qwen.gguf", root / "mmproj.gguf"
            _write_gguf(mcpm5, arch="minicpm5moe", name="MiniCPM5-MoE", n_layers=4, n_embd=256, n_heads=4, n_kv_heads=2)
            _write_gguf(other, arch="qwen3moe", name="Qwen3-MoE")
            _write_gguf(mmproj, arch="clip", name="clip")
            v3_auto, v3_fixed, v2_file, v3_trunc, v3_bad_q = (root / n for n in ("auto.kloop", "fixed.kloop", "v2.kloop", "trunc.kloop", "bad_q.kloop"))
            _write_kloop_stub(v3_auto, 3, q_plans=3, scoring=1)
            _write_kloop_stub(v3_fixed, 3, q_plans=1, scoring=0)
            _write_kloop_stub(v2_file, 2, size=64)
            _write_kloop_stub(v3_trunc, 3, size=64)
            _write_kloop_stub(v3_bad_q, 3, q_plans=2)
            base, ka = ["serve", str(mcpm5), "--alias", "m", "--dry-run"], "--kloop-adaptive"
            for hint in ("insane", "easy", "tier=3", "chat:abc", "chat:-1", "chat:", "chat\n", "chat\x07", "", " "):
                with self.subTest(hint=repr(hint)):
                    self._assert_rejected([*base, ka, hint], "--kloop-adaptive")
            for extra, needle in (
                ([ka, "chat"], "--kloop-adaptive requires --loop"),
                ([ka, "chat", "--mmproj", str(mmproj)], "--kloop-adaptive requires --loop"),
                (["--loop", str(v2_file), ka, "chat"], "--kloop-adaptive requires a .kloop v3 adapter"),
                (["--loop", str(v3_trunc), ka, "chat"], "truncated"),
                (["--loop", str(v3_bad_q), ka, "chat"], "plan count"),
                (["--loop", str(v3_auto), "--loop-plan", "easy", ka, "chat"], "conflicts with --loop-plan"),
                (["--loop", str(v3_auto), "--kloop-plan", "auto", ka, "chat"], "conflicts with --loop-plan"),
                (["--loop", str(v3_auto), ka, "chat", "--loop-passes", "4"], "--loop-passes is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--loop-repulsion-beta", "1.5"], "--loop-repulsion-beta is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--loop-moe-route-replay"], "--loop-moe-route-replay is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--moe-k", "8"], "--moe-k is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--moe-k-schedule", "8,8,8,8"], "--moe-k-schedule is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--kv-policy", str(v3_auto)], "--kv-policy is forbidden"),
                (["--loop", str(v3_auto), ka, "chat", "--dory2-loops", "2"], "--dory2-loops"),
                (["--loop", str(v3_auto), ka, "chat", "--dory2-loops", "1"], "--dory2-loops"),
                (["--loop", str(v3_auto), ka, "chat", "--mmproj", str(mmproj)], "--mmproj"),
                (["--loop", str(v3_fixed), ka, "chat", "--mmproj", str(mmproj)], "--mmproj"),
            ):
                with self.subTest(extra=[str(e) for e in extra]):
                    self._assert_rejected([*base, *extra], needle)
            self._assert_rejected(["serve", str(other), "--alias", "m", "--loop", str(v3_auto), ka, "chat", "--dry-run"], "MiniCPM5")
            self._assert_rejected(["serve", str(other), "--alias", "m", "--loop", str(v3_auto), ka, "chat", "--dry-run"], "--kloop-adaptive requires a MiniCPM5 model")
            with mock.patch.object(self.cli, "_load_planner_module", side_effect=ImportError("planner module tools.sandrune.kloop_adaptive not found")):
                self._assert_rejected([*base, "--loop", str(v3_auto), ka, "chat"], "kloop_adaptive")
            cli = self.cli
            for bad in ("chat\n", "chat\x00", "chat\r", ""):
                with self.subTest(validate=repr(bad)), self.assertRaisesRegex(SystemExit, "ERROR: --kloop-adaptive"):
                    cli._validate_kloop_adaptive(bad)
            self.assertEqual(cli._validate_kloop_adaptive("Reasoning: 4096"), {"task_class": "reasoning", "prompt_tokens": 4096})

    def test_kloop_adaptive_help_is_advanced_opt_in(self) -> None:
        ph = _ts.run_cli(["serve", "--help-advanced"], timeout=60)
        self.assertTrue(ph.returncode == 0 and "--kloop-adaptive" in ph.stdout and "MO-08" in ph.stdout, ph.stderr[-400:])
        self.assertNotIn("--kloop-adaptive", _ts.run_cli(["serve", "--help"], timeout=60).stdout)


class TestCacheSchedDocAndDoctorSync(unittest.TestCase):
    """SV-02 SANDRUNE_CACHE_SCHED: C++ wiring, ENV-VARS.md row, --cache-sched flag, and doctor visibility."""

    def test_env_doc_row_matches_cpp_wiring_and_cli_flag(self) -> None:
        doc = (_ts.REPO_ROOT / "docs/sandrune/ENV-VARS.md").read_text(encoding="utf-8")
        rows = [ln for ln in doc.splitlines() if ln.startswith("| `SANDRUNE_CACHE_SCHED` |")]
        self.assertEqual(len(rows), 1, rows)
        m = re.match(r"^\| `SANDRUNE_CACHE_SCHED` \| `(?P<owner>[^`]+)` \| (?P<purpose>.+) \|$", rows[0])
        self.assertIsNotNone(m, rows[0])
        self.assertEqual(m.group("owner"), "tools/server/server-context.cpp")
        for tok in ("SV-02", "`0` or `1`", "strict parser", "--cache-sched", "not auto-enabled"):
            self.assertIn(tok, m.group("purpose"))
        self.assertTrue(rows[0].isascii() and "\x00" not in rows[0])
        cpp = (_ts.REPO_ROOT / "tools/server/server-context.cpp").read_text(encoding="utf-8")
        self.assertIn('sandrune_parse_strict_bool01_env("SANDRUNE_CACHE_SCHED", sandrune_opt_cache_sched, err)', cpp)
        self.assertRegex(cpp, r"slot_sched\.enable_cache_sched\s*=\s*sandrune_opt_cache_sched;")
        for sib in ("SANDRUNE_RADIX_PREFIX", "SANDRUNE_CACHE_SCHED", "SANDRUNE_RESULT_CACHE"):
            self.assertEqual(sum(1 for ln in doc.splitlines() if ln.startswith(f"| `{sib}` |")), 1, sib)
        lines = doc.splitlines()
        self.assertLess(next(i for i, ln in enumerate(lines) if ln.startswith("| `SANDRUNE_AUTOTUNE_DB` |")), next(i for i, ln in enumerate(lines) if ln.startswith("| `SANDRUNE_CACHE_SCHED` |")))
        self.assertLess(next(i for i, ln in enumerate(lines) if ln.startswith("| `SANDRUNE_CACHE_SCHED` |")), next(i for i, ln in enumerate(lines) if ln.startswith("| `SANDRUNE_DENSE_EARLY_EXIT` |")))
        cli = _load_cli()
        self.assertIn(("--cache-sched", "cache_sched", "SANDRUNE_CACHE_SCHED"), cli.SERVE_TIER13_BOOL_FLAGS)
        self.assertIn("SANDRUNE_CACHE_SCHED", cli.SANDRUNE_OVERRIDE_VARS)
        proc = _ts.run_cli(["serve", "--help-advanced"], timeout=60)
        self.assertTrue(proc.returncode == 0 and "--cache-sched" in proc.stdout, proc.stderr[-400:])

    def test_doctor_surfaces_cache_sched_state(self) -> None:
        cli = _ts.load_cli_module("sandrune_cli_tier13_doctor")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            bdir = _make_bins(root, ("llama-bench",))

            def doctor(env_extra: dict[str, str]) -> str:
                out = io.StringIO()
                with mock.patch.dict(os.environ, {"SANDRUNE_BIN_DIR": str(bdir), "XDG_CACHE_HOME": str(root / "cache"), **env_extra}, clear=False), \
                     mock.patch.object(cli, "get_vulkan_summary", return_value=dict(_MOCK_VK)), \
                     mock.patch.object(cli, "get_mem_info_gib", return_value={"total": 16.0, "available": 12.0, "swap_total": 0.0, "swap_free": 0.0}), \
                     mock.patch.object(cli, "get_live_vram_guard_gib", return_value={"free_gib": None, "total_gib": None, "gtt_free_gib": None, "backend": "none", "active_llm_units": [], "active_llm_pids": []}), \
                     mock.patch.object(cli, "get_macsmc_telemetry", return_value={"ac_online": True, "system_w": None, "heatpipe_w": None, "fan_rpms": [], "source": "mock"}), \
                     mock.patch.object(cli, "detect_peak_bw", return_value=None), \
                     mock.patch.object(cli, "find_default_coopmat_icd", return_value=None), \
                     mock.patch.object(cli, "_lazy_mod", return_value=None), \
                     contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    os.environ.pop("SANDRUNE_CACHE_SCHED", None)
                    os.environ.pop("SANDRUNES_CACHE_SCHED", None)
                    os.environ.update(env_extra)
                    cli.cmd_doctor(argparse.Namespace(coopmat=False, device="auto"))
                return out.getvalue()

            off = doctor({})
            self.assertEqual(sum(1 for ln in off.splitlines() if ln.startswith("Cache Sched     :")), 1, off)
            self.assertIn("Cache Sched     : off", off)
            self.assertIn("--cache-sched", off)
            self.assertIn("SV-02", off)
            self.assertLess(off.index("Pipeline Cache  :"), off.index("Cache Sched     :"))
            self.assertLess(off.index("Cache Sched     :"), off.index("Vulkan Levers:"))
            self.assertIn("SANDRUNE_CACHE_SCHED=1 (on)", doctor({"SANDRUNE_CACHE_SCHED": "1"}))
            self.assertIn("SANDRUNE_CACHE_SCHED=0 (off)", doctor({"SANDRUNE_CACHE_SCHED": "0"}))
            self.assertIn("SANDRUNE_CACHE_SCHED=1 (on)", doctor({"SANDRUNES_CACHE_SCHED": "1"}))
            self.assertIn("SANDRUNE_CACHE_SCHED=0 (off)", doctor({"SANDRUNES_CACHE_SCHED": "1", "SANDRUNE_CACHE_SCHED": "0"}))
            self.assertIn("SANDRUNE_CACHE_SCHED=1 (on)", doctor({"SANDRUNES_CACHE_SCHED": "1", "SANDRUNE_CACHE_SCHED": ""}))
            for bad in ("yes", "true", "2", " 1", "1 ", ""):
                for env_k in ("SANDRUNE_CACHE_SCHED", "SANDRUNES_CACHE_SCHED"):
                    res = doctor({env_k: bad})
                    self.assertTrue("INVALID" in res and "fails closed" in res and repr(bad) in res, (env_k, bad, [ln for ln in res.splitlines() if "Cache Sched" in ln]))
            self.assertNotIn("\x1b", doctor({"SANDRUNE_CACHE_SCHED": "\x1b[31m"}))
            self.assertIn(repr("\x1b[31m"), doctor({"SANDRUNE_CACHE_SCHED": "\x1b[31m"}))


if __name__ == "__main__":
    unittest.main()
