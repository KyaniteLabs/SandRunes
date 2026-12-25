#!/usr/bin/env python3
"""E2E CLI tests for Tier 1-3 planner registry and canonical env flag wiring."""

from __future__ import annotations

import argparse
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parents[1]
CLI_PATH = TOOLS_DIR / "sandrune"

EXPECTED_PLANNERS = (
    # Tier 1 (7)
    ("quant", "QT-01", 1, "quant_planner"),
    ("rotate-awq", "QT-03", 1, "rotation_quant"),
    ("moe-place", "MO-04", 1, "moe_placement"),
    ("drafter-catalog", "SP-08", 1, "drafter_catalog"),
    ("compact", "SV-08", 1, "context_compactor"),
    ("cascade", "SV-09", 1, "cascade_router"),
    ("autotune-db", "KE-05", 1, "evolve.autotune_db"),
    # Tier 2 (12)
    ("kloop-adaptive", "MO-08", 2, "kloop_adaptive"),
    ("multigpu", "KE-14", 2, "multigpu_split"),
    ("disagg", "SV-03", 2, "disagg_pd"),
    ("mesh-parallel", "SV-04", 2, "mesh_parallel"),
    ("drafter-train", "SP-13", 2, "drafter_train"),
    ("mtp", "SP-14", 2, "mtp_planner"),
    ("vendor-profiles", "QT-07", 2, "evolve.vendor_matrix_profiles"),
    ("cpu-vec", "KE-11", 2, "cpu_vec_planner"),
    ("hk-readiness", "TP-06", 2, "hk_coopmat_readiness"),
    ("diffusion", "MO-13", 2, "diffusion_sched"),
    ("arm-simd", "TP-10", 2, "arm_simd_planner"),
    ("multimodal", "KE-13", 2, "multimodal_planner"),
    # Tier 3 (6)
    ("act-sparsity", "MO-12", 3, "act_sparsity"),
    ("qat-lowbit", "QT-12", 3, "qat_lowbit"),
    ("distill", "QT-11", 3, "distill_recipes"),
    ("kv-lowrank", "KV-14", 3, "kv_lowrank_merge"),
    ("model-prune", "QT-10", 3, "model_pruner"),
    ("moe-prune", "MO-02", 3, "moe_pruner"),
)

SERVE_BOOL_FLAG_ENVS = (
    ("--radix-prefix", "SANDRUNE_RADIX_PREFIX"),
    ("--cache-sched", "SANDRUNE_CACHE_SCHED"),
    ("--prefix-snapshots", "SANDRUNE_PREFIX_SNAPSHOTS"),
    ("--spec-sched", "SANDRUNE_SPEC_SCHED"),
    ("--kv-head-alloc", "SANDRUNE_KV_HEAD_ALLOC"),
    ("--kv-evict", "SANDRUNE_KV_EVICT"),
    ("--block-sparse-attn", "SANDRUNE_BLOCK_SPARSE_ATTN"),
    ("--mla-latent", "SANDRUNE_MLA_LATENT"),
    ("--kv-crosslayer", "SANDRUNE_KV_CROSSLAYER"),
    ("--spec-tree", "SANDRUNE_SPEC_TREE"),
    ("--self-spec", "SANDRUNE_SELF_SPEC"),
    ("--loop-draft", "SANDRUNE_LOOP_DRAFT"),
    ("--vocab-shortlist", "SANDRUNE_VOCAB_SHORTLIST"),
    ("--dense-early-exit", "SANDRUNE_DENSE_EARLY_EXIT"),
    ("--vk-tc-select", "SANDRUNE_VK_TC_SELECT"),
    ("--vk-fp8-guard", "SANDRUNE_VK_FP8_GUARD"),
)


def _load_cli():
    loader = importlib.machinery.SourceFileLoader("sandrune_cli_tier13_test", str(CLI_PATH))
    spec = importlib.util.spec_from_loader("sandrune_cli_tier13_test", loader)
    if spec is None:
        raise RuntimeError("failed to create module spec for sandrune CLI")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str = "qwen3",
    name: str = "Qwen3-4B",
    n_layers: int = 36,
    n_embd: int = 2560,
    n_heads: int = 20,
    n_kv_heads: int = 4,
    n_experts: int = 0,
    k_used: int = 0,
) -> None:
    meta: list[tuple[str, int, object]] = [
        ("general.architecture", 8, arch),
        ("general.name", 8, name),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.context_length", 4, 32768),
        (f"{arch}.embedding_length", 4, n_embd),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_kv_heads),
        (f"{arch}.attention.key_length", 4, n_embd // n_heads),
        (f"{arch}.attention.value_length", 4, n_embd // n_heads),
    ]
    if n_experts > 0:
        meta.append((f"{arch}.expert_count", 4, n_experts))
        meta.append((f"{arch}.expert_used_count", 4, k_used))
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, len(meta))
    for k, vtype, val in meta:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            buf += _pack_gguf_str(str(val))
        else:
            buf += struct.pack("<I", int(val))
    # One tiny F16 tensor descriptor + minimal bytes so file is valid non-empty GGUF
    buf += _pack_gguf_str("blk.0.attn_q.weight")
    buf += struct.pack("<IQQIQ", 2, 16, 16, 1, 0)
    buf += b"\x00" * 512
    path.write_bytes(bytes(buf))


def _make_fake_bin_dir(root: Path, binaries: tuple[str, ...]) -> Path:
    bdir = root / "bin"
    bdir.mkdir(parents=True, exist_ok=True)
    for name in binaries:
        p = bdir / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    return bdir


def _run_cli(args: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy() if env is None else dict(env)
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        env=run_env,
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )


def _reject_json_constant(tok: str):
    raise ValueError(f"non-RFC-8259 constant rejected: {tok}")


class TestPlanRegistry(unittest.TestCase):
    def test_plan_list_json_all_25_strict_rfc8259(self) -> None:
        proc = _run_cli(["plan", "list", "--json"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout, parse_constant=_reject_json_constant)
        self.assertEqual(data["count"], 25)
        planners = data["planners"]
        self.assertEqual(len(planners), 25)
        got = [(p["name"], p["id"], p["tier"], p["module"]) for p in planners]
        self.assertEqual(got, list(EXPECTED_PLANNERS))
        tier_counts = {1: 0, 2: 0, 3: 0}
        for p in planners:
            self.assertIn("summary", p)
            self.assertTrue(isinstance(p["summary"], str) and p["summary"].strip())
            tier_counts[p["tier"]] += 1
        self.assertEqual(tier_counts, {1: 7, 2: 12, 3: 6})

    def test_plan_list_text(self) -> None:
        proc = _run_cli(["plan", "list"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for name, pid, tier, mod in EXPECTED_PLANNERS:
            self.assertIn(name, proc.stdout)
            self.assertIn(pid, proc.stdout)
            self.assertIn(f"T{tier}", proc.stdout)
            self.assertIn(mod, proc.stdout)

    def test_all_25_planners_launch_help_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Run from an arbitrary cwd outside the repo to verify path resolution.
            for name, _pid, _tier, _mod in EXPECTED_PLANNERS:
                with self.subTest(planner=name):
                    proc = _run_cli(["plan", name, "--help"], cwd=Path(td))
                    self.assertEqual(
                        proc.returncode, 0,
                        msg=f"sandrune plan {name} --help failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
                    )
                    self.assertTrue((proc.stdout + proc.stderr).strip())
                    self.assertNotIn("Traceback", proc.stderr)

    def test_plan_dispatch_runs_real_planner_and_preserves_exit_code(self) -> None:
        proc = _run_cli(["plan", "rotate-awq", "--demo", "--json"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout, parse_constant=_reject_json_constant)
        self.assertIn("gate", payload)
        self.assertTrue(payload["gate"]["passed"])

        # Missing required args must forward non-zero exit code without traceback.
        bad = _run_cli(["plan", "quant"])
        self.assertEqual(bad.returncode, 2)
        self.assertNotIn("Traceback", bad.stderr)

    def test_unknown_and_control_char_planner_fail_closed_exit_2(self) -> None:
        for bad_name in ("no-such-planner", "bad\nname", "bad\x07name"):
            with self.subTest(planner=bad_name):
                proc = _run_cli(["plan", bad_name])
                self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                self.assertIn("ERROR:", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

        cli = _load_cli()
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli._dispatch_plan_argv(["bad\x00name"])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR:", err_buf.getvalue())

    def test_plan_help(self) -> None:
        proc = _run_cli(["plan", "--help"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("sandrunes plan", proc.stdout)
        self.assertIn("list [--json]", proc.stdout)


class TestServeTier13Flags(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name).resolve()
        self.model = self.root / "Qwen3-4B-Q4_K_M.gguf"
        _write_minimal_gguf(self.model)
        self.bdir = _make_fake_bin_dir(self.root, ("llama-server", "llama-bench"))
        self.env = os.environ.copy()
        self.env["SANDRUNE_BIN_DIR"] = str(self.bdir)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_override_vars_include_all_tier13_envs(self) -> None:
        cli = _load_cli()
        for _flag, env_name in SERVE_BOOL_FLAG_ENVS:
            self.assertIn(env_name, cli.SANDRUNE_OVERRIDE_VARS)
        self.assertIn("SANDRUNE_PREFIX_INDEX_DIR", cli.SANDRUNE_OVERRIDE_VARS)
        self.assertIn("SANDRUNE_AUTOTUNE_DB", cli.SANDRUNE_OVERRIDE_VARS)

    def test_serve_dry_run_emits_all_17_canonical_env_vars_and_keeps_security(self) -> None:
        prefix_dir = self.root / "prefix_idx"
        autotune_db = self.root / "autotune.db"
        args = [
            "serve", str(self.model),
            "--alias", "tier13test",
            "--dry-run",
            "--prefix-index-dir", str(prefix_dir),
            "--autotune-db", str(autotune_db),
        ]
        for flag, _env_name in SERVE_BOOL_FLAG_ENVS:
            args.append(flag)
        proc = _run_cli(args, env=self.env)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = proc.stdout
        if sys.platform == "win32":
            self.assertIn(f"$env:SANDRUNE_PREFIX_INDEX_DIR = '{prefix_dir}'", out)
            self.assertIn(f"$env:SANDRUNE_AUTOTUNE_DB = '{autotune_db}'", out)
            for _flag, env_name in SERVE_BOOL_FLAG_ENVS:
                self.assertIn(f"$env:{env_name} = '1'", out)
        else:
            self.assertIn(f'Environment="SANDRUNE_PREFIX_INDEX_DIR={prefix_dir}"', out)
            self.assertIn(f'Environment="SANDRUNE_AUTOTUNE_DB={autotune_db}"', out)
            for _flag, env_name in SERVE_BOOL_FLAG_ENVS:
                self.assertIn(f'Environment="{env_name}=1"', out)
            self.assertIn('"--cors-origins" "localhost"', out)
            self.assertIn("MemoryHigh=", out)
            self.assertIn("MemoryMax=", out)
            self.assertIn("MemorySwapMax=256M", out)

    def test_serve_dry_run_rejects_bad_prefix_index_dir_and_autotune_db(self) -> None:
        real_dir = self.root / "real_idx"
        real_dir.mkdir()
        link_dir = self.root / "link_idx"
        link_dir.symlink_to(real_dir)

        bad_prefix_values = [
            "",
            "   ",
            f"{self.root}/a/../b",
            f"{self.root}/a\nb",
            f"{self.root}/a\x07b",
            str(link_dir),
            f"{link_dir}/",
            str(link_dir / "nested"),
        ]
        for val in bad_prefix_values:
            with self.subTest(flag="--prefix-index-dir", val=val):
                proc = _run_cli(
                    ["serve", str(self.model), "--alias", "t", "--dry-run", "--prefix-index-dir", val],
                    env=self.env,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("ERROR:", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

        cli = _load_cli()
        with self.assertRaises(SystemExit) as cm_nul:
            cli._validate_safe_path(f"{self.root}/a\x00b", "--prefix-index-dir", reject_symlink=True)
        self.assertIn("ERROR:", str(cm_nul.exception))

        # Symlinked ancestor directory must be rejected even when the leaf itself is not a symlink.
        nested_real = real_dir / "child"
        nested_real.mkdir()
        with self.assertRaises(SystemExit) as cm_anc:
            cli._validate_safe_path(str(link_dir / "child"), "--prefix-index-dir", reject_symlink=True)
        self.assertIn("ERROR:", str(cm_anc.exception))

    def test_validate_safe_path_rejects_symlink_ancestor(self) -> None:
        cli = _load_cli()
        real_dir = self.root / "real_parent"
        nested = real_dir / "sub"
        nested.mkdir(parents=True)
        cfg = nested / "cascade.json"
        cfg.write_text("[]", encoding="utf-8")
        sym_parent = self.root / "sym_parent"
        sym_parent.symlink_to(real_dir)
        self.assertEqual(cli._validate_safe_path(str(cfg), "--cascade-config", reject_symlink=True), str(cfg))
        with self.assertRaises(SystemExit) as cm_sym:
            cli._validate_safe_path(str(sym_parent / "sub" / "cascade.json"), "--cascade-config", reject_symlink=True)
        self.assertIn("symlink", str(cm_sym.exception))

    def test_validate_context_budget_tokens_upper_bound(self) -> None:
        cli = _load_cli()
        self.assertEqual(cli._validate_context_budget_tokens(256), 256)
        self.assertEqual(cli._validate_context_budget_tokens(1_000_000), 1_000_000)
        for bad in (255, 1_000_001, 10**400, True):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as cm_bud:
                    cli._validate_context_budget_tokens(bad)
                self.assertIn("ERROR:", str(cm_bud.exception))

        bad_db_values = [
            "",
            "   ",
            f"{self.root}/sub/../db.json",
            f"{self.root}/bad\rdb.json",
            f"{self.root}/bad\x1bdb.json",
        ]
        for val in bad_db_values:
            with self.subTest(flag="--autotune-db", val=val):
                proc = _run_cli(
                    ["serve", str(self.model), "--alias", "t", "--dry-run", "--autotune-db", val],
                    env=self.env,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("ERROR:", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)


class TestRouterChatCodeFlags(unittest.TestCase):
    def test_help_surfaces_new_flags(self) -> None:
        r_help = _run_cli(["router", "--help"])
        self.assertEqual(r_help.returncode, 0, msg=r_help.stderr)
        self.assertIn("--cascade-config", r_help.stdout)

        ch_help = _run_cli(["chat", "--help"])
        self.assertEqual(ch_help.returncode, 0, msg=ch_help.stderr)
        self.assertIn("--context-budget-tokens", ch_help.stdout)

        co_help = _run_cli(["code", "--help"])
        self.assertEqual(co_help.returncode, 0, msg=co_help.stderr)
        self.assertIn("--context-budget-tokens", co_help.stdout)

        q_help = _run_cli(["quantize", "--help"])
        self.assertEqual(q_help.returncode, 0, msg=q_help.stderr)
        self.assertIn("--mixed-plan", q_help.stdout)
        self.assertIn("--rotate-awq", q_help.stdout)

    def test_cmd_router_validates_and_exports_cascade_config(self) -> None:
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td).resolve() / "cascade.json"
            cfg.write_text("{}", encoding="utf-8")
            link = Path(td) / "cascade_link.json"
            link.symlink_to(cfg)

            captured: dict[str, str | None] = {}

            def fake_serve_router(*, host, port, auth_token, tailnet_only):
                captured["env"] = os.environ.get("SANDRUNE_CASCADE_CONFIG")
                return 0

            fake_rmod = types.SimpleNamespace(serve_router=fake_serve_router)
            fake_mesh = types.SimpleNamespace(
                detect_local_tailnet_ip=lambda: None,
                generate_share_token=lambda: "tok",
            )
            args = argparse.Namespace(
                host="127.0.0.1", port=8088, tailnet=False, auth_token=None,
                cascade_config=str(cfg), json=False,
            )
            with mock.patch.object(cli, "_load_mesh_router_module", return_value=fake_rmod), \
                 mock.patch.object(cli, "_load_mesh_module", return_value=fake_mesh), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SANDRUNE_CASCADE_CONFIG", None)
                cli.cmd_router(args)
            self.assertEqual(captured["env"], str(cfg))

            for bad in ("", f"{td}/../escape.json", f"{td}/bad\n.json", str(link)):
                with self.subTest(bad_cfg=bad):
                    bad_args = argparse.Namespace(
                        host="127.0.0.1", port=8088, tailnet=False, auth_token=None,
                        cascade_config=bad, json=False,
                    )
                    with mock.patch.object(cli, "_load_mesh_router_module", return_value=fake_rmod), \
                         mock.patch.object(cli, "_load_mesh_module", return_value=fake_mesh):
                        with self.assertRaises(SystemExit) as cm:
                            cli.cmd_router(bad_args)
                    self.assertIn("ERROR:", str(cm.exception))

    def test_chat_and_code_validate_context_budget_tokens(self) -> None:
        cli = _load_cli()
        self.assertEqual(cli._validate_context_budget_tokens(1_000_000), 1_000_000)
        for bad in (255, 0, -1, 1_000_001, 10**400, True):
            with self.subTest(cmd="chat", bad=bad):
                args = argparse.Namespace(
                    prompt="hi", server="http://127.0.0.1:8080", peer=None, model=None,
                    system=None, no_auto_code=False, max_turns=2, timeout=5.0,
                    llm_timeout=None, allow_chat=False, no_mcp=True, session=None,
                    context_budget_tokens=bad, json=False,
                )
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_chat(args)
                self.assertIn("ERROR:", str(cm.exception))

            with self.subTest(cmd="code", bad=bad):
                args = argparse.Namespace(
                    sdk=True, source=None, file=None, goal=None,
                    server="http://127.0.0.1:8080", model=None, max_turns=2,
                    timeout=5.0, llm_timeout=None, allow_chat=False, session=None,
                    context_budget_tokens=bad, json=False,
                )
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_code(args)
                self.assertIn("ERROR:", str(cm.exception))

        captured: dict[str, str | None] = {}

        def fake_unified_chat_turn(*_a, **_kw):
            captured["chat"] = os.environ.get("SANDRUNE_CONTEXT_BUDGET_TOKENS")
            return {"ok": True, "answer": "ok"}

        def fake_sdk_manifest():
            captured["code"] = os.environ.get("SANDRUNE_CONTEXT_BUDGET_TOKENS")
            return {"ok": True}

        fake_cm = types.SimpleNamespace(
            run_unified_chat_turn=fake_unified_chat_turn,
            get_sdk_manifest=fake_sdk_manifest,
            CODE_MODE_SDK_SPEC="sdk",
        )
        with mock.patch.dict(sys.modules, {"code_mode": fake_cm}), \
             mock.patch.dict(os.environ, {}, clear=False), \
             contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("SANDRUNE_CONTEXT_BUDGET_TOKENS", None)
            cli.cmd_chat(argparse.Namespace(
                prompt="hi", server="http://127.0.0.1:8080", peer=None, model=None,
                system=None, no_auto_code=False, max_turns=2, timeout=5.0,
                llm_timeout=None, allow_chat=False, no_mcp=True, session=None,
                context_budget_tokens=2048, json=False,
            ))
            cli.cmd_code(argparse.Namespace(
                sdk=True, source=None, file=None, goal=None,
                server="http://127.0.0.1:8080", model=None, max_turns=2,
                timeout=5.0, llm_timeout=None, allow_chat=False, session=None,
                context_budget_tokens=4096, json=True,
            ))
        self.assertEqual(captured["chat"], "2048")
        self.assertEqual(captured["code"], "4096")


class TestAdviseAndQuantizeWiring(unittest.TestCase):
    def test_advise_enriches_with_drafter_and_cpu_hints_and_degrades_gracefully(self) -> None:
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "Qwen3-4B-Q4_K_M.gguf"
            _write_minimal_gguf(model, arch="qwen3", name="Qwen3-4B")
            args = argparse.Namespace(model=str(model), device="auto", ctx=8192, kv_type="auto")
            fake_vk = {
                "device": "Apple M2 Pro",
                "driver": "Honeykrisp",
                "driver_name": "Honeykrisp",
                "coopmat": True,
                "int_dot": True,
                "all_devices": [],
                "selected_id": "Vulkan0",
            }
            fake_mem = {"total": 16.0, "available": 12.0, "swap_total": 0.0, "swap_free": 0.0}
            fake_guard = {"backend": "uma", "free_gib": None, "total_gib": None, "gtt_free_gib": None, "active_llm_units": [], "active_llm_pids": []}

            buf = io.StringIO()
            with mock.patch.object(cli, "get_vulkan_summary", return_value=fake_vk), \
                 mock.patch.object(cli, "get_mem_info_gib", return_value=fake_mem), \
                 mock.patch.object(cli, "get_live_vram_guard_gib", return_value=fake_guard), \
                 contextlib.redirect_stdout(buf):
                cli.cmd_advise(args)
            out = buf.getvalue()
            self.assertIn("[DRAFT] SP-08 match:", out)
            self.assertIn("[CPU]   KE-11 hint:", out)

            # Graceful degradation if optional planner modules fail to import.
            buf2 = io.StringIO()
            with mock.patch.object(cli, "get_vulkan_summary", return_value=fake_vk), \
                 mock.patch.object(cli, "get_mem_info_gib", return_value=fake_mem), \
                 mock.patch.object(cli, "get_live_vram_guard_gib", return_value=fake_guard), \
                 mock.patch.object(cli, "_load_planner_module", side_effect=ImportError("unavailable")), \
                 contextlib.redirect_stdout(buf2):
                cli.cmd_advise(args)
            out2 = buf2.getvalue()
            self.assertIn("SANDRUNES HARDWARE-AWARE MODEL ADVISOR", out2)
            self.assertNotIn("[DRAFT]", out2)
            self.assertNotIn("[CPU]", out2)

    def test_quantize_mixed_plan_and_rotate_awq_wiring(self) -> None:
        cli = _load_cli()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "base.gguf"
            out_model = root / "out.gguf"
            _write_minimal_gguf(model)
            bdir = _make_fake_bin_dir(root, ("llama-quantize",))

            spec_path = root / "qt01_spec.json"
            spec_path.write_text(json.dumps({
                "schema": "sandrune.quant_planner_qt01.v1",
                "quality_track": "default",
                "budget": {"target_bpw": 8.0},
                "model": {"n_embd": 256, "vocab": 1024, "n_layers": 1, "n_kv_heads": 4, "head_dim": 64},
                "tensors": [
                    {"name": "token_embd.weight", "shape": [256, 1024], "dtype": "f16"},
                    {"name": "blk.0.attn_q.weight", "shape": [256, 256], "dtype": "f16"},
                    {"name": "blk.0.attn_norm.weight", "shape": [256], "dtype": "f32"},
                ],
            }), encoding="utf-8")

            def fake_qt_run(cmd, env, what, timeout):
                out_model.write_bytes(b"GGUF" + b"\x00" * 128)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            qargs = argparse.Namespace(
                model=str(model), out=str(out_model), type="Q4_K_M",
                imatrix=None, imatrix_from=None, pure=False, leave_output_tensor=False,
                threads=2, ctx=512, timeout=30.0, overwrite=True, max_size_gib=None,
                kld_gate=False, track="default", eval_data=None, kld=None,
                ppl_delta_pct=None, niah=None, receipt=None, ledger=None,
                keep_on_fail=False, mixed_plan=str(spec_path), rotate_awq=True,
            )
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            with mock.patch.object(cli, "find_sandrune_bin", return_value=bdir), \
                 mock.patch.object(cli, "_qt_run", side_effect=fake_qt_run), \
                 contextlib.redirect_stderr(err_buf), \
                 contextlib.redirect_stdout(out_buf):
                cli.cmd_quantize(qargs)
            receipt_path = root / "out.gguf.qt02.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(receipt["mixed_plan"])
            self.assertIsNotNone(receipt["rotate_awq"])
            self.assertIn("QT-01 quant plan", err_buf.getvalue())
            self.assertIn("QT-03 Rotation + AWQ", err_buf.getvalue())

            # Invalid --mixed-plan must fail closed before calling llama-quantize.
            bad_spec = root / "bad_spec.json"
            bad_spec.write_text('{"schema": "wrong"}', encoding="utf-8")
            bad_args = argparse.Namespace(**{**vars(qargs), "mixed_plan": str(bad_spec), "rotate_awq": False})
            with mock.patch.object(cli, "_qt_run") as m_run:
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_quantize(bad_args)
            self.assertIn("ERROR: --mixed-plan", str(cm.exception))
            m_run.assert_not_called()


class TestCliHygiene(unittest.TestCase):
    def test_sandrune_cli_ascii_no_shell_true_no_bare_assert(self) -> None:
        raw = CLI_PATH.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b >= 128]
        self.assertEqual(non_ascii, [], msg="tools/sandrune/sandrune must be strictly ASCII")
        txt = raw.decode("ascii")
        self.assertNotIn("shell=True", txt)
        import ast
        tree = ast.parse(txt, filename=str(CLI_PATH))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [], msg=f"bare assert found at lines {asserts}")


if __name__ == "__main__":
    unittest.main()
