#!/usr/bin/env python3
"""Unit tests for .kloop v3 --loop-plan / --kloop-plan CLI validation and serve integration."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SANDRUNE_PATH = REPO_ROOT / "tools" / "sandrune" / "sandrune"


def _load_sandrune_module():
    loader = importlib.machinery.SourceFileLoader("sandrune_cli_kloop_v3", str(SANDRUNE_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise RuntimeError("failed to create module spec for sandrune")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _write_minimal_gguf(path: Path, arch: str = "minicpm5moe") -> None:
    # GGUF v3 header with 1 KV entry: general.architecture = arch
    key_b = b"general.architecture"
    val_b = arch.encode("utf-8")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    buf += struct.pack("<Q", len(key_b)) + key_b
    buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    buf += struct.pack("<Q", len(val_b)) + val_b
    path.write_bytes(bytes(buf))


def _write_kloop_v3_stub(path: Path, q_plans: int, scoring: int) -> None:
    buf = bytearray(192)
    buf[0:4] = b"KLOP"
    struct.pack_into("<I", buf, 4, 3)  # version 3
    buf[64:68] = b"PSP3"
    struct.pack_into("<I", buf, 68, 192)
    struct.pack_into("<Q", buf, 72, 192)
    struct.pack_into("<I", buf, 88, q_plans)
    struct.pack_into("<I", buf, 92, scoring)
    path.write_bytes(bytes(buf))


def _write_kloop_v2_stub(path: Path) -> None:
    buf = bytearray(64)
    buf[0:4] = b"KLOP"
    struct.pack_into("<I", buf, 4, 2)  # version 2
    path.write_bytes(bytes(buf))


class TestKloopV3Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_sandrune_module()

    def test_validate_loop_plan_valid_values(self) -> None:
        cases = {
            "auto": "auto",
            "AUTO": "auto",
            " fixed ": "fixed",
            "0": "tier=0",
            "easy": "tier=0",
            "EASY": "tier=0",
            "tier=0": "tier=0",
            "1": "tier=1",
            "medium": "tier=1",
            "tier=1": "tier=1",
            "2": "tier=2",
            "hard": "tier=2",
            "tier=2": "tier=2",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.cli._validate_loop_plan(raw), expected)

    def test_validate_loop_plan_rejections(self) -> None:
        bad = [
            "",
            "   ",
            "-1",
            "3",
            "tier=3",
            "tier=-1",
            "tier=",
            "auto\n",
            "auto\r",
            "easy\x00",
            "medium\t",
            "hard;id",
            "0 1",
            "unknown",
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(SystemExit):
                    self.cli._validate_loop_plan(raw)

    def _run_serve_dry_run(self, argv: list[str]) -> str:
        fake_bdir = Path("/tmp/fake-sandrune-bin")
        with (
            mock.patch.object(self.cli, "find_sandrune_bin", return_value=fake_bdir),
            mock.patch.object(
                self.cli,
                "get_vulkan_summary",
                return_value={"device": "Lavapipe", "driver": "1.3", "all_devices": [], "selected_id": None},
            ),
            mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": 32.0, "available": 24.0}),
            mock.patch.object(
                self.cli,
                "get_live_vram_guard_gib",
                return_value={"free_gib": None, "backend": "none", "active_llm_units": [], "active_llm_pids": []},
            ),
            mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}),
            mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None),
            mock.patch.object(self.cli.sys, "platform", "linux"),
            mock.patch.object(self.cli.sys, "argv", ["sandrune", *argv]),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                self.cli.main()
            return out.getvalue()

    def test_serve_kloop_v3_auto_and_tier_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            model = tdp / "mcpm5.gguf"
            v3_auto = tdp / "auto.kloop"
            v3_fixed = tdp / "fixed.kloop"
            _write_minimal_gguf(model, "minicpm5moe")
            _write_kloop_v3_stub(v3_auto, q_plans=3, scoring=1)
            _write_kloop_v3_stub(v3_fixed, q_plans=1, scoring=0)

            unit_auto = self._run_serve_dry_run([
                "serve", str(model), "--alias", "mcpm5",
                "--loop", str(v3_auto), "--loop-plan", "auto", "--dry-run",
            ])
            self.assertIn("MINICPM5_LOOP_ADAPTER=", unit_auto)
            self.assertIn("MINICPM5_LOOP_PASS_SPEC=auto", unit_auto)

            unit_easy = self._run_serve_dry_run([
                "serve", str(model), "--alias", "mcpm5",
                "--loop", str(v3_auto), "--kloop-plan", "easy", "--dry-run",
            ])
            self.assertIn("MINICPM5_LOOP_PASS_SPEC=tier=0", unit_easy)

            unit_hard = self._run_serve_dry_run([
                "serve", str(model), "--alias", "mcpm5",
                "--loop", str(v3_auto), "--loop-pass-spec", "2", "--dry-run",
            ])
            self.assertIn("MINICPM5_LOOP_PASS_SPEC=tier=2", unit_hard)

            unit_fixed = self._run_serve_dry_run([
                "serve", str(model), "--alias", "mcpm5",
                "--loop", str(v3_fixed), "--loop-plan", "fixed", "--dry-run",
            ])
            self.assertIn("MINICPM5_LOOP_PASS_SPEC=fixed", unit_fixed)

    def test_serve_kloop_v3_fail_closed_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mcpm5 = tdp / "mcpm5.gguf"
            other = tdp / "qwen.gguf"
            v3_auto = tdp / "auto.kloop"
            v3_fixed = tdp / "fixed.kloop"
            v2_file = tdp / "v2.kloop"
            _write_minimal_gguf(mcpm5, "minicpm5moe")
            _write_minimal_gguf(other, "qwen3moe")
            _write_kloop_v3_stub(v3_auto, q_plans=3, scoring=1)
            _write_kloop_v3_stub(v3_fixed, q_plans=1, scoring=0)
            _write_kloop_v2_stub(v2_file)

            bad_invocations = [
                # --loop-plan without --loop
                ["serve", str(mcpm5), "--alias", "m", "--loop-plan", "auto", "--dry-run"],
                # --loop-plan on v2 adapter
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v2_file), "--loop-plan", "auto", "--dry-run"],
                # v3 on non-MiniCPM5 model
                ["serve", str(other), "--alias", "m", "--loop", str(v3_auto), "--loop-plan", "auto", "--dry-run"],
                # auto on Q=1 fixed bundle
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_fixed), "--loop-plan", "auto", "--dry-run"],
                # fixed on Q=3 auto bundle
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-plan", "fixed", "--dry-run"],
                # tier out of range on Q=1 fixed bundle
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_fixed), "--loop-plan", "medium", "--dry-run"],
                # conflicting legacy flags with v3
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-passes", "4", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-repulsion-beta", "2.0", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--moe-k", "8", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--moe-k-schedule", "8,8,8,8", "--dry-run"],
            ]
            for argv in bad_invocations:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        self._run_serve_dry_run(argv)

            # Confirm v2 still accepts --loop-passes and --loop-repulsion-beta cleanly
            unit_v2 = self._run_serve_dry_run([
                "serve", str(mcpm5), "--alias", "m",
                "--loop", str(v2_file), "--loop-passes", "4", "--loop-repulsion-beta", "1.5", "--dry-run",
            ])
            self.assertIn("MINICPM5_LOOP_PASSES=4", unit_v2)
            self.assertIn("MINICPM5_LOOP_REPULSION_BETA=1.5", unit_v2)
            self.assertNotIn("MINICPM5_LOOP_PASS_SPEC", unit_v2)

    def test_serve_kloop_v3_audit_header_scoring_and_mmproj_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mcpm5 = tdp / "mcpm5.gguf"
            mmproj = tdp / "mmproj.gguf"
            v3_auto = tdp / "auto.kloop"
            v3_trunc = tdp / "trunc.kloop"
            v3_bad_magic = tdp / "bad_magic.kloop"
            v3_bad_len = tdp / "bad_len.kloop"
            v3_bad_score = tdp / "bad_score.kloop"
            v3_bad_q = tdp / "bad_q.kloop"
            _write_minimal_gguf(mcpm5, "minicpm5moe")
            _write_minimal_gguf(mmproj, "clip")
            _write_kloop_v3_stub(v3_auto, q_plans=3, scoring=1)
            # Truncated v3 header (only 64 bytes)
            v3_trunc.write_bytes(b"KLOP" + struct.pack("<I", 3) + bytes(56))
            # 192 bytes but wrong PSP3 magic at offset 64
            bad_m = bytearray(192)
            bad_m[0:4] = b"KLOP"
            struct.pack_into("<I", bad_m, 4, 3)
            bad_m[64:68] = b"BAD!"
            v3_bad_magic.write_bytes(bytes(bad_m))
            # Header claims file_length=512 but file is 192 bytes
            bad_l = bytearray(192)
            bad_l[0:4] = b"KLOP"
            struct.pack_into("<I", bad_l, 4, 3)
            bad_l[64:68] = b"PSP3"
            struct.pack_into("<I", bad_l, 68, 192)
            struct.pack_into("<Q", bad_l, 72, 512)
            struct.pack_into("<I", bad_l, 88, 3)
            struct.pack_into("<I", bad_l, 92, 1)
            v3_bad_len.write_bytes(bytes(bad_l))
            # Unsupported scoring mode 99
            _write_kloop_v3_stub(v3_bad_score, q_plans=3, scoring=99)
            # Unsupported Q=2
            _write_kloop_v3_stub(v3_bad_q, q_plans=2, scoring=1)

            reject_cases = [
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_trunc), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_magic), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_len), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_score), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_q), "--loop-plan", "tier=0", "--dry-run"],
                # Explicit --loop-plan auto + --mmproj must fail closed
                ["serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj), "--loop", str(v3_auto), "--loop-plan", "auto", "--dry-run"],
                # Implicit default auto (Q=3 with omitted --loop-plan) + --mmproj must fail closed
                ["serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj), "--loop", str(v3_auto), "--dry-run"],
            ]
            for argv in reject_cases:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        self._run_serve_dry_run(argv)

            # Explicit fixed tier + --mmproj remains allowed
            unit_mm_tier = self._run_serve_dry_run([
                "serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj),
                "--loop", str(v3_auto), "--loop-plan", "easy", "--dry-run",
            ])
            self.assertIn("--mmproj", unit_mm_tier)
            self.assertIn("MINICPM5_LOOP_PASS_SPEC=tier=0", unit_mm_tier)


if __name__ == "__main__":
    unittest.main()
