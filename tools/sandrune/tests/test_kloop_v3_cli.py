#!/usr/bin/env python3
"""Unit tests for .kloop v3 --loop-plan / --kloop-plan CLI validation and serve integration."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts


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


class TestKloopV3Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _ts.load_cli_module("sandrune_cli_kloop_v3")

    def _run_serve_dry_run(self, argv: list[str]) -> str:
        fake_bdir = Path("/tmp/fake-sandrune-bin")
        with (
            mock.patch.object(self.cli, "find_sandrune_bin", return_value=fake_bdir),
            mock.patch.object(self.cli, "get_vulkan_summary", return_value={"device": "Lavapipe", "driver": "1.3", "all_devices": [], "selected_id": None}),
            mock.patch.object(self.cli, "get_mem_info_gib", return_value={"total": 32.0, "available": 24.0}),
            mock.patch.object(self.cli, "get_live_vram_guard_gib", return_value={"free_gib": None, "backend": "none", "active_llm_units": [], "active_llm_pids": []}),
            mock.patch.object(self.cli, "get_macsmc_telemetry", return_value={"ac_online": True}),
            mock.patch.object(self.cli, "resolve_coopmat_icd", return_value=None),
            mock.patch.object(self.cli.sys, "platform", "linux"),
            mock.patch.object(self.cli.sys, "argv", ["sandrune", *argv]),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                self.cli.main()
            return out.getvalue()

    def test_validate_loop_plan_valid_and_rejected(self) -> None:
        for raw, exp in {
            "auto": "auto", "AUTO": "auto", " fixed ": "fixed",
            "0": "tier=0", "easy": "tier=0", "EASY": "tier=0", "tier=0": "tier=0",
            "1": "tier=1", "medium": "tier=1", "tier=1": "tier=1",
            "2": "tier=2", "hard": "tier=2", "tier=2": "tier=2",
        }.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.cli._validate_loop_plan(raw), exp)
        for raw in ("", "   ", "-1", "3", "tier=3", "tier=-1", "tier=", "auto\n", "auto\r", "easy\x00", "medium\t", "hard;id", "0 1", "unknown"):
            with self.subTest(raw=raw), self.assertRaises(SystemExit):
                self.cli._validate_loop_plan(raw)

    def test_serve_kloop_v3_emission_conflicts_and_header_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mcpm5, other, mmproj = tdp / "mcpm5.gguf", tdp / "qwen.gguf", tdp / "mmproj.gguf"
            _ts.write_synthetic_gguf(mcpm5, metadata={"general.architecture": "minicpm5moe"})
            _ts.write_synthetic_gguf(other, metadata={"general.architecture": "qwen3moe"})
            _ts.write_synthetic_gguf(mmproj, metadata={"general.architecture": "clip"})

            v3_auto, v3_fixed, v2_file = tdp / "auto.kloop", tdp / "fixed.kloop", tdp / "v2.kloop"
            v3_trunc, v3_bad_m, v3_bad_l, v3_bad_s, v3_bad_q = (tdp / n for n in ("trunc.kloop", "bad_magic.kloop", "bad_len.kloop", "bad_score.kloop", "bad_q.kloop"))
            _write_kloop_stub(v3_auto, 3, q_plans=3, scoring=1)
            _write_kloop_stub(v3_fixed, 3, q_plans=1, scoring=0)
            _write_kloop_stub(v2_file, 2, size=64)
            _write_kloop_stub(v3_trunc, 3, size=64)
            _write_kloop_stub(v3_bad_m, 3, magic=b"BAD!")
            _write_kloop_stub(v3_bad_l, 3, claim_len=512)
            _write_kloop_stub(v3_bad_s, 3, scoring=99)
            _write_kloop_stub(v3_bad_q, 3, q_plans=2)

            for loop_f, flag, val, exp_tok in (
                (v3_auto, "--loop-plan", "auto", "MINICPM5_LOOP_PASS_SPEC=auto"),
                (v3_auto, "--kloop-plan", "easy", "MINICPM5_LOOP_PASS_SPEC=tier=0"),
                (v3_auto, "--loop-pass-spec", "2", "MINICPM5_LOOP_PASS_SPEC=tier=2"),
                (v3_fixed, "--loop-plan", "fixed", "MINICPM5_LOOP_PASS_SPEC=fixed"),
            ):
                with self.subTest(flag=flag, val=val):
                    unit = self._run_serve_dry_run(["serve", str(mcpm5), "--alias", "mcpm5", "--loop", str(loop_f), flag, val, "--dry-run"])
                    self.assertTrue("MINICPM5_LOOP_ADAPTER=" in unit and exp_tok in unit)

            rejects = [
                ["serve", str(mcpm5), "--alias", "m", "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v2_file), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(other), "--alias", "m", "--loop", str(v3_auto), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_fixed), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-plan", "fixed", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_fixed), "--loop-plan", "medium", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-passes", "4", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--loop-repulsion-beta", "2.0", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--moe-k", "8", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_auto), "--moe-k-schedule", "8,8,8,8", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_trunc), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_m), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_l), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_s), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--loop", str(v3_bad_q), "--loop-plan", "tier=0", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj), "--loop", str(v3_auto), "--loop-plan", "auto", "--dry-run"],
                ["serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj), "--loop", str(v3_auto), "--dry-run"],
            ]
            for argv in rejects:
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    self._run_serve_dry_run(argv)

            unit_v2 = self._run_serve_dry_run(["serve", str(mcpm5), "--alias", "m", "--loop", str(v2_file), "--loop-passes", "4", "--loop-repulsion-beta", "1.5", "--dry-run"])
            self.assertTrue("MINICPM5_LOOP_PASSES=4" in unit_v2 and "MINICPM5_LOOP_REPULSION_BETA=1.5" in unit_v2 and "MINICPM5_LOOP_PASS_SPEC" not in unit_v2)
            unit_mm = self._run_serve_dry_run(["serve", str(mcpm5), "--alias", "m", "--mmproj", str(mmproj), "--loop", str(v3_auto), "--loop-plan", "easy", "--dry-run"])
            self.assertTrue("--mmproj" in unit_mm and "MINICPM5_LOOP_PASS_SPEC=tier=0" in unit_mm)


if __name__ == "__main__":
    unittest.main()
