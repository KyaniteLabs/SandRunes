#!/usr/bin/env python3
"""CLI regression tests for tools/sandrune/sandrune and baremetal/cli.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SANDRUNE_CLI = _REPO_ROOT / "tools" / "sandrune" / "sandrune"
if str(_REPO_ROOT / "baremetal") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "baremetal"))

import cli as bm_cli  # noqa: E402


class TestBaremetalCli(unittest.TestCase):
    def test_inspect_pe32plus_fails_closed_without_llvm_objdump(self) -> None:
        fake_readobj_out = (
            "Format: COFF-ARM64\n"
            "Subsystem: IMAGE_SUBSYSTEM_EFI_APPLICATION (0xA)\n"
            "  Section {\n"
            "    Name: .text\n"
            "    IMAGE_SCN_MEM_EXECUTE\n"
            "  }\n"
            "DIR64\n"
        )
        fake_cp = subprocess.CompletedProcess(args=["llvm-readobj"], returncode=0, stdout=fake_readobj_out, stderr="")

        def fake_which(name: str) -> str | None:
            if name == "llvm-readobj":
                return "/usr/bin/llvm-readobj"
            if name == "llvm-objdump":
                return None
            return None

        with mock.patch.object(bm_cli.shutil, "which", side_effect=fake_which), \
             mock.patch.object(bm_cli, "_run_checked", return_value=fake_cp):
            with self.assertRaises(SystemExit) as cm:
                bm_cli._inspect_pe32plus(Path("/tmp/BOOTAA64.EFI"), arch="aarch64", ci_mode=False)
            self.assertIn("llvm-objdump", str(cm.exception))

    def test_existing_cli_help_preserved(self) -> None:
        res = subprocess.run([sys.executable, str(_SANDRUNE_CLI), "--help"], text=True, capture_output=True)
        self.assertEqual(res.returncode, 0)
        for sub in ("doctor", "models", "advise", "bench", "prof", "serve", "preload", "baremetal"):
            self.assertIn(sub, res.stdout)

    def test_baremetal_help_and_validation(self) -> None:
        res = subprocess.run([sys.executable, str(_SANDRUNE_CLI), "baremetal", "--help"], text=True, capture_output=True)
        self.assertEqual(res.returncode, 0)
        for cmd in ("doctor", "build", "image", "test"):
            self.assertIn(cmd, res.stdout)

        # Control character rejection
        bad = subprocess.run(
            [sys.executable, str(_SANDRUNE_CLI), "baremetal", "build", "--out", "/tmp/bad\npath"],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(bad.returncode, 0)

        # Missing input file rejection
        with tempfile.TemporaryDirectory() as td:
            miss = subprocess.run(
                [
                    sys.executable, str(_SANDRUNE_CLI), "baremetal", "image",
                    "--model", str(Path(td) / "nonexistent.gguf"),
                    "--out", td,
                ],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(miss.returncode, 0)


if __name__ == "__main__":
    unittest.main()
