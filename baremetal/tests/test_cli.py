#!/usr/bin/env python3
"""CLI regression tests for tools/sandrune/sandrune and baremetal/cli.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SANDRUNE_CLI = _REPO_ROOT / "tools" / "sandrune" / "sandrune"


class TestBaremetalCli(unittest.TestCase):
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
