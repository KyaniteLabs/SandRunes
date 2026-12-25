#!/usr/bin/env python3
"""Tests for user-facing SandRunes plural cohesion (zero internal refactor)."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools" / "sandrune"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from sandrune_common import get_sandrunes_env, normalize_sandrunes_env  # noqa: E402


class TestPluralCohesion(unittest.TestCase):
    def test_get_sandrunes_env_plural_precedence_and_legacy_fallback(self) -> None:
        self.assertEqual(
            get_sandrunes_env("MODELS_DIR", environ={"SANDRUNES_MODELS_DIR": "/plural", "SANDRUNE_MODELS_DIR": "/legacy"}),
            "/plural",
        )
        self.assertEqual(
            get_sandrunes_env("MODELS_DIR", environ={"SANDRUNE_MODELS_DIR": "/legacy"}),
            "/legacy",
        )
        self.assertEqual(get_sandrunes_env("MODELS_DIR", default="/def", environ={}), "/def")

    def test_normalize_sandrunes_env_mirrors_plural_without_clobbering_explicit_legacy(self) -> None:
        env = {
            "SANDRUNES_RADIX_PREFIX": "1",
            "SANDRUNES_PROF": "1",
            "SANDRUNE_PROF": "0",
            "OTHER_VAR": "x",
        }
        out = normalize_sandrunes_env(env)
        self.assertEqual(out["SANDRUNE_RADIX_PREFIX"], "1")
        self.assertEqual(out["SANDRUNE_PROF"], "0")
        self.assertEqual(out["SANDRUNES_RADIX_PREFIX"], "1")
        self.assertEqual(out["OTHER_VAR"], "x")

    def test_cli_plural_entrypoint_and_singular_alias_both_work(self) -> None:
        plural = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "sandrunes"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(plural.returncode, 0, msg=plural.stderr)
        self.assertIn("usage: sandrunes", plural.stdout)
        self.assertIn("SandRunes", plural.stdout)

        legacy = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "sandrune"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(legacy.returncode, 0, msg=legacy.stderr)
        self.assertIn("SandRunes", legacy.stdout)

    def test_tui_plural_entrypoint_and_env_alias(self) -> None:
        res = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "sandrunes-tui"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            env={**os.environ, "SANDRUNES_THEME": "dark"},
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("usage: sandrunes-tui", res.stdout)
        self.assertIn("SANDRUNES_MODELS_DIR", res.stdout)

    def test_ui_assets_uses_plural_cli_hints(self) -> None:
        html = (TOOLS_DIR / "ui_assets" / "index.html").read_text(encoding="utf-8")
        for cmd in ("sandrunes doctor", "sandrunes serve", "sandrunes ui serve", "sandrunes node", "sandrunes recommend"):
            self.assertIn(cmd, html)
        for legacy_hint in ("sandrune doctor", "sandrune serve", "sandrune ui serve", "sandrune node", "sandrune recommend"):
            self.assertNotIn(legacy_hint, html)


if __name__ == "__main__":
    unittest.main()
