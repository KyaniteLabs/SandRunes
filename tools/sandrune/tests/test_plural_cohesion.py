#!/usr/bin/env python3
"""Tests for user-facing SandRunes plural cohesion (zero internal refactor)."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from sandrune_common import get_sandrunes_env, normalize_sandrunes_env  # noqa: E402


class TestPluralCohesion(unittest.TestCase):
    def test_env_entrypoints_and_ui_hints(self) -> None:
        self.assertEqual(get_sandrunes_env("MODELS_DIR", environ={"SANDRUNES_MODELS_DIR": "/plural", "SANDRUNE_MODELS_DIR": "/legacy"}), "/plural")
        self.assertEqual(get_sandrunes_env("MODELS_DIR", environ={"SANDRUNE_MODELS_DIR": "/legacy"}), "/legacy")
        self.assertEqual(get_sandrunes_env("MODELS_DIR", default="/def", environ={}), "/def")
        out = normalize_sandrunes_env({"SANDRUNES_RADIX_PREFIX": "1", "SANDRUNES_PROF": "1", "SANDRUNE_PROF": "0", "OTHER_VAR": "x"})
        self.assertEqual((out["SANDRUNE_RADIX_PREFIX"], out["SANDRUNE_PROF"], out["SANDRUNES_RADIX_PREFIX"], out["OTHER_VAR"]), ("1", "0", "1", "x"))

        for script, needles in (
            ("sandrunes", ("usage: sandrunes", "SandRunes")),
            ("sandrune", ("SandRunes",)),
            ("sandrunes-tui", ("usage: sandrunes-tui", "SANDRUNES_MODELS_DIR")),
        ):
            r = subprocess.run([sys.executable, str(_ts.SANDRUNE_DIR / script), "--help"], capture_output=True, text=True, timeout=15, env={**os.environ, "SANDRUNES_THEME": "dark"})
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            for n in needles:
                self.assertIn(n, r.stdout)

        html = (_ts.SANDRUNE_DIR / "ui_assets" / "index.html").read_text(encoding="utf-8")
        for sub in ("doctor", "serve", "ui serve", "node", "recommend"):
            self.assertIn(f"sandrunes {sub}", html)
            self.assertNotIn(f"sandrune {sub}", html)


if __name__ == "__main__":
    unittest.main()
