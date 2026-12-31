#!/usr/bin/env python3
"""Unit tests for Phase 3 zero-debt shift-left guards in preflight_check.py."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_SR_DIR = Path(__file__).resolve().parent.parent
if str(_SR_DIR) not in sys.path:
    sys.path.insert(0, str(_SR_DIR))

import preflight_check  # noqa: E402


class TestZeroDebtPreflightGuards(unittest.TestCase):
    def _make_repo(self, root: Path) -> None:
        (root / "tools/sandrune").mkdir(parents=True)
        (root / "tools/server").mkdir(parents=True)
        (root / "common").mkdir(parents=True)
        (root / "ggml/src/ggml-vulkan").mkdir(parents=True)
        (root / "tools/sandrune/sandrune").write_text("import real_mod\n", encoding="utf-8")
        (root / "tools/sandrune/real_mod.py").write_text("X = 1\n", encoding="utf-8")
        (root / "tools/sandrune/lab_tool.py").write_text("Y = 2\n", encoding="utf-8")
        (root / "tools/sandrune/CATALOG.md").write_text(
            "| `tools/sandrune/lab_tool.py` | `[OFFLINE-LAB]` | Offline tool |\n",
            encoding="utf-8",
        )
        (root / "tools/server/server-good.h").write_text("int good();\n", encoding="utf-8")
        (root / "tools/server/server-context.cpp").write_text('#include "server-good.h"\n', encoding="utf-8")

    def test_clean_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_repo(root)
            errs: list[str] = []
            preflight_check.check_no_unwired_or_fake_multipliers(errs, repo_root=root)
            self.assertEqual(errs, [])

    def test_rejects_control_plane_estimator_and_selector(self) -> None:
        for tok in ("control_plane_estimator", "control_plane_selector"):
            with self.subTest(tok=tok), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                self._make_repo(root)
                (root / "tools/server/server-context.cpp").write_text(
                    f'#include "server-good.h"\nconst char * s = "{tok}";\n',
                    encoding="utf-8",
                )
                errs: list[str] = []
                preflight_check.check_no_unwired_or_fake_multipliers(errs, repo_root=root)
                self.assertTrue(any(tok in e for e in errs), errs)

    def test_rejects_uncataloged_unwired_python_module(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_repo(root)
            (root / "tools/sandrune/mystery_shelf.py").write_text("Z = 3\n", encoding="utf-8")
            errs: list[str] = []
            preflight_check.check_no_unwired_or_fake_multipliers(errs, repo_root=root)
            self.assertTrue(any("mystery_shelf.py" in e for e in errs), errs)

    def test_rejects_zero_caller_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_repo(root)
            (root / "tools/server/server-orphan.h").write_text("int orphan();\n", encoding="utf-8")
            errs: list[str] = []
            preflight_check.check_no_unwired_or_fake_multipliers(errs, repo_root=root)
            self.assertTrue(any("server-orphan.h" in e for e in errs), errs)

    def test_allows_libllama_staged_header_only_when_backed_by_unit_test(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_repo(root)
            (root / "tools/server/server-staged.h").write_text("int staged();\n", encoding="utf-8")
            (root / "tools/sandrune/CATALOG.md").write_text(
                "| `tools/sandrune/lab_tool.py` | `[OFFLINE-LAB]` | Offline tool |\n"
                "| `tools/server/server-staged.h` | `[LIBLLAMA-STAGED]` | Staged header |\n",
                encoding="utf-8",
            )
            # Without tests/test-*.cpp referencing server-staged.h -> still fails closed
            errs_untested: list[str] = []
            preflight_check.check_no_unwired_or_fake_multipliers(errs_untested, repo_root=root)
            self.assertTrue(any("server-staged.h" in e for e in errs_untested), errs_untested)
            # With tests/test-server-staged.cpp referencing server-staged.h -> passes
            (root / "tests").mkdir(parents=True)
            (root / "tests/test-server-staged.cpp").write_text('#include "../tools/server/server-staged.h"\n', encoding="utf-8")
            errs_tested: list[str] = []
            preflight_check.check_no_unwired_or_fake_multipliers(errs_tested, repo_root=root)
            self.assertEqual(errs_tested, [])


if __name__ == "__main__":
    unittest.main()
