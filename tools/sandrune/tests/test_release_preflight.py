#!/usr/bin/env python3
"""Unit tests for prepare_release_notes.py and release_preflight.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGING_DIR = REPO_ROOT / "tools/sandrune/packaging"
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import prepare_release_notes  # noqa: E402
import release_preflight  # noqa: E402


class TestPrepareReleaseNotes(unittest.TestCase):
    def test_rewrites_relative_links_and_preserves_anchors_and_external_urls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "BENCHMARKS.md").write_text("# Bench\n", encoding="utf-8")
            (root / "docs/sandrune").mkdir(parents=True)
            (root / "docs/sandrune/OECP.md").write_text("# OECP\n", encoding="utf-8")
            md = (
                "See [Bench](../../BENCHMARKS.md#summary), [OECP](OECP.md), "
                "[Site](https://sandrunes.dev), and [Section](#top).\n"
            )
            rendered, count, missing = prepare_release_notes.rewrite_relative_links(
                md,
                repo="KyaniteLabs/SandRunes",
                tag="v1.0.1",
                source_rel_dir="docs/sandrune",
                repo_root=root,
            )
            self.assertEqual(missing, [])
            self.assertEqual(count, 2)
            self.assertIn("https://github.com/KyaniteLabs/SandRunes/blob/v1.0.1/BENCHMARKS.md#summary", rendered)
            self.assertIn("https://github.com/KyaniteLabs/SandRunes/blob/v1.0.1/docs/sandrune/OECP.md", rendered)
            self.assertIn("https://sandrunes.dev", rendered)
            self.assertIn("(#top)", rendered)

    def test_fails_closed_on_missing_target_or_root_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "docs/sandrune").mkdir(parents=True)
            _rendered, _count, missing = prepare_release_notes.rewrite_relative_links(
                "Broken [Nope](../../DOES-NOT-EXIST.md) and [Escape](../../../etc/passwd).\n",
                repo="KyaniteLabs/SandRunes",
                tag="v1.0.1",
                source_rel_dir="docs/sandrune",
                repo_root=root,
            )
            self.assertEqual(len(missing), 3)

    def test_live_repo_release_notes_rewrite_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PACKAGING_DIR / "prepare_release_notes.py"), "--tag", "v1.0.1", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("unresolved=0", proc.stdout)


class TestReleasePreflight(unittest.TestCase):
    def test_release_preflight_passes_for_current_checkout(self) -> None:
        import tomllib
        ver = tomllib.loads((REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{ver}"
        proc = subprocess.run(
            [sys.executable, str(PACKAGING_DIR / "release_preflight.py"), "--tag", tag, "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["failed_count"], 0)
        names = {c["name"] for c in report["checks"]}
        for required in (
            "pkgbuild_version",
            "pyproject_version",
            "bootstrap_default_version",
            "ios_marketing_version",
            "runtime_bootstrap_manifest",
            "release_notes_links",
            "oci_rocm_ld_library_path",
            "oci_cuda_stub_smoke_guard",
            "release_workflow_notes_rewrite",
            "release_gpu_runner_and_ccache",
        ):
            self.assertIn(required, names)

    def test_release_preflight_catches_version_mismatch(self) -> None:
        report = release_preflight.run_release_preflight(REPO_ROOT, "v9.9.9")
        self.assertFalse(report["passed"])
        failed_names = {c["name"] for c in report["checks"] if c["status"] == "FAIL"}
        self.assertIn("pkgbuild_version", failed_names)
        self.assertIn("pyproject_version", failed_names)
        self.assertIn("bootstrap_default_version", failed_names)


if __name__ == "__main__":
    unittest.main()
