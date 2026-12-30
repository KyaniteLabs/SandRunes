#!/usr/bin/env python3
"""Unit tests for prepare_release_notes.py and release_preflight.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_release_preflight_bench_ledger_pass_and_fail(self) -> None:
        import tomllib
        ver = tomllib.loads((REPO_ROOT / "packaging/pypi/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        tag = f"v{ver}"

        # Reuse the test_bench_rigor_gate clean suite fixture
        tests_dir = REPO_ROOT / "tools/sandrune/tests"
        if str(tests_dir) not in sys.path:
            sys.path.insert(0, str(tests_dir))
        import test_bench_rigor_gate as tbrg

        with tempfile.TemporaryDirectory() as td:
            # Failing suite: missing upstream_stock arm
            bad_suite = tbrg._to_two_arm(tbrg._make_clean_suite())
            bad_path = Path(td) / "bad_rigor.json"
            bad_path.write_text(json.dumps(bad_suite), encoding="utf-8")
            rep_bad = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=bad_path)
            self.assertFalse(rep_bad["passed"])
            check_bad = next(c for c in rep_bad["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_bad["status"], "FAIL")
            self.assertIn("MISSING_UPSTREAM_STOCK_ARM", check_bad["detail"])

            # Invalid JSON ledger fails closed
            inv_path = Path(td) / "invalid.json"
            inv_path.write_text("{not json", encoding="utf-8")
            rep_inv = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=inv_path)
            check_inv = next(c for c in rep_inv["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_inv["status"], "FAIL")
            self.assertIn("INVALID_BENCH_LEDGER_JSON", check_inv["detail"])

            # Passing suite against real HEAD~1..HEAD git diff (covers all surface rules
            # so PRs/commits modifying any backend or runtime surface stay deterministic)
            head_sha = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            parent_proc = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "HEAD~1"],
                capture_output=True,
                text=True,
                check=False,
            )
            good_suite = tbrg._make_clean_suite()
            all_surface_tags = sorted({tag for _, tag, _ in tbrg.brg.GIT_DIFF_SURFACE_RULES})
            good_suite["cells"][0]["exercised_tags"] = sorted(
                set(good_suite["cells"][0].get("exercised_tags") or []) | set(all_surface_tags)
            )
            unex_suite = tbrg._make_clean_suite()
            unex_suite["touched_paths"] = ["ggml/src/ggml-metal/ggml-metal.m"]
            if parent_proc.returncode == 0:
                parent_sha = parent_proc.stdout.strip()
                for suite_obj in (good_suite, unex_suite):
                    for cell in suite_obj["cells"]:
                        cell["arms"]["prior_release"]["sha"] = parent_sha
                        cell["arms"]["candidate"]["sha"] = head_sha
                diff_ctx = mock.MagicMock()
                diff_ctx.__enter__.return_value = None
                diff_ctx.__exit__.return_value = False
            else:
                diff_ctx = mock.patch.object(tbrg.brg, "_git_diff_paths", return_value=[])
            good_path = Path(td) / "good_rigor.json"
            good_path.write_text(json.dumps(good_suite), encoding="utf-8")
            unex_path = Path(td) / "unexercised_rigor.json"
            unex_path.write_text(json.dumps(unex_suite), encoding="utf-8")
            with diff_ctx:
                rep_good = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=good_path)
                rep_unex = release_preflight.run_release_preflight(REPO_ROOT, tag, bench_ledger=unex_path)
            check_good = next(c for c in rep_good["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_good["status"], "PASS", check_good["detail"])
            check_unex = next(c for c in rep_unex["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_unex["status"], "FAIL")
            self.assertIn("UNEXERCISED_GIT_DIFF_SURFACE", check_unex["detail"])

        # require_bench_rigor=True with missing default receipt path fails closed
        rep_req = release_preflight.run_release_preflight(REPO_ROOT, tag, require_bench_rigor=True)
        check_req = next(c for c in rep_req["checks"] if c["name"] == "bench_rigor_gate")
        self.assertEqual(check_req["status"], "FAIL")
        self.assertIn("MISSING_BENCH_LEDGER", check_req["detail"])

        # CLI smoke for --bench-ledger
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "bad_rigor.json"
            bad_path.write_text(json.dumps(tbrg._to_two_arm(tbrg._make_clean_suite())), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(PACKAGING_DIR / "release_preflight.py"), "--tag", tag, "--bench-ledger", str(bad_path), "--json"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            check_cli = next(c for c in report["checks"] if c["name"] == "bench_rigor_gate")
            self.assertEqual(check_cli["status"], "FAIL")
            self.assertIn("MISSING_UPSTREAM_STOCK_ARM", check_cli["detail"])


if __name__ == "__main__":
    unittest.main()
