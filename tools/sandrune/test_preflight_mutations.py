#!/usr/bin/env python3
"""Mutation tests proving tools/sandrune/preflight_check.py fails closed on real regressions."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
PREFLIGHT_PATH = REPO / "tools/sandrune/preflight_check.py"


def _load_preflight():
    spec = importlib.util.spec_from_file_location("preflight_check_mut", PREFLIGHT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["preflight_check_mut"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestPreflightMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pf = _load_preflight()

    def test_discover_formal_scripts_includes_prefill_fusion(self) -> None:
        names = {p.name for p in self.pf.discover_formal_scripts(REPO)}
        self.assertIn("verify_prefill_fusion.py", names)
        self.assertNotIn("verify_formal.py", names)
        self.assertNotIn("verify_kill_gate.py", names)

    def test_private_fleet_leaks_caught_across_repo(self) -> None:
        cases = [
            ("docs/sandrune/SAMPLE.md", "forgejo" + "-r2"),
            ("docs/sandrune/SAMPLE.md", "/" + "home/" + "simon/sample"),
            ("src/models/demo.cpp", "world" + "b_routing_policy.json"),
            ("common/demo.h", "world" + "b-auto"),
            ("tests/demo.cpp", "100." + "88.1.2"),
            ("tools/sandrune/test_demo.py", "100." + "88.1.2"),
            ("src/demo.cpp", "192.168." + "68.74"),
            ("common/demo.cpp", "swm" + "-noca"),
        ]
        for rel, token in cases:
            with self.subTest(rel=rel, token=token), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"// sample {token}\n", encoding="utf-8")
                fake_ls = mock.Mock(returncode=0, stdout=f"{rel}\n", stderr="")
                errors: list[str] = []
                pub = [target] if rel.startswith("docs/") else []
                with mock.patch.object(self.pf, "REPO", root), \
                     mock.patch.object(self.pf, "PUBLIC_DOCS", pub), \
                     mock.patch.object(self.pf, "run", return_value=fake_ls):
                    self.pf.check_world_b_fleet_leaks(errors)
                self.assertTrue(errors, f"expected fleet leak gate to fail on {rel}: {token}")

    def test_readme_em_dash_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "README.md").write_text("Bad \u2014 dash\n", encoding="utf-8")
            errors: list[str] = []
            with mock.patch.object(self.pf, "REPO", root):
                self.pf.check_readme_dashes(errors)
            self.assertTrue(any("em=1" in e for e in errors), errors)

    def test_raw_assert_and_non_ascii_cpp_diff_caught(self) -> None:
        fake_diff = "\n".join([
            "+++ b/src/foo.cpp",
            "+assert(x > 0);",
            "+// bad arrow \u2192 here",
        ])

        def fake_run(cmd):
            if cmd[:2] == ["git", "rev-parse"]:
                return mock.Mock(returncode=0, stdout="deadbeef\n", stderr="")
            if "-U0" in cmd:
                return mock.Mock(returncode=0, stdout=fake_diff, stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        errors: list[str] = []
        with mock.patch.object(self.pf, "run", side_effect=fake_run):
            self.pf.check_git_diff_and_ascii(errors, "github/main")
        self.assertTrue(any("Non-ASCII" in e for e in errors), errors)
        self.assertTrue(any("assert()" in e for e in errors), errors)

    def test_workflow_mutations_fail_closed(self) -> None:
        sha = "a" * 40
        cases = {
            "missing_concurrency.yml": f"""name: Test
on: [pull_request]
permissions:
  contents: read
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha}
""",
            "cancel_main.yml": f"""name: Test
on:
  push:
    branches: [main]
permissions:
  contents: read
concurrency:
  group: test
  cancel-in-progress: true
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha}
""",
            "sha_cache_key.yml": f"""name: Test
on: [pull_request]
permissions:
  contents: read
concurrency:
  group: test
  cancel-in-progress: ${{{{ github.event_name == 'pull_request' }}}}
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/cache@{sha}
        with:
          key: ccache-${{{{ github.sha }}}}
""",
            "container_pipefail.yml": f"""name: Test
on: [pull_request]
permissions:
  contents: read
concurrency:
  group: test
  cancel-in-progress: ${{{{ github.event_name == 'pull_request' }}}}
jobs:
  j:
    runs-on: ubuntu-latest
    container:
      image: ubuntu:24.04
    steps:
      - uses: actions/checkout@{sha}
      - run: |
          set -euo pipefail
          true
""",
            "sandrune-release.yml": f"""name: Release
on: [workflow_dispatch]
permissions:
  contents: write
concurrency:
  group: rel
  cancel-in-progress: false
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha}
""",
            "sigpipe_grep.yml": f"""name: Test
on: [pull_request]
permissions:
  contents: read
concurrency:
  group: test
  cancel-in-progress: ${{{{ github.event_name == 'pull_request' }}}}
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha}
      - run: |
          set -euo pipefail
          echo "$OUT" | grep -Eq "ok"
""",
            "ccache_native_sigill.yml": f"""name: Test
on: [pull_request]
permissions:
  contents: read
concurrency:
  group: test
  cancel-in-progress: ${{{{ github.event_name == 'pull_request' }}}}
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{sha}
      - run: cmake -B build -DCMAKE_C_COMPILER_LAUNCHER=ccache
""",
        }
        for filename, body in cases.items():
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as td:
                wf_dir = Path(td)
                (wf_dir / filename).write_text(body, encoding="utf-8")
                issues = self.pf.validate_github_workflows(wf_dir, strict_invariants=True)
                self.assertTrue(issues, f"expected failure for mutated workflow {filename}")

    def test_engram_attach_mutation_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "src/models"
            models.mkdir(parents=True)
            (models / "kyanite_engram_v2.hpp").write_text("void attach_graph_input();\n", encoding="utf-8")
            (models / "one.cpp").write_text("attach_graph_input();\n", encoding="utf-8")
            errors: list[str] = []
            self.pf.check_engram_attach_lifecycle(root, errors, strict_invariants=True)
            self.assertTrue(errors, "expected failure when fewer than 2 models call attach_graph_input")

    def test_ci_asan_missing_target_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wf = Path(td) / "sandrune-ci.yml"
            wf.write_text(
                f"      - name: {self.pf.CI_ASAN_STEP_NAME}\n"
                "        run: |\n"
                "          cmake --build build-asan --target llama-server\n",
                encoding="utf-8",
            )
            errors: list[str] = []
            with mock.patch.object(self.pf, "CI_ASAN_WORKFLOW", wf):
                self.pf.check_ci_unit_coverage(errors)
            self.assertTrue(errors, "expected failure when CI_ASAN_UNIT_TESTS targets are omitted")


if __name__ == "__main__":
    unittest.main()
