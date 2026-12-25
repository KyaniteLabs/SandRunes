#!/usr/bin/env python3
"""Mutation tests proving tools/sandrune/preflight_check.py fails closed on real regressions."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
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

    def test_ui_server_entry_guard_mutations_caught(self) -> None:
        """One mutation at a time on the real ui_server.py; each must fail the entry-guard check."""
        src = (REPO / "tools/sandrune/ui_server.py").read_text(encoding="utf-8")

        def in_function(fn_name: str, old: str, new: str) -> str:
            tree = ast.parse(src)
            fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
            segment = ast.get_source_segment(src, fn)
            assert segment is not None and segment.count(old) == 1, (fn_name, old)
            return src.replace(segment, segment.replace(old, new), 1)

        denial = "            self._send_json(exc.status_code, exc.payload)\n            return None\n"
        read = "            if read_body:\n                return self._read_json_object(max_bytes)\n"
        loosened = ("loopback_only=True", "loopback_only=False")
        cases = [
            ("gate ignores loopback_only", "_guard_json_post",
             "if loopback_only else", "if False else", "'loopback_only' choice"),
            ("denied peer falls through", "_guard_json_post",
             "if not allowed:", "if False:", "'if not allowed' return guard"),
            ("same-origin check removed", "_guard_json_post",
             "            self._require_same_origin_json_post()\n", "", "before _check_tailnet_auth"),
            ("tailnet auth removed", "_guard_json_post",
             "auth_err = self._check_tailnet_auth()", "auth_err = None", "before _check_tailnet_auth"),
            ("auth result ignored", "_guard_json_post",
             "if auth_err is not None:", "if False:", "raise on a failed _check_tailnet_auth"),
            ("body read before the checks", "_guard_json_post",
             "            self._require_same_origin_json_post()\n", read + "            self._require_same_origin_json_post()\n",
             "before _read_json_object"),
            ("denial not answered", "_guard_json_post",
             denial, "            return None\n", "_send_json and return None"),
            ("denial reported as success", "_guard_json_post",
             denial, "            self._send_json(exc.status_code, exc.payload)\n            return {}\n",
             "_send_json and return None"),
            ("runner models opened to the tailnet", "_handle_runner_models_post", *loosened,
             "_handle_runner_models_post missing first-statement"),
            ("mcp bridge opened to the tailnet", "_handle_mcp_post", *loosened,
             "_handle_mcp_post missing first-statement"),
            ("code mode opened to the tailnet", "_handle_code_post",
             "if not _is_loopback_peer(self.client_address[0]):", "if not self._peer_allowed():",
             "_handle_code_post missing first-statement"),
            ("failover drill guard moved late", "_handle_failover_drill_post",
             "        body = self._guard_json_post(16 * 1024, loopback_only=False)\n",
             "        _ = 0\n        body = self._guard_json_post(16 * 1024, loopback_only=False)\n",
             "_handle_failover_drill_post missing first-statement"),
            ("peers ignores a denial", "_handle_peers_post",
             "        if body is None:\n            return\n", "        if False:\n            return\n",
             "_handle_peers_post missing first-statement"),
            ("sessions ignores a denial", "_handle_sessions_post",
             "if self._guard_json_post(0, loopback_only=False, read_body=False) is None:\n            return\n",
             "self._guard_json_post(0, loopback_only=False, read_body=False)\n",
             "_handle_sessions_post missing first-statement"),
        ]
        with tempfile.TemporaryDirectory() as td:
            ui_srv = Path(td) / "ui_server.py"
            ui_srv.write_text(src, encoding="utf-8")
            control: list[str] = []
            self.pf.check_ui_server_entry_guards(ui_srv, control)
            self.assertEqual(control, [], "the unmodified ui_server.py must pass the entry-guard check")
            for label, fn_name, old, new, expected in cases:
                with self.subTest(mutation=label):
                    ui_srv.write_text(in_function(fn_name, old, new), encoding="utf-8")
                    errors: list[str] = []
                    self.pf.check_ui_server_entry_guards(ui_srv, errors)
                    self.assertTrue(any(expected in e for e in errors), f"{label}: expected '{expected}', got {errors}")


if __name__ == "__main__":
    unittest.main()
