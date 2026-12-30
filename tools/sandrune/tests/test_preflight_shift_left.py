#!/usr/bin/env python3
"""Unit tests for shift-left preflight guards (auto test mapping, CLI scope, Darwin printf, JSON depth)."""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO / "tools/sandrune") not in sys.path:
    sys.path.insert(0, str(REPO / "tools/sandrune"))
import preflight_check  # noqa: E402


class TestSelectDiffScopedTestsAutoMap(unittest.TestCase):
    def test_auto_maps_modules_packaging_tests_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "tools/sandrune/tests").mkdir(parents=True)
            (root / "tools/sandrune/packaging").mkdir(parents=True)
            (root / "tools/sandrune/tests/test_alpha.py").write_text("", encoding="utf-8")
            (root / "tools/sandrune/test_alpha.py").write_text("", encoding="utf-8")
            (root / "tools/sandrune/tests/test_pkg_mod.py").write_text("", encoding="utf-8")
            (root / "tools/sandrune/tests/test_cli_tier13_wiring.py").write_text("", encoding="utf-8")

            mods = preflight_check.select_diff_scoped_tests(
                [
                    "tools/sandrune/__init__.py",
                    "tools/sandrune/alpha.py",
                    "tools/sandrune/missing_mod.py",
                    "tools/sandrune/packaging/pkg_mod.py",
                    "tools/sandrune/tests/test_direct_nested.py",
                    "tools/sandrune/test_direct_top.py",
                    "tools/sandrune/sandrune",
                ],
                repo_root=root,
            )
            self.assertEqual(
                mods,
                [
                    "tools.sandrune.tests.test_alpha",
                    "tools.sandrune.test_alpha",
                    "tools.sandrune.tests.test_release_preflight",
                    "tools.sandrune.tests.test_release_doors_and_manifests",
                    "tools.sandrune.test_runtime_bootstrap",
                    "tools.sandrune.tests.test_pkg_mod",
                    "tools.sandrune.tests.test_direct_nested",
                    "tools.sandrune.test_direct_top",
                    "tools.sandrune.tests.test_cli_tier13_wiring",
                ],
            )

    def test_one_arg_caller_backwards_compatible(self) -> None:
        mods = preflight_check.select_diff_scoped_tests(["tools/sandrune/preflight_check.py"])
        self.assertIsInstance(mods, list)

    def test_recursion_guard_env_skips_unittest_subprocess(self) -> None:
        errors: list[str] = []
        with mock.patch.dict(os.environ, {"SANDRUNE_IN_DIFF_TESTS": "1"}):
            with mock.patch.object(preflight_check, "_changed_files_against_base", return_value=["tools/sandrune/sandrune"]):
                with mock.patch.object(preflight_check, "_added_line_numbers_by_file", return_value={}):
                    with mock.patch.object(preflight_check.subprocess, "run") as mock_run:
                        preflight_check.check_diff_scoped_guards(errors, "HEAD", run_diff_tests=True)
                        mock_run.assert_not_called()
        self.assertEqual(errors, [])


class TestPlannerServerCliFlags(unittest.TestCase):
    def test_parse_non_server_cli_flags_synthetic(self) -> None:
        sample = """
        add_opt(common_arg(
            {"--cli-only-flag"},
            "only for cli, mentions --fake-in-help",
            [](common_params &) {}
        ).set_examples({LLAMA_EXAMPLE_CLI}));
        add_opt(common_arg(
            {"--shared-server-flag"},
            "for server and cli",
            [](common_params &) {}
        ).set_examples({LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--common-flag"},
            "for common",
            [](common_params &) {}
        ).set_examples({LLAMA_EXAMPLE_COMMON}));
        add_opt(common_arg(
            {"--dual-reg-flag"},
            "first reg non-server",
            [](common_params &) {}
        ).set_examples({LLAMA_EXAMPLE_CLI}));
        add_opt(common_arg(
            {"--dual-reg-flag"},
            "second reg server",
            [](common_params &) {}
        ).set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--unscoped-flag"},
            "no set_examples call means all examples",
            [](common_params &) {}
        ));
        add_opt(common_arg(
            {"--pos-flag"},
            {"--neg-flag"},
            "pair flags",
            [](common_params &, bool) {}
        ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
        """
        non_server = preflight_check.parse_non_server_cli_flags(sample)
        self.assertEqual(non_server, {"--cli-only-flag", "--pos-flag", "--neg-flag"})

    def test_parse_real_common_arg_cpp(self) -> None:
        arg_cpp = REPO / "common/arg.cpp"
        flags = preflight_check.parse_non_server_cli_flags(arg_cpp.read_text(encoding="utf-8"))
        self.assertIn("--server-base", flags)
        self.assertIn("--verbose-prompt", flags)
        self.assertNotIn("--help", flags)
        self.assertNotIn("--ctx-check", flags)
        self.assertNotIn("--cache-ram", flags)
        self.assertNotIn("--threads", flags)

    def test_scan_planner_flags_gated_vs_unguarded(self) -> None:
        non_server = {"--verbose-prompt", "--server-base"}
        src = (
            "def bad_args():\n"
            "    return ['--verbose-prompt']\n"
            "\n"
            "def gated_args(target_example):\n"
            "    if target_example == 'cli':\n"
            "        return ['--verbose-prompt']\n"
            "    return []\n"
            "\n"
            "def gated_const():\n"
            "    # Uses TREE_NODES_EXAMPLES guard\n"
            "    return ['--server-base']\n"
            "\n"
            "def comment_only():\n"
            "    # '--verbose-prompt' in comment\n"
            "    return []\n"
        )
        hits = preflight_check.scan_planner_non_server_flags(src, non_server)
        self.assertEqual(len(hits), 1)
        self.assertIn("line 2", hits[0])
        self.assertIn("--verbose-prompt", hits[0])

        # With line_filter excluding line 2, no hits.
        self.assertEqual(preflight_check.scan_planner_non_server_flags(src, non_server, line_filter={6, 11}), [])

    def test_check_planner_server_cli_flags_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            planner = root / "planner.py"
            planner.write_text("def emit():\n    return ['--verbose-prompt']\n", encoding="utf-8")
            errors: list[str] = []
            with mock.patch.object(preflight_check, "REPO", root):
                preflight_check.check_planner_server_cli_flags(
                    errors,
                    {"planner.py": {2}},
                    arg_cpp_path=REPO / "common/arg.cpp",
                )
            self.assertEqual(len(errors), 1)
            self.assertIn("--verbose-prompt", errors[0])

            # Test files under tests/ and test_*.py are skipped.
            test_dir = root / "tools/sandrune/tests"
            test_dir.mkdir(parents=True)
            test_file = test_dir / "test_sample.py"
            test_file.write_text("def t():\n    return '--verbose-prompt'\n", encoding="utf-8")
            skip_errors: list[str] = []
            with mock.patch.object(preflight_check, "REPO", root):
                preflight_check.check_planner_server_cli_flags(
                    skip_errors,
                    {"tools/sandrune/tests/test_sample.py": {2}},
                    arg_cpp_path=REPO / "common/arg.cpp",
                )
            self.assertEqual(skip_errors, [])


class TestDarwinArm64PrintfPortability(unittest.TestCase):
    def test_flags_zu_and_lu_with_64bit_args(self) -> None:
        code = (
            'void f(uint64_t a, size_t s) {\n'
            '    printf("%zu\\n", (uint64_t)a);\n'
            '    printf("%zd\\n", (int64_t)a);\n'
            '    printf("%zu\\n", (unsigned long long)a);\n'
            '    printf("%zu\\n", 42ULL);\n'
            '    printf("%lu\\n", (uint64_t)a);\n'
            '    printf("%ld\\n", (int64_t)a);\n'
            '    snprintf(buf, sizeof(buf), "%zu", (uint64_t)a);\n'
            '    LOG_INF("count=%zu\\n", (uint64_t)a);\n'
            '    GGML_LOG_INFO("count=%zu\\n", (long long)a);\n'
            '}\n'
        )
        issues = preflight_check.scan_darwin_arm64_printf_portability(
            "src/foo.cpp", code, set(range(2, 11))
        )
        self.assertEqual(len(issues), 9)

    def test_accepts_portable_formats_and_ignores_untouched_lines(self) -> None:
        code = (
            'void f(uint64_t a, size_t s) {\n'
            '    printf("%zu\\n", s);\n'
            '    printf("%zu\\n", (size_t)a);\n'
            '    printf("%" PRIu64 "\\n", (uint64_t)a);\n'
            '    printf("%" PRId64 "\\n", (int64_t)a);\n'
            '    // printf("%zu\\n", (uint64_t)a);\n'
            '    printf("%zu\\n", (uint64_t)a);\n'
            '}\n'
        )
        # Line 7 is not in added_lines, so nothing should be flagged.
        issues = preflight_check.scan_darwin_arm64_printf_portability(
            "src/foo.cpp", code, {2, 3, 4, 5, 6}
        )
        self.assertEqual(issues, [])


class TestUnboundedJsonLoads(unittest.TestCase):
    def test_flags_recursion_error_without_depth_helper(self) -> None:
        bad = (
            "import json\n"
            "def parse(raw):\n"
            "    try:\n"
            "        return json.loads(raw)\n"
            "    except (ValueError, RecursionError):\n"
            "        return None\n"
        )
        issues = preflight_check.scan_unbounded_json_loads("tools/sandrune/foo.py", bad, {4})
        self.assertEqual(len(issues), 1)
        self.assertIn("Python 3.15", issues[0])

    def test_accepts_when_nested_in_if_is_guarded_and_catches_when_unguarded(self) -> None:
        nested_bad = (
            "import json\n"
            "def parse(raw, flag):\n"
            "    if flag:\n"
            "        try:\n"
            "            return json.loads(raw)\n"
            "        except RecursionError:\n"
            "            return None\n"
        )
        issues = preflight_check.scan_unbounded_json_loads("tools/sandrune/foo.py", nested_bad, {5})
        self.assertEqual(len(issues), 1)

    def test_accepts_with_depth_helper_and_skips_excluded_paths(self) -> None:
        good = (
            "import json\n"
            "def parse(raw):\n"
            "    _check_json_nesting_depth(raw)\n"
            "    try:\n"
            "        return json.loads(raw)\n"
            "    except (ValueError, RecursionError):\n"
            "        return None\n"
        )
        self.assertEqual(
            preflight_check.scan_unbounded_json_loads("tools/sandrune/foo.py", good, {5}),
            [],
        )
        bad = (
            "import json\n"
            "def parse(raw):\n"
            "    try:\n"
            "        return json.loads(raw)\n"
            "    except RecursionError:\n"
            "        return None\n"
        )
        self.assertEqual(
            preflight_check.scan_unbounded_json_loads("tools/sandrune/planner_base.py", bad, {4}),
            [],
        )
        self.assertEqual(
            preflight_check.scan_unbounded_json_loads("tools/sandrune/tests/test_foo.py", bad, {4}),
            [],
        )


if __name__ == "__main__":
    unittest.main()
