#!/usr/bin/env python3
"""Unit tests for shift-left git hooks, preflight diff-scoped checks, and daily claims schedule."""

from __future__ import annotations

import os
import pathlib
import shutil
import stat
import subprocess
import tempfile
import unittest

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

REPO = pathlib.Path(__file__).resolve().parents[3]
import sys
if str(REPO / "tools/sandrune") not in sys.path:
    sys.path.insert(0, str(REPO / "tools/sandrune"))
import preflight_check  # noqa: E402


class TestShiftLeftGates(unittest.TestCase):
    def test_githooks_exist_executable_and_valid_bash(self) -> None:
        for name in ("pre-commit", "commit-msg", "pre-push"):
            hook = REPO / ".githooks" / name
            self.assertTrue(hook.is_file(), f"missing .githooks/{name}")
            mode = hook.stat().st_mode
            self.assertTrue(bool(mode & stat.S_IXUSR), f".githooks/{name} must be executable")
            if shutil.which("bash"):
                res = subprocess.run(["bash", "-n", str(hook)], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, f"bash -n failed on {name}: {res.stderr}")
        installer = REPO / "tools/sandrune/install_git_hooks.sh"
        self.assertTrue(installer.is_file())
        self.assertTrue(bool(installer.stat().st_mode & stat.S_IXUSR))
        if shutil.which("bash"):
            res = subprocess.run(["bash", "-n", str(installer)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)

    @unittest.skipUnless(shutil.which("bash"), "bash unavailable")
    def test_commit_msg_hook_blocks_private_refs_and_accepts_clean_msg(self) -> None:
        hook = REPO / ".githooks/commit-msg"
        with tempfile.TemporaryDirectory() as tmp:
            clean_f = pathlib.Path(tmp) / "clean.txt"
            clean_f.write_text(
                "ci(hooks): activate repo-managed git hooks\n\n# git comment with /Users/ignored\n",
                encoding="utf-8",
            )
            res = subprocess.run([str(hook), str(clean_f)], cwd=REPO, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            bad_path = pathlib.Path(tmp) / "bad_path.txt"
            bad_path.write_text("fix: update " + "/Users/" + "someone/project\n", encoding="utf-8")
            res = subprocess.run([str(hook), str(bad_path)], cwd=REPO, capture_output=True, text=True, check=False)
            self.assertNotEqual(res.returncode, 0)

            bad_audit = pathlib.Path(tmp) / "bad_audit.txt"
            bad_audit.write_text("fix: apply " + "truth-" + "audit findings\n", encoding="utf-8")
            res = subprocess.run([str(hook), str(bad_audit)], cwd=REPO, capture_output=True, text=True, check=False)
            self.assertNotEqual(res.returncode, 0)

            bad_prio = pathlib.Path(tmp) / "bad_prio.txt"
            bad_prio.write_text("fix: resolve " + "P0" + ": release issue\n", encoding="utf-8")
            res = subprocess.run([str(hook), str(bad_prio)], cwd=REPO, capture_output=True, text=True, check=False)
            self.assertNotEqual(res.returncode, 0)

    def test_pre_push_hook_enforces_tag_release_preflight(self) -> None:
        txt = (REPO / ".githooks/pre-push").read_text(encoding="utf-8")
        self.assertIn("preflight_check.py", txt)
        self.assertIn("check_public_text.py", txt)
        self.assertIn("refs/tags/v*", txt)
        self.assertIn("release_preflight.py", txt)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash/git unavailable")
    def test_pre_push_tag_gate_cannot_be_skipped_or_push_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            hook = root / ".githooks/pre-push"
            hook.parent.mkdir(parents=True)
            shutil.copy2(REPO / ".githooks/pre-push", hook)
            hook.chmod(0o755)
            stub = root / "tools/sandrune/packaging/release_preflight.py"
            stub.parent.mkdir(parents=True)
            marker = root / "tag-preflight-ran"
            stub.write_text(f"#!/usr/bin/env python3\nimport pathlib, sys\npathlib.Path({str(marker)!r}).touch()\nsys.exit(42)\n")
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", SANDRUNE_SKIP_PREPUSH="1")
            subprocess.run(["git", "init", "-b", "main"], cwd=root, env=env, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, env=env, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=root, env=env, check=True)
            subprocess.run(["git", "add", ".githooks/pre-push", "tools"], cwd=root, env=env, check=True)
            subprocess.run(["git", "commit", "-m", "fixture"], cwd=root, env=env, check=True, capture_output=True)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            zero = "0" * 40
            push = subprocess.run(["bash", str(hook)], cwd=root, env=env, text=True, capture_output=True,
                                  input=f"refs/tags/v1.2.3 {sha} refs/tags/v1.2.3 {zero}\n")
            self.assertEqual(push.returncode, 42, push.stdout + push.stderr)
            self.assertTrue(marker.exists())
            deletion = subprocess.run(["bash", str(hook)], cwd=root, env=env, text=True, capture_output=True,
                                      input=f"refs/tags/v1.2.3 {zero} refs/tags/v1.2.3 {sha}\n")
            self.assertNotEqual(deletion.returncode, 0)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("git"), "bash/git unavailable")
    def test_install_git_hooks_script_sets_and_checks_hookspath(self) -> None:
        installer = REPO / "tools/sandrune/install_git_hooks.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            env = {
                **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
            }
            subprocess.run(["git", "init", "-b", "main"], cwd=root, env=env, check=True, capture_output=True)
            hooks_dir = root / ".githooks"
            hooks_dir.mkdir()
            for name in ("pre-commit", "commit-msg", "pre-push"):
                p = hooks_dir / name
                p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                p.chmod(0o755)
            chk_before = subprocess.run(
                ["bash", str(installer), "--check"], cwd=root, env=env, capture_output=True, text=True
            )
            self.assertNotEqual(chk_before.returncode, 0)
            inst = subprocess.run(
                ["bash", str(installer)], cwd=root, env=env, capture_output=True, text=True
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + inst.stderr)
            chk_after = subprocess.run(
                ["bash", str(installer), "--check"], cwd=root, env=env, capture_output=True, text=True
            )
            self.assertEqual(chk_after.returncode, 0, chk_after.stdout + chk_after.stderr)

    def test_select_diff_scoped_tests_maps_workflows_and_packaging(self) -> None:
        self.assertEqual(preflight_check.select_diff_scoped_tests(["README.md"]), [])
        oci_mods = preflight_check.select_diff_scoped_tests(["Dockerfile"])
        self.assertIn("tools.sandrune.test_oci_packaging", oci_mods)
        self.assertIn("tools.sandrune.tests.test_oci_identity", oci_mods)
        rel_mods = preflight_check.select_diff_scoped_tests([".github/workflows/sandrune-release.yml"])
        self.assertIn("tools.sandrune.tests.test_release_preflight", rel_mods)
        self.assertIn("tools.sandrune.test_runtime_bootstrap", rel_mods)
        win_mods = preflight_check.select_diff_scoped_tests([".github/workflows/sandrune-windows.yml"])
        self.assertEqual(win_mods, ["tools.sandrune.test_windows_portability"])
        hook_mods = preflight_check.select_diff_scoped_tests([".githooks/pre-push"])
        self.assertEqual(hook_mods, ["tools.sandrune.tests.test_shift_left_gates"])

    def test_msvc_portability_scanner_flags_unguarded_and_accepts_guarded(self) -> None:
        unguarded = "#include <unistd.h>\nint f(void) __attribute__((unused));\n"
        issues = preflight_check.scan_msvc_portability_in_file("src/llama-foo.cpp", unguarded, {1, 2})
        self.assertEqual(len(issues), 2)
        self.assertIn("unistd.h", issues[0])
        self.assertIn("__attribute__", issues[1])

        guarded = (
            "#ifndef _WIN32\n"
            "#include <unistd.h>\n"
            "#endif\n"
            "#ifdef _WIN32\n"
            "int x = 1;\n"
            "#else\n"
            "#include <sys/mman.h>\n"
            "#endif\n"
            "#if defined(__GNUC__) || defined(__clang__)\n"
            "int g(void) __attribute__((unused));\n"
            "#endif\n"
        )
        self.assertEqual(
            preflight_check.scan_msvc_portability_in_file("src/llama-foo.cpp", guarded, {2, 7, 10}),
            [],
        )
        # Linux-only path is skipped cleanly.
        self.assertEqual(
            preflight_check.scan_msvc_portability_in_file("src/llama-dmabuf-linux.cpp", unguarded, {1, 2}),
            [],
        )

    def test_glsl_syntax_and_standalone_classifier(self) -> None:
        good = "#version 450\n#ifdef FOO\nvoid main() { int a = 1; }\n#endif\n"
        self.assertEqual(preflight_check.check_glsl_syntax_text("shader.comp", good), [])
        self.assertTrue(preflight_check.is_standalone_comp_shader(good))

        templated = "#version 450\nvoid main() { A_TYPE x = A_TYPE(0); }\n"
        self.assertFalse(preflight_check.is_standalone_comp_shader(templated))

        bad = "#version 450\n#ifdef FOO\nvoid main() {\n"
        bad_issues = preflight_check.check_glsl_syntax_text("broken.comp", bad)
        self.assertEqual(len(bad_issues), 2)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_public_claims_workflow_runs_daily(self) -> None:
        wf = yaml.load(
            (REPO / ".github/workflows/sandrune-public-claims.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        crons = [item["cron"] for item in wf["on"]["schedule"]]
        self.assertEqual(crons, ["30 7 * * *"])


if __name__ == "__main__":
    unittest.main()
