"""Unit tests for SandRunes 2-step onboarding, zero-arg CLI quickstart, and 7-target installers."""

from __future__ import annotations

import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = Path(__file__).resolve().parents[1]
CLI_PATH = TOOLS_DIR / "sandrune"
INSTALL_SH = TOOLS_DIR / "packaging" / "install.sh"
INSTALL_PS1 = TOOLS_DIR / "packaging" / "install.ps1"
README_MD = REPO_ROOT / "README.md"


def _make_stub(bindir: Path, name: str, body: str) -> None:
    p = bindir / name
    p.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


def _base_env_with_stubs(stub_dir: Path, os_name: str, arch_name: str) -> dict[str, str]:
    for tool in ("awk", "grep", "sed", "tr", "printf", "find", "mktemp", "rm", "mkdir", "ln", "mv", "chmod", "cat"):
        # Rely on /usr/bin and /bin after stub_dir.
        _ = tool
    _make_stub(stub_dir, "uname", f'case "$1" in -s) echo {os_name};; -m) echo {arch_name};; *) echo unknown;; esac')
    sysroot = stub_dir / "sysroot"
    sysroot.mkdir(exist_ok=True)
    return {
        "HOME": str(stub_dir / "home"),
        "PATH": f"{stub_dir}:/usr/bin:/bin",
        "SANDRUNES_PREFIX": "/tmp/sandrunes-test-opt",
        "SANDRUNES_BIN_DIR_INSTALL": "/tmp/sandrunes-test-bin",
        "SANDRUNES_SYSROOT": str(sysroot),
    }


class TestOnboardingAndInstallers(unittest.TestCase):
    def test_zero_arg_cli_prints_quickstart_and_exits_zero(self) -> None:
        r = subprocess.run([sys.executable, str(CLI_PATH)], capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)
        for cmd in ("doctor", "discover", "run qwen3:4b", "serve", "ui serve --open", "--help"):
            self.assertIn(cmd, r.stdout)

    def test_install_sh_dry_run_all_seven_targets(self) -> None:
        # On macOS, /dev/kfd and /usr/lib/libvulkan.so.1 do not exist, so PATH stubs drive detection cleanly.
        cases = [
            ("Darwin", "arm64", [], "macos-arm64-metal", []),
            ("Linux", "x86_64", ["nvidia-smi"], "linux-x86_64-cuda", []),
            ("Linux", "x86_64", ["rocminfo"], "linux-x86_64-rocm", []),
            ("Linux", "x86_64", ["vulkaninfo"], "linux-x86_64-vulkan", []),
            ("Linux", "x86_64", [], "linux-x86_64-cpu", []),
            ("Linux", "aarch64", ["vulkaninfo"], "linux-arm64-vulkan", []),
            ("Linux", "aarch64", [], "linux-arm64-cpu", []),
            ("Linux", "x86_64", ["nvidia-smi"], "linux-x86_64-cpu", ["--backend", "cpu"]),
        ]
        for os_name, arch_name, stubs, expected_target, extra_args in cases:
            with self.subTest(os=os_name, arch=arch_name, stubs=stubs, extra=extra_args):
                with tempfile.TemporaryDirectory() as td:
                    stub_dir = Path(td)
                    (stub_dir / "home").mkdir()
                    env = _base_env_with_stubs(stub_dir, os_name, arch_name)
                    for st in stubs:
                        _make_stub(stub_dir, st, "exit 0")
                    r = subprocess.run(
                        ["sh", str(INSTALL_SH), "--version", "v0.10.3", "--dry-run", *extra_args],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertIn(f"target:       {expected_target}", r.stdout)
                    self.assertIn(f"sandrunes-v0.10.3-{expected_target}.tar.gz", r.stdout)
                    self.assertIn("SHA256SUMS.txt", r.stdout)

    def test_install_sh_scopes_libvulkan_by_target_arch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stub_dir = Path(td)
            (stub_dir / "home").mkdir()
            env = _base_env_with_stubs(stub_dir, "Linux", "aarch64")
            x86_vk = stub_dir / "sysroot" / "usr" / "lib" / "x86_64-linux-gnu" / "libvulkan.so.1"
            x86_vk.parent.mkdir(parents=True)
            x86_vk.write_text("", encoding="utf-8")
            r_cpu = subprocess.run(
                ["sh", str(INSTALL_SH), "--version", "v0.10.3", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(r_cpu.returncode, 0, r_cpu.stderr)
            self.assertIn("target:       linux-arm64-cpu", r_cpu.stdout)

            arm_vk = stub_dir / "sysroot" / "usr" / "lib" / "aarch64-linux-gnu" / "libvulkan.so.1"
            arm_vk.parent.mkdir(parents=True)
            arm_vk.write_text("", encoding="utf-8")
            r_vk = subprocess.run(
                ["sh", str(INSTALL_SH), "--version", "v0.10.3", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(r_vk.returncode, 0, r_vk.stderr)
            self.assertIn("target:       linux-arm64-vulkan", r_vk.stdout)

    def test_install_sh_rejects_traversal_and_system_paths(self) -> None:
        for flag, bad_val in (
            ("--prefix", "/tmp/../etc"),
            ("--prefix", "/usr/local"),
            ("--prefix", "relative/path"),
            ("--bin-dir", "/opt/bin"),
            ("--backend", "bogus"),
            ("--version", "v1.0;rm"),
        ):
            with self.subTest(flag=flag, val=bad_val):
                r = subprocess.run(
                    ["sh", str(INSTALL_SH), "--dry-run", flag, bad_val],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(r.returncode, 0)

    def test_readme_quickstart_and_ps1_coverage(self) -> None:
        readme = README_MD.read_text(encoding="utf-8")
        self.assertIn("brew install kyanitelabs/tap/sandrunes", readme)
        self.assertIn("tools/sandrune/packaging/install.sh | sh", readme)
        self.assertIn("tools/sandrune/packaging/install.ps1 | iex", readme)
        self.assertIn("sandrunes doctor", readme)
        self.assertIn("sandrunes discover", readme)
        self.assertIn("sandrunes run qwen3:4b", readme)
        self.assertIn("sandrunes ui serve --open", readme)
        self.assertNotIn("\u2014", readme)
        self.assertNotIn("\u2013", readme)

        ps1 = INSTALL_PS1.read_text(encoding="utf-8")
        for token in ("windows-arm64-cpu", "windows-x64-vulkan", "SHA256SUMS.txt", "$DryRun", "sandrunes-tui.cmd"):
            self.assertIn(token, ps1)


if __name__ == "__main__":
    unittest.main()
