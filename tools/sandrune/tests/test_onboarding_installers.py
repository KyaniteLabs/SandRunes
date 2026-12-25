"""Unit tests for SandRunes 2-step onboarding, zero-arg CLI quickstart, and 7-target installers."""

from __future__ import annotations

import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

INSTALL_SH = _ts.SANDRUNE_DIR / "packaging" / "install.sh"
INSTALL_PS1 = _ts.SANDRUNE_DIR / "packaging" / "install.ps1"
README_MD = _ts.REPO_ROOT / "README.md"


def _stub(bindir: Path, name: str, body: str) -> None:
    p = bindir / name
    p.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


def _env(stub_dir: Path, os_name: str, arch_name: str) -> dict[str, str]:
    _stub(stub_dir, "uname", f'case "$1" in -s) echo {os_name};; -m) echo {arch_name};; *) echo unknown;; esac')
    (stub_dir / "home").mkdir(exist_ok=True)
    (stub_dir / "sysroot").mkdir(exist_ok=True)
    return {"HOME": str(stub_dir / "home"), "PATH": f"{stub_dir}:/usr/bin:/bin", "SANDRUNES_PREFIX": "/tmp/sandrunes-test-opt", "SANDRUNES_BIN_DIR_INSTALL": "/tmp/sandrunes-test-bin", "SANDRUNES_SYSROOT": str(stub_dir / "sysroot")}


class TestOnboardingAndInstallers(unittest.TestCase):
    def test_zero_arg_cli_and_readme_ps1(self) -> None:
        r = _ts.run_cli([], timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)
        for cmd in ("doctor", "discover", "run qwen3:4b", "serve", "ui serve --open", "--help"):
            self.assertIn(cmd, r.stdout)
        readme = README_MD.read_text(encoding="utf-8")
        for tok in ("brew install kyanitelabs/tap/sandrunes", "tools/sandrune/packaging/install.sh | sh", "tools/sandrune/packaging/install.ps1 | iex", "sandrunes doctor", "sandrunes discover", "sandrunes run qwen3:4b", "sandrunes ui serve --open"):
            self.assertIn(tok, readme)
        self.assertTrue("\u2014" not in readme and "\u2013" not in readme)
        ps1 = INSTALL_PS1.read_text(encoding="utf-8")
        for tok in ("windows-arm64-cpu", "windows-x64-vulkan", "SHA256SUMS.txt", "$DryRun", "sandrunes-tui.cmd"):
            self.assertIn(tok, ps1)

    def test_install_sh_targets_arch_scope_and_guards(self) -> None:
        for os_n, arch_n, stubs, target, extra in (
            ("Darwin", "arm64", [], "macos-arm64-metal", []),
            ("Linux", "x86_64", ["nvidia-smi"], "linux-x86_64-cuda", []),
            ("Linux", "x86_64", ["rocminfo"], "linux-x86_64-rocm", []),
            ("Linux", "x86_64", ["vulkaninfo"], "linux-x86_64-vulkan", []),
            ("Linux", "x86_64", [], "linux-x86_64-cpu", []),
            ("Linux", "aarch64", ["vulkaninfo"], "linux-arm64-vulkan", []),
            ("Linux", "aarch64", [], "linux-arm64-cpu", []),
            ("Linux", "x86_64", ["nvidia-smi"], "linux-x86_64-cpu", ["--backend", "cpu"]),
        ):
            with self.subTest(os=os_n, arch=arch_n, stubs=stubs, extra=extra), tempfile.TemporaryDirectory() as td:
                sd = Path(td)
                env = _env(sd, os_n, arch_n)
                for st in stubs:
                    _stub(sd, st, "exit 0")
                r = subprocess.run(["sh", str(INSTALL_SH), "--version", "v0.10.3", "--dry-run", *extra], env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(r.returncode, 0, r.stderr)
                for tok in (f"target:       {target}", f"sandrunes-v0.10.3-{target}.tar.gz", "SHA256SUMS.txt"):
                    self.assertIn(tok, r.stdout)

        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            env = _env(sd, "Linux", "aarch64")
            for sub, expected in (("x86_64-linux-gnu", "linux-arm64-cpu"), ("aarch64-linux-gnu", "linux-arm64-vulkan")):
                vk = sd / "sysroot" / "usr" / "lib" / sub / "libvulkan.so.1"
                vk.parent.mkdir(parents=True)
                vk.write_text("", encoding="utf-8")
                r = subprocess.run(["sh", str(INSTALL_SH), "--version", "v0.10.3", "--dry-run"], env=env, capture_output=True, text=True, timeout=15)
                self.assertTrue(r.returncode == 0 and f"target:       {expected}" in r.stdout, r.stderr)

        for flag, bad in (("--prefix", "/tmp/../etc"), ("--prefix", "/usr/local"), ("--prefix", "relative/path"), ("--bin-dir", "/opt/bin"), ("--backend", "bogus"), ("--version", "v1.0;rm")):
            with self.subTest(flag=flag, val=bad):
                self.assertNotEqual(subprocess.run(["sh", str(INSTALL_SH), "--dry-run", flag, bad], capture_output=True, text=True, timeout=15).returncode, 0)


if __name__ == "__main__":
    unittest.main()
