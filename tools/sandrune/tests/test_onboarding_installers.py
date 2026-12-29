"""Unit tests for SandRunes 2-step onboarding, zero-arg CLI quickstart, and 7-target installers."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

INSTALL_SH = _ts.SANDRUNE_DIR / "packaging" / "install.sh"
INSTALL_PS1 = _ts.SANDRUNE_DIR / "packaging" / "install.ps1"
PKGBUILD = _ts.SANDRUNE_DIR / "omarchy" / "PKGBUILD"
BREW_LOCAL_RB = _ts.SANDRUNE_DIR / "packaging" / "sandrunes.rb"
BREW_TAP_RB = _ts.REPO_ROOT / "packaging" / "homebrew" / "sandrunes.rb"
FAST_CLI_C = _ts.SANDRUNE_DIR / "fast_cli.c"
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
        for tok in ("brew install kyanitelabs/tap/sandrunes", "https://sandrunes.dev/install.sh | sh", "https://sandrunes.dev/install.ps1 | iex", "sandrunes doctor", "sandrunes discover", "sandrunes run qwen3.5:4b", "sandrunes ui serve --open"):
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

    def test_fast_cli_self_guard_sandrune_py_and_cache(self) -> None:
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("cc not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bindir = root / "bin"
            bindir.mkdir()
            fast_bin = bindir / "sandrunes-fast"
            build = subprocess.run(
                [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(fast_bin), str(FAST_CLI_C)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            sym = bindir / "sandrune"
            sym.symlink_to(fast_bin)

            r_help = subprocess.run([str(sym), "--help"], cwd=str(root), capture_output=True, text=True, timeout=10)
            self.assertEqual(r_help.returncode, 0, r_help.stderr)
            self.assertIn("sandrune", r_help.stdout)

            r_miss = subprocess.run([str(sym), "receipt", "--json"], cwd=str(root), env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=10)
            self.assertEqual(r_miss.returncode, 1)
            self.assertIn("could not locate", r_miss.stderr)

            py_cli = bindir / "sandrune-py"
            py_cli.write_text("#!/usr/bin/env python3\nimport sys\nprint('SANDRUNE_PY_OK', *sys.argv[1:])\n", encoding="utf-8")
            py_cli.chmod(0o755)
            r_py = subprocess.run([str(sym), "probe-arg"], cwd=str(root), env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "SANDRUNES_BIN_DIR": str(bindir)}, capture_output=True, text=True, timeout=10)
            self.assertEqual(r_py.returncode, 0, r_py.stderr)
            self.assertEqual(r_py.stdout.strip(), "SANDRUNE_PY_OK probe-arg")

            xdg = root / "xdg"
            xdg.mkdir(mode=0o700)
            env_cache = {
                "HOME": str(root),
                "XDG_CACHE_HOME": str(xdg),
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "SANDRUNES_PYTHON_DIR": str(_ts.REPO_ROOT),
            }
            r_cold = subprocess.run([str(fast_bin), "recipes", "--json"], cwd=str(root), env=env_cache, capture_output=True, text=True, timeout=15)
            self.assertEqual(r_cold.returncode, 0, r_cold.stderr)
            cache_files = list((xdg / "sandrune" / "fast_cli").glob("*.cache"))
            self.assertEqual(len(cache_files), 1)
            self.assertTrue(cache_files[0].read_bytes().startswith(b"SRFC1\n"))

            env_hit = dict(env_cache)
            env_hit["PATH"] = "/nonexistent"
            r_hit = subprocess.run([str(fast_bin), "recipes", "--json"], cwd=str(root), env=env_hit, capture_output=True, text=True, timeout=10)
            self.assertEqual(r_hit.returncode, 0, r_hit.stderr)
            self.assertEqual(r_hit.stdout, r_cold.stdout)
            self.assertIsInstance(json.loads(r_hit.stdout), dict)

    def test_sandrune_lazy_imports(self) -> None:
        script = (
            "import importlib.machinery, importlib.util, json, sys\n"
            f"cli = {str(_ts.SANDRUNE_DIR / 'sandrune')!r}\n"
            "loader = importlib.machinery.SourceFileLoader('sr_lazy_test', cli)\n"
            "spec = importlib.util.spec_from_loader('sr_lazy_test', loader)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "loader.exec_module(mod)\n"
            "names = ('planner_base', 'model_recommender', 'roofline_ceiling', 'serve_recipes')\n"
            "before = [n for n in names if n in sys.modules]\n"
            "assert not before, f'eagerly imported: {before}'\n"
            "bw_len = len(mod.KNOWN_GPU_BW_GBS)\n"
            "assert bw_len > 0\n"
            "assert mod.KNOWN_GPU_BW_GBS.copy()\n"
            "assert mod._pb is not None\n"
            "assert mod._model_rec is not None\n"
            "assert mod._roof is not None\n"
            "assert mod._recipes is not None\n"
            "after = [n for n in names if n in sys.modules]\n"
            "print(json.dumps({'before': before, 'after': sorted(after), 'bw_len': bw_len}))\n"
        )
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertEqual(data["before"], [])
        self.assertEqual(data["after"], ["model_recommender", "planner_base", "roofline_ceiling", "serve_recipes"])

    def test_installers_wire_sandrunes_fast_frontdoor(self) -> None:
        self.assertIn('exec "${CURRENT_LINK}/bin/sandrunes-fast"', INSTALL_SH.read_text(encoding="utf-8"))
        pkg = PKGBUILD.read_text(encoding="utf-8")
        for tok in ('"${pkgdir}/usr/bin/sandrune-py"', "/opt/sandrune/bin/sandrunes-fast"):
            self.assertIn(tok, pkg)
        self.assertRegex(pkg, r"(?m)^pkgver=[0-9]+\.[0-9]+\.[0-9]+")
        for rb in (BREW_LOCAL_RB, BREW_TAP_RB):
            txt = rb.read_text(encoding="utf-8")
            self.assertIn('"sandrunes-fast"', txt)
            self.assertIn('#{libexec}/bin/sandrunes-fast', txt)
            self.assertRegex(txt, r'version "[0-9]+\.[0-9]+\.[0-9]+"')
        self.assertEqual(BREW_LOCAL_RB.read_text(encoding="utf-8"), BREW_TAP_RB.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
