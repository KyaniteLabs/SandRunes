"""Setuptools build script that stages SandRunes control-plane files into the wheel."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TOOLS_SRC = REPO_ROOT / "tools" / "sandrune"
SUBDIRS = ("evolve", "design_space", "recipes", "ui_assets", "packaging", "verifiers", "receipts", "lab")
SCRIPTS = ("sandrune", "sandrunes", "sandrune-tui", "sandrunes-tui")


class StageSandrunesBuildPy(build_py):
    def run(self) -> None:
        super().run()
        dst_root = Path(self.build_lib) / "sandrunes_pkg" / "tools" / "sandrune"
        if dst_root.exists():
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)
        (Path(self.build_lib) / "sandrunes_pkg" / "__init__.py").write_text(
            '"""Packaged SandRunes control-plane payload."""\n', encoding="utf-8"
        )
        for legal_name in ("LICENSE", "NOTICE"):
            legal_src = REPO_ROOT / legal_name
            if legal_src.is_file():
                shutil.copy2(legal_src, Path(self.build_lib) / "sandrunes_pkg" / legal_name)

        if not TOOLS_SRC.is_dir():
            raise RuntimeError(f"Expected tools/sandrune directory at {TOOLS_SRC}")

        for item in sorted(TOOLS_SRC.iterdir()):
            if item.is_file() and item.suffix in (".py", ".json") and not item.name.startswith("test_"):
                shutil.copy2(item, dst_root / item.name)
        for sname in SCRIPTS:
            src_script = TOOLS_SRC / sname
            if src_script.is_file():
                shutil.copy2(src_script, dst_root / sname)
        for sub in SUBDIRS:
            src_sub = TOOLS_SRC / sub
            if src_sub.is_dir():
                shutil.copytree(
                    src_sub,
                    dst_root / sub,
                    ignore=shutil.ignore_patterns("test_*.py", "__pycache__", "*.pyc"),
                )


setup(
    py_modules=["sandrunes_cli"],
    cmdclass={"build_py": StageSandrunesBuildPy},
)
