"""Setuptools build script that stages SandRunes control-plane files into sdist and wheel."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent
SUBDIRS = ("evolve", "design_space", "recipes", "ui_assets", "packaging", "verifiers", "receipts", "lab")
SCRIPTS = ("sandrune", "sandrunes", "sandrune-tui", "sandrunes-tui")
IGNORE_PATTERNS = shutil.ignore_patterns("test_*", "__pycache__", "*.pyc")


def _stage_sandrunes_pkg(dst_pkg: Path) -> None:
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)

    # When building a wheel from an extracted sdist (e.g. `python -m build`),
    # `sandrunes_pkg/` is already staged alongside setup.py inside the sdist root.
    pre_staged = HERE / "sandrunes_pkg"
    if (pre_staged / "tools" / "sandrune").is_dir():
        shutil.copytree(pre_staged, dst_pkg, ignore=IGNORE_PATTERNS)
        return

    repo_root = HERE.parents[1] if len(HERE.parents) > 1 else None
    tools_src = (repo_root / "tools" / "sandrune") if repo_root is not None else None
    if tools_src is None or not tools_src.is_dir():
        raise RuntimeError(
            f"Expected pre-staged payload at {pre_staged} or repo checkout at {tools_src}"
        )

    dst_root = dst_pkg / "tools" / "sandrune"
    dst_root.mkdir(parents=True, exist_ok=True)
    (dst_pkg / "__init__.py").write_text(
        '"""Packaged SandRunes control-plane payload."""\n', encoding="utf-8"
    )
    for legal_name in ("LICENSE", "NOTICE"):
        legal_src = repo_root / legal_name
        if legal_src.is_file():
            shutil.copy2(legal_src, dst_pkg / legal_name)

    for item in sorted(tools_src.iterdir()):
        if item.is_file() and item.suffix in (".py", ".json") and not item.name.startswith("test_"):
            shutil.copy2(item, dst_root / item.name)
    for sname in SCRIPTS:
        src_script = tools_src / sname
        if src_script.is_file():
            shutil.copy2(src_script, dst_root / sname)
    for sub in SUBDIRS:
        src_sub = tools_src / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, dst_root / sub, ignore=IGNORE_PATTERNS)


class StageSandrunesSdist(sdist):
    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        super().make_release_tree(base_dir, files)
        _stage_sandrunes_pkg(Path(base_dir) / "sandrunes_pkg")


class StageSandrunesBuildPy(build_py):
    def run(self) -> None:
        super().run()
        _stage_sandrunes_pkg(Path(self.build_lib) / "sandrunes_pkg")


if __name__ == "__main__":
    setup(
        py_modules=["sandrunes_cli"],
        cmdclass={"build_py": StageSandrunesBuildPy, "sdist": StageSandrunesSdist},
    )
