"""Console entry points for the packaged SandRunes CLI, TUI, and bootstrapper."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def _payload_tools_dir() -> Path:
    import sandrunes_pkg

    return Path(sandrunes_pkg.__file__).resolve().parent / "tools" / "sandrune"


def _ensure_import_paths(tools_dir: Path) -> None:
    for p in (str(tools_dir), str(tools_dir.parents[1])):
        if p not in sys.path:
            sys.path.insert(0, p)


def _wire_cached_bin_dir(tools_dir: Path) -> None:
    if os.environ.get("SANDRUNES_BIN_DIR") or os.environ.get("SANDRUNE_BIN_DIR"):
        return
    _ensure_import_paths(tools_dir)
    import runtime_bootstrap

    found = runtime_bootstrap.cached_bin_dir()
    if found is not None:
        os.environ["SANDRUNES_BIN_DIR"] = str(found)
        os.environ["SANDRUNE_BIN_DIR"] = str(found)


def main_cli() -> None:
    tools_dir = _payload_tools_dir()
    _wire_cached_bin_dir(tools_dir)
    script = tools_dir / "sandrune"
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


def main_tui() -> None:
    tools_dir = _payload_tools_dir()
    _wire_cached_bin_dir(tools_dir)
    script = tools_dir / "sandrune-tui"
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


def main_bootstrap() -> int:
    tools_dir = _payload_tools_dir()
    _ensure_import_paths(tools_dir)
    import runtime_bootstrap

    return runtime_bootstrap.main(sys.argv[1:])
