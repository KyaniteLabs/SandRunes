"""Shared stdlib-only helpers for SandRunes Python control-plane tools."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, MutableMapping


def get_sandrunes_env(
    suffix: str,
    default: str = "",
    environ: Mapping[str, str] | None = None,
) -> str:
    """Read SANDRUNES_<suffix> with backwards-compatible fallback to SANDRUNE_<suffix>."""
    env = os.environ if environ is None else environ
    key = suffix.lstrip("_")
    plural = env.get(f"SANDRUNES_{key}")
    if plural is not None and plural != "":
        return plural
    singular = env.get(f"SANDRUNE_{key}")
    if singular is not None and singular != "":
        return singular
    return default


def normalize_sandrunes_env(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Mirror SANDRUNES_<KEY> vars to SANDRUNE_<KEY> for native binaries without overwriting explicit SANDRUNE_<KEY>."""
    for key, value in list(env.items()):
        if key.startswith("SANDRUNES_") and len(key) > len("SANDRUNES_"):
            legacy_key = "SANDRUNE_" + key[len("SANDRUNES_"):]
            if not env.get(legacy_key):
                env[legacy_key] = value
    return env


def atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    refuse_symlink: bool = True,
    fsync_dir: bool = True,
) -> None:
    """Write bytes atomically via mkstemp + fchmod + fsync + os.replace."""
    if refuse_symlink and path.is_symlink():
        raise ValueError(f"refusing to write through symlink: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, mode)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        os.chmod(path, mode)
    except OSError:
        pass
    if fsync_dir and os.name == "posix":
        dir_fd = -1
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            if dir_fd >= 0:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o600,
    refuse_symlink: bool = True,
    fsync_dir: bool = True,
) -> None:
    """Write text atomically using atomic_write_bytes."""
    atomic_write_bytes(
        path,
        text.encode(encoding),
        mode=mode,
        refuse_symlink=refuse_symlink,
        fsync_dir=fsync_dir,
    )


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    mode: int = 0o600,
    ensure_ascii: bool = True,
    sort_keys: bool = True,
    indent: int | None = 2,
    trailing_newline: bool = True,
    refuse_symlink: bool = True,
    fsync_dir: bool = True,
) -> None:
    """Serialize JSON and persist atomically via atomic_write_text."""
    text = json.dumps(payload, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    if trailing_newline:
        text += "\n"
    atomic_write_text(
        path,
        text,
        encoding="utf-8",
        mode=mode,
        refuse_symlink=refuse_symlink,
        fsync_dir=fsync_dir,
    )
