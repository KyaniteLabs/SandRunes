#!/usr/bin/env python3
"""Shared stdlib-only validation, strict JSON, catalog, GGML, and CLI helpers for planners."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

try:
    from .sandrune_common import atomic_write_bytes, atomic_write_json, atomic_write_text
except ImportError:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from sandrune_common import atomic_write_bytes, atomic_write_json, atomic_write_text  # type: ignore[no-redef]

__all__ = [
    "GGML_TYPE_SPEC",
    "KV_BYTES_PER_ELEM",
    "MAX_JSON_DEPTH",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "check_json_nesting_depth",
    "dumps_strict_json",
    "has_control_chars",
    "is_macos_os_root_symlink",
    "load_json_spec",
    "load_planner_catalog",
    "loads_strict_json",
    "parse_cli_float",
    "parse_cli_int",
    "read_text_file",
    "reject_control_chars",
    "reject_duplicate_json_keys",
    "reject_json_constant",
    "require_bool",
    "require_finite_float",
    "require_int",
    "require_list",
    "require_mapping",
    "require_str",
    "run_planner_cli",
    "sanitize_text",
    "sha256_file",
    "tensor_nbytes",
    "validate_safe_path",
]

# GGML tensor type ID -> (block_elements, block_bytes) matching ggml/src/ggml.c.
GGML_TYPE_SPEC: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
    40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1), 44: (128, 50),
    45: (128, 34), 46: (128, 50), 47: (128, 34),
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0, "q5_0": 22.0 / 32.0, "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0, "iq4_nl": 18.0 / 32.0,
    "sph3_kv": 50.0 / 128.0, "sph2_kv": 34.0 / 128.0,
}

_CATALOG_CACHE: dict[Path, dict[str, Any]] = {}


def tensor_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    if not dims:
        return 0
    ne = 1
    for d in dims:
        if d <= 0:
            return 0
        ne *= d
    blk_el, blk_bytes = GGML_TYPE_SPEC.get(ggml_type, (1, 2))
    return ((ne + blk_el - 1) // blk_el) * blk_bytes


def has_control_chars(value: str, *, allow_newline: bool = False) -> bool:
    for ch in value:
        code = ord(ch)
        if allow_newline and ch in ("\n", "\r", "\t"):
            continue
        if code < 0x20 or code == 0x7F:
            return True
    return False


def reject_control_chars(
    value: str,
    label: str = "value",
    *,
    allow_newline: bool = False,
    error_cls: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str):
        raise error_cls(f"{label} must be a string")
    if has_control_chars(value, allow_newline=allow_newline):
        raise error_cls(f"{label} contains forbidden control characters")
    return value


def sanitize_text(value: Any, *, max_len: int = 256, fallback: str = "") -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = "".join(ch if (0x20 <= ord(ch) != 0x7F) else " " for ch in value)
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_len] if max_len > 0 else cleaned


MAX_JSON_DEPTH = 64

_MACOS_ROOT_SYMLINK_TARGETS: dict[str, str] = {
    "/var": "private/var",
    "/tmp": "private/tmp",
    "/etc": "private/etc",
}


def is_macos_os_root_symlink(path: str | os.PathLike[str]) -> bool:
    """Return True only for exact macOS OS-root compatibility symlinks."""
    if sys.platform != "darwin":
        return False
    p_str = os.fspath(path)
    expected = _MACOS_ROOT_SYMLINK_TARGETS.get(p_str)
    if expected is None:
        return False
    try:
        return os.path.islink(p_str) and os.readlink(p_str).rstrip("/") == expected
    except OSError:
        return False


def check_json_nesting_depth(
    text: str,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    error_cls: type[Exception] = ValueError,
) -> None:
    """Reject JSON text whose lexical container nesting exceeds max_depth.

    Python 3.15+ parses JSON iteratively in C and no longer raises RecursionError
    on deeply nested payloads such as '[' * 50000.
    """
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[" or ch == "{":
            depth += 1
            if depth > max_depth:
                raise error_cls(f"JSON nesting depth exceeds maximum of {max_depth}")
        elif ch == "]" or ch == "}":
            if depth > 0:
                depth -= 1


def reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


def loads_strict_json(
    raw: str | bytes,
    *,
    reject_duplicates: bool = True,
    error_cls: type[Exception] = ValueError,
) -> Any:
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        if not isinstance(text, str):
            raise ValueError("JSON input must be str or bytes")
        check_json_nesting_depth(text, error_cls=error_cls)
        kwargs: dict[str, Any] = {"parse_constant": reject_json_constant}
        if reject_duplicates:
            kwargs["object_pairs_hook"] = reject_duplicate_json_keys
        return json.loads(text, **kwargs)
    except Exception as exc:
        if isinstance(exc, error_cls):
            raise
        raise error_cls(f"invalid JSON: {exc}") from exc


def dumps_strict_json(
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    ensure_ascii: bool = True,
) -> str:
    return json.dumps(
        payload,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )


def read_text_file(
    path: str | Path,
    *,
    max_bytes: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> str:
    p = Path(path)
    if p.is_symlink():
        raise error_cls(f"refusing symlink input: {p.name}")
    try:
        st = p.stat()
    except OSError as exc:
        raise error_cls(f"cannot stat {p}: {exc}") from exc
    if max_bytes is not None and st.st_size > max_bytes:
        raise error_cls(f"file exceeds {max_bytes} bytes: {p.name}")
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise error_cls(f"cannot read {p}: {exc}") from exc


def load_json_spec(
    path: str | Path,
    *,
    max_bytes: int | None = 16 * 1024 * 1024,
    reject_duplicates: bool = True,
    require_object: bool = True,
    error_cls: type[Exception] = ValueError,
) -> Any:
    raw = read_text_file(path, max_bytes=max_bytes, error_cls=error_cls)
    data = loads_strict_json(raw, reject_duplicates=reject_duplicates, error_cls=error_cls)
    if require_object and not isinstance(data, dict):
        raise error_cls(f"expected JSON object in {Path(path).name}")
    return data


def require_str(
    value: Any,
    label: str = "value",
    *,
    allow_empty: bool = False,
    allow_newline: bool = False,
    max_len: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str):
        raise error_cls(f"{label} must be a string")
    reject_control_chars(value, label, allow_newline=allow_newline, error_cls=error_cls)
    if not allow_empty and not value.strip():
        raise error_cls(f"{label} must not be empty")
    if max_len is not None and len(value) > max_len:
        raise error_cls(f"{label} exceeds max length {max_len}")
    return value


def require_bool(
    value: Any,
    label: str = "value",
    *,
    error_cls: type[Exception] = ValueError,
) -> bool:
    if not isinstance(value, bool):
        raise error_cls(f"{label} must be a boolean")
    return value


def require_int(
    value: Any,
    label: str = "value",
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise error_cls(f"{label} must be an integer")
    if min_value is not None and value < min_value:
        raise error_cls(f"{label} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise error_cls(f"{label} must be <= {max_value}")
    return value


def require_finite_float(
    value: Any,
    label: str = "value",
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    positive: bool = False,
    error_cls: type[Exception] = ValueError,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(f"{label} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise error_cls(f"{label} must be finite")
    if positive and out <= 0.0:
        raise error_cls(f"{label} must be > 0")
    if min_value is not None and out < min_value:
        raise error_cls(f"{label} must be >= {min_value}")
    if max_value is not None and out > max_value:
        raise error_cls(f"{label} must be <= {max_value}")
    return out


def require_mapping(
    value: Any,
    label: str = "value",
    *,
    error_cls: type[Exception] = ValueError,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{label} must be a JSON object")
    return value


def require_list(
    value: Any,
    label: str = "value",
    *,
    min_len: int = 0,
    max_len: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> list[Any]:
    if not isinstance(value, list):
        raise error_cls(f"{label} must be a list")
    if len(value) < min_len:
        raise error_cls(f"{label} must have at least {min_len} items")
    if max_len is not None and len(value) > max_len:
        raise error_cls(f"{label} must have at most {max_len} items")
    return value


def parse_cli_int(raw: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    try:
        val = int(raw, 10)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if min_value is not None and val < min_value:
        raise argparse.ArgumentTypeError(f"value must be >= {min_value}: {val}")
    if max_value is not None and val > max_value:
        raise argparse.ArgumentTypeError(f"value must be <= {max_value}: {val}")
    return val


def parse_cli_float(
    raw: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    positive: bool = False,
) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from exc
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"non-finite number: {raw!r}")
    if positive and val <= 0.0:
        raise argparse.ArgumentTypeError(f"value must be > 0: {val}")
    if min_value is not None and val < min_value:
        raise argparse.ArgumentTypeError(f"value must be >= {min_value}: {val}")
    if max_value is not None and val > max_value:
        raise argparse.ArgumentTypeError(f"value must be <= {max_value}: {val}")
    return val


def validate_safe_path(
    raw: str | Path,
    label: str = "path",
    *,
    base_dir: Path | None = None,
    refuse_symlink: bool = True,
    error_cls: type[Exception] = ValueError,
) -> Path:
    text = str(raw)
    reject_control_chars(text, label, error_cls=error_cls)
    if not text.strip():
        raise error_cls(f"{label} must not be empty")
    candidate = Path(text).expanduser()
    if refuse_symlink and candidate.exists() and candidate.is_symlink():
        raise error_cls(f"{label} must not be a symlink: {candidate.name}")
    resolved = candidate.resolve(strict=False)
    if base_dir is not None:
        base_resolved = base_dir.resolve(strict=False)
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise error_cls(f"{label} escapes allowed directory") from exc
    return resolved


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_catalog_file(path: Path) -> dict[str, Any]:
    cached = _CATALOG_CACHE.get(path)
    if cached is not None:
        return cached
    data = loads_strict_json(path.read_text(encoding="utf-8"), reject_duplicates=True)
    if not isinstance(data, dict):
        raise ValueError(f"catalog file must be a JSON object: {path.name}")
    _CATALOG_CACHE[path] = data
    return data


def load_planner_catalog(name: str, *, base_dir: Path | None = None) -> Any:
    """Load a named section from planner_catalogs.json."""
    root = Path(__file__).resolve().parent if base_dir is None else base_dir
    p = root / "planner_catalogs.json"
    if not p.is_file():
        raise KeyError(f"planner catalog file not found: {p.name}")
    table = _load_catalog_file(p)
    if name in table:
        return table[name]
    raise KeyError(f"planner catalog not found: {name}")


def run_planner_cli(
    build_parser_fn: Callable[[], argparse.ArgumentParser],
    dispatch_fn: Callable[[argparse.Namespace], Any],
    *,
    error_cls: tuple[type[BaseException], ...] = (ValueError,),
    argv: Sequence[str] | None = None,
) -> int:
    parser = build_parser_fn()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        result = dispatch_fn(args)
    except error_cls as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if isinstance(result, int):
        return result
    if result is not None and getattr(args, "json", False):
        print(dumps_strict_json(result))
    elif isinstance(result, str):
        print(result)
    return 0
