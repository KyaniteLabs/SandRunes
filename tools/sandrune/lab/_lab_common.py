"""Shared pure-stdlib helpers for tools/sandrune/lab/ modules."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import ssl
import tempfile
from typing import Any
import urllib.parse


def reject_control_chars(value: str, label: str = "value", *, require_nonempty: bool = False) -> str:
    if require_nonempty and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def parse_base_url(
    base_url: str,
    *,
    label: str = "base_url",
    reject_creds: bool = False,
    pin_fn: Any = None,
) -> tuple[str, str, int, str]:
    raw = reject_control_chars(str(base_url or "").strip(), label, require_nonempty=True).rstrip("/")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme in {label}: {parsed.scheme!r}")
    if reject_creds and (parsed.username or parsed.password):
        raise ValueError(f"{label} must not contain embedded credentials")
    if not parsed.hostname:
        raise ValueError(f"{label} must include a host")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    host = pin_fn(parsed.hostname, port)["pinned_ip"] if pin_fn is not None else parsed.hostname
    return parsed.scheme, host, port, parsed.path.rstrip("/")


def open_http_conn(scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
    t = max(1.0, float(timeout_s))
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=t, context=ssl.create_default_context())
    return http.client.HTTPConnection(host, port, timeout=t)


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
    headers: dict[str, str] | None = None,
    pin_fn: Any = None,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[int, dict[str, Any]]:
    scheme, host, port, prefix = parse_base_url(base_url, reject_creds=True, pin_fn=pin_fn)
    conn = open_http_conn(scheme, host, port, timeout_s)
    req_headers = {"Accept": "application/json"}
    body_bytes = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    try:
        conn.request(method, prefix + path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read(max_bytes)
        status = int(resp.status)
    finally:
        conn.close()
    try:
        data = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
    except json.JSONDecodeError:
        data = {"raw": raw.decode("utf-8", errors="replace")[:512]}
    if not isinstance(data, dict):
        data = {"data": data}
    return status, data


def serialize_json_strict(payload: Any, *, indent: int | None = 2, trailing_nl: bool = True) -> str:
    txt = json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return txt + ("\n" if trailing_nl else "")


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__}: {value!r})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def require_finite_float(
    value: object, name: str, *, min_value: float | None = None, max_value: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__}: {value!r})")
    res = float(value)
    if not math.isfinite(res):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if min_value is not None and res < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {res})")
    if max_value is not None and res > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {res})")
    return res
