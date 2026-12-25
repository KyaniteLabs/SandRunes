#!/usr/bin/env python3
"""Shared stdlib-only fixtures and helpers for tools/sandrune unit tests."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import http.client
import http.server
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import unittest
import urllib.parse
from typing import Any

SANDRUNE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SANDRUNE_DIR.parents[1]
if str(SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(SANDRUNE_DIR))

_MOD_CACHE: dict[tuple[str, str], Any] = {}

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_PACK: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def load_cli_module(
    name: str,
    filename: str = "sandrune",
    *,
    cache: bool = True,
) -> Any:
    """Load an extensionless script (e.g. sandrune or sandrune-tui) as a module."""
    key = (name, filename)
    if cache and key in _MOD_CACHE:
        return _MOD_CACHE[key]
    target = SANDRUNE_DIR / filename
    loader = importlib.machinery.SourceFileLoader(name, str(target))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    if cache:
        _MOD_CACHE[key] = mod
    return mod


def run_cli(
    args: Sequence[str],
    *,
    script: str = "sandrune",
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
    timeout: float = 30.0,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env is not None:
        merged_env.update(env)
    return subprocess.run(
        [sys.executable, str(SANDRUNE_DIR / script), *args],
        cwd=str(cwd) if cwd is not None else str(REPO_ROOT),
        env=merged_env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def pack_gguf_value(value_type: int, value: Any) -> bytes:
    if value_type == GGUF_TYPE_STRING:
        return pack_gguf_str(str(value))
    if value_type == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out = bytearray(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            out += pack_gguf_value(elem_type, item)
        return bytes(out)
    fmt = _GGUF_SCALAR_PACK[value_type]
    return struct.pack(fmt, value)


def _infer_gguf_kv(val: Any) -> tuple[int, Any]:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int):
        return val
    if isinstance(val, bool):
        return GGUF_TYPE_BOOL, val
    if isinstance(val, int):
        return (GGUF_TYPE_UINT32, val) if val >= 0 else (GGUF_TYPE_INT32, val)
    if isinstance(val, float):
        return GGUF_TYPE_FLOAT32, val
    if isinstance(val, str):
        return GGUF_TYPE_STRING, val
    if isinstance(val, list):
        if not val:
            return GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [])
        elem_type, _ = _infer_gguf_kv(val[0])
        return GGUF_TYPE_ARRAY, (elem_type, val)
    raise TypeError(f"unsupported GGUF metadata value: {val!r}")


def write_synthetic_gguf(
    path: Path | str,
    *,
    metadata: Mapping[str, Any] | None = None,
    tensors: Sequence[tuple[str, Sequence[int], int, int | bytes]] | None = None,
    version: int = 3,
    alignment: int = 32,
) -> Path:
    """Write a minimal valid GGUF v2/v3 file with optional KV metadata and tensors."""
    meta = dict(metadata or {})
    tensor_list = list(tensors or [])
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", version, len(tensor_list), len(meta)))
    for key, raw_val in meta.items():
        vtype, val = _infer_gguf_kv(raw_val)
        buf += pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        buf += pack_gguf_value(vtype, val)
    data_chunks = bytearray()
    for tname, dims, ggml_type, payload in tensor_list:
        buf += pack_gguf_str(tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        offset = len(data_chunks)
        buf += struct.pack("<IQ", int(ggml_type), offset)
        if isinstance(payload, (bytes, bytearray)):
            chunk = bytes(payload)
        else:
            chunk = b"\x00" * int(payload)
        data_chunks += chunk
        rem = len(data_chunks) % alignment
        if rem:
            data_chunks += b"\x00" * (alignment - rem)
    rem = len(buf) % alignment
    if rem:
        buf += b"\x00" * (alignment - rem)
    buf += data_chunks
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(buf))
    return out


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def http_json(
    url_or_port: str | int,
    path: str = "/",
    *,
    method: str = "GET",
    body: Any = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, Any, dict[str, str]]:
    if isinstance(url_or_port, int):
        host, port, target = "127.0.0.1", url_or_port, path
    else:
        parsed = urllib.parse.urlparse(url_or_port)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        target = f"{base_path}{path}" if path.startswith("/") else (base_path or "/")
        if parsed.query and "?" not in target:
            target = f"{target}?{parsed.query}"
    req_headers = dict(headers or {})
    payload = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        else:
            payload = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, target, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed_body = json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, UnicodeDecodeError):
            parsed_body = raw.decode("utf-8", errors="replace")
        return resp.status, parsed_body, hdrs
    finally:
        conn.close()


class EphemeralHTTPTestServer:
    """Context manager wrapping ThreadingHTTPServer on an ephemeral port."""

    def __init__(
        self,
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        host: str = "127.0.0.1",
    ) -> None:
        self.handler_cls = handler_cls
        self.host = host
        self.server: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> "EphemeralHTTPTestServer":
        self.server = http.server.ThreadingHTTPServer((self.host, 0), self.handler_cls)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=3.0)


def flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def run_table_subtests(
    testcase: unittest.TestCase,
    cases: Iterable[Any],
    check_fn: Callable[[Any], None],
    *,
    label_fn: Callable[[Any], str] | None = None,
) -> None:
    for idx, case in enumerate(cases):
        label = label_fn(case) if label_fn is not None else f"case_{idx}"
        with testcase.subTest(case=label):
            check_fn(case)


class FakeCursesWin:
    """Bounds-checking mock curses window for sandrune-tui tests."""

    def __init__(self, h: int, w: int, keys: list[int] | None = None) -> None:
        self.h = h
        self.w = w
        self.keys = list(keys or [])
        self.oob = 0
        self.br = 0
        self.writes: list[tuple[int, int, str]] = []

    def getmaxyx(self) -> tuple[int, int]:
        return self.h, self.w

    def erase(self) -> None:
        self.writes.clear()

    def refresh(self) -> None:
        return

    def keypad(self, flag: bool) -> None:
        return

    def timeout(self, ms: int) -> None:
        return

    def getch(self) -> int:
        return self.keys.pop(0) if self.keys else ord("q")

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        if y < 0 or y >= self.h or x < 0 or x >= self.w or (x + len(text)) > self.w:
            self.oob += 1
            raise RuntimeError("oob")
        if y == self.h - 1 and (x + len(text)) >= self.w:
            self.br += 1
        self.writes.append((y, x, text))

    def addnstr(self, y: int, x: int, text: str, n: int, attr: int = 0) -> None:
        self.addstr(y, x, text[:n], attr)

    def clear(self) -> None:
        self.writes.clear()

    def noutrefresh(self) -> None:
        return

    def bkgd(self, *_: Any) -> None:
        return

    def move(self, y: int, x: int) -> None:
        return

    def attron(self, *_: Any) -> None:
        return

    def attroff(self, *_: Any) -> None:
        return
