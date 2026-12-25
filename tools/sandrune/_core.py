#!/usr/bin/env python3
"""Shared pure-stdlib core primitives for SandRunes control-plane tooling.

Provides:
- mmap-backed GGUF v2/v3 header, KV, and tensor index cache keyed by (dev, ino, size, mtime_ns)
- streaming sha256_file()
- atomic 0600 O_NOFOLLOW file/JSON writer and safe JSON reader
- reject_control_chars()
- DNS-pinned loopback/tailnet HTTP helper
- compact planner CLI runner
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import mmap
import os
import pathlib
import socket
import struct
import threading
import urllib.parse
from typing import Any, Callable

GGUF_MAGIC = b"GGUF"
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_MAX_GGUF_STR = 16 * 1024 * 1024
_MAX_GGUF_ARR = 16 * 1024 * 1024

_GGUF_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_GGUF_CACHE_LOCK = threading.Lock()
_GGUF_CACHE: dict[tuple[int, int, int, int], dict[str, Any]] = {}
_GGUF_CACHE_MAX = 64


def reject_control_chars(value: str, label: str = "value") -> str:
    """Raise ValueError if value contains NUL or ASCII control characters (0x00-0x1F, 0x7F)."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127:
            raise ValueError(f"{label} contains disallowed control character (0x{code:02x})")
    return value


def sha256_file(path: str | pathlib.Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Return lowercase hex SHA-256 digest of a regular file."""
    p = pathlib.Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_private(path: str | pathlib.Path, data: bytes, mode: int = 0o600) -> pathlib.Path:
    """Write bytes atomically via O_CREAT|O_EXCL|O_NOFOLLOW temp file, fsync, and os.replace."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = -1
    try:
        try:
            fd = os.open(tmp, flags, mode)
        except FileExistsError:
            tmp.unlink()
            fd = os.open(tmp, flags, mode)
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write during atomic_write_private")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        raise
    return target


def atomic_write_json(path: str | pathlib.Path, payload: Any, mode: int = 0o600) -> pathlib.Path:
    """Serialize payload as canonical JSON and write atomically with O_NOFOLLOW."""
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    return atomic_write_private(path, raw, mode=mode)


def read_json_nofollow(path: str | pathlib.Path, max_bytes: int = 8 * 1024 * 1024) -> Any:
    """Read and parse a JSON file refusing symlinks and oversized payloads."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise ValueError(f"JSON file exceeds max_bytes ({st.st_size} > {max_bytes})")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise ValueError(f"JSON file grew past max_bytes ({max_bytes})")
            chunks.append(buf)
    finally:
        os.close(fd)
    return json.loads(b"".join(chunks).decode("utf-8"))


def _read_u64(mm: mmap.mmap, pos: int, end: int) -> tuple[int, int]:
    if pos + 8 > end:
        raise ValueError("truncated GGUF u64")
    return struct.unpack_from("<Q", mm, pos)[0], pos + 8


def _read_u32(mm: mmap.mmap, pos: int, end: int) -> tuple[int, int]:
    if pos + 4 > end:
        raise ValueError("truncated GGUF u32")
    return struct.unpack_from("<I", mm, pos)[0], pos + 4


def _read_str(mm: mmap.mmap, pos: int, end: int) -> tuple[str, int]:
    length, pos = _read_u64(mm, pos, end)
    if length > _MAX_GGUF_STR or pos + length > end:
        raise ValueError(f"invalid GGUF string length {length}")
    return bytes(mm[pos:pos + length]).decode("utf-8", errors="replace"), pos + length


def _read_kv_value(mm: mmap.mmap, pos: int, end: int, vtype: int) -> tuple[Any, int]:
    if vtype in _GGUF_SCALAR_FMT:
        fmt, size = _GGUF_SCALAR_FMT[vtype]
        if pos + size > end:
            raise ValueError(f"truncated GGUF scalar type {vtype}")
        return struct.unpack_from(fmt, mm, pos)[0], pos + size
    if vtype == 8:  # STRING
        return _read_str(mm, pos, end)
    if vtype == 9:  # ARRAY
        elem_type, pos = _read_u32(mm, pos, end)
        count, pos = _read_u64(mm, pos, end)
        if count > _MAX_GGUF_ARR:
            raise ValueError(f"GGUF array too large: {count}")
        if elem_type in _GGUF_SCALAR_FMT:
            fmt, size = _GGUF_SCALAR_FMT[elem_type]
            total = count * size
            if pos + total > end:
                raise ValueError("truncated GGUF numeric array")
            if count <= 64:
                vals = [struct.unpack_from(fmt, mm, pos + i * size)[0] for i in range(count)]
                return vals, pos + total
            return {"_array_type": elem_type, "_count": count}, pos + total
        items: list[Any] = []
        for i in range(count):
            val, pos = _read_kv_value(mm, pos, end, elem_type)
            if i < 64:
                items.append(val)
        return (items if count <= 64 else {"_array_type": elem_type, "_count": count}), pos
    raise ValueError(f"unsupported GGUF KV value type {vtype}")


def parse_gguf_index(path: str | pathlib.Path, *, use_cache: bool = True) -> dict[str, Any]:
    """Parse GGUF v2/v3 header, KV dict, and tensor index via mmap with stat-keyed caching."""
    p = pathlib.Path(path)
    st = os.stat(p)
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if use_cache:
        with _GGUF_CACHE_LOCK:
            cached = _GGUF_CACHE.get(key)
            if cached is not None:
                return cached
    if st.st_size < 24:
        raise ValueError(f"GGUF file too small: {st.st_size} bytes")

    with p.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        end = len(mm)
        if bytes(mm[0:4]) != GGUF_MAGIC:
            raise ValueError("invalid GGUF magic")
        version, pos = _read_u32(mm, 4, end)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count, pos = _read_u64(mm, pos, end)
        kv_count, pos = _read_u64(mm, pos, end)
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            k, pos = _read_str(mm, pos, end)
            vtype, pos = _read_u32(mm, pos, end)
            val, pos = _read_kv_value(mm, pos, end, vtype)
            kv[k] = val
        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name, pos = _read_str(mm, pos, end)
            n_dims, pos = _read_u32(mm, pos, end)
            dims: list[int] = []
            for _ in range(n_dims):
                d, pos = _read_u64(mm, pos, end)
                dims.append(d)
            ggml_type, pos = _read_u32(mm, pos, end)
            offset, pos = _read_u64(mm, pos, end)
            tensors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})

    index: dict[str, Any] = {
        "version": version,
        "size_bytes": st.st_size,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "kv": kv,
        "tensors": tensors,
    }
    if use_cache:
        with _GGUF_CACHE_LOCK:
            if len(_GGUF_CACHE) >= _GGUF_CACHE_MAX:
                _GGUF_CACHE.pop(next(iter(_GGUF_CACHE)))
            _GGUF_CACHE[key] = index
    return index


def _ip_allowed(ip_str: str, *, allow_loopback: bool, allow_tailnet: bool) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if allow_loopback and addr.is_loopback:
        return True
    if allow_tailnet and isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NET:
        return True
    return False


def resolve_pinned_endpoint(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_tailnet: bool = True,
) -> tuple[str, str, int, str]:
    """Validate URL and DNS-pin it to an allowed loopback/tailnet IP address."""
    reject_control_chars(url, "url")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("URL credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    pinned_ip = ""
    for info in infos:
        cand = info[4][0]
        if _ip_allowed(cand, allow_loopback=allow_loopback, allow_tailnet=allow_tailnet):
            pinned_ip = cand
            break
    if not pinned_ip:
        raise ValueError(f"refusing endpoint {host!r}: resolved IP outside loopback/tailnet policy")
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return parsed.scheme, pinned_ip, port, path


def http_request_pinned(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 10.0,
    max_bytes: int = 4 * 1024 * 1024,
    allow_loopback: bool = True,
    allow_tailnet: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    """Perform a DNS-pinned loopback/tailnet HTTP(S) request without following redirects."""
    scheme, pinned_ip, port, path = resolve_pinned_endpoint(
        url, allow_loopback=allow_loopback, allow_tailnet=allow_tailnet
    )
    req_headers = dict(headers or {})
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname and "Host" not in req_headers and "host" not in req_headers:
        req_headers["Host"] = parsed.netloc
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(pinned_ip, port, timeout=timeout_s)
    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        conn.request(method.upper(), path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"HTTP response exceeded max_bytes ({max_bytes})")
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def run_planner_cli(
    description: str,
    handler: Callable[[argparse.Namespace], dict[str, Any]],
    configure: Callable[[argparse.ArgumentParser], None] | None = None,
    argv: list[str] | None = None,
) -> int:
    """Compact JSON-capable CLI runner for pure-stdlib SandRunes planner modules."""
    ap = argparse.ArgumentParser(description=description)
    if configure is not None:
        configure(ap)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)
    result = handler(args)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for k, v in result.items():
            print(f"{k}: {v}")
    return 0 if result.get("ok", True) else 1
