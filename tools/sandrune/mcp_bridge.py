#!/usr/bin/env python3
"""Host-mediated zero-dependency MCP-via-Code-Mode bridge (stdio + DNS-pinned HTTP/SSE)."""

from __future__ import annotations

import atexit
from collections import OrderedDict
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import re
import selectors
import signal
import socket
import ssl
import stat
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    import mesh as _mesh  # noqa: E402
except Exception as _mesh_exc:  # noqa: silent-swallow
    print(f"sandrune mcp_bridge: mesh module unavailable ({type(_mesh_exc).__name__})", file=sys.stderr)
    _mesh = None

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_MAX_SERVERS, MCP_MAX_TOOLS_RETURN = 32, 64
MCP_MAX_STDIO_SESSIONS = 16
MCP_MAX_WIRE_BYTES, MCP_MAX_RESULT_BYTES, MCP_MAX_ARGS_BYTES = 1024 * 1024, 32768, 65536
MCP_DEFAULT_TIMEOUT_S, MCP_MAX_TIMEOUT_S = 10.0, 60.0

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SECRET_ENV_KEY_RE = re.compile(r"(?i)(?:token|key|secret|pass|auth|cred|bearer|cookie)")
_SECRET_JSON_KEY_RE = re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|token|authorization|secret|password|x-api-key)")
_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_LINK_LOCAL_V6 = ipaddress.ip_network("fe80::/10")
_SAFE_BASE_ENV_KEYS = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")


def _reject_ctrl(val: str, label: str) -> str:
    return _pb.reject_control_chars(val, label)


def _sanitize_text(val: Any, max_len: int = 256) -> str:
    if val is None:
        return ""
    s = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", str(val))
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+", " ", s).strip()[:max_len]


def _redact_secrets(text: str, secrets_list: list[str]) -> str:
    out = text
    for pat, repl in (
        (r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]"),
        (r"(?i)\bbasic\s+[A-Za-z0-9+/=_-]+", "Basic [REDACTED]"),
        (r"(?i)(x-api-key\s*[:=]\s*)([^\s,;\"'&]+)", r"\1[REDACTED]"),
        (r"(?i)([?&](?:token|api[_-]?key|access[_-]?token|auth|secret)=)([^&#\s\"']+)", r"\1[REDACTED]"),
        (r'(?i)("(?:api[_-]?key|access[_-]?token|token|authorization|secret|password)"\s*:\s*")([^"\\]*(?:\\.[^"\\]*)*)(")', r"\1[REDACTED]\3"),
    ):
        out = re.sub(pat, repl, out)
    # Longest-first exact replacement; short secrets (1..3 chars) require word boundaries.
    for sec in sorted({s for s in secrets_list if isinstance(s, str) and s}, key=len, reverse=True):
        out = out.replace(sec, "[REDACTED]") if len(sec) >= 4 else re.sub(rf"(?<!\w){re.escape(sec)}(?!\w)", "[REDACTED]", out)
    return out


def _collect_server_secrets(entry: dict[str, Any], *, secret_env_only: bool = False) -> list[str]:
    out: list[str] = []
    if isinstance(entry.get("token"), str) and entry["token"]:
        out.append(entry["token"])
    if isinstance(entry.get("headers"), dict):
        out.extend(v for v in entry["headers"].values() if isinstance(v, str) and v)
    if isinstance(entry.get("env"), dict):
        out.extend(v for k, v in entry["env"].items() if isinstance(v, str) and v and (not secret_env_only or _SECRET_ENV_KEY_RE.search(str(k))))
    return out


def _scrub_json_secrets(value: Any, secrets_list: list[str], depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("MCP payload nested too deeply")
    if isinstance(value, str):
        return _redact_secrets(value, secrets_list)
    if isinstance(value, list):
        return [_scrub_json_secrets(v, secrets_list, depth + 1) for v in value]
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if isinstance(v, str) and _SECRET_JSON_KEY_RE.fullmatch(str(k)) else _scrub_json_secrets(v, secrets_list, depth + 1))
            for k, v in value.items()
        }
    return value


def _safe_error_text(exc: Any, secrets_list: list[str], max_len: int = 300) -> str:
    return _sanitize_text(_redact_secrets(str(exc), secrets_list), max_len)


def _clean_json(value: Any, depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("MCP payload nested too deeply")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_clean_json(v, depth + 1) for v in value[:256]]
    if isinstance(value, dict):
        return {str(k)[:128]: _clean_json(v, depth + 1) for k, v in list(value.items())[:256]}
    return str(value)


def _bound_json_payload(obj: Any, max_bytes: int = MCP_MAX_RESULT_BYTES) -> Any:
    cleaned = _clean_json(obj)
    encoded = json.dumps(cleaned, allow_nan=False, ensure_ascii=True)
    if len(encoded) <= max_bytes:
        return cleaned
    return {"truncated": True, "preview": encoded[: max(256, max_bytes - 128)], "original_bytes": len(encoded)}


def validate_server_name(name: Any) -> str:
    if not isinstance(name, str) or not _SERVER_NAME_RE.fullmatch(name):
        raise ValueError("invalid MCP server name (expected ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$)")
    return name


def validate_tool_name(name: Any) -> str:
    if not isinstance(name, str) or not _TOOL_NAME_RE.fullmatch(name):
        raise ValueError("invalid MCP tool name")
    return name


def mcp_config_path() -> Path:
    env_p = os.environ.get("SANDRUNE_MCP_CONFIG", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return (Path(xdg).expanduser() if xdg else (Path.home() / ".config")) / "sandrune" / "mcp_servers.json"


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    _pb.atomic_write_json(path, payload, mode=0o600, ensure_ascii=True, refuse_symlink=True)


def _read_regular_file_nofollow(path: Path, max_bytes: int = 256 * 1024) -> bytes:
    if path.is_symlink():
        raise ValueError(f"refusing symlinked MCP config: {path.name}")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"MCP config is not a regular file: {path.name}")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("MCP config exceeds maximum size cap")
        return b"".join(chunks)
    finally:
        os.close(fd)


def _normalize_ip(addr: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip_obj = ipaddress.ip_address(addr)
    return ip_obj.ipv4_mapped if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None else ip_obj


def _resolve_mcp_http_url(raw_url: str, *, allow_public: bool = False, expected_pinned_ip: str | None = None) -> dict[str, Any]:
    """Validate and single-lookup DNS-pin an MCP HTTP(S) URL (zero redirects/proxies/SSRF)."""
    parsed = urllib.parse.urlsplit(_reject_ctrl(raw_url.strip(), "url"))
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported MCP URL scheme {scheme!r} (expected http or https)")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ValueError("MCP URL must not contain credentials or fragment")
    if not parsed.hostname:
        raise ValueError("MCP URL missing hostname")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise ValueError(f"MCP URL port out of range: {port}")
    path = (parsed.path or "/mcp") + (f"?{parsed.query}" if parsed.query else "")
    host = parsed.hostname.strip().lower().rstrip(".")
    if not host:
        raise ValueError("MCP URL missing hostname")
    if "%" in host:
        raise ValueError("IPv6 zone IDs are not permitted in MCP URL")
    if not allow_public:
        if _mesh is None:
            raise RuntimeError("SandRunes mesh validator unavailable")
        return {**_mesh.resolve_and_pin_mesh_host(host, port, scheme=scheme, expected_pinned_ip=expected_pinned_ip), "path": path}
    if scheme != "https":
        raise ValueError("public MCP servers require https://")
    try:
        ips = [_normalize_ip(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            raise ValueError(f"failed to resolve MCP host {host!r}") from None
        ips = []
        for info in infos:
            if info[4] and isinstance(info[4][0], str):
                ip_obj = _normalize_ip(info[4][0].split("%", 1)[0])
                if ip_obj not in ips:
                    ips.append(ip_obj)
    if not ips:
        raise ValueError(f"failed to resolve MCP host {host!r}")
    for ip_obj in ips:
        if not ip_obj.is_global or any((ip_obj.is_unspecified, ip_obj.is_multicast, ip_obj.is_private, ip_obj.is_loopback, ip_obj.is_link_local, ip_obj.is_reserved)):
            raise ValueError(f"public MCP host resolved to non-global IP {ip_obj}")
        if (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _LINK_LOCAL_V4) or (isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj in _LINK_LOCAL_V6):
            raise ValueError(f"MCP host resolved to link-local/metadata IP {ip_obj}")
    ip_strs = [str(x) for x in ips]
    if expected_pinned_ip:
        if expected_pinned_ip not in ip_strs:
            raise ValueError(f"MCP server pinned IP changed (expected {expected_pinned_ip}, got {ip_strs})")
        pinned_ip = expected_pinned_ip
    else:
        pinned_ip = next((str(x) for x in ips if isinstance(x, ipaddress.IPv4Address)), ip_strs[0])
    host_part = f"[{host}]" if ":" in host else host
    return {
        "host": host, "port": port, "scheme": scheme, "pinned_ip": pinned_ip,
        "host_header": host_part if port == 443 else f"{host_part}:{port}", "path": path,
    }


def _open_pinned_mcp_http(pinned: dict[str, Any], timeout_s: float) -> http.client.HTTPConnection:
    if pinned["scheme"] != "https":
        return http.client.HTTPConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
    if pinned["pinned_ip"] == pinned["host"]:
        return http.client.HTTPSConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
    if _mesh is not None:
        return _mesh._PinnedHTTPSConnection(pinned["pinned_ip"], int(pinned["port"]), server_hostname=pinned["host"], timeout=timeout_s)  # noqa: SLF001

    class _LocalPinnedHTTPS(http.client.HTTPSConnection):
        def connect(self_inner) -> None:
            raw = socket.create_connection((pinned["pinned_ip"], self_inner.port), self_inner.timeout)
            try:
                self_inner.sock = self_inner._context.wrap_socket(raw, server_hostname=pinned["host"])
            except Exception:  # noqa: silent-swallow
                raw.close()
                raise

    return _LocalPinnedHTTPS(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s, context=ssl.create_default_context())


def _validate_server_entry(name: str, item: dict[str, Any]) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    if not isinstance(item, dict):
        raise ValueError(f"MCP server {clean_name!r} entry must be an object")
    transport = str(item.get("transport") or "").strip().lower()
    if transport not in ("stdio", "http"):
        raise ValueError(f"MCP server {clean_name!r} transport must be 'stdio' or 'http'")
    base = {"name": clean_name, "transport": transport, "enabled": bool(item.get("enabled", True)), "read_only": bool(item.get("read_only", False)), "description": _sanitize_text(item.get("description") or "", 160)}
    if transport == "stdio":
        cmd = item.get("command")
        if not isinstance(cmd, list) or not cmd or len(cmd) > 64:
            raise ValueError(f"MCP stdio server {clean_name!r} requires non-empty command list")
        clean_cmd = [_reject_ctrl(str(c), "command") for c in cmd]
        if not clean_cmd[0].strip():
            raise ValueError(f"MCP stdio server {clean_name!r} command executable cannot be empty")
        raw_env = item.get("env") or {}
        if not isinstance(raw_env, dict) or len(raw_env) > 32:
            raise ValueError(f"MCP stdio server {clean_name!r} env must be a dict (<=32 entries)")
        clean_env: dict[str, str] = {}
        for k, v in raw_env.items():
            ks = str(k)
            if not _ENV_KEY_RE.fullmatch(ks):
                raise ValueError(f"invalid env key {ks!r} for MCP server {clean_name!r}")
            clean_env[ks] = _reject_ctrl(str(v), f"env.{ks}")
        return {**base, "command": clean_cmd, "env": clean_env}

    raw_url = str(item.get("url") or "").strip()
    if not raw_url:
        raise ValueError(f"MCP http server {clean_name!r} requires url")
    allow_public = bool(item.get("allow_public", False))
    parsed = urllib.parse.urlsplit(_reject_ctrl(raw_url, "url"))
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"MCP http server {clean_name!r} invalid scheme")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ValueError(f"MCP http server {clean_name!r} URL must not contain credentials or fragment")
    if allow_public and scheme != "https":
        raise ValueError(f"MCP http server {clean_name!r} allow_public requires https")
    tok = item.get("token")
    pin = item.get("pinned_ip")
    clean_pin = None
    if isinstance(pin, str) and pin.strip():
        ipaddress.ip_address(pin.strip())
        clean_pin = pin.strip()
    return {
        **base, "url": raw_url, "scheme": scheme,
        "token": _reject_ctrl(tok.strip(), "token") if isinstance(tok, str) and tok.strip() else None,
        "pinned_ip": clean_pin, "allow_public": allow_public,
    }


def _persist_servers(cfg: Path, servers: dict[str, dict[str, Any]]) -> None:
    serial = {k: {sk: sv for sk, sv in v.items() if sk != "name" and sv is not None} for k, v in servers.items()}
    _atomic_write_json_0600(cfg, {"version": 1, "servers": serial})


def load_mcp_servers(path: Path | None = None, *, config_path: Path | None = None, strict: bool = False) -> dict[str, dict[str, Any]]:
    cfg = path or config_path or mcp_config_path()
    if not cfg.exists() and not cfg.is_symlink():
        return {}
    try:
        raw = json.loads(_read_regular_file_nofollow(cfg).decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        if strict:
            raise ValueError(f"refusing to overwrite unreadable or corrupt MCP config ({type(exc).__name__})") from None
        return {}
    servers_obj = raw.get("servers") if isinstance(raw, dict) else None
    if not isinstance(servers_obj, dict):
        if strict:
            raise ValueError("refusing to overwrite corrupt MCP config (missing 'servers' object)")
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, item in list(servers_obj.items())[:MCP_MAX_SERVERS]:
        try:
            entry = _validate_server_entry(name, item)
        except ValueError:
            continue
        out[entry["name"]] = entry
    return out


def save_mcp_server(
    name: str, *, transport: str, command: str | list[str] | None = None, args: list[str] | None = None,
    env: dict[str, str] | None = None, url: str | None = None, token: str | None = None,
    allow_public: bool = False, enabled: bool = True, read_only: bool = False, description: str = "",
    path: Path | None = None, config_path: Path | None = None,
) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    raw_entry: dict[str, Any] = {"transport": transport, "enabled": bool(enabled), "read_only": bool(read_only), "description": description}
    if transport == "stdio":
        raw_entry["command"] = ([command] if isinstance(command, str) else list(command or [])) + list(args or [])
        raw_entry["env"] = dict(env or {})
    elif transport == "http":
        raw_entry["url"] = str(url or "").strip()
        raw_entry["allow_public"] = bool(allow_public)
        if token is not None and str(token).strip():
            raw_entry["token"] = str(token).strip()
        try:
            raw_entry["pinned_ip"] = _resolve_mcp_http_url(raw_entry["url"], allow_public=bool(allow_public))["pinned_ip"]
        except ValueError as exc:
            if "failed to resolve" not in str(exc).lower():
                raise
            parsed = urllib.parse.urlsplit(raw_entry["url"])
            if not allow_public and _mesh is not None and parsed.hostname:
                _mesh.classify_mesh_host(parsed.hostname)
            elif not parsed.hostname:
                raise
            if raw_entry.get("token") and (parsed.scheme or "").lower() == "http":
                raise ValueError("refusing to save bearer token for unpinned plaintext http:// MCP server; use https:// or a resolvable host") from None
    entry = _validate_server_entry(clean_name, raw_entry)
    cfg = path or config_path or mcp_config_path()
    servers = load_mcp_servers(cfg, strict=True)
    if clean_name not in servers and len(servers) >= MCP_MAX_SERVERS:
        raise ValueError(f"MCP server limit ({MCP_MAX_SERVERS}) reached")
    servers[clean_name] = entry
    _persist_servers(cfg, servers)
    return _public_server_summary(entry)


def remove_mcp_server(name: str, path: Path | None = None, *, config_path: Path | None = None) -> bool:
    clean_name = validate_server_name(name)
    cfg = path or config_path or mcp_config_path()
    servers = load_mcp_servers(cfg, strict=True)
    if clean_name not in servers:
        return False
    del servers[clean_name]
    _persist_servers(cfg, servers)
    return True


def _public_server_summary(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {k: entry.get(k, d) for k, d in (("name", ""), ("transport", ""), ("enabled", True), ("read_only", False), ("description", ""))}
    if entry["transport"] == "stdio":
        out["command"] = entry["command"][0]
        out["env_keys"] = sorted(entry.get("env", {}).keys())
    else:
        parsed = urllib.parse.urlsplit(entry["url"])
        out["url"] = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        if parsed.query:
            out["has_query"] = True
        out["has_token"] = bool(entry.get("token"))
        out["allow_public"] = bool(entry.get("allow_public", False))
        if entry.get("pinned_ip"):
            out["pinned_ip"] = entry["pinned_ip"]
    return out


def list_mcp_servers_public(path: Path | None = None, *, config_path: Path | None = None, enabled_only: bool = True) -> list[dict[str, Any]]:
    servers = load_mcp_servers(path or config_path)
    return sorted((_public_server_summary(v) for v in servers.values() if not enabled_only or v.get("enabled", True)), key=lambda x: x["name"])


def _read_stdio_jsonrpc_message(stream: Any, max_bytes: int = MCP_MAX_WIRE_BYTES) -> dict[str, Any]:
    while True:
        line = stream.readline(max_bytes + 1)
        if not line:
            raise RuntimeError("MCP stdio server closed stdout unexpectedly")
        if len(line) > max_bytes:
            raise ValueError("MCP stdio frame exceeded safety byte cap")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            obj = json.loads(stripped.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                return obj
            raise ValueError("MCP stdio response must be a JSON object")
        if stripped.lower().startswith(b"content-length:"):
            try:
                clen = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                raise ValueError("invalid MCP Content-Length header") from exc
            if clen <= 0 or clen > max_bytes:
                raise ValueError("MCP Content-Length out of bounds")
            while (hdr := stream.readline(4096)) and hdr not in (b"\r\n", b"\n"):
                pass
            body = stream.read(clen)
            if len(body) != clen:
                raise RuntimeError("truncated MCP stdio Content-Length body")
            obj = json.loads(body.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                return obj
            raise ValueError("MCP stdio body must be a JSON object")


def _init_params() -> dict[str, Any]:
    return {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "sandrunes", "version": "0.10.3"}}


def _extract_rpc_result(msg: dict[str, Any]) -> Any:
    if "error" in msg:
        err = msg["error"]
        raise RuntimeError(f"MCP error: {err.get('message', str(err)) if isinstance(err, dict) else err}")
    return msg.get("result")


_StdioPoolKey = tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]


class _DeadSessionError(RuntimeError):
    """Raised when a pooled stdio MCP session died before or during an exchange."""


class _StdioSession:
    def __init__(self, key: _StdioPoolKey, entry: dict[str, Any], child_env: dict[str, str], pool: _StdioSessionPool) -> None:
        self._key = key
        self._name = str(entry["name"])
        self._pool = pool
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._cleaned_up = False
        self._initialized = False
        self._next_id = 2
        self._queue: queue.Queue[tuple[dict[str, Any] | None, BaseException | None]] = queue.Queue(maxsize=1024)
        self._proc = subprocess.Popen(
            entry["command"],
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    def _reader_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._queue.put((None, RuntimeError("MCP stdio pipes unavailable")))
            return
        while not self._closed:
            try:
                msg = _read_stdio_jsonrpc_message(stdout)
            except Exception as exc:  # noqa: silent-swallow
                self._queue.put((None, exc))
                return
            if isinstance(msg, dict) and "id" not in msg and "method" in msg:
                continue
            try:
                self._queue.put_nowait((msg, None))
            except queue.Full:
                self._closed = True
                return

    def is_alive(self) -> bool:
        return not self._closed and self._proc.poll() is None

    def is_busy(self) -> bool:
        return self._lock.locked()

    def close(self) -> None:
        with self._close_lock:
            if self._cleaned_up:
                return
            self._closed = True
            self._cleaned_up = True
        proc = self._proc
        if proc.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.wait(timeout=0.15)
            except subprocess.TimeoutExpired:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        if threading.current_thread() is not self._reader:
            self._reader.join(timeout=0.5)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                if pipe is proc.stdout and self._reader.is_alive():
                    continue
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

    def _fail_and_close(self, exc: Any, secrets_list: list[str], *, as_timeout: bool = False, as_dead: bool = False) -> None:
        self.close()
        self._pool.evict(self._key, self)
        safe = _safe_error_text(exc, secrets_list, 300)
        if as_dead:
            raise _DeadSessionError(safe) from None
        if as_timeout:
            raise TimeoutError(safe) from None
        raise RuntimeError(safe) from None

    def _write_json_locked(self, payload: dict[str, Any], deadline: float, secrets_list: list[str]) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            raise _DeadSessionError("MCP stdio pipes unavailable")
        data = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            fd = stdin.fileno()
        except (AttributeError, OSError, ValueError):
            self._fail_and_close("MCP stdio pipes unavailable", secrets_list, as_dead=True)
        sent = 0
        view = memoryview(data)
        use_nonblocking = hasattr(os, "set_blocking") and os.name == "posix"
        if use_nonblocking:
            try:
                os.set_blocking(fd, False)
            except OSError:
                use_nonblocking = False
        if not use_nonblocking:
            try:
                stdin.write(data)
                stdin.flush()
                return
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._fail_and_close(f"MCP request outcome unknown: {exc}", secrets_list)
        sel = selectors.DefaultSelector()
        try:
            sel.register(fd, selectors.EVENT_WRITE)
            while sent < len(view):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if sent == 0:
                        self._fail_and_close(
                            f"MCP stdio server {self._name!r} timed out before dispatch",
                            secrets_list,
                            as_timeout=True,
                        )
                    self._fail_and_close(
                        f"MCP request outcome unknown: MCP stdio server {self._name!r} write timed out",
                        secrets_list,
                        as_timeout=True,
                    )
                events = sel.select(timeout=rem)
                if not events:
                    continue
                try:
                    n = os.write(fd, view[sent:])
                except BlockingIOError:
                    continue
                except (BrokenPipeError, OSError) as exc:
                    if sent == 0:
                        self._fail_and_close(exc, secrets_list, as_dead=True)
                    self._fail_and_close(f"MCP request outcome unknown: {exc}", secrets_list)
                if n <= 0:
                    if sent == 0:
                        self._fail_and_close("MCP stdio pipe closed before dispatch", secrets_list, as_dead=True)
                    self._fail_and_close("MCP request outcome unknown: MCP stdio pipe closed mid-write", secrets_list)
                sent += n
        finally:
            try:
                sel.close()
            except OSError:
                pass

    def _recv_for_id_locked(self, expected_id: int, deadline: float, secrets_list: list[str], *, dispatched: bool) -> dict[str, Any]:
        prefix = "MCP request outcome unknown: " if dispatched else ""
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._fail_and_close(f"{prefix}MCP stdio server {self._name!r} timed out", secrets_list, as_timeout=True)
            try:
                msg, exc = self._queue.get(timeout=rem)
            except queue.Empty:
                self._fail_and_close(f"{prefix}MCP stdio server {self._name!r} timed out", secrets_list, as_timeout=True)
            if exc is not None:
                self._fail_and_close(f"{prefix}{exc}", secrets_list)
            if isinstance(msg, dict):
                mid = msg.get("id")
                if type(mid) is int and mid == expected_id:
                    return msg

    def _initialize_locked(self, deadline: float, secrets_list: list[str]) -> None:
        self._write_json_locked({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": _init_params()}, deadline, secrets_list)
        init_msg = self._recv_for_id_locked(1, deadline, secrets_list, dispatched=False)
        if "error" in init_msg:
            self._fail_and_close(f"MCP initialize failed: {init_msg['error']}", secrets_list)
        self._write_json_locked({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, deadline, secrets_list)
        self._initialized = True

    def _drain_stale_locked(self, secrets_list: list[str]) -> None:
        while True:
            try:
                _msg, exc = self._queue.get_nowait()
            except queue.Empty:
                return
            if exc is not None:
                self._fail_and_close(exc, secrets_list, as_dead=True)

    def call(self, method: str, params: dict[str, Any], deadline: float, secrets_list: list[str]) -> Any:
        rem = deadline - time.monotonic()
        if rem <= 0 or not self._lock.acquire(timeout=rem):
            raise TimeoutError(_safe_error_text(f"MCP stdio server {self._name!r} timed out", secrets_list, 300))
        try:
            if self._closed or self._proc.poll() is not None:
                raise _DeadSessionError("MCP stdio session closed before dispatch")
            if not self._initialized:
                self._initialize_locked(deadline, secrets_list)
            else:
                self._drain_stale_locked(secrets_list)
            req_id = self._next_id
            self._next_id += 1
            self._write_json_locked({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, deadline, secrets_list)
            msg = self._recv_for_id_locked(req_id, deadline, secrets_list, dispatched=True)
            try:
                return _extract_rpc_result(msg)
            except Exception as exc:  # noqa: silent-swallow
                raise RuntimeError(_safe_error_text(exc, secrets_list, 300)) from None
        finally:
            self._lock.release()


class _StdioSessionPool:
    def __init__(self, max_sessions: int = MCP_MAX_STDIO_SESSIONS) -> None:
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[_StdioPoolKey, _StdioSession] = OrderedDict()

    def acquire(self, key: _StdioPoolKey, entry: dict[str, Any], child_env: dict[str, str]) -> tuple[_StdioSession, bool]:
        stale: list[_StdioSession] = []
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                if existing.is_alive():
                    self._sessions.move_to_end(key)
                    return existing, True
                del self._sessions[key]
                stale.append(existing)
        for sess in stale:
            sess.close()

        candidate = _StdioSession(key, entry, child_env, self)
        evicted: list[_StdioSession] = []
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None and existing.is_alive():
                self._sessions.move_to_end(key)
                evicted.append(candidate)
                chosen, reused = existing, True
            else:
                if existing is not None:
                    del self._sessions[key]
                    evicted.append(existing)
                while len(self._sessions) >= self._max_sessions:
                    evict_key = next((k for k, s in self._sessions.items() if not s.is_busy()), next(iter(self._sessions)))
                    evicted.append(self._sessions.pop(evict_key))
                self._sessions[key] = candidate
                chosen, reused = candidate, False
        for sess in evicted:
            sess.close()
        return chosen, reused

    def evict(self, key: _StdioPoolKey, session: _StdioSession) -> None:
        with self._lock:
            if self._sessions.get(key) is session:
                del self._sessions[key]

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.close()


_STDIO_POOL = _StdioSessionPool()


def close_stdio_sessions() -> None:
    _STDIO_POOL.close_all()


atexit.register(close_stdio_sessions)


def _stdio_rpc_exchange(entry: dict[str, Any], method: str, params: dict[str, Any], *, timeout_s: float) -> Any:
    secrets_list = _collect_server_secrets(entry)
    child_env = {k: os.environ[k] for k in _SAFE_BASE_ENV_KEYS if k in os.environ}
    child_env.update(entry.get("env") or {})
    key: _StdioPoolKey = (entry["name"], tuple(entry["command"]), tuple(sorted(child_env.items())))
    deadline = time.monotonic() + max(0.2, min(float(timeout_s), MCP_MAX_TIMEOUT_S))
    for attempt in range(2):
        session, reused = _STDIO_POOL.acquire(key, entry, child_env)
        try:
            return session.call(method, params, deadline, secrets_list)
        except _DeadSessionError as exc:
            _STDIO_POOL.evict(key, session)
            session.close()
            if reused and attempt == 0:
                continue
            raise RuntimeError(_safe_error_text(exc, secrets_list, 300)) from None
    raise RuntimeError(_safe_error_text("MCP stdio session retry exhausted", secrets_list, 300))


def _set_resp_sock_timeout(resp: http.client.HTTPResponse, deadline: float) -> None:
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("MCP HTTP server timed out")
    raw_sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    if raw_sock is not None and hasattr(raw_sock, "settimeout"):
        try:
            raw_sock.settimeout(max(0.05, rem))
        except OSError:
            pass


def _parse_mcp_http_response(resp: http.client.HTTPResponse, expected_id: int, deadline: float) -> dict[str, Any]:
    if (resp.headers.get_content_type() or "").lower() == "text/event-stream":
        total, data_lines, line_buf = 0, [], bytearray()

        def _flush() -> dict[str, Any] | None:
            if not data_lines:
                return None
            payload = b"\n".join(data_lines).strip()
            data_lines.clear()
            if not payload or payload == b"[DONE]":
                return None
            try:
                obj = json.loads(payload.decode("utf-8", errors="replace"))
            except ValueError:
                return None
            return obj if isinstance(obj, dict) and obj.get("id") == expected_id else None

        def _consume_line(raw_line: bytes) -> None:
            s = raw_line.rstrip(b"\r\n")
            if s.startswith(b"data:"):
                part = s[5:]
                data_lines.append(part[1:] if part.startswith(b" ") else part)

        while True:
            _set_resp_sock_timeout(resp, deadline)
            chunk = resp.readline(min(65536, MCP_MAX_WIRE_BYTES + 1 - total))
            if not chunk:
                if line_buf:
                    _consume_line(bytes(line_buf))
                if (matched := _flush()) is not None:
                    return matched
                break
            total += len(chunk)
            if total > MCP_MAX_WIRE_BYTES:
                raise ValueError("MCP HTTP SSE response exceeded 1 MiB cap")
            line_buf.extend(chunk)
            if not chunk.endswith(b"\n"):
                continue
            s = bytes(line_buf).rstrip(b"\r\n")
            line_buf.clear()
            if not s:
                if (matched := _flush()) is not None:
                    return matched
            else:
                _consume_line(s)
        raise RuntimeError("MCP SSE response did not contain matching JSON-RPC result")

    chunks, total = [], 0
    while True:
        _set_resp_sock_timeout(resp, deadline)
        chunk = resp.read(min(16384, MCP_MAX_WIRE_BYTES + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > MCP_MAX_WIRE_BYTES:
            raise ValueError("MCP HTTP response exceeded 1 MiB cap")
    obj = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item.get("id") == expected_id:
                return item
    if isinstance(obj, dict):
        return obj
    raise ValueError("MCP HTTP response must be a JSON object")


def _http_rpc_exchange(entry: dict[str, Any], method: str, params: dict[str, Any], *, timeout_s: float) -> Any:
    tok = entry.get("token")
    secrets_list = _collect_server_secrets(entry)
    deadline = time.monotonic() + max(0.2, min(float(timeout_s), MCP_MAX_TIMEOUT_S))
    pinned = _resolve_mcp_http_url(entry["url"], allow_public=bool(entry.get("allow_public", False)), expected_pinned_ip=entry.get("pinned_ip"))
    if tok and str(entry.get("scheme", "http")).lower() != pinned["scheme"]:
        raise ValueError("MCP server scheme mismatch; refusing to send bearer token")
    if tok and pinned["scheme"] == "http" and not entry.get("pinned_ip"):
        raise ValueError("refusing to send bearer token over unpinned plaintext http:// MCP server")

    def _post(payload: dict[str, Any], sid: str | None) -> tuple[int, dict[str, Any] | None, str | None]:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"MCP HTTP server {entry['name']!r} timed out")
        conn = _open_pinned_mcp_http(pinned, timeout_s=max(0.05, rem))
        hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if pinned["pinned_ip"] != pinned["host"]:
            hdrs["Host"] = pinned["host_header"]
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        if sid:
            hdrs["Mcp-Session-Id"] = sid
        try:
            conn.request("POST", pinned["path"], json.dumps(payload).encode("utf-8"), hdrs)
            resp = conn.getresponse()
            raw_sid = resp.headers.get("Mcp-Session-Id")
            try:
                new_sid = _reject_ctrl(raw_sid.strip(), "Mcp-Session-Id") if isinstance(raw_sid, str) and raw_sid.strip() and len(raw_sid) <= 256 else None
            except ValueError:
                new_sid = None
            new_sid = new_sid or sid
            if resp.status == 202 or "id" not in payload:
                _set_resp_sock_timeout(resp, deadline)
                resp.read(1024)
                return resp.status, None, new_sid
            if resp.status != 200:
                _set_resp_sock_timeout(resp, deadline)
                raise RuntimeError(f"MCP HTTP {resp.status}: {_safe_error_text(resp.read(2048).decode('utf-8', errors='replace'), secrets_list, 256)}")
            return 200, _parse_mcp_http_response(resp, int(payload["id"]), deadline), new_sid
        finally:
            conn.close()

    try:
        _, init_msg, sid = _post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": _init_params()}, None)
        if isinstance(init_msg, dict) and "error" in init_msg:
            raise RuntimeError(f"MCP initialize failed: {init_msg['error']}")
        try:
            _post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: silent-swallow
            print(f"sandrune mcp_bridge: notifications/initialized failed ({_safe_error_text(exc, secrets_list, 120)})", file=sys.stderr)
        _, res_msg, _ = _post({"jsonrpc": "2.0", "id": 2, "method": method, "params": params}, sid)
        if not isinstance(res_msg, dict):
            raise RuntimeError("MCP server returned empty response")
        return _extract_rpc_result(res_msg)
    except TimeoutError as exc:
        raise TimeoutError(_safe_error_text(exc, secrets_list, 300)) from None
    except Exception as exc:  # noqa: silent-swallow
        raise RuntimeError(_safe_error_text(exc, secrets_list, 300)) from None


def _require_enabled_server(server_name: str, path: Path | None = None) -> dict[str, Any]:
    clean = validate_server_name(server_name)
    entry = load_mcp_servers(path).get(clean)
    if entry is None or not entry.get("enabled", True):
        raise ValueError(f"MCP server {clean!r} is not configured or disabled")
    return entry


def _rpc_dispatch(entry: dict[str, Any], method: str, params: dict[str, Any], timeout_s: float) -> Any:
    return (_stdio_rpc_exchange if entry["transport"] == "stdio" else _http_rpc_exchange)(entry, method, params, timeout_s=timeout_s)


def discover_mcp_tools(server_name: str, *, query: str | None = None, timeout_s: float = MCP_DEFAULT_TIMEOUT_S, path: Path | None = None, config_path: Path | None = None) -> dict[str, Any]:
    entry = _require_enabled_server(server_name, path=path or config_path)
    q = _sanitize_text(query, 128).lower() if query is not None else ""
    raw = _rpc_dispatch(entry, "tools/list", {}, timeout_s)
    tools_raw = raw.get("tools", []) if isinstance(raw, dict) and isinstance(raw.get("tools"), list) else []
    compact, overflow = [], False
    for item in tools_raw:
        if not isinstance(item, dict):
            continue
        tname, tdesc = _sanitize_text(item.get("name", ""), 128), _sanitize_text(item.get("description", ""), 240)
        if not tname or (q and q not in tname.lower() and q not in tdesc.lower()):
            continue
        if len(compact) >= MCP_MAX_TOOLS_RETURN:
            overflow = True
            break
        schema = item.get("inputSchema") or item.get("input_schema") or {}
        compact.append({"name": tname, "description": tdesc, "input_schema": _clean_json(schema) if isinstance(schema, dict) else {}})
    payload: dict[str, Any] = {"server": entry["name"], "count": len(compact), "total_reported": len(tools_raw), "tools": compact}
    truncated = overflow
    while len(json.dumps(payload, allow_nan=False, ensure_ascii=True)) > MCP_MAX_RESULT_BYTES and compact:
        truncated = True
        compact.pop()
        payload["count"] = len(compact)
    if truncated:
        payload["truncated"] = True
    return payload


class PreconditionFailedError(ValueError):
    """Raised before an MCP tool executes when expected_state_hash mismatches live state."""

    def __init__(self, expected_state_hash: str, actual_state_hash: str, message: str | None = None) -> None:
        self.expected_state_hash = expected_state_hash
        self.actual_state_hash = actual_state_hash
        super().__init__(message or f"MCP precondition failed: expected_state_hash {expected_state_hash[:12]} != actual {actual_state_hash[:12]}")


def compute_state_hash(state: Any) -> str:
    canonical = json.dumps(_clean_json(state), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def call_mcp_tool(
    server_name: str, tool_name: str, arguments: dict[str, Any] | None = None, *,
    timeout_s: float = MCP_DEFAULT_TIMEOUT_S, path: Path | None = None, config_path: Path | None = None,
    expected_state_hash: str | None = None, current_state: Any = None, state_provider: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    entry = _require_enabled_server(server_name, path=path or config_path)
    if entry.get("read_only"):
        raise ValueError(f"MCP server {entry['name']!r} is configured read_only; mcp.call is disabled")
    clean_tool = validate_tool_name(tool_name)
    verified_hash: str | None = None
    if expected_state_hash is not None:
        exp_norm = str(expected_state_hash).strip().lower()
        if not _HEX64_RE.fullmatch(exp_norm):
            raise ValueError("expected_state_hash must be a 64-character lowercase hex SHA-256 digest")
        if state_provider is not None:
            if not callable(state_provider):
                raise ValueError("state_provider must be callable")
            live_state = state_provider()
        elif current_state is not None:
            live_state = current_state
        else:
            raise PreconditionFailedError(exp_norm, "0" * 64, "MCP precondition failed: expected_state_hash supplied without current_state or state_provider")
        actual_hash = compute_state_hash(live_state)
        if not hmac.compare_digest(exp_norm, actual_hash):
            raise PreconditionFailedError(exp_norm, actual_hash)
        verified_hash = actual_hash
    args_obj = {} if arguments is None else arguments
    if not isinstance(args_obj, dict):
        raise ValueError("MCP tool arguments must be a JSON object")
    args_json = json.dumps(_clean_json(args_obj), allow_nan=False, ensure_ascii=True)
    if len(args_json) > MCP_MAX_ARGS_BYTES:
        raise ValueError(f"MCP tool arguments exceed {MCP_MAX_ARGS_BYTES} byte cap")
    raw = _rpc_dispatch(entry, "tools/call", {"name": clean_tool, "arguments": json.loads(args_json)}, timeout_s)
    secrets_list = _collect_server_secrets(entry, secret_env_only=True)
    text_parts = [blk["text"] for blk in raw.get("content", []) if isinstance(blk, dict) and isinstance(blk.get("text"), str)] if isinstance(raw, dict) and isinstance(raw.get("content"), list) else []
    out: dict[str, Any] = {
        "server": entry["name"], "tool": clean_tool,
        "text": _redact_secrets("\n".join(text_parts), secrets_list),
        "result": _scrub_json_secrets(_clean_json(raw), secrets_list),
    }
    if verified_hash is not None:
        out["state_hash"] = verified_hash
    return _bound_json_payload(out)
