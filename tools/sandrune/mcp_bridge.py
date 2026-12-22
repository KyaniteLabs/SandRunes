#!/usr/bin/env python3
"""
SandRunes Host-Mediated MCP-via-Code-Mode Bridge.

Zero-dependency MCP client (stdio + Streamable HTTP/SSE) that runs ONLY on the
host process behind the Code Mode JSON-RPC boundary. The sandboxed Python worker
never touches the filesystem, network, or subprocesses; it invokes:
  - mcp.servers()
  - mcp.tools(server, query=None)
  - mcp.call(server, tool, arguments=None)

Security invariants:
  - Explicit local allowlist only (~/.config/sandrune/mcp_servers.json, mode 0600).
  - Worker/LLM cannot supply arbitrary commands or URLs -- only configured server names.
  - HTTP/SSE servers use single-lookup DNS pinning, reject metadata/link-local IPs
    (169.254/16, fe80::/10, multicast, unspecified), disable redirects and proxies,
    and bind saved bearer tokens to (pinned_ip, scheme).
  - Stdio servers run with minimal clean env, start_new_session=True, strict
    wall-clock deadlines, and process-group SIGKILL teardown.
  - Secrets (bearer tokens, configured env values) are redacted from all errors
    and never emitted in public server listings.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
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

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    import mesh as _mesh  # noqa: E402
except Exception as _mesh_exc:
    print(f"sandrune mcp_bridge: mesh module unavailable ({type(_mesh_exc).__name__})", file=sys.stderr)
    _mesh = None

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_MAX_SERVERS = 32
MCP_MAX_TOOLS_RETURN = 64
MCP_MAX_WIRE_BYTES = 1024 * 1024
MCP_MAX_RESULT_BYTES = 32768
MCP_MAX_ARGS_BYTES = 65536
MCP_DEFAULT_TIMEOUT_S = 10.0
MCP_MAX_TIMEOUT_S = 60.0

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_LINK_LOCAL_V6 = ipaddress.ip_network("fe80::/10")
_SAFE_BASE_ENV_KEYS = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")


def _reject_ctrl(val: str, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in val):
        raise ValueError(f"control characters not permitted in {label}")
    return val


def _sanitize_text(val: Any, max_len: int = 256) -> str:
    if val is None:
        return ""
    s = str(val)
    s = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", s)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+", " ", s)
    return s.strip()[:max_len]


def _redact_secrets(text: str, secrets_list: list[str]) -> str:
    out = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]", text)
    out = re.sub(r"(?i)\bbasic\s+[A-Za-z0-9+/=_-]+", "Basic [REDACTED]", out)
    out = re.sub(r"(?i)(x-api-key\s*[:=]\s*)([^\s,;\"'&]+)", r"\1[REDACTED]", out)
    out = re.sub(
        r"(?i)([?&](?:token|api[_-]?key|access[_-]?token|auth|secret)=)([^&#\s\"']+)",
        r"\1[REDACTED]",
        out,
    )
    out = re.sub(
        r'(?i)("(?:api[_-]?key|access[_-]?token|token|authorization|secret|password)"\s*:\s*")'
        r'([^"\\]*(?:\\.[^"\\]*)*)(")',
        r"\1[REDACTED]\3",
        out,
    )
    # Longest-first exact replacement; short secrets (1..3 chars) require word boundaries.
    for sec in sorted({s for s in secrets_list if isinstance(s, str) and s}, key=len, reverse=True):
        if len(sec) >= 4:
            out = out.replace(sec, "[REDACTED]")
        else:
            out = re.sub(rf"(?<!\w){re.escape(sec)}(?!\w)", "[REDACTED]", out)
    return out


_SECRET_ENV_KEY_RE = re.compile(r"(?i)(?:token|key|secret|pass|auth|cred|bearer|cookie)")


def _collect_server_secrets(entry: dict[str, Any], *, secret_env_only: bool = False) -> list[str]:
    secrets_list: list[str] = []
    tok = entry.get("token")
    if isinstance(tok, str) and tok:
        secrets_list.append(tok)
    headers = entry.get("headers")
    if isinstance(headers, dict):
        for val in headers.values():
            if isinstance(val, str) and val:
                secrets_list.append(val)
    env = entry.get("env")
    if isinstance(env, dict):
        for k, val in env.items():
            if isinstance(val, str) and val and (not secret_env_only or _SECRET_ENV_KEY_RE.search(str(k))):
                secrets_list.append(val)
    return secrets_list


def _scrub_json_secrets(value: Any, secrets_list: list[str], depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("MCP payload nested too deeply")
    if isinstance(value, str):
        return _redact_secrets(value, secrets_list)
    if isinstance(value, list):
        return [_scrub_json_secrets(v, secrets_list, depth + 1) for v in value]
    if isinstance(value, dict):
        scrubbed: dict[str, Any] = {}
        for k, v in value.items():
            key_s = str(k)
            if isinstance(v, str) and re.fullmatch(
                r"(?i)(?:api[_-]?key|access[_-]?token|token|authorization|secret|password|x-api-key)",
                key_s,
            ):
                scrubbed[key_s] = "[REDACTED]"
            else:
                scrubbed[key_s] = _scrub_json_secrets(v, secrets_list, depth + 1)
        return scrubbed
    return value


def _safe_error_text(exc: Any, secrets_list: list[str], max_len: int = 300) -> str:
    return _sanitize_text(_redact_secrets(str(exc), secrets_list), max_len)


def _clean_json(value: Any, depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("MCP payload nested too deeply")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, str):
        return value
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
    return {
        "truncated": True,
        "preview": encoded[: max(256, max_bytes - 128)],
        "original_bytes": len(encoded),
    }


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
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "sandrune" / "mcp_servers.json"


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    try:
        from . import sandrune_common as _sr_common
    except ImportError:
        import sandrune_common as _sr_common

    _sr_common.atomic_write_json(path, payload, mode=0o600, ensure_ascii=True, refuse_symlink=True)


def _read_regular_file_nofollow(path: Path, max_bytes: int = 256 * 1024) -> bytes:
    if path.is_symlink():
        raise ValueError(f"refusing symlinked MCP config: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"MCP config is not a regular file: {path.name}")
        chunks: list[bytes] = []
        total = 0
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


def _resolve_mcp_http_url(
    raw_url: str,
    *,
    allow_public: bool = False,
    expected_pinned_ip: str | None = None,
) -> dict[str, Any]:
    """Validate and single-lookup DNS-pin an MCP HTTP(S) URL (zero redirects/proxies/SSRF)."""
    url = _reject_ctrl(raw_url.strip(), "url")
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported MCP URL scheme {scheme!r} (expected http or https)")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ValueError("MCP URL must not contain credentials or fragment")
    if not parsed.hostname:
        raise ValueError("MCP URL missing hostname")
    raw_port = parsed.port
    port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise ValueError(f"MCP URL port out of range: {port}")
    path = parsed.path or "/mcp"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    host = parsed.hostname.strip().lower().rstrip(".")
    if not host:
        raise ValueError("MCP URL missing hostname")
    if "%" in host:
        raise ValueError("IPv6 zone IDs are not permitted in MCP URL")

    if not allow_public:
        if _mesh is None:
            raise RuntimeError("SandRunes mesh validator unavailable")
        pinned = _mesh.resolve_and_pin_mesh_host(
            host,
            port,
            scheme=scheme,
            expected_pinned_ip=expected_pinned_ip,
        )
        return {**pinned, "path": path}

    # Explicit opt-in public MCP server: must use HTTPS and resolve ONLY to globally routable IPs.
    if scheme != "https":
        raise ValueError("public MCP servers require https://")
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        ips = [ip_obj]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            raise ValueError(f"failed to resolve MCP host {host!r}") from None
        ips = []
        for info in infos:
            sa = info[4]
            if not sa or not isinstance(sa[0], str):
                continue
            addr_s = sa[0].split("%", 1)[0]
            ip_obj = ipaddress.ip_address(addr_s)
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                ip_obj = ip_obj.ipv4_mapped
            if ip_obj not in ips:
                ips.append(ip_obj)
    if not ips:
        raise ValueError(f"failed to resolve MCP host {host!r}")
    for ip_obj in ips:
        if (
            not ip_obj.is_global
            or ip_obj.is_unspecified
            or ip_obj.is_multicast
            or ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
        ):
            raise ValueError(f"public MCP host resolved to non-global IP {ip_obj}")
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _LINK_LOCAL_V4:
            raise ValueError(f"MCP host resolved to link-local/metadata IP {ip_obj}")
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj in _LINK_LOCAL_V6:
            raise ValueError(f"MCP host resolved to IPv6 link-local {ip_obj}")
    ip_strs = [str(x) for x in ips]
    if expected_pinned_ip:
        if expected_pinned_ip not in ip_strs:
            raise ValueError(f"MCP server pinned IP changed (expected {expected_pinned_ip}, got {ip_strs})")
        pinned_ip = expected_pinned_ip
    else:
        v4s = [str(x) for x in ips if isinstance(x, ipaddress.IPv4Address)]
        pinned_ip = v4s[0] if v4s else ip_strs[0]
    host_part = f"[{host}]" if ":" in host else host
    host_header = host_part if port == 443 else f"{host_part}:{port}"
    return {
        "host": host,
        "port": port,
        "scheme": scheme,
        "pinned_ip": pinned_ip,
        "host_header": host_header,
        "path": path,
    }


def _open_pinned_mcp_http(pinned: dict[str, Any], timeout_s: float) -> http.client.HTTPConnection:
    if pinned["scheme"] == "https":
        if pinned["pinned_ip"] != pinned["host"]:
            if _mesh is not None:
                return _mesh._PinnedHTTPSConnection(  # noqa: SLF001
                    pinned["pinned_ip"],
                    int(pinned["port"]),
                    server_hostname=pinned["host"],
                    timeout=timeout_s,
                )
            ctx = ssl.create_default_context()

            class _LocalPinnedHTTPS(http.client.HTTPSConnection):
                def connect(self_inner) -> None:
                    raw = socket.create_connection((pinned["pinned_ip"], self_inner.port), self_inner.timeout)
                    try:
                        self_inner.sock = self_inner._context.wrap_socket(raw, server_hostname=pinned["host"])
                    except Exception:
                        raw.close()
                        raise

            return _LocalPinnedHTTPS(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s, context=ctx)
        return http.client.HTTPSConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)
    return http.client.HTTPConnection(pinned["pinned_ip"], int(pinned["port"]), timeout=timeout_s)


def _validate_server_entry(name: str, item: dict[str, Any]) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    if not isinstance(item, dict):
        raise ValueError(f"MCP server {clean_name!r} entry must be an object")
    transport = str(item.get("transport") or "").strip().lower()
    if transport not in ("stdio", "http"):
        raise ValueError(f"MCP server {clean_name!r} transport must be 'stdio' or 'http'")
    enabled = bool(item.get("enabled", True))
    read_only = bool(item.get("read_only", False))
    description = _sanitize_text(item.get("description") or "", 160)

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
        return {
            "name": clean_name,
            "transport": "stdio",
            "command": clean_cmd,
            "env": clean_env,
            "enabled": enabled,
            "read_only": read_only,
            "description": description,
        }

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
    clean_tok = _reject_ctrl(tok.strip(), "token") if isinstance(tok, str) and tok.strip() else None
    pin = item.get("pinned_ip")
    clean_pin: str | None = None
    if isinstance(pin, str) and pin.strip():
        ipaddress.ip_address(pin.strip())
        clean_pin = pin.strip()
    return {
        "name": clean_name,
        "transport": "http",
        "url": raw_url,
        "scheme": scheme,
        "token": clean_tok,
        "pinned_ip": clean_pin,
        "allow_public": allow_public,
        "enabled": enabled,
        "read_only": read_only,
        "description": description,
    }


def load_mcp_servers(
    path: Path | None = None, *, config_path: Path | None = None, strict: bool = False
) -> dict[str, dict[str, Any]]:
    cfg = path or config_path or mcp_config_path()
    if not cfg.exists() and not cfg.is_symlink():
        return {}
    try:
        raw_bytes = _read_regular_file_nofollow(cfg)
        raw = json.loads(raw_bytes.decode("utf-8"))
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
    name: str,
    *,
    transport: str,
    command: str | list[str] | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    token: str | None = None,
    allow_public: bool = False,
    enabled: bool = True,
    read_only: bool = False,
    description: str = "",
    path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    raw_entry: dict[str, Any] = {
        "transport": transport,
        "enabled": bool(enabled),
        "read_only": bool(read_only),
        "description": description,
    }
    if transport == "stdio":
        if isinstance(command, str):
            cmd_list = [command] + list(args or [])
        else:
            cmd_list = list(command or []) + list(args or [])
        raw_entry["command"] = cmd_list
        raw_entry["env"] = dict(env or {})
    elif transport == "http":
        raw_entry["url"] = str(url or "").strip()
        raw_entry["allow_public"] = bool(allow_public)
        if token is not None and str(token).strip():
            raw_entry["token"] = str(token).strip()
        try:
            pinned = _resolve_mcp_http_url(raw_entry["url"], allow_public=bool(allow_public))
            raw_entry["pinned_ip"] = pinned["pinned_ip"]
        except ValueError as exc:
            # Never swallow SSRF/metadata/scheme/IP errors; only allow offline DNS resolution for valid hostnames.
            if "failed to resolve" not in str(exc).lower():
                raise
            parsed = urllib.parse.urlsplit(raw_entry["url"])
            if not allow_public and _mesh is not None and parsed.hostname:
                _mesh.classify_mesh_host(parsed.hostname)
            elif not parsed.hostname:
                raise
            if raw_entry.get("token") and (parsed.scheme or "").lower() == "http":
                raise ValueError(
                    "refusing to save bearer token for unpinned plaintext http:// MCP server; use https:// or a resolvable host"
                ) from None
    entry = _validate_server_entry(clean_name, raw_entry)
    cfg = path or config_path or mcp_config_path()
    servers = load_mcp_servers(cfg, strict=True)
    if clean_name not in servers and len(servers) >= MCP_MAX_SERVERS:
        raise ValueError(f"MCP server limit ({MCP_MAX_SERVERS}) reached")
    servers[clean_name] = entry
    serial: dict[str, dict[str, Any]] = {}
    for k, v in servers.items():
        obj = {sk: sv for sk, sv in v.items() if sk != "name" and sv is not None}
        serial[k] = obj
    _atomic_write_json_0600(cfg, {"version": 1, "servers": serial})
    return _public_server_summary(entry)


def remove_mcp_server(name: str, path: Path | None = None, *, config_path: Path | None = None) -> bool:
    clean_name = validate_server_name(name)
    cfg = path or config_path or mcp_config_path()
    servers = load_mcp_servers(cfg, strict=True)
    if clean_name not in servers:
        return False
    del servers[clean_name]
    serial = {k: {sk: sv for sk, sv in v.items() if sk != "name" and sv is not None} for k, v in servers.items()}
    _atomic_write_json_0600(cfg, {"version": 1, "servers": serial})
    return True


def _public_url_without_query(raw_url: str) -> tuple[str, bool]:
    parsed = urllib.parse.urlsplit(raw_url)
    redacted = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    return redacted, bool(parsed.query)


def _public_server_summary(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": entry["name"],
        "transport": entry["transport"],
        "enabled": bool(entry.get("enabled", True)),
        "read_only": bool(entry.get("read_only", False)),
        "description": entry.get("description", ""),
    }
    if entry["transport"] == "stdio":
        out["command"] = entry["command"][0]
        out["env_keys"] = sorted(entry.get("env", {}).keys())
    else:
        safe_url, has_query = _public_url_without_query(entry["url"])
        out["url"] = safe_url
        if has_query:
            out["has_query"] = True
        out["has_token"] = bool(entry.get("token"))
        out["allow_public"] = bool(entry.get("allow_public", False))
        if entry.get("pinned_ip"):
            out["pinned_ip"] = entry["pinned_ip"]
    return out


def list_mcp_servers_public(
    path: Path | None = None, *, config_path: Path | None = None, enabled_only: bool = True
) -> list[dict[str, Any]]:
    servers = load_mcp_servers(path or config_path)
    items = [
        _public_server_summary(v)
        for v in servers.values()
        if (not enabled_only) or v.get("enabled", True)
    ]
    items.sort(key=lambda x: x["name"])
    return items


# ---------------------------------------------------------------------------
# Stdio MCP JSON-RPC Client (bounded, session-isolated, SIGKILL on timeout)
# ---------------------------------------------------------------------------


def _read_stdio_jsonrpc_message(stream: Any, max_bytes: int = MCP_MAX_WIRE_BYTES) -> dict[str, Any]:
    """Read one JSON-RPC 2.0 message supporting both newline-JSON and Content-Length framing."""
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
                content_len = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                raise ValueError("invalid MCP Content-Length header") from exc
            if content_len <= 0 or content_len > max_bytes:
                raise ValueError("MCP Content-Length out of bounds")
            while True:
                hdr = stream.readline(4096)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(content_len)
            if len(body) != content_len:
                raise RuntimeError("truncated MCP stdio Content-Length body")
            obj = json.loads(body.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                return obj
            raise ValueError("MCP stdio body must be a JSON object")
        # Ignore non-JSON banner lines


def _stdio_rpc_exchange(
    entry: dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    timeout_s: float,
) -> Any:
    secrets_list = _collect_server_secrets(entry)
    child_env = {k: os.environ[k] for k in _SAFE_BASE_ENV_KEYS if k in os.environ}
    child_env.update(entry.get("env") or {})
    deadline = time.monotonic() + max(0.2, min(float(timeout_s), MCP_MAX_TIMEOUT_S))
    result_box: dict[str, Any] = {}
    done = threading.Event()

    with subprocess.Popen(
        entry["command"],
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as proc:
        def _worker() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                init_req = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "sandrunes", "version": "0.9.1"},
                    },
                }
                proc.stdin.write((json.dumps(init_req) + "\n").encode("utf-8"))
                proc.stdin.flush()
                while True:
                    msg = _read_stdio_jsonrpc_message(proc.stdout)
                    if msg.get("id") == 1:
                        if "error" in msg:
                            raise RuntimeError(f"MCP initialize failed: {msg['error']}")
                        break

                notif = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
                proc.stdin.write((json.dumps(notif) + "\n").encode("utf-8"))
                req = {"jsonrpc": "2.0", "id": 2, "method": method, "params": params}
                proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
                proc.stdin.flush()

                while True:
                    msg = _read_stdio_jsonrpc_message(proc.stdout)
                    if msg.get("id") == 2:
                        if "error" in msg:
                            err_obj = msg["error"]
                            emsg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                            raise RuntimeError(f"MCP error: {emsg}")
                        result_box["result"] = msg.get("result")
                        break
            except Exception as exc:
                result_box["error"] = _safe_error_text(exc, secrets_list, 300)
            finally:
                done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            if not done.wait(max(0.05, deadline - time.monotonic())):
                raise TimeoutError(f"MCP stdio server {entry['name']!r} timed out")
            if "error" in result_box:
                raise RuntimeError(result_box["error"])
            return result_box.get("result")
        finally:
            if proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass


# ---------------------------------------------------------------------------
# Streamable HTTP / SSE MCP JSON-RPC Client (DNS-pinned, no redirects/proxy)
# ---------------------------------------------------------------------------


def _set_resp_sock_timeout(resp: http.client.HTTPResponse, deadline: float) -> None:
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("MCP HTTP server timed out")
    fp = getattr(resp, "fp", None)
    raw_sock = getattr(getattr(fp, "raw", None), "_sock", None)
    if raw_sock is not None and hasattr(raw_sock, "settimeout"):
        try:
            raw_sock.settimeout(max(0.05, rem))
        except OSError:
            pass


def _parse_mcp_http_response(
    resp: http.client.HTTPResponse, expected_id: int, deadline: float
) -> dict[str, Any]:
    ctype = (resp.headers.get_content_type() or "").lower()
    if ctype == "text/event-stream":
        total = 0
        data_lines: list[bytes] = []
        line_buf = bytearray()

        def _flush_event() -> dict[str, Any] | None:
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
            if isinstance(obj, dict) and obj.get("id") == expected_id:
                return obj
            return None

        while True:
            _set_resp_sock_timeout(resp, deadline)
            chunk = resp.readline(min(65536, MCP_MAX_WIRE_BYTES + 1 - total))
            if not chunk:
                if line_buf:
                    stripped = bytes(line_buf).rstrip(b"\r\n")
                    line_buf.clear()
                    if stripped.startswith(b"data:"):
                        part = stripped[5:]
                        if part.startswith(b" "):
                            part = part[1:]
                        data_lines.append(part)
                matched = _flush_event()
                if matched is not None:
                    return matched
                break
            total += len(chunk)
            if total > MCP_MAX_WIRE_BYTES:
                raise ValueError("MCP HTTP SSE response exceeded 1 MiB cap")
            line_buf.extend(chunk)
            if not chunk.endswith(b"\n"):
                continue
            stripped = bytes(line_buf).rstrip(b"\r\n")
            line_buf.clear()
            if not stripped:
                matched = _flush_event()
                if matched is not None:
                    return matched
                continue
            if stripped.startswith(b"data:"):
                part = stripped[5:]
                if part.startswith(b" "):
                    part = part[1:]
                data_lines.append(part)
        raise RuntimeError("MCP SSE response did not contain matching JSON-RPC result")

    chunks: list[bytes] = []
    total = 0
    while True:
        _set_resp_sock_timeout(resp, deadline)
        chunk = resp.read(min(16384, MCP_MAX_WIRE_BYTES + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > MCP_MAX_WIRE_BYTES:
            raise ValueError("MCP HTTP response exceeded 1 MiB cap")
    raw = b"".join(chunks)
    obj = json.loads(raw.decode("utf-8", errors="replace"))
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item.get("id") == expected_id:
                return item
    if isinstance(obj, dict):
        return obj
    raise ValueError("MCP HTTP response must be a JSON object")


def _http_rpc_exchange(
    entry: dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    timeout_s: float,
) -> Any:
    tok = entry.get("token")
    secrets_list = _collect_server_secrets(entry)
    deadline = time.monotonic() + max(0.2, min(float(timeout_s), MCP_MAX_TIMEOUT_S))
    pinned = _resolve_mcp_http_url(
        entry["url"],
        allow_public=bool(entry.get("allow_public", False)),
        expected_pinned_ip=entry.get("pinned_ip"),
    )
    if tok and str(entry.get("scheme", "http")).lower() != pinned["scheme"]:
        raise ValueError("MCP server scheme mismatch; refusing to send bearer token")
    if tok and pinned["scheme"] == "http" and not entry.get("pinned_ip"):
        raise ValueError("refusing to send bearer token over unpinned plaintext http:// MCP server")

    def _clean_sid(raw_sid: str | None) -> str | None:
        if not isinstance(raw_sid, str) or not raw_sid.strip() or len(raw_sid) > 256:
            return None
        try:
            return _reject_ctrl(raw_sid.strip(), "Mcp-Session-Id")
        except ValueError:
            return None

    def _post_one(payload: dict[str, Any], session_id: str | None) -> tuple[int, dict[str, Any] | None, str | None]:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"MCP HTTP server {entry['name']!r} timed out")
        conn = _open_pinned_mcp_http(pinned, timeout_s=max(0.05, rem))
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        try:
            conn.request("POST", pinned["path"], json.dumps(payload).encode("utf-8"), headers)
            resp = conn.getresponse()
            hdr_sid = _clean_sid(resp.headers.get("Mcp-Session-Id"))
            new_sid = hdr_sid or session_id
            if resp.status == 202:
                _set_resp_sock_timeout(resp, deadline)
                _ = resp.read(1024)
                return 202, None, new_sid
            if resp.status != 200:
                _set_resp_sock_timeout(resp, deadline)
                raw_err = resp.read(2048).decode("utf-8", errors="replace")
                err_txt = _safe_error_text(raw_err, secrets_list, 256)
                raise RuntimeError(f"MCP HTTP {resp.status}: {err_txt}")
            if "id" not in payload:
                _set_resp_sock_timeout(resp, deadline)
                _ = resp.read(1024)
                return 200, None, new_sid
            parsed = _parse_mcp_http_response(resp, int(payload["id"]), deadline)
            return 200, parsed, new_sid
        finally:
            conn.close()

    try:
        _, init_msg, sid = _post_one(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "sandrunes", "version": "0.9.1"},
                },
            },
            None,
        )
        if isinstance(init_msg, dict) and "error" in init_msg:
            raise RuntimeError(f"MCP initialize failed: {init_msg['error']}")
        try:
            _post_one({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)
        except TimeoutError:
            raise
        except Exception as exc:
            print(
                f"sandrune mcp_bridge: notifications/initialized failed ({_safe_error_text(exc, secrets_list, 120)})",
                file=sys.stderr,
            )
        _, res_msg, _ = _post_one({"jsonrpc": "2.0", "id": 2, "method": method, "params": params}, sid)
        if not isinstance(res_msg, dict):
            raise RuntimeError("MCP server returned empty response")
        if "error" in res_msg:
            err_obj = res_msg["error"]
            emsg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            raise RuntimeError(f"MCP error: {emsg}")
        return res_msg.get("result")
    except TimeoutError as exc:
        raise TimeoutError(_safe_error_text(exc, secrets_list, 300)) from None
    except Exception as exc:
        raise RuntimeError(_safe_error_text(exc, secrets_list, 300)) from None


# ---------------------------------------------------------------------------
# Public Host-Mediated Progressive Discovery & Tool Call API
# ---------------------------------------------------------------------------


def _require_enabled_server(server_name: str, path: Path | None = None) -> dict[str, Any]:
    clean = validate_server_name(server_name)
    servers = load_mcp_servers(path)
    entry = servers.get(clean)
    if entry is None or not entry.get("enabled", True):
        raise ValueError(f"MCP server {clean!r} is not configured or disabled")
    return entry


def discover_mcp_tools(
    server_name: str,
    *,
    query: str | None = None,
    timeout_s: float = MCP_DEFAULT_TIMEOUT_S,
    path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    entry = _require_enabled_server(server_name, path=path or config_path)
    q = _sanitize_text(query, 128).lower() if query is not None else ""
    if entry["transport"] == "stdio":
        raw = _stdio_rpc_exchange(entry, "tools/list", {}, timeout_s=timeout_s)
    else:
        raw = _http_rpc_exchange(entry, "tools/list", {}, timeout_s=timeout_s)
    tools_raw = raw.get("tools", []) if isinstance(raw, dict) else []
    if not isinstance(tools_raw, list):
        tools_raw = []
    compact: list[dict[str, Any]] = []
    matched_overflow = False
    for item in tools_raw:
        if not isinstance(item, dict):
            continue
        tname = _sanitize_text(item.get("name", ""), 128)
        tdesc = _sanitize_text(item.get("description", ""), 240)
        if not tname:
            continue
        if q and (q not in tname.lower() and q not in tdesc.lower()):
            continue
        if len(compact) >= MCP_MAX_TOOLS_RETURN:
            matched_overflow = True
            break
        schema = item.get("inputSchema") or item.get("input_schema") or {}
        compact.append({
            "name": tname,
            "description": tdesc,
            "input_schema": _clean_json(schema) if isinstance(schema, dict) else {},
        })
    truncated = matched_overflow
    payload = {
        "server": entry["name"],
        "count": len(compact),
        "total_reported": len(tools_raw),
        "tools": compact,
    }
    while len(json.dumps(payload, allow_nan=False, ensure_ascii=True)) > MCP_MAX_RESULT_BYTES and compact:
        truncated = True
        compact.pop()
        payload["count"] = len(compact)
    if truncated:
        payload["truncated"] = True
    return payload


_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")


class PreconditionFailedError(ValueError):
    """Raised before an MCP tool executes when expected_state_hash mismatches live state."""

    def __init__(self, expected_state_hash: str, actual_state_hash: str, message: str | None = None) -> None:
        self.expected_state_hash = expected_state_hash
        self.actual_state_hash = actual_state_hash
        super().__init__(
            message
            or (
                "MCP precondition failed: expected_state_hash "
                f"{expected_state_hash[:12]} != actual {actual_state_hash[:12]}"
            )
        )


def compute_state_hash(state: Any) -> str:
    """Return canonical lowercase SHA-256 hex digest of JSON-normalized state."""
    canonical = json.dumps(
        _clean_json(state),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def call_mcp_tool(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout_s: float = MCP_DEFAULT_TIMEOUT_S,
    path: Path | None = None,
    config_path: Path | None = None,
    expected_state_hash: str | None = None,
    current_state: Any = None,
    state_provider: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    entry = _require_enabled_server(server_name, path=path or config_path)
    if entry.get("read_only"):
        raise ValueError(f"MCP server {entry['name']!r} is configured read_only; mcp.call is disabled")
    clean_tool = validate_tool_name(tool_name)
    verified_state_hash: str | None = None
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
            raise PreconditionFailedError(
                exp_norm,
                "0" * 64,
                "MCP precondition failed: expected_state_hash supplied without current_state or state_provider",
            )
        actual_hash = compute_state_hash(live_state)
        if not hmac.compare_digest(exp_norm, actual_hash):
            raise PreconditionFailedError(exp_norm, actual_hash)
        verified_state_hash = actual_hash
    args_obj = {} if arguments is None else arguments
    if not isinstance(args_obj, dict):
        raise ValueError("MCP tool arguments must be a JSON object")
    args_json = json.dumps(_clean_json(args_obj), allow_nan=False, ensure_ascii=True)
    if len(args_json) > MCP_MAX_ARGS_BYTES:
        raise ValueError(f"MCP tool arguments exceed {MCP_MAX_ARGS_BYTES} byte cap")
    params = {"name": clean_tool, "arguments": json.loads(args_json)}
    if entry["transport"] == "stdio":
        raw = _stdio_rpc_exchange(entry, "tools/call", params, timeout_s=timeout_s)
    else:
        raw = _http_rpc_exchange(entry, "tools/call", params, timeout_s=timeout_s)
    secrets_list = _collect_server_secrets(entry, secret_env_only=True)
    text_parts: list[str] = []
    if isinstance(raw, dict) and isinstance(raw.get("content"), list):
        for blk in raw["content"]:
            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                text_parts.append(blk["text"])
    scrubbed_raw = _scrub_json_secrets(_clean_json(raw), secrets_list)
    scrubbed_text = _redact_secrets("\n".join(text_parts), secrets_list)
    out_payload: dict[str, Any] = {
        "server": entry["name"],
        "tool": clean_tool,
        "text": scrubbed_text,
        "result": scrubbed_raw,
    }
    if verified_state_hash is not None:
        out_payload["state_hash"] = verified_state_hash
    return _bound_json_payload(out_payload)
