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
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    import mesh as _mesh  # noqa: E402
except Exception:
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
    out = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", text)
    for sec in secrets_list:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "[REDACTED]")
    return out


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
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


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
    if parsed.username or parsed.password or parsed.fragment:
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
    if "%" in host:
        raise ValueError("IPv6 zone IDs are not permitted in MCP URL")

    if not allow_public:
        if _mesh is None:
            raise RuntimeError("SandRunes mesh validator unavailable")
        pinned = _mesh.resolve_and_pin_mesh_host(host, port, scheme=scheme)
        if expected_pinned_ip and pinned["pinned_ip"] != expected_pinned_ip:
            raise ValueError(f"MCP server pinned IP changed (expected {expected_pinned_ip}, got {pinned['pinned_ip']})")
        return {**pinned, "path": path}

    # Explicit opt-in public MCP server: must use HTTPS and still block metadata/link-local/rebinding.
    if scheme != "https":
        raise ValueError("public MCP servers require https://")
    try:
        ip_obj = ipaddress.ip_address(host)
        ips = [ip_obj]
    except ValueError:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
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
        if ip_obj.is_unspecified or ip_obj.is_multicast:
            raise ValueError(f"MCP host resolved to unspecified/multicast IP {ip_obj}")
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _LINK_LOCAL_V4:
            raise ValueError(f"MCP host resolved to link-local/metadata IP {ip_obj}")
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj in _LINK_LOCAL_V6:
            raise ValueError(f"MCP host resolved to IPv6 link-local {ip_obj}")
    v4s = [str(x) for x in ips if isinstance(x, ipaddress.IPv4Address)]
    pinned_ip = v4s[0] if v4s else str(ips[0])
    if expected_pinned_ip and pinned_ip != expected_pinned_ip:
        raise ValueError(f"MCP server pinned IP changed (expected {expected_pinned_ip}, got {pinned_ip})")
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
        "description": description,
    }


def load_mcp_servers(path: Path | None = None, *, config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    cfg = path or config_path or mcp_config_path()
    if not cfg.is_file() or cfg.is_symlink():
        return {}
    try:
        raw = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    servers_obj = raw.get("servers") if isinstance(raw, dict) else None
    if not isinstance(servers_obj, dict):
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
    description: str = "",
    path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    clean_name = validate_server_name(name)
    raw_entry: dict[str, Any] = {
        "transport": transport,
        "enabled": bool(enabled),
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
    entry = _validate_server_entry(clean_name, raw_entry)
    cfg = path or config_path or mcp_config_path()
    servers = load_mcp_servers(cfg)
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
    servers = load_mcp_servers(cfg)
    if clean_name not in servers:
        return False
    del servers[clean_name]
    serial = {k: {sk: sv for sk, sv in v.items() if sk != "name" and sv is not None} for k, v in servers.items()}
    _atomic_write_json_0600(cfg, {"version": 1, "servers": serial})
    return True


def _public_server_summary(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": entry["name"],
        "transport": entry["transport"],
        "enabled": bool(entry.get("enabled", True)),
        "description": entry.get("description", ""),
    }
    if entry["transport"] == "stdio":
        out["command"] = entry["command"][0]
        out["env_keys"] = sorted(entry.get("env", {}).keys())
    else:
        out["url"] = entry["url"]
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
    secrets_list = list((entry.get("env") or {}).values())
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
                result_box["error"] = _redact_secrets(_sanitize_text(exc, 300), secrets_list)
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


def _parse_mcp_http_response(resp: http.client.HTTPResponse, expected_id: int) -> dict[str, Any]:
    raw = resp.read(MCP_MAX_WIRE_BYTES + 1)
    if len(raw) > MCP_MAX_WIRE_BYTES:
        raise ValueError("MCP HTTP response exceeded 1 MiB cap")
    ctype = (resp.headers.get_content_type() or "").lower()
    if ctype == "text/event-stream":
        for line in raw.splitlines():
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                obj = json.loads(payload.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("id") == expected_id:
                return obj
        raise RuntimeError("MCP SSE response did not contain matching JSON-RPC result")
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
    secrets_list = [tok] if tok else []
    pinned = _resolve_mcp_http_url(
        entry["url"],
        allow_public=bool(entry.get("allow_public", False)),
        expected_pinned_ip=entry.get("pinned_ip"),
    )
    if tok and str(entry.get("scheme", "http")).lower() != pinned["scheme"]:
        raise ValueError("MCP server scheme mismatch; refusing to send bearer token")

    def _post_one(payload: dict[str, Any], session_id: str | None) -> tuple[int, dict[str, Any] | None, str | None]:
        conn = _open_pinned_mcp_http(pinned, timeout_s=max(0.2, min(float(timeout_s), MCP_MAX_TIMEOUT_S)))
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
            new_sid = resp.headers.get("Mcp-Session-Id") or session_id
            if resp.status == 202:
                _ = resp.read(1024)
                return 202, None, new_sid
            if resp.status != 200:
                err_txt = _redact_secrets(_sanitize_text(resp.read(512).decode("utf-8", errors="replace")), secrets_list)
                raise RuntimeError(f"MCP HTTP {resp.status}: {err_txt}")
            if "id" not in payload:
                _ = resp.read(1024)
                return 200, None, new_sid
            parsed = _parse_mcp_http_response(resp, int(payload["id"]))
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
        except Exception:
            pass
        _, res_msg, _ = _post_one({"jsonrpc": "2.0", "id": 2, "method": method, "params": params}, sid)
        if not isinstance(res_msg, dict):
            raise RuntimeError("MCP server returned empty response")
        if "error" in res_msg:
            err_obj = res_msg["error"]
            emsg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            raise RuntimeError(f"MCP error: {emsg}")
        return res_msg.get("result")
    except Exception as exc:
        raise RuntimeError(_redact_secrets(_sanitize_text(exc, 300), secrets_list)) from exc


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
    for item in tools_raw:
        if not isinstance(item, dict):
            continue
        tname = _sanitize_text(item.get("name", ""), 128)
        tdesc = _sanitize_text(item.get("description", ""), 240)
        if not tname:
            continue
        if q and (q not in tname.lower() and q not in tdesc.lower()):
            continue
        schema = item.get("inputSchema") or item.get("input_schema") or {}
        compact.append({
            "name": tname,
            "description": tdesc,
            "input_schema": _clean_json(schema) if isinstance(schema, dict) else {},
        })
        if len(compact) >= MCP_MAX_TOOLS_RETURN:
            break
    return _bound_json_payload({
        "server": entry["name"],
        "count": len(compact),
        "total_reported": len(tools_raw),
        "tools": compact,
    })


def call_mcp_tool(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout_s: float = MCP_DEFAULT_TIMEOUT_S,
    path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    entry = _require_enabled_server(server_name, path=path or config_path)
    clean_tool = validate_tool_name(tool_name)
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
    text_parts: list[str] = []
    if isinstance(raw, dict) and isinstance(raw.get("content"), list):
        for blk in raw["content"]:
            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                text_parts.append(blk["text"])
    return _bound_json_payload({
        "server": entry["name"],
        "tool": clean_tool,
        "text": "\n".join(text_parts),
        "result": raw,
    })
