#!/usr/bin/env python3
"""
Opt-in local Web GUI manager and read-only HTTP API server for SandRunes.

Default installs ship CLI + TUI only (0 GUI files installed).
Users explicitly opt in with:
  sandrunes ui install
  sandrunes ui serve

Pure Python 3 standard library -- zero third-party dependencies, zero Electron.
All GET routes are read-only. Chat streaming, Code Mode and offline dictation (/api/stt/*)
accept bounded same-origin POSTs on loopback only.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import hmac
import http.client
import http.cookies
import http.server
import importlib.machinery
import importlib.util
import inspect
import ipaddress
import json
import math
import os
import queue as _queue
import re
import secrets
import select
import shlex
import socket
import stat
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable

UI_VERSION = "6.0.0"
UI_MAX_BUNDLE_BYTES = 280 * 1024
INDEX_FILENAME = "index.html"
MANIFEST_FILENAME = "manifest.json"

# Code Mode (Pi-style typed `sr` SDK) HTTP surface.
CODE_SDK_ROUTE = "/api/code/sdk"
CODE_EXEC_ROUTE = "/api/code/exec"
CODE_AGENT_ROUTE = "/api/code/agent"
CODE_POST_ROUTES = frozenset({CODE_EXEC_ROUTE, CODE_AGENT_ROUTE})
CODE_MAX_BODY_BYTES = 64 * 1024
CODE_DEFAULT_TIMEOUT_S = 10.0
CODE_TIMEOUT_MAX_S = 60.0
CODE_AGENT_DEFAULT_TURNS = 6
CODE_AGENT_MAX_TURNS = 12
CODE_DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
CODE_SHORT_FIELD_MAX_LEN = 256
CODE_SESSION_ID_MAX_LEN = 128
CODE_EXEC_FIELDS = frozenset({"code", "timeout_s", "allow_chat", "allow_mcp", "server_url", "session_id"})
CODE_AGENT_FIELDS = frozenset({"goal", "server_url", "model", "max_turns", "timeout_s", "allow_chat", "allow_mcp", "session_id"})
CODE_MODULE_FILENAME = "code_mode.py"
CODE_MODULE_REQUIRED_FUNCS = ("get_sdk_manifest", "build_default_host_handlers", "execute_code", "run_agent_loop")
_CODE_MODULE_FALLBACK_DIRS: tuple[str, ...] = (
    "/usr/share/sandrune/python/tools/sandrune",
    "/opt/sandrune/share/sandrune/python/tools/sandrune",
)
_POST_ONLY_ROUTES = CODE_POST_ROUTES | frozenset({
    "/api/chat/stream", "/api/peers", "/api/mcp", "/api/mesh/control",
    "/api/fleet/failover-drill", "/api/auth/login", "/api/auth/logout",
})
_STT_ROUTES = frozenset({"/api/stt/start", "/api/stt/chunk", "/api/stt/close"})
_CHAT_FIELDS = frozenset({
    "server_url", "peer_id", "route", "model", "system", "prompt",
    "auto_code", "history", "session_id", "max_turns", "timeout_s", "allow_chat", "allow_mcp",
    "temperature", "top_p", "max_tokens",
})
_PEER_FIELDS = frozenset({
    "action", "address", "name", "token", "control_token", "beacon_port", "target", "pairing_uri",
})
_MCP_FIELDS = frozenset({
    "action", "name", "transport", "url", "token", "allow_public", "read_only",
    "description", "query", "timeout_s",
})
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
UTILITY_CHAT_ROLE_TOKENS: tuple[str, ...] = ("d1-", "d1_", "reranker", "bge-reranker", "compaction")
UI_CSP_HEADER = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self' http://127.0.0.1:* http://localhost:*; "
    "base-uri 'none'; frame-ancestors 'self'; form-action 'none'"
)

_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}\Z)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z"
)
_ALIAS_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CLI_MODULE_CACHE: Any = None
_SANDRUNE_COMMON_CACHE: Any = None
_CLI_LOAD_LOCK = threading.Lock()
_CODE_LOAD_LOCK = threading.Lock()
_MODULE_LOCKS: dict[str, threading.Lock] = {}
_MODULE_LOCKS_GUARD = threading.Lock()


def _lock_for(name: str) -> threading.Lock:
    with _MODULE_LOCKS_GUARD:
        return _MODULE_LOCKS.setdefault(name, threading.Lock())


def reject_control_chars(value: str, label: str, *, allow_source_whitespace: bool = False) -> str:
    allowed_ws = ("\n", "\r", "\t") if allow_source_whitespace else ()
    if any((ord(c) < 32 and c not in allowed_ws) or ord(c) == 127 for c in value):
        raise ValueError(f"{label} contains disallowed control characters")
    return value


class CodeModeUnavailable(RuntimeError):
    """Raised when the optional code_mode.py SDK module is missing or incompatible."""


class _RequestError(Exception):
    """Control-flow error for JSON routes carrying an HTTP status and JSON body."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.payload = {"error": error, "detail": detail}


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def _import_local_module(name: str) -> Any:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    return __import__(name)


def _code_mode_search_dirs() -> list[str]:
    dirs = [str(Path(__file__).resolve().parent)]
    env_dir = os.environ.get("SANDRUNE_PYTHON_DIR", "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
        dirs.extend([str(base / "tools" / "sandrune"), str(base)])
    dirs.extend(_CODE_MODULE_FALLBACK_DIRS)
    return dirs


def _check_code_mode_interface(mod: Any) -> Any:
    missing = [fn for fn in CODE_MODULE_REQUIRED_FUNCS if not callable(getattr(mod, fn, None))]
    if missing:
        raise CodeModeUnavailable(f"{CODE_MODULE_FILENAME} is missing required function(s): {', '.join(missing)}")
    return mod


def _load_code_mode() -> Any:
    """Lazily load code_mode.py; raises CodeModeUnavailable (HTTP 503) when unusable."""
    mod = sys.modules.get("code_mode")
    if mod is not None:
        return _check_code_mode_interface(mod)
    with _CODE_LOAD_LOCK:
        mod = sys.modules.get("code_mode")
        if mod is not None:
            return _check_code_mode_interface(mod)
        for cand_dir in _code_mode_search_dirs():
            cand = Path(cand_dir) / CODE_MODULE_FILENAME
            try:
                if not cand.is_file():
                    continue
            except OSError:
                continue
            spec = importlib.util.spec_from_file_location("code_mode", cand)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules["code_mode"] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception as exc:
                sys.modules.pop("code_mode", None)
                print(f"sandrune-ui: {CODE_MODULE_FILENAME} failed to load from {cand}: {exc!r}", file=sys.stderr)
                raise CodeModeUnavailable(
                    f"{CODE_MODULE_FILENAME} failed to load ({type(exc).__name__}); see server log"
                ) from exc
            return _check_code_mode_interface(mod)
    raise CodeModeUnavailable(
        f"{CODE_MODULE_FILENAME} not found; install the SandRunes python tools or set SANDRUNE_PYTHON_DIR"
    )


def _load_sibling_module(
    filename: str, mod_name: str, lock: threading.Lock | None = None, *, register: bool = False, required: bool = False,
) -> Any:
    with (lock or _lock_for(mod_name)):
        for directory in _code_mode_search_dirs():
            path = Path(directory) / filename
            if path.is_file():
                spec = importlib.util.spec_from_file_location(mod_name, path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    if register:
                        sys.modules[spec.name] = module
                    spec.loader.exec_module(module)
                    return module
    if required:
        raise RuntimeError(f"{filename} not found; reinstall the SandRunes python tools")
    return None


@functools.lru_cache(maxsize=1)
def _load_mesh_module() -> Any:
    return _load_sibling_module("mesh.py", "_sandrune_mesh")


def _require_mesh_module() -> Any:
    mod = _load_mesh_module()
    if mod is None:
        raise RuntimeError("Mesh module unavailable")
    return mod


@functools.lru_cache(maxsize=1)
def _load_mesh_router_module() -> Any:
    return _load_sibling_module("mesh_router.py", "_sandrune_mesh_router")


@functools.lru_cache(maxsize=1)
def _load_mesh_split_module() -> Any:
    return _load_sibling_module("mesh_split.py", "_sandrune_mesh_split")


@functools.lru_cache(maxsize=1)
def _load_mesh_node_module() -> Any:
    return _load_sibling_module("mesh_node.py", "_sandrune_mesh_node")


@functools.lru_cache(maxsize=1)
def _load_mesh_bridge_module() -> Any:
    return _load_sibling_module("ui_mesh_bridge.py", "_sandrune_ui_mesh_bridge", register=True, required=True)


@functools.lru_cache(maxsize=1)
def _load_mcp_bridge_module() -> Any:
    return _load_sibling_module("mcp_bridge.py", "_sandrune_mcp_bridge")


@functools.lru_cache(maxsize=1)
def _recognizer_class() -> Any:
    mod = _load_sibling_module("local_stt.py", "local_stt")
    if mod is None:
        raise RuntimeError("Local speech module unavailable")
    return mod.Recognizer


def _new_recognizer() -> Any:
    return _recognizer_class()()


def _load_session_store() -> Any:
    try:
        return _import_local_module("session_store")
    except ImportError as exc:
        print(f"sandrune-ui: session_store unavailable ({type(exc).__name__})", file=sys.stderr)
        return None


def _import_pkg_or_top(name: str) -> Any:
    for loader in (lambda: __import__(f"{__package__}.{name}", fromlist=["*"]) if __package__ else None,
                   lambda: __import__(name)):
        try:
            mod = loader()
            if mod is not None:
                return mod
        except ImportError:
            pass
    return None


def _load_hardware_module() -> Any:
    return _import_pkg_or_top("hardware") or _load_sibling_module("hardware.py", "_sandrune_ui_hardware", register=True)


def _load_sandrune_common() -> Any:
    global _SANDRUNE_COMMON_CACHE
    if _SANDRUNE_COMMON_CACHE is not None:
        return _SANDRUNE_COMMON_CACHE
    mod = _import_pkg_or_top("sandrune_common") or _load_sibling_module("sandrune_common.py", "_sandrune_common_sibling")
    if mod is None:
        raise ImportError(f"cannot locate sandrune_common.py next to {__file__}")
    _SANDRUNE_COMMON_CACHE = mod
    return mod


def _load_cli_probe_module() -> Any:
    """Load the sibling sandrune CLI as a module for live VRAM + GGUF probes (cached)."""
    global _CLI_MODULE_CACHE
    if _CLI_MODULE_CACHE is not None:
        return _CLI_MODULE_CACHE
    with _CLI_LOAD_LOCK:
        if _CLI_MODULE_CACHE is not None:
            return _CLI_MODULE_CACHE
        cli_path = Path(__file__).resolve().parent / "sandrune"
        if not cli_path.is_file():
            return None
        loader = importlib.machinery.SourceFileLoader("_sandrune_cli_probe", str(cli_path))
        spec = importlib.util.spec_from_loader("_sandrune_cli_probe", loader)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_sandrune_cli_probe"] = mod
        loader.exec_module(mod)
        _CLI_MODULE_CACHE = mod
        return mod


_hardware = _load_hardware_module()


def is_local_http_url(url: str) -> bool:
    """SSRF guard: True only for http(s) URLs targeting localhost, 127.0.0.1, or ::1."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
            return False
        if parsed.path not in ("", "/", "/v1", "/v1/"):
            return False
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            return False
        return (parsed.hostname or "").strip().lower() in _LOOPBACK_HOSTS
    except ValueError:
        return False


def _normalize_origin_host(scheme: str, host_hdr: str) -> str:
    host = host_hdr.strip().lower()
    if scheme == "http" and host.endswith(":80"):
        return host[:-3]
    if scheme == "https" and host.endswith(":443"):
        return host[:-4]
    return host


def _parse_host_port(value: str) -> tuple[str, int | None] | None:
    host = value.strip().lower()
    port_num: int | None = None
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return None
        rest = host[end + 1 :]
        if rest:
            if not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
                return None
            port_num = int(rest[1:])
        host = host[1:end]
    elif host.count(":") == 1:
        host, _, port_s = host.partition(":")
        if not (port_s.isascii() and port_s.isdigit()):
            return None
        port_num = int(port_s)
    return host, port_num


def _is_local_host_header(value: str, expected_port: int | None = None) -> bool:
    parsed = _parse_host_port(value)
    if parsed is None:
        return False
    host, port_num = parsed
    if host not in _LOOPBACK_HOSTS:
        return False
    if expected_port is not None and (80 if port_num is None else port_num) != int(expected_port):
        return False
    return True


def default_llama_server_url() -> str:
    env_url = os.environ.get("SANDRUNE_SERVER_URL", "").strip()
    return env_url if is_local_http_url(env_url) else CODE_DEFAULT_SERVER_URL


def configured_llama_server_url() -> str:
    env_url = os.environ.get("SANDRUNE_SERVER_URL", "").strip()
    return env_url if is_local_http_url(env_url) else ""


def _validate_code_timeout(value: Any) -> float:
    return CODE_DEFAULT_TIMEOUT_S if value is None else _validate_bounded_num(value, "timeout_s", 1e-9, CODE_TIMEOUT_MAX_S)


def _validate_code_bool(value: Any, label: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _validate_bounded_str(value: Any, label: str, max_len: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    cleaned = value.strip()
    if len(cleaned) > max_len:
        raise ValueError(f"{label} is too long")
    reject_control_chars(cleaned, label)
    return cleaned or None


def _validate_bounded_num(value: Any, label: str, lo: float, hi: float, *, as_int: bool = False) -> Any:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int if as_int else (int, float))):
        kind = "an integer" if as_int else "a finite number"
        raise ValueError(f"{label} must be {kind} within {lo}..{hi}")
    num = int(value) if as_int else float(value)
    if (not as_int and not math.isfinite(num)) or not lo <= num <= hi:
        kind = "an integer" if as_int else "a finite number"
        raise ValueError(f"{label} must be {kind} within {lo}..{hi}")
    return num


def _validate_local_server_url(value: Any, default: str | None = None) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    url = _validate_bounded_str(value, "server_url", CODE_SHORT_FIELD_MAX_LEN)
    if not url or not is_local_http_url(url):
        raise ValueError("server_url must be an http(s) URL on localhost (127.0.0.1, ::1, or localhost)")
    return url


def _open_local_upstream_conn(
    scheme: str,
    hostname: str | None,
    port: int | None,
    *,
    timeout_s: float,
) -> http.client.HTTPConnection:
    mesh_mod = _load_mesh_module()
    attach_nodelay = getattr(mesh_mod, "_attach_tcp_nodelay", None) if mesh_mod is not None else None
    raw_host = hostname or "127.0.0.1"
    eff_port = port or (443 if scheme == "https" else 80)
    if scheme == "https":
        # Preserve original hostname so TLS SNI and cert validation match localhost.
        conn = http.client.HTTPSConnection(raw_host, eff_port, timeout=timeout_s)
        return attach_nodelay(conn) if callable(attach_nodelay) else conn
    if raw_host.lower() == "localhost":
        conn = http.client.HTTPConnection("127.0.0.1", eff_port, timeout=timeout_s)
        if callable(attach_nodelay):
            conn = attach_nodelay(conn)
        try:
            conn.connect()
            return conn
        except OSError:
            conn.close()
    conn = http.client.HTTPConnection(raw_host, eff_port, timeout=timeout_s)
    return attach_nodelay(conn) if callable(attach_nodelay) else conn


def _validate_code_session_id(value: Any) -> str | None:
    return _validate_bounded_str(value, "session_id", CODE_SESSION_ID_MAX_LEN)


def _validate_code_model(value: Any) -> str | None:
    return _validate_bounded_str(value, "model", CODE_SHORT_FIELD_MAX_LEN)


def _validate_code_source(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string" if isinstance(value, str) else f"{label} must be a string")
    return reject_control_chars(value, label, allow_source_whitespace=True)


def _reject_unknown_fields(body: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(str(k) for k in body if k not in allowed)
    if unknown:
        raise ValueError("unknown field(s): " + ", ".join(sanitize_text(k) for k in unknown))


def build_code_exec_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    _reject_unknown_fields(body, CODE_EXEC_FIELDS)
    return {
        "code": _validate_code_source(body.get("code"), "code"), "timeout_s": _validate_code_timeout(body.get("timeout_s")),
        "allow_chat": _validate_code_bool(body.get("allow_chat"), "allow_chat"), "allow_mcp": _validate_code_bool(body.get("allow_mcp"), "allow_mcp"),
        "server_url": _validate_local_server_url(body.get("server_url")), "session_id": _validate_code_session_id(body.get("session_id")),
    }


def build_code_agent_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    _reject_unknown_fields(body, CODE_AGENT_FIELDS)
    raw_turns = body.get("max_turns")
    max_turns = CODE_AGENT_DEFAULT_TURNS if raw_turns is None else _validate_bounded_num(raw_turns, "max_turns", 1, CODE_AGENT_MAX_TURNS, as_int=True)
    return {
        "goal": _validate_code_source(body.get("goal"), "goal"),
        "server_url": _validate_local_server_url(body.get("server_url"), default=default_llama_server_url()) or CODE_DEFAULT_SERVER_URL,
        "model": _validate_code_model(body.get("model")), "max_turns": max_turns, "timeout_s": _validate_code_timeout(body.get("timeout_s")),
        "allow_chat": _validate_code_bool(body.get("allow_chat"), "allow_chat"), "allow_mcp": _validate_code_bool(body.get("allow_mcp"), "allow_mcp"),
        "session_id": _validate_code_session_id(body.get("session_id")),
    }


def _dict_tolerant(fn: Callable[..., Any]) -> Callable[..., Any]:
    def handler(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            return fn(**args[0])
        return fn(*args, **kwargs)
    return handler


def build_live_host_handlers(
    code_mod: Any,
    provider: Any,
    *,
    server_url: str | None,
    allow_chat: bool,
    allow_mcp: bool = False,
    chat_timeout_s: float = CODE_DEFAULT_TIMEOUT_S,
    deadline_fn: Callable[[], float] | None = None,
) -> dict[str, Callable[..., Any]]:
    """Build SDK-schema-compliant host handlers using code_mode's canonical typed probes."""
    models_dir = getattr(provider, "models_dir", None)
    build_fn = code_mod.build_default_host_handlers
    base = {"server_url": server_url, "allow_chat": allow_chat}
    for extra in (
        {"allow_mcp": allow_mcp, "chat_timeout_s": chat_timeout_s, "models_dir": models_dir, "deadline_fn": deadline_fn},
        {"allow_mcp": allow_mcp, "chat_timeout_s": chat_timeout_s, "models_dir": models_dir},
        {"chat_timeout_s": chat_timeout_s},
        {},
    ):
        try:
            return dict(build_fn(**base, **extra))
        except TypeError:
            continue
    return dict(build_fn(**base))


def sanitize_text(value: Any) -> str:
    if value is None:
        return ""
    return "".join(ch if (ord(ch) >= 32 and ord(ch) != 127) else " " for ch in str(value))


def sanitize_path_display(path: Path) -> str:
    try:
        rel = path.expanduser().resolve().relative_to(Path.home().resolve())
        return sanitize_text(f"~/{rel}" if str(rel) != "." else "~")
    except (ValueError, OSError):
        return sanitize_text(str(path))


def _is_loopback_peer(addr: str) -> bool:
    if not addr:
        return False
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0].strip())
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _is_loopback_bind_host(host: str) -> bool:
    raw = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    return raw.strip().lower() == "localhost" or _is_loopback_peer(raw)


def _peer_half_closed(sock: socket.socket | None) -> bool:
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        return bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def _quote_display_path(disp_path: str) -> str:
    if disp_path == "~":
        return "~"
    if disp_path.startswith("~/"):
        return "~/" + shlex.quote(disp_path[2:])
    return shlex.quote(disp_path)


def _safe_alias_from_name(display_name: str) -> str:
    cleaned = _ALIAS_CLEAN_RE.sub("-", Path(display_name).stem.lower()).strip(".-")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "-")
    return (cleaned if cleaned and cleaned[0].isalnum() else "local-model")[:48]


def validate_host(host: str) -> str:
    reject_control_chars(host, "--host")
    if host.startswith("-"):
        raise ValueError(f"invalid --host {host!r} (cannot start with '-')")
    raw = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        ipaddress.ip_address(raw)
        return raw
    except ValueError:
        pass
    if _HOSTNAME_RE.match(host):
        return host
    raise ValueError(f"invalid --host {host!r} (must be valid IPv4, IPv6, or hostname)")


def validate_port(port: int, allow_ephemeral: bool = False) -> int:
    min_port = 0 if allow_ephemeral else 1
    if not isinstance(port, int) or isinstance(port, bool) or port < min_port or port > 65535:
        raise ValueError(f"invalid --port {port!r} (must be {min_port}..65535)")
    return port


def default_ui_dir(prefix: str | None = None) -> Path:
    if prefix is not None:
        reject_control_chars(prefix, "--prefix")
        if not prefix.strip():
            raise ValueError("--prefix must not be empty")
        return Path(prefix).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        reject_control_chars(xdg_data, "XDG_DATA_HOME")
        base = Path(xdg_data).expanduser()
    else:
        base = Path.home() / ".local" / "share"
    return base / "sandrune" / "ui"


def find_bundled_index() -> Path | None:
    here = Path(__file__).resolve().parent
    for cand in (
        here / "ui_assets" / INDEX_FILENAME,
        here.parent / "share" / "sandrune" / "ui_assets" / INDEX_FILENAME,
        Path("/usr/share/sandrune/ui_assets") / INDEX_FILENAME,
        Path("/opt/sandrune/share/sandrune/ui_assets") / INDEX_FILENAME,
    ):
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    _load_sandrune_common().atomic_write_bytes(target, payload, mode=0o644, refuse_symlink=True)


def _read_regular_file_nofollow(path: Path, max_bytes: int | None = None) -> bytes:
    if path.is_symlink():
        raise OSError(f"Refusing to follow symlink: {path.name}")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Not a regular file: {path.name}")
        chunks: list[bytes] = []
        total = 0
        while True:
            to_read = 65536 if max_bytes is None else min(65536, max_bytes - total)
            if to_read <= 0:
                break
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _ui_status_dict(ui_dir: Path, status: str, *, installed: bool, verified: bool = False, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "installed": installed, "verified": verified, "status": status,
        "install_dir": sanitize_path_display(ui_dir), "install_dir_abs": str(ui_dir),
    }
    out.update(extra)
    return out


def ui_status(prefix: str | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    idx_p, man_p = ui_dir / INDEX_FILENAME, ui_dir / MANIFEST_FILENAME
    if ui_dir.is_symlink():
        return _ui_status_dict(ui_dir, "corrupt", installed=True, error="Refusing symlinked UI install directory.")
    if not any((idx_p.exists(), idx_p.is_symlink(), man_p.exists(), man_p.is_symlink())):
        return _ui_status_dict(ui_dir, "not_installed", installed=False, hint="Run 'sandrunes ui install' to install the opt-in web GUI (< 280 KB, zero Electron).")
    if idx_p.is_symlink() or man_p.is_symlink():
        return _ui_status_dict(ui_dir, "corrupt", installed=True, error="Refusing symlinked UI asset or manifest. Remove the symlink or run 'sandrunes ui uninstall' before 'sandrunes ui install'.")
    if not idx_p.is_file() or not man_p.is_file():
        return _ui_status_dict(ui_dir, "corrupt", installed=True, error="Incomplete installation (missing index.html or manifest.json). Run 'sandrunes ui install' to repair.")
    try:
        raw_html = _read_regular_file_nofollow(idx_p, max_bytes=UI_MAX_BUNDLE_BYTES + 1)
        manifest = json.loads(_read_regular_file_nofollow(man_p, max_bytes=65536).decode("utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return _ui_status_dict(ui_dir, "corrupt", installed=True, error=f"Failed to read UI installation: {sanitize_text(exc)}")
    actual_sha = sha256_bytes(raw_html)
    expected_sha = str(manifest.get("sha256", "")) if isinstance(manifest, dict) else ""
    size_ok, sha_ok = (0 < len(raw_html) < UI_MAX_BUNDLE_BYTES), (bool(expected_sha) and actual_sha == expected_sha)
    out = _ui_status_dict(
        ui_dir, "installed" if (size_ok and sha_ok) else "corrupt", installed=True, verified=(size_ok and sha_ok),
        bundle_bytes=len(raw_html), sha256=actual_sha, expected_sha256=expected_sha,
        version=sanitize_text(manifest.get("version", UI_VERSION)) if isinstance(manifest, dict) else UI_VERSION,
    )
    if not size_ok:
        out["error"] = f"Bundle size {len(raw_html)} bytes violates limit (< {UI_MAX_BUNDLE_BYTES} bytes)"
    elif not sha_ok:
        out["error"] = "SHA-256 verification failed; run 'sandrunes ui install' to reinstall cleanly."
    return out


def _is_unsafe_uninstall_target(ui_dir: Path) -> bool:
    try:
        resolved = ui_dir.resolve()
    except OSError:
        resolved = ui_dir
    unsafe = {Path("/"), Path("/usr"), Path("/etc"), Path("/var"), Path("/opt"), Path("/tmp")}
    try:
        unsafe.add(Path.home().resolve())
    except OSError:
        pass
    return resolved in unsafe


def _assert_safe_ui_dir(ui_dir: Path, verb: str) -> None:
    if ui_dir.is_symlink():
        raise ValueError(f"Refusing to {verb} UI through symlinked directory: {sanitize_path_display(ui_dir)}")
    if _is_unsafe_uninstall_target(ui_dir):
        raise ValueError(f"Refusing to {verb} UI in protected path: {sanitize_path_display(ui_dir)}")


def ui_install(prefix: str | None = None, source_index: Path | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    _assert_safe_ui_dir(ui_dir, "install")
    if (ui_dir / INDEX_FILENAME).is_symlink() or (ui_dir / MANIFEST_FILENAME).is_symlink():
        raise ValueError("Refusing to overwrite symlinked UI files in target directory.")
    src = source_index if source_index is not None else find_bundled_index()
    if src is None or not src.is_file():
        raise FileNotFoundError("Bundled SandRunes web GUI asset (ui_assets/index.html) not found.")
    raw_html = src.read_bytes()
    if not raw_html or len(raw_html) >= UI_MAX_BUNDLE_BYTES:
        raise ValueError("Bundled index.html is empty" if not raw_html else f"Bundled index.html ({len(raw_html)} bytes) exceeds max limit ({UI_MAX_BUNDLE_BYTES} bytes)")
    manifest = {"version": UI_VERSION, "index_file": INDEX_FILENAME, "size_bytes": len(raw_html), "sha256": sha256_bytes(raw_html), "installed_at": int(time.time())}
    _atomic_write_bytes(ui_dir / INDEX_FILENAME, raw_html)
    _atomic_write_bytes(ui_dir / MANIFEST_FILENAME, (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8"))
    verified = ui_status(prefix=str(ui_dir))
    if not verified.get("verified"):
        raise RuntimeError(f"Post-install SHA-256 verification failed: {verified.get('error', 'unknown error')}")
    return verified


def ui_uninstall(prefix: str | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    _assert_safe_ui_dir(ui_dir, "uninstall")
    if not ui_dir.exists():
        return {"removed": False, "status": "not_installed", "install_dir": sanitize_path_display(ui_dir), "install_dir_abs": str(ui_dir)}
    removed_any = False
    for p in (ui_dir / INDEX_FILENAME, ui_dir / MANIFEST_FILENAME):
        if p.is_file() or p.is_symlink():
            p.unlink()
            removed_any = True
    for tmp in ui_dir.glob(".*.tmp.*"):
        try:
            if tmp.is_file():
                tmp.unlink()
        except OSError:
            pass
    try:
        ui_dir.rmdir()
        removed_any = True
    except OSError:
        pass
    return {"removed": removed_any, "status": "uninstalled" if removed_any else "not_installed", "install_dir": sanitize_path_display(ui_dir), "install_dir_abs": str(ui_dir)}


def _enrich_chat_eligibility(item: dict[str, Any]) -> dict[str, Any]:
    copy = dict(item)
    util = _is_utility_chat_node(copy)
    copy["is_utility"] = util
    copy["chat_eligible"] = not util
    return copy


class LiveProbeProvider:
    """Read-only live telemetry provider backed by real SandRunes host probes."""

    def __init__(
        self,
        ui_meta: dict[str, Any],
        models_dir: str | None = None,
        cache_dir: Path | None = None,
        evolve_dir: Path | None = None,
        control_state_path: Path | None = None,
    ) -> None:
        self.ui_meta, self.models_dir, self.cache_dir, self.evolve_dir, self.control_state_path = dict(ui_meta), models_dir, cache_dir, evolve_dir, control_state_path
        self._cached_vk = self._cached_local_entries = self._cached_peers = self._cached_topo = self._router = None
        self._cached_vk_at = self._cached_local_entries_at = self._cached_peers_at = self._cached_topo_at = 0.0
        self._cached_evolve = None
        self._cached_evolve_at = 0.0
        self._vk_lock, self._entries_lock, self._peers_lock, self._topo_lock, self._router_lock, self._evolve_lock = (threading.Lock() for _ in range(6))

    def _clear_mesh_caches(self) -> None:
        with self._peers_lock:
            self._cached_peers, self._cached_peers_at = None, 0.0
        with self._topo_lock:
            self._cached_topo, self._cached_topo_at = None, 0.0

    def get_router(self) -> Any:
        with self._router_lock:
            if self._router is None:
                rmod = _load_mesh_router_module()
                if rmod is not None:
                    kwargs: dict[str, Any] = {}
                    if self.control_state_path is not None and "control_state_path" in inspect.signature(
                        rmod.MeshRouter.__init__
                    ).parameters:
                        kwargs["control_state_path"] = self.control_state_path
                    self._router = rmod.MeshRouter(**kwargs)
            return self._router

    def _get_vulkan(self, tui: Any) -> Any:
        with self._vk_lock:
            now = time.monotonic()
            if self._cached_vk is None or (now - self._cached_vk_at) > 30.0:
                self._cached_vk = tui.get_vulkan_info()
                self._cached_vk_at = now
            return self._cached_vk

    def _get_status_ui_meta(self) -> dict[str, Any]:
        return {"version": sanitize_text(self.ui_meta.get("version", UI_VERSION)), "bundle_bytes": int(self.ui_meta.get("bundle_bytes", 0)), "sha256": sanitize_text(self.ui_meta.get("sha256", ""))}

    def get_status(self) -> dict[str, Any]:
        tui, ui_info = _hardware, self._get_status_ui_meta()
        if tui is None:
            return {"service": "sandrune-ui", "timestamp": time.time(), "platform": sys.platform, "host_online": True, "vulkan": {"device": "unknown", "driver": "unknown", "api": "unknown", "coopmat_status": "OFF"}, "memory": {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0, "safe_budget_gib": 8.0}, "thermal": {"ac_online": None, "system_w": None, "heatpipe_w": None, "fan_rpms": []}, "units": [], "ui": ui_info}
        mem, th, vk, units = tui.get_mem_info(), tui.get_thermal_info(), self._get_vulkan(tui), tui.get_systemd_units()
        return {
            "service": "sandrune-ui", "timestamp": round(time.time(), 3), "platform": sys.platform, "host_online": True, "ui": ui_info,
            "vulkan": {"device": sanitize_text(vk.device), "driver": sanitize_text(vk.driver), "api": sanitize_text(vk.api), "subgroup_size": int(vk.subgroup_size), "coopmat_live": bool(vk.coopmat_live), "coopmat_status": sanitize_text(vk.coopmat_status), "push_descriptor": bool(vk.push_descriptor), "peak_bw_gbs": vk.peak_bw_gbs, "error": sanitize_text(vk.error) if vk.error else None},
            "memory": {"total_gib": round(mem.total_gib, 3), "available_gib": round(mem.available_gib, 3), "used_gib": round(mem.used_gib, 3), "safe_budget_gib": round(mem.safe_budget_gib, 3), "swap_total_gib": round(mem.swap_total_gib, 3), "swap_used_gib": round(mem.swap_used_gib, 3)},
            "thermal": {"ac_online": th.ac_online, "system_w": round(th.system_w, 2) if th.system_w is not None else None, "heatpipe_w": round(th.heatpipe_w, 2) if th.heatpipe_w is not None else None, "fan_rpms": [int(r) for r in th.fan_rpms]},
            "units": [{"name": sanitize_text(u.name), "load": sanitize_text(u.load), "active": sanitize_text(u.active), "sub": sanitize_text(u.sub), "description": sanitize_text(u.description)} for u in units],
        }

    def get_models(self) -> dict[str, Any]:
        tui = _hardware
        if tui is None:
            return {"memory": {"total_gib": 0.0, "available_gib": 0.0, "safe_budget_gib": 8.0}, "model_dirs": [], "models": []}
        mem, dirs = tui.get_mem_info(), tui.resolve_model_dirs(self.models_dir)
        models_out = [
            {"display_name": sanitize_text(m.display_name), "path_display": (disp := sanitize_path_display(m.path)),
             "size_bytes": int(m.size_bytes), "size_gib": round(m.size_gib, 3), "tag": sanitize_text(m.tag), "shards_note": sanitize_text(m.shards_note),
             "advise_cmd": f"sandrunes advise {(q := _quote_display_path(disp))}", "serve_cmd": f"sandrunes serve {q} --alias {_safe_alias_from_name(m.display_name)} --port 8080 --foreground"}
            for m in tui.scan_models(dirs, mem)
        ]
        return {"memory": {"total_gib": round(mem.total_gib, 3), "available_gib": round(mem.available_gib, 3), "safe_budget_gib": round(mem.safe_budget_gib, 3)}, "model_dirs": [sanitize_path_display(d) for d in dirs], "models": models_out}

    def _get_evolve_cached(self, tui: Any) -> Any:
        with self._evolve_lock:
            now = time.monotonic()
            if self._cached_evolve is None or (now - self._cached_evolve_at) > 2.0:
                self._cached_evolve = tui.collect_evolve_summary(cache_dir=self.cache_dir, evolve_dir=self.evolve_dir)
                self._cached_evolve_at = time.monotonic()
            return self._cached_evolve

    def get_evolve(self) -> dict[str, Any]:
        tui = _hardware
        if tui is None:
            return {"has_runs": False, "receipt_count": 0, "floor_pct": 99.0, "goal_pct": 99.9, "climb_history": [], "entries": []}
        ev = self._get_evolve_cached(tui)
        rnd = lambda v: round(v, 3) if v is not None else None
        return {
            "has_runs": bool(ev.has_runs), "receipt_count": int(ev.receipt_count), "latest_source": sanitize_text(ev.latest_source), "device": sanitize_text(ev.device),
            "total_candidates": int(ev.total_candidates), "eligible_candidates": int(ev.eligible_candidates), "failing_candidates": int(ev.failing_candidates),
            "replay_coverage": ev.replay_coverage, "held_out_coverage": ev.held_out_coverage, "tests_passed": int(ev.tests_passed), "tests_failed": int(ev.tests_failed),
            "best_speedup_pct": rnd(ev.best_speedup_pct), "best_regime": sanitize_text(ev.best_regime), "best_roof_pct": rnd(ev.best_roof_pct),
            "floor_pct": float(tui.FLOOR_PCT), "goal_pct": float(tui.GOAL_PCT), "climb_history": [round(float(x), 3) for x in ev.climb_history],
            "entries": [{"source": sanitize_text(e.source), "regime": sanitize_text(e.regime), "speedup_pct": rnd(e.speedup_pct), "roof_pct": rnd(e.roof_pct), "passed": int(e.passed), "failed": int(e.failed), "note": sanitize_text(e.note)} for e in ev.entries],
        }

    def get_recommend(self, task: str = "general", min_tps: float = 15.0, ctx: int = 8192, top: int = 3, kv_type: str = "auto") -> dict[str, Any]:
        mr = _import_local_module("model_recommender")
        status = self.get_status()
        vk_st, mem_st = status.get("vulkan") or {}, status.get("memory") or {}
        device_name = str(vk_st.get("device") or "unknown")
        vk_stub = {"device": device_name, "driver": str(vk_st.get("driver") or ""), "coopmat": bool(vk_st.get("coopmat_live")), "int_dot": vk_st.get("int_dot"), "all_devices": vk_st.get("all_devices") or [], "selected_id": vk_st.get("selected_id")}
        mem_stub = {"total": float(mem_st.get("total_gib") or 0.0), "available": float(mem_st.get("available_gib") or 0.0)}
        if mem_st.get("vram_total_gib") is not None:
            vram_guard = {"backend": str(mem_st.get("vram_backend") or "uma"), "total_gib": mem_st.get("vram_total_gib"), "free_gib": mem_st.get("vram_free_gib"), "gtt_free_gib": mem_st.get("gtt_free_gib")}
        else:
            vram_guard = {"backend": "uma", "total_gib": None, "free_gib": None, "gtt_free_gib": None}
            cli_mod = _load_cli_probe_module()
            if cli_mod is not None:
                try:
                    vram_guard = cli_mod.get_live_vram_guard_gib(preferred_device=device_name)
                except Exception as exc:  # noqa: silent-swallow
                    print(f"sandrune-ui: live VRAM guard probe failed: {exc!r}", file=sys.stderr)
        hw = mr.build_hardware_profile(vk=vk_stub, mem=mem_stub, vram_guard=vram_guard, platform_name=sys.platform)
        result = mr.recommend_models(hw, task=task, min_tps=min_tps, ctx=ctx, kv_type=kv_type, top=top)
        result["local_best"] = self._rank_local_best(mr, hw, min_tps=min_tps, ctx=ctx, kv_type=kv_type)
        return result

    def _rank_local_best(self, model_recommender: Any, hw: Any, *, min_tps: float, ctx: int, kv_type: str) -> dict[str, Any] | None:
        cli_mod = _load_cli_probe_module()
        if cli_mod is None:
            return None
        try:
            discover_fn = getattr(cli_mod, "discover_local_model_entries", None) or cli_mod._discover_local_model_entries  # noqa: SLF001
            with self._entries_lock:
                if self._cached_local_entries is None or (time.monotonic() - self._cached_local_entries_at) > 5.0:
                    kw = {"models_dir": self.models_dir} if "models_dir" in inspect.signature(discover_fn).parameters else {}
                    self._cached_local_entries, self._cached_local_entries_at = list(discover_fn(**kw)), time.monotonic()
                entries = list(self._cached_local_entries)
            return model_recommender.rank_local_models(entries, hw, min_tps=min_tps, ctx=ctx, kv_type=kv_type) if entries else None
        except Exception as exc:  # noqa: silent-swallow
            print(f"sandrune-ui: local model ranking failed: {exc!r}", file=sys.stderr)
            return None

    def get_fleet(self) -> dict[str, Any]:
        tui, machines = _hardware, []
        if tui is not None:
            vk = self._get_vulkan(tui)
            ev = self._get_evolve_cached(tui)
            dev = sanitize_text(vk.device if vk.device and vk.device != "unknown" else "Local Host")
            bw, pct = vk.peak_bw_gbs, ev.best_roof_pct
            txt = (f"Reference DRAM bandwidth is {bw:.1f} GB/s. " + (f"Latest evolution receipt reports {pct:.1f}% of roof." if pct is not None else "Run a local memory-roof probe to measure roof percentage.")) if bw is not None else "Live local telemetry active. Run 'sandrunes doctor' or 'sandrunes bench' to measure local memory bandwidth."
            machines.append({"id": "local", "name": f"Local ({dev})", "short": dev[:16], "device": dev, "is_local": True, "roof": bw, "records": [{"kernel": "live", "bw_gbs": bw, "roof_pct": round(pct, 2) if pct is not None else None, "slc": False}], "title": f"Local host: {dev}.", "text": txt, "summary": f"Local \u00b7 {dev}" + (f" \u00b7 DRAM ref {bw:.1f} GB/s" if bw else "")})
            for ref in tui.REFERENCE_FLEET:
                recs = [{"kernel": sanitize_text(ref["kernel"]), "bw_gbs": ref["bw_gbs"], "roof_pct": ref["roof_pct"], "slc": bool(ref["slc"])}]
                if ref["name"] == "Steam Deck":
                    recs.append({"kernel": "CPU q8_0", "bw_gbs": None, "roof_pct": 99.4, "slc": False})
                elif ref["name"] == "Apple M4 Air":
                    recs.extend([{"kernel": "q3_K", "bw_gbs": 107.8, "roof_pct": None, "slc": True}, {"kernel": "CPU", "bw_gbs": 92.6, "roof_pct": None, "slc": False}])
                machines.append({"id": _safe_alias_from_name(str(ref["name"])), "name": sanitize_text(ref["name"]), "short": sanitize_text(ref["short"]), "device": sanitize_text(ref["device"]), "is_local": False, "roof": ref["roof_gbs"], "records": recs, "title": sanitize_text(f"{ref['name']} ({ref['device']})."), "text": sanitize_text(ref["note"]), "summary": sanitize_text(f"{ref['device']} \u00b7 {ref['note']}")})
        return {"machines": machines, "slc_note": "*SLC marks effective rates assisted by the system-level cache."}

    def get_peers(self, *, refresh: bool = False) -> dict[str, Any]:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            return {"peers": [], "count": 0, "service_type": "_sandrune._tcp"}
        now = time.monotonic()
        with self._peers_lock:
            cached = list(self._cached_peers) if self._cached_peers is not None else None
            age = now - self._cached_peers_at
        # Rate-limit forced refreshes; never hold _peers_lock across network I/O.
        if cached is not None and ((not refresh and age < 15.0) or (refresh and age < 3.0)):
            peers = cached
        else:
            peers = mesh_mod.discover_mesh_peers(include_mdns=True, include_tailnet=True, include_local=True, timeout_s=0.9, mdns_timeout_s=0.4)
            with self._peers_lock:
                self._cached_peers, self._cached_peers_at = list(peers), time.monotonic()
        enriched = [_enrich_chat_eligibility(p) for p in peers]
        return {"peers": enriched, "count": len(enriched), "service_type": mesh_mod.MESH_SERVICE_TYPE}

    def add_peer(self, address: str, *, name: str | None = None, token: str | None = None, control_token: str | None = None, beacon_port: int | None = None) -> dict[str, Any]:
        mesh_mod = _require_mesh_module()
        ep = mesh_mod.parse_mesh_target(address)
        saved = mesh_mod.save_mesh_peer(ep["host"], ep["port"], name=name, scheme=ep["scheme"], token=token, control_token=control_token, beacon_port=beacon_port)
        self._clear_mesh_caches()
        return saved

    def remove_peer(self, target: str) -> bool:
        removed = _require_mesh_module().remove_mesh_peer(target)
        self._clear_mesh_caches()
        return removed

    def get_mesh_topology(self, *, refresh: bool = False) -> dict[str, Any]:
        mesh_mod, router = _load_mesh_module(), self.get_router()
        ctrl = router.control_state() if router is not None else {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}, "circuit_ttl_s": 30.0}
        kpi = router.hub.kpi_summary() if router is not None else {"active": 0, "window_calls": 0, "ok": 0, "errors": 0, "failovers": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "p50_tps": None, "latest_tps": None, "spark_tps": [], "per_node_ewma_tps": {}, "per_node_stats": {}}
        if mesh_mod is None:
            return {"generated_at": time.time(), "tailscale": {"available": False, "self_ip": None, "online_count": 0, "total_count": 0}, "counts": {"serving": 0, "standby": 0, "rpc_worker": 0, "client_only": 0, "tailnet_other": 0, "offline": 0, "sandrune_total": 0, "total": 0}, "nodes": [], "control": ctrl, "kpi": kpi}
        with self._topo_lock:
            cached, age = self._cached_topo, time.monotonic() - self._cached_topo_at
        if cached is not None and ((not refresh and age < 10.0) or (refresh and age < 2.0)):
            topo = dict(cached)
        else:
            topo = mesh_mod.discover_mesh_topology(include_mdns=True, include_tailnet=True, include_local=True, timeout_s=0.7, mdns_timeout_s=0.35)
            with self._topo_lock:
                self._cached_topo, self._cached_topo_at = dict(topo), time.monotonic()
        disabled, cb_map, per_stats = set(ctrl.get("disabled_nodes") or []), (ctrl.get("circuit_breakers") or {}), (kpi.get("per_node_stats") or {})
        topo.update({"nodes": [{**_enrich_chat_eligibility(n), "drained": (nid := str(n.get("id") or "")) in disabled, "circuit": cb_map.get(nid), "perf": per_stats.get(nid)} for n in topo.get("nodes") or []], "control": ctrl, "kpi": kpi})
        return topo

    def get_mesh_calls(self) -> dict[str, Any]:
        router = self.get_router()
        return {"server_time": "", "active": [], "recent": [], "totals": {}, "control": {}} if router is None else {**router.hub.snapshot_payload(), "control": router.control_state()}

    def get_mesh_placements(self, *, model: str | None = None, weights_gib: float | None = None, n_ctx: int = 8192, kv_type: str = "q8_0", strategy: str = "auto", allow_derp: bool = False, max_nodes: int = 4) -> dict[str, Any]:
        smod = _load_mesh_split_module()
        if smod is None:
            raise RuntimeError("Mesh split planner module unavailable")
        topo = self.get_mesh_topology(refresh=False)
        name, wg = (model or "").strip() or None, weights_gib
        if name and wg is None:
            wg = next((float(m.get("size_gib") or 0.0) or None for m in self.get_models().get("models") or [] if m.get("display_name") == name), None)
        if not name and wg is None:
            name, wg = "example-20GiB-model", 20.0
        spec = smod.estimate_model_requirements(name, weights_gib=wg, n_ctx=n_ctx, kv_type=kv_type, model_name=name, allow_fs_probe=False)
        return smod.plan_mesh_split(topo.get("nodes") or [], spec, strategy=strategy, allow_derp=allow_derp, max_nodes=max_nodes, disabled_ids=set((topo.get("control") or {}).get("disabled_nodes") or []))

    def apply_mesh_control(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action, router = str(payload.get("action") or "").strip().lower(), self.get_router()
        if action in ("drain", "clear_circuit", "set_override", "reset_overrides"):
            if router is None:
                return 503, {"error": "router_unavailable"}
            try:
                return 200, router.apply_control(payload)
            except ValueError as exc:
                return 400, {"error": "invalid_request", "detail": sanitize_text(exc)}
        beacon_routes = {"model_start": "/v1/node/model/start", "model_stop": "/v1/node/model/stop", "model_swap": "/v1/node/model/swap", "set_node_role": "/v1/node/role", "rpc_start": "/v1/node/rpc/start", "rpc_stop": "/v1/node/rpc/stop"}
        if action not in beacon_routes:
            return 400, {"error": "invalid_action", "detail": f"Unknown mesh control action: {sanitize_text(action)}"}
        node_id = str(payload.get("node_id") or "").strip()
        if not node_id:
            return 400, {"error": "invalid_request", "detail": "node_id is required"}
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            return 503, {"error": "mesh_unavailable"}
        node = next((n for n in self.get_mesh_topology(refresh=False).get("nodes") or [] if node_id in (n.get("id"), n.get("node_id"))), None)
        if node is None:
            return 404, {"error": "node_not_found", "detail": "Target mesh node not found"}
        if not node.get("control_enabled"):
            return 403, {"error": "control_disabled", "detail": "Remote node beacon does not have control enabled"}
        try:
            pinned = mesh_mod.resolve_and_pin_mesh_host(str(node["host"]), int(node.get("beacon_port") or mesh_mod.MESH_NODE_DEFAULT_PORT), scheme=str(node.get("scheme", "http")))
        except ValueError as exc:
            return 400, {"error": "invalid_node_host", "detail": sanitize_text(exc)}
        ctrl_token, quarantined, _ = _load_mesh_bridge_module().resolve_control_token_for_node(node, pinned, mesh_mod, node_mod=_load_mesh_node_module())
        if quarantined:
            return 403, {"error": "token_quarantined", "detail": "Saved control token quarantined (IP/scheme mismatch)"}
        if not ctrl_token:
            return 401, {"error": "control_token_required", "detail": "Save node --control-token with `sandrunes peers --add` first"}
        fwd_keys = {"model_start": ("model", "port", "alias", "ctx", "kv_type"), "model_swap": ("model", "port", "alias", "ctx", "kv_type"), "model_stop": ("port",), "rpc_start": ("port", "use_cache", "device", "threads")}
        fwd = {"role_mode": str(payload.get("role_mode") or "auto")} if action == "set_node_role" else {k: payload[k] for k in fwd_keys.get(action, ()) if payload.get(k) is not None}
        try:
            code, body = mesh_mod._http_post_json_pinned(pinned, beacon_routes[action], fwd, token=ctrl_token, timeout_s=15.0)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return 502, {"error": "beacon_unreachable", "detail": sanitize_text(exc)}
        with self._topo_lock:
            self._cached_topo, self._cached_topo_at = None, 0.0
        if router is not None:
            router.hub.publish("topology", {"refresh": True})
        return code, (body if isinstance(body, dict) else {"ok": 200 <= code < 300})

    def resolve_mesh_peer(self, peer_id: str, *, trusted_only: bool = False) -> dict[str, Any]:
        mesh_mod = _require_mesh_module()
        if not getattr(mesh_mod, "is_valid_peer_selector", mesh_mod.is_valid_peer_id)(peer_id):
            raise ValueError("invalid peer_id")
        try:
            return mesh_mod.resolve_peer_for_chat(peer_id, self.get_peers(refresh=False).get("peers") or [], trusted_only=trusted_only)
        except ValueError:
            return mesh_mod.resolve_peer_for_chat(peer_id, self.get_peers(refresh=True).get("peers") or [], trusted_only=trusted_only)


def _is_utility_chat_node(node: dict[str, Any]) -> bool:
    """Return True for utility endpoints (System-1 d1, reranker, compaction) excluded from chat."""
    mesh_mod = _load_mesh_module()
    if mesh_mod is not None and callable(getattr(mesh_mod, "is_utility_chat_node", None)):
        return bool(mesh_mod.is_utility_chat_node(node))
    if not isinstance(node, dict):
        return False
    if node.get("chat_eligible") is False or node.get("is_utility") is True:
        return True
    role_tag = str(node.get("role_tag") or node.get("utility_role") or "").strip().lower()
    if role_tag in ("utility", "systemone", "reranker", "compaction"):
        return True
    name_low = str(node.get("name") or "").strip().lower()
    active_low = str(node.get("active_model") or "").strip().lower()
    models = [str(m).strip().lower() for m in (node.get("models") or []) if m]
    if any(t and any(tok in t for tok in UTILITY_CHAT_ROLE_TOKENS) for t in (name_low, active_low)):
        return True
    return bool(models) and all(any(tok in m for tok in UTILITY_CHAT_ROLE_TOKENS) for m in models)


def _read_router_token() -> str | None:
    tok_path = Path.home() / ".config" / "sandrune" / "router.token"
    if not tok_path.is_file():
        return None
    try:
        return tok_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _resolve_smart_router_candidate(
    mesh_mod: Any, bridge_mod: Any, *, model_name: str, topo_nodes: list[dict[str, Any]], allow_tailnet: bool,
) -> Any | None:
    req_model = "auto" if str(model_name or "").strip().lower() in ("", "local", "auto", "default") else str(model_name)
    env_url = (os.environ.get("SANDRUNE_SMART_ROUTER_URL") or "").strip()
    host, port, scheme, token, name = "", 8088, "http", None, "smart-router"
    if env_url:
        parsed = urllib.parse.urlsplit(env_url)
        if parsed.hostname:
            host, port, scheme, token = parsed.hostname, int(parsed.port or (443 if parsed.scheme == "https" else 80)), (parsed.scheme or "http"), _read_router_token()
    else:
        topo_ids = {str(n.get("id") or "") for n in topo_nodes}
        for sp in (mesh_mod.load_saved_peers() if hasattr(mesh_mod, "load_saved_peers") else []):
            if (int(sp.get("port") or 0) == 8088 or "router" in str(sp.get("name") or "").lower()) and sp.get("token") and (allow_tailnet or sp.get("id") in topo_ids):
                host, port, scheme, token, name = str(sp.get("host") or ""), int(sp.get("port") or 8088), str(sp.get("scheme") or "http"), str(sp.get("token")), str(sp.get("name") or "smart-router")
                break
        if not host and allow_tailnet and (tok_val := _read_router_token()):
            host, token = (mesh_mod.detect_local_tailnet_ip() if hasattr(mesh_mod, "detect_local_tailnet_ip") else None) or "127.0.0.1", tok_val
    if not host:
        return None
    try:
        pinned = mesh_mod.resolve_and_pin_mesh_host(host, port, scheme=scheme)
    except (ValueError, TypeError, OSError):
        return None
    pinned["name"], pinned["link_mode"] = name, ("self" if host in _LOOPBACK_HOSTS else "direct")
    return bridge_mod.AutoRouteCandidate(pinned=pinned, target=urllib.parse.urlsplit(pinned["base_url"]), token=token, node_id=pinned["id"], name=name, link_mode=pinned["link_mode"], model=req_model)


def _resolve_host_for_model(routed_model: str, topo_nodes: list[dict[str, Any]], fallback_host: str) -> str:
    needle = (routed_model or "").strip().lower()
    if needle:
        for n in topo_nodes:
            if not isinstance(n, dict) or _is_utility_chat_node(n):
                continue
            am = str(n.get("active_model") or "").strip().lower()
            ms = [str(m).strip().lower() for m in (n.get("models") or []) if m]
            if am == needle or needle in ms:
                return str(n.get("name") or n.get("host") or fallback_host)
    return fallback_host


def _require_str_field(body: dict[str, Any], key: str, msg: str | None = None, *, allow_none: bool = False) -> str | None:
    val = body.get(key)
    if val is None and allow_none:
        return None
    if not isinstance(val, str) or (not allow_none and not val.strip()):
        raise ValueError(msg or (f"{key} must be a string" if allow_none else f"{key} is required"))
    return val


def _query_str(qs: dict[str, list[str]], key: str, default: str = "") -> str:
    return (qs.get(key) or [default])[0].strip()


def _query_bool(qs: dict[str, list[str]], key: str) -> bool:
    return _query_str(qs, key, "0").lower() in ("1", "true", "yes")


class _SandruneUIHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, server_address: tuple[str, int], index_html: bytes, provider: LiveProbeProvider,
        *, allow_tailnet: bool = False, auth_token: str | None = None,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in str(server_address[0]) else socket.AF_INET
        self.stt_lock, self.stt_sessions = threading.Lock(), {}
        self.index_html, self.index_html_gz = index_html, gzip.compress(index_html, compresslevel=6)
        self.index_etag = '"' + hashlib.sha256(index_html).hexdigest()[:16] + '"'
        self._api_cache_lock, self._api_cache = threading.Lock(), {}
        self.provider, self.allow_tailnet, self.auth_token = provider, bool(allow_tailnet), auth_token
        mesh_mod = _load_mesh_module() if self.allow_tailnet else None
        self.tailnet_dns_name: str | None = mesh_mod.detect_self_tailnet_dns() if (self.allow_tailnet and mesh_mod is not None) else None
        self._tailnet_dns_lock, self._tailnet_dns_checked_at = threading.Lock(), time.monotonic()
        self.token_store = _load_mesh_bridge_module().SessionTokenStore()
        self._shutdown_event = threading.Event()
        super().__init__(server_address, _SandruneUIRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def get_tailnet_dns_name(self) -> str | None:
        if not self.allow_tailnet or self.tailnet_dns_name is not None:
            return self.tailnet_dns_name if self.allow_tailnet else None
        if time.monotonic() - self._tailnet_dns_checked_at < 60.0:
            return None
        with self._tailnet_dns_lock:
            if self.tailnet_dns_name is not None or time.monotonic() - self._tailnet_dns_checked_at < 60.0:
                return self.tailnet_dns_name
            self._tailnet_dns_checked_at = time.monotonic()
            mesh_mod = _load_mesh_module()
            if mesh_mod is None:
                return None
            try:
                self.tailnet_dns_name = mesh_mod.detect_self_tailnet_dns()
            except Exception as exc:
                print(f"sandrune-ui: tailnet MagicDNS detection failed: {type(exc).__name__}", file=sys.stderr)
                return None
            return self.tailnet_dns_name

    def make_session_cookie(self) -> str:
        return self.token_store.make_cookie()

    def verify_session_cookie(self, value: str) -> bool:
        return bool(self.auth_token) and self.token_store.verify_cookie(value)

    def revoke_session_cookie(self, value: str) -> None:
        self.token_store.revoke_cookie(value)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        super().shutdown()

    def feed_stt(self, token: str, pcm: bytes) -> tuple[int, dict[str, Any]]:
        expired = 404, {"error": "stt_expired"}
        with self.stt_lock:
            session = self.stt_sessions.get(token)
        if session is None:
            return expired
        decoder, _, decode_lock = session
        with decode_lock:
            with self.stt_lock:
                if token not in self.stt_sessions:
                    return expired
            try:
                result = decoder.feed(pcm)
            except Exception as exc:
                with self.stt_lock:
                    self.stt_sessions.pop(token, None)
                    counts = getattr(self, "stt_error_counts", None)
                    if counts is None:
                        counts = {}
                        self.stt_error_counts = counts
                    cls_name = type(exc).__name__
                    counts[cls_name] = counts.get(cls_name, 0) + 1
                return 503, {"error": "local_unavailable"}
            with self.stt_lock:
                if token not in self.stt_sessions:
                    return expired
                self.stt_sessions[token] = (decoder, time.monotonic(), decode_lock)
            return 200, result

    def service_actions(self) -> None:
        if self.stt_lock.acquire(blocking=False):
            try:
                now = time.monotonic()
                for token, (_, last, _) in list(self.stt_sessions.items()):
                    if now - last > 120:
                        del self.stt_sessions[token]
            finally:
                self.stt_lock.release()


class _SandruneUIRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_headers(self, status_code: int, pairs: tuple[tuple[str, str], ...], extra: dict[str, str] | None = None) -> None:
        self.send_response(status_code)
        for k, v in pairs:
            self.send_header(k, v)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()

    def _send_bytes(self, status_code: int, content_type: str, body: bytes, head_only: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        self._send_headers(status_code, (
            ("Content-Type", content_type), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
            ("Content-Security-Policy", UI_CSP_HEADER), ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "SAMEORIGIN"), ("Referrer-Policy", "no-referrer"),
        ), extra_headers)
        if not head_only:
            self.wfile.write(body)

    def _send_json(self, status_code: int, obj: Any, head_only: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self._send_bytes(status_code, "application/json; charset=utf-8", body, head_only=head_only, extra_headers=extra_headers)

    def _send_err(self, status_code: int, error: str, detail: Any = None, *, head_only: bool = False, close: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        if close:
            self.close_connection = True
        payload: dict[str, Any] = {"error": error}
        if detail is not None:
            payload["detail"] = sanitize_text(detail)
        self._send_json(status_code, payload, head_only=head_only, extra_headers=extra_headers)

    def _authorize_json_post(self) -> None:
        self._require_same_origin_json_post()
        auth_err = self._check_tailnet_auth()
        if auth_err is not None:
            raise _RequestError(auth_err[0], auth_err[1]["error"], auth_err[1]["detail"])

    def _invalidate_api_cache(self) -> None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        with srv._api_cache_lock:
            srv._api_cache.clear()

    def _send_cached_json(self, cache_key: str, builder: Callable[[], Any], head_only: bool = False, ttl_s: float = 1.0) -> None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        now = time.monotonic()
        with srv._api_cache_lock:
            hit = srv._api_cache.get(cache_key)
            if hit is not None and (now - hit[0]) < ttl_s:
                self._send_bytes(200, "application/json; charset=utf-8", hit[1], head_only=head_only, extra_headers={"X-Sandrune-Cache": "HIT"})
                return
        body = json.dumps(builder(), sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        with srv._api_cache_lock:
            srv._api_cache[cache_key] = (now, body)
        self._send_bytes(200, "application/json; charset=utf-8", body, head_only=head_only, extra_headers={"X-Sandrune-Cache": "MISS"})

    def _peer_allowed(self) -> bool:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        peer_ip = str(self.client_address[0] or "")
        if _is_loopback_peer(peer_ip):
            return True
        if not srv.allow_tailnet:
            return False
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            return False
        try:
            _canon, transport = mesh_mod.classify_mesh_host(peer_ip.split("%", 1)[0])
        except ValueError:
            return False
        return transport in ("loopback", "tailnet")

    def _host_header_allowed(self, host_hdr: str) -> bool:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        srv_port = getattr(srv, "server_port", None)
        if _is_local_host_header(host_hdr, expected_port=srv_port):
            return True
        if not getattr(srv, "allow_tailnet", False):
            return False
        parsed = _parse_host_port(host_hdr)
        if parsed is None:
            return False
        h, port_num = parsed
        if srv_port is not None and (80 if port_num is None else port_num) != int(srv_port):
            return False
        if h == str(srv.server_address[0]).strip().lower():
            return True
        dns_name = srv.get_tailnet_dns_name()
        return bool(dns_name and h == dns_name)

    def _session_cookie_value(self) -> str | None:
        raw_cookie = self.headers.get("Cookie") or ""
        if not raw_cookie:
            return None
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
            morsel = jar.get("sr_ui_session")
            return morsel.value if morsel is not None else None
        except http.cookies.CookieError:
            return None

    def _throttled_response(self, peer_ip: str, detail: str) -> tuple[int, dict[str, Any]] | None:
        if not self.server.token_store.is_throttled(peer_ip):
            return None
        self.close_connection = True
        return 403, {"error": "login_throttled", "detail": detail, "auth_required": True}

    def _check_tailnet_auth(self) -> tuple[int, dict[str, Any]] | None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        if not getattr(srv, "allow_tailnet", False) or not srv.auth_token:
            return None
        peer_ip = str(self.client_address[0] or "")
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if auth_hdr.startswith("Bearer "):
            throttled = self._throttled_response(peer_ip, "Too many failed auth attempts; wait 60s")
            if throttled is not None:
                return throttled
            provided = auth_hdr[7:].strip()
            if provided and hmac.compare_digest(provided, srv.auth_token):
                srv.token_store.reset_ip(peer_ip)
                return None
            srv.token_store.record_failure(peer_ip)
            return 401, {"error": "auth_required", "auth_required": True, "detail": "UI bearer token required"}
        cookie_val = self._session_cookie_value()
        if cookie_val is not None and srv.verify_session_cookie(cookie_val):
            return None
        return self._throttled_response(peer_ip, "Too many failed auth attempts; wait 60s") or (401, {"error": "auth_required", "auth_required": True, "detail": "UI bearer token required"})

    def _is_tailnet_authenticated(self) -> bool:
        return self._check_tailnet_auth() is None

    def _proxy_local_runner(
        self, method: str, path: str, raw_url: str | None, *, timeout_s: float,
        body_obj: dict[str, Any] | None = None, ok_statuses: tuple[int, ...] = (200,),
    ) -> tuple[int, dict[str, Any]]:
        target_url = _validate_local_server_url(raw_url, default=default_llama_server_url()) or default_llama_server_url()
        base_u = target_url.rstrip("/")
        if base_u.endswith("/v1"):
            base_u = base_u[:-3]
        pt = urllib.parse.urlsplit(base_u)
        conn = _open_local_upstream_conn(pt.scheme, pt.hostname, pt.port, timeout_s=timeout_s)
        headers = {"Accept": "application/json", "Connection": "close"}
        req_bytes: bytes | None = None
        if body_obj is not None:
            req_bytes = json.dumps(body_obj).encode("utf-8")
            headers.update({"Content-Type": "application/json", "Content-Length": str(len(req_bytes))})
        try:
            conn.request(method, f"{pt.path.rstrip('/')}{path}", body=req_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(256 * 1024 + 1)
            if len(raw) > 256 * 1024:
                raise ValueError("upstream_response_too_large")
            if resp.status not in ok_statuses:
                return 502, {"error": "runner_http_error", "detail": f"HTTP {resp.status}"}
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant) if raw.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("upstream_not_object")
            return 200, payload
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve_brand_asset(self, filename: str, content_type: str, head_only: bool) -> None:
        here = Path(__file__).resolve().parent
        brand_name = "sandrune-64.png" if filename == "icon-64.png" else filename
        for cand in (
            here / "ui_assets" / filename,
            here.parent / "share" / "sandrune" / "ui_assets" / filename,
            here.parent.parent / "assets" / "branding" / brand_name,
            Path("/usr/share/sandrune/ui_assets") / filename,
            Path("/opt/sandrune/share/sandrune/ui_assets") / filename,
        ):
            try:
                if cand.is_file() and not cand.is_symlink():
                    data = _read_regular_file_nofollow(cand, max_bytes=65536)
                    if data:
                        self._send_bytes(200, content_type, data, head_only=head_only, extra_headers={"Cache-Control": "public, max-age=86400"})
                        return
            except OSError:
                continue
        self._send_err(404, "not_found", filename, head_only=head_only)

    def _serve_index(self, head_only: bool) -> None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        inm = (self.headers.get("If-None-Match") or "").strip()
        if inm and inm == srv.index_etag:
            self._send_bytes(304, "text/html; charset=utf-8", b"", head_only=True, extra_headers={"ETag": srv.index_etag, "Vary": "Accept-Encoding"})
        elif "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
            self._send_bytes(200, "text/html; charset=utf-8", srv.index_html_gz, head_only=head_only, extra_headers={"Content-Encoding": "gzip", "ETag": srv.index_etag, "Vary": "Accept-Encoding"})
        else:
            self._send_bytes(200, "text/html; charset=utf-8", srv.index_html, head_only=head_only, extra_headers={"ETag": srv.index_etag, "Vary": "Accept-Encoding"})

    def _handle_read(self, head_only: bool = False) -> None:
        if not self._peer_allowed():
            self._send_err(403, "loopback_only", "Requests require a loopback peer", head_only=head_only, close=True)
            return
        if not self._host_header_allowed((self.headers.get("Host") or "").strip().lower()):
            self._send_err(403, "forbidden_host", "Requests require a matching Host header for this port", head_only=head_only)
            return
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path
        if route.startswith("/api/"):
            try:
                self._require_same_origin_request(is_post=False)
            except _RequestError as exc:
                self._send_json(exc.status_code, exc.payload, head_only=head_only)
                return
            if route != "/api/health":
                auth_err = self._check_tailnet_auth()
                if auth_err is not None:
                    self._send_json(auth_err[0], auth_err[1], head_only=head_only)
                    return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
        cached_routes = {
            "/api/status": ("status", srv.provider.get_status), "/api/models": ("models", srv.provider.get_models),
            "/api/fleet": ("fleet", srv.provider.get_fleet),
            "/api/state": ("state", lambda: {"status": srv.provider.get_status(), "models": srv.provider.get_models(), "fleet": srv.provider.get_fleet()}),
        }
        try:
            if route in ("/", "/index.html"):
                self._serve_index(head_only)
            elif route == "/favicon.ico":
                self._serve_brand_asset("favicon.ico", "image/x-icon", head_only)
            elif route == "/icon-64.png":
                self._serve_brand_asset("icon-64.png", "image/png", head_only)
            elif route == "/wordmark-dark.svg":
                self._serve_brand_asset("wordmark-dark.svg", "image/svg+xml", head_only)
            elif route == "/wordmark-light.svg":
                self._serve_brand_asset("wordmark-light.svg", "image/svg+xml", head_only)
            elif route in cached_routes:
                self._send_cached_json(*cached_routes[route], head_only=head_only)
            elif route == "/api/health":
                self._send_json(200, {"ok": True, "service": "sandrune-ui", "version": UI_VERSION, "auth_required": bool(getattr(srv, "allow_tailnet", False) and srv.auth_token), "loopback_client": _is_loopback_peer(self.client_address[0]), "default_server_url": default_llama_server_url(), "configured_server_url": configured_llama_server_url()}, head_only=head_only)
            elif route == "/api/runner/models":
                try:
                    code, payload = self._proxy_local_runner("GET", "/v1/models", _query_str(qs, "server_url") or None, timeout_s=3.0)
                except ValueError as exc:
                    self._send_err(400, "invalid_server_url", exc, head_only=head_only)
                    return
                except Exception as exc:  # noqa: silent-swallow
                    self._send_err(502, "runner_unreachable", type(exc).__name__, head_only=head_only)
                    return
                if code == 200 and "data" not in payload and isinstance(payload.get("models"), list):
                    payload["data"] = [{"id": str(m.get("model") or m.get("name") or "")} for m in payload["models"] if isinstance(m, dict) and (m.get("model") or m.get("name"))]
                self._send_json(code, payload, head_only=head_only)
            elif route == "/api/sessions" or route.startswith("/api/sessions/"):
                ss_mod = _load_session_store()
                if ss_mod is None:
                    self._send_err(503, "session_store_unavailable", head_only=head_only)
                    return
                if route == "/api/sessions":
                    self._send_json(200, {"sessions": ss_mod.list_sessions()}, head_only=head_only)
                    return
                raw_after = _query_str(qs, "after_seq", "0")
                if not raw_after.isdigit():
                    self._send_err(400, "invalid_after_seq", head_only=head_only)
                    return
                try:
                    data = ss_mod.read_session_events(route[len("/api/sessions/"):].strip("/"), after_seq=int(raw_after))
                except ValueError as exc:
                    self._send_err(400, "invalid_session", exc, head_only=head_only)
                    return
                self._send_json(200, data, head_only=head_only)
            elif route == "/api/peers":
                self._send_json(200, srv.provider.get_peers(refresh=_query_bool(qs, "refresh")), head_only=head_only)
            elif route == "/api/mesh/topology":
                self._send_json(200, srv.provider.get_mesh_topology(refresh=_query_bool(qs, "refresh")), head_only=head_only)
            elif route == "/api/mesh/calls":
                self._send_json(200, srv.provider.get_mesh_calls(), head_only=head_only)
            elif route == "/api/mesh/placements":
                raw_wg = _query_str(qs, "weights_gib")
                try:
                    wg, ctx_v, max_n = (float(raw_wg) if raw_wg else None), int(_query_str(qs, "ctx", "8192")), int(_query_str(qs, "max_nodes", "4"))
                except (ValueError, OverflowError):
                    self._send_err(400, "invalid_query_params", head_only=head_only)
                    return
                try:
                    self._send_json(200, srv.provider.get_mesh_placements(model=_query_str(qs, "model") or None, weights_gib=wg, n_ctx=ctx_v, kv_type=_query_str(qs, "kv", "q8_0").lower(), strategy=_query_str(qs, "strategy", "auto").lower(), allow_derp=_query_bool(qs, "allow_derp"), max_nodes=max_n), head_only=head_only)
                except (ValueError, RuntimeError) as exc:
                    self._send_err(400, sanitize_text(exc), head_only=head_only)
            elif route == "/api/constrained-plan":
                try:
                    acfg, cp = _import_local_module("autoconfig_serve"), _import_local_module("constrained_proof")
                    hw, raw_ram = acfg.probe_host_profile(), _query_str(qs, "ram_gib")
                    ram_q, ctx_q = (float(raw_ram) if raw_ram else float(hw.total_ram_gib)), int(_query_str(qs, "ctx", "8192"))
                    if not math.isfinite(ram_q) or not 0 < ram_q <= 4096:
                        raise ValueError("ram_gib must be finite and in (0, 4096]")
                    if not 256 <= ctx_q <= 262144:
                        raise ValueError("ctx must be in [256, 262144]")
                    self._send_json(200, cp.recommend_constrained_matrix(ram_gib=ram_q, is_uma=bool(hw.is_uma), n_ctx=ctx_q, kv_type=_query_str(qs, "kv_type", "q8_0").lower(), hardware_label=hw.label), head_only=head_only)
                except (ValueError, OverflowError, TypeError) as exc:
                    self._send_err(400, "invalid_query_params", exc, head_only=head_only)
                except ImportError as exc:
                    self._send_err(503, "constrained_plan_unavailable", exc, head_only=head_only)
            elif route == "/api/fleet/plan":
                try:
                    fo, w_q = _import_local_module("fleet_orchestrator"), float(_query_str(qs, "weights_gib", "18.0"))
                    if not math.isfinite(w_q) or not 0 < w_q <= 2048:
                        raise ValueError("weights_gib must be finite and in (0, 2048]")
                    topo_nodes, demo_used = self._fleet_planner_nodes(fo, force_demo=_query_bool(qs, "demo"))
                    plan = fo.plan_fleet_execution(topo_nodes, {"weights_gib": w_q}, requested_mode=_query_str(qs, "mode", "auto").lower())
                    self._send_json(200, {**plan, "demo_cluster": demo_used} if isinstance(plan, dict) else plan, head_only=head_only)
                except (ValueError, OverflowError, TypeError) as exc:
                    self._send_err(400, "invalid_fleet_plan", exc, head_only=head_only)
                except ImportError as exc:
                    self._send_err(503, "fleet_planner_unavailable", exc, head_only=head_only)
            elif route == "/api/mesh/stream":
                self._send_bytes(200, "text/event-stream; charset=utf-8", b"", head_only=True) if head_only else self._handle_mesh_sse()
            elif route == "/api/mcp":
                bridge = _load_mcp_bridge_module()
                servers = bridge.list_mcp_servers_public() if bridge is not None else []
                self._send_json(200, {"servers": servers, "count": len(servers)}, head_only=head_only)
            elif route == "/api/evolve":
                self._send_json(200, srv.provider.get_evolve(), head_only=head_only)
            elif route == "/api/recommend":
                try:
                    min_tps, ctx, top = float(_query_str(qs, "min_tps", "15")), int(_query_str(qs, "ctx", "8192")), int(_query_str(qs, "top", "3"))
                except (ValueError, OverflowError):
                    self._send_err(400, "invalid_query_params", head_only=head_only)
                    return
                if not math.isfinite(min_tps) or min_tps <= 0:
                    self._send_err(400, "invalid_query_params", "min_tps must be finite and > 0", head_only=head_only)
                    return
                try:
                    self._send_json(200, srv.provider.get_recommend(task=_query_str(qs, "task", "general").lower(), min_tps=min_tps, ctx=ctx, top=max(1, min(top, 10)), kv_type=_query_str(qs, "kv", "auto").lower()), head_only=head_only)
                except (ValueError, OverflowError) as exc:
                    self._send_err(400, sanitize_text(exc), head_only=head_only)
            elif route == CODE_SDK_ROUTE:
                try:
                    cm = _load_code_mode()
                    manifest = dict(cm.get_sdk_manifest())
                    if hasattr(cm, "sandbox_capabilities"):
                        sb = cm.sandbox_capabilities()
                        manifest["sandbox"], manifest["usable"] = sb, bool(sb.get("usable", False))
                    self._send_json(200, manifest, head_only=head_only)
                except CodeModeUnavailable as exc:
                    self._send_err(503, "code_mode_unavailable", exc, head_only=head_only)
            elif route in _POST_ONLY_ROUTES:
                self._send_err(405, "method_not_allowed", "This route requires POST with a JSON body", head_only=head_only, extra_headers={"Allow": "POST"})
            else:
                self._send_json(404, {"error": "not_found", "path": sanitize_text(route)}, head_only=head_only)
        except Exception as exc:  # noqa: silent-swallow
            print(f"sandrune-ui: 500 {sanitize_text(route)}: {sanitize_text(exc)!r}", file=sys.stderr)
            try:
                self._send_err(500, "internal_error", type(exc).__name__, head_only=head_only)
            except OSError:
                pass

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        del explain
        extra = {"Allow": "GET, HEAD"} if code in (405, 501) else None
        self.close_connection = True
        try:
            self._send_json(
                int(code), {"error": "http_error", "code": int(code), "detail": sanitize_text(message or "Request error")},
                head_only=getattr(self, "command", "") == "HEAD", extra_headers=extra,
            )
        except OSError:
            pass

    def do_GET(self) -> None:
        self._handle_read(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_read(head_only=True)

    def _reject_write(self) -> None:
        self._send_err(405, "method_not_allowed", "Only /api/chat/stream, /api/runner/models, /api/peers, /api/mcp, /api/code/exec, /api/code/agent and /api/stt/* accept POST", extra_headers={"Allow": "GET, HEAD"})

    def _require_same_origin_request(self, *, is_post: bool) -> str:
        label = "POST" if is_post else "API read"
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not self._host_header_allowed(host_hdr):
            raise _RequestError(403, "forbidden_host", f"{'POST' if is_post else 'Requests'} require a matching Host header for this port")
        origin = (self.headers.get("Origin") or "").strip().lower()
        allowed_origins = {f"http://{host_hdr}", f"http://{_normalize_origin_host('http', host_hdr)}"}
        if origin and origin not in allowed_origins:
            raise _RequestError(403, "forbidden_origin", f"Cross-origin {label} is not allowed")
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            raise _RequestError(403, "forbidden_cross_site", f"Cross-site {label} is not allowed")
        return host_hdr

    def _require_same_origin_json_post(self) -> None:
        self._require_same_origin_request(is_post=True)
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise _RequestError(415, "unsupported_media_type", "Content-Type must be application/json")

    def _read_json_object(self, max_bytes: int) -> dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "").strip()
        if not raw_len.isascii() or not raw_len.isdigit():
            raise _RequestError(400, "invalid_content_length", "Content-Length must be a positive integer")
        length = int(raw_len)
        if length <= 0:
            raise _RequestError(400, "empty_body", "Request body must be a JSON object")
        if length > max_bytes:
            raise _RequestError(400, "body_too_large", f"Request body exceeds the {max_bytes} byte limit")
        try:
            raw = self.rfile.read(length)
        except OSError as exc:
            raise _RequestError(400, "read_failed", f"Could not read the request body ({type(exc).__name__})") from exc
        if len(raw) != length:
            raise _RequestError(400, "truncated_body", "Request body is shorter than Content-Length")
        try:
            body = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise _RequestError(400, "invalid_json", f"Body is not valid JSON ({sanitize_text(str(exc))})") from exc
        if not isinstance(body, dict):
            raise _RequestError(400, "invalid_body", "JSON body must be an object")
        return body

    def _guard_json_post(self, max_bytes: int, *, loopback_only: bool, read_body: bool = True) -> dict[str, Any] | None:
        """Shared prologue for JSON POST routes: peer gate, same-origin, tailnet auth, body read."""
        allowed = _is_loopback_peer(self.client_address[0]) if loopback_only else self._peer_allowed()
        if not allowed:
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
            return None
        try:
            self._require_same_origin_json_post()
            auth_err = self._check_tailnet_auth()
            if auth_err is not None:
                raise _RequestError(auth_err[0], auth_err[1]["error"], auth_err[1]["detail"])
            if read_body:
                return self._read_json_object(max_bytes)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return None
        return {}

    def _handle_code_post(self, route: str) -> None:
        if not _is_loopback_peer(self.client_address[0]):
            self._send_err(403, "loopback_only", close=True)
            return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        try:
            self._authorize_json_post()
            body = self._read_json_object(CODE_MAX_BODY_BYTES)
            is_exec = route == CODE_EXEC_ROUTE
            req = build_code_exec_request(body) if is_exec else build_code_agent_request(body)
            code_mod = _load_code_mode()
            exec_deadline = time.monotonic() + float(req["timeout_s"])
            handlers = build_live_host_handlers(
                code_mod, srv.provider, server_url=req["server_url"], allow_chat=req["allow_chat"],
                allow_mcp=req["allow_mcp"], chat_timeout_s=req["timeout_s"],
                deadline_fn=(lambda: exec_deadline) if is_exec else None,
            )
            kw: dict[str, Any] = {"host_handlers": handlers, "timeout_s": req["timeout_s"], "allow_chat": req["allow_chat"], "server_url": req["server_url"], "session_id": req["session_id"]}
            if req["allow_mcp"]:
                kw["allow_mcp"] = True
            receipt = code_mod.execute_code(req["code"], **kw) if is_exec else code_mod.run_agent_loop(req["goal"], model=req["model"], max_turns=req["max_turns"], **kw)
            self._send_json(200, receipt)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
        except CodeModeUnavailable as exc:
            self._send_err(503, "code_mode_unavailable", exc)
        except ValueError as exc:
            self._send_err(400, "invalid_request", exc)
        except Exception as exc:  # noqa: silent-swallow
            print(f"sandrune-ui: 500 {sanitize_text(route)}: {sanitize_text(exc)!r}", file=sys.stderr)
            try:
                self._send_err(500, "internal_error", type(exc).__name__)
            except OSError:
                pass

    def _handle_stt(self, route: str) -> None:
        port = self.server.server_port
        allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        if (self.client_address[0] != "127.0.0.1" or self.server.server_address[0] != "127.0.0.1"
                or not any(self.headers.get_all("Host") == [h] and self.headers.get_all("Origin") == ["http://" + h] for h in allowed_hosts)
                or self.headers.get_all("X-Sandrune-STT") != ["1"] or self.headers.get_all("Content-Type") != ["application/octet-stream"]
                or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            self._send_err(403, "loopback_only", close=True)
            return
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not re.fullmatch("[0-9]{1,5}", lengths[0]):
            self._send_err(400, "invalid_length", close=True)
            return
        size, is_chunk = int(lengths[0]), route == "/api/stt/chunk"
        if size % 2 or size > 32000 or bool(size) != is_chunk:
            self._send_err(400, "invalid_pcm", close=True)
            return
        pcm = self.rfile.read(size)
        if len(pcm) != size:
            self._send_err(400, "truncated_body", close=True)
            return
        token, sessions = self.headers.get("X-STT-Session", ""), self.server.stt_sessions
        status, result = 200, {}
        if route == "/api/stt/start":
            try:
                decoder = _new_recognizer()
            except Exception:  # noqa: silent-swallow
                status, result = 503, {"error": "local_unavailable"}
            else:
                token = secrets.token_urlsafe(24)
                with self.server.stt_lock:
                    if len(sessions) >= 2:
                        del sessions[next(iter(sessions))]
                    sessions[token] = (decoder, time.monotonic(), threading.Lock())
                result = {"session": token}
        elif is_chunk:
            status, result = self.server.feed_stt(token, pcm)
        else:
            with self.server.stt_lock:
                sessions.pop(token, None)
        self._send_json(status, result)

    def _finish_router_call(self, router: Any, call_id: str | None, tel: dict[str, Any], messages: list[dict[str, str]]) -> None:
        if router is None or call_id is None:
            return None
        lat_ms, ttft_ms, comp = (time.monotonic() - tel["t0"]) * 1000.0, tel["ttft_ms"], tel["comp_toks"]
        router.hub.finish_call(
            call_id, status=200, node_id=tel["node_id"], node_name=tel["node_name"], model=tel["model"],
            link_mode=tel["link"], failover=tel["failover"], ttft_ms=ttft_ms, latency_ms=lat_ms,
            tok_per_sec=(comp / max(0.001, (lat_ms - (ttft_ms or 0.0)) / 1000.0)) if comp > 0 else None,
            prompt_tokens=tel["prompt_toks"], completion_tokens=comp, cached_tokens=tel["cached_toks"],
        )
        rmod = _load_mesh_router_module()
        router.record_success(tel["node_id"], prefix_hash=rmod.compute_prefix_hash(messages) if rmod is not None else "", model=tel["model"])
        return None

    def _chat_event(self, event: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(event).encode("ascii") + b"\n\n")
        self.wfile.flush()

    def _handle_mesh_sse(self) -> None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        router = srv.provider.get_router()
        self.close_connection = True
        sub: Any = None
        if router is not None:
            try:
                sub = router.hub.subscribe()
            except RuntimeError as exc:
                if "too_many_sse_subscribers" not in str(exc):
                    raise
                self._send_json(503, {"error": "too_many_sse_subscribers"})
                return
        self._send_headers(200, (
            ("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-store"),
            ("X-Accel-Buffering", "no"), ("X-Content-Type-Options", "nosniff"),
        ))
        if router is None or sub is None:
            try:
                self.wfile.write(b"event: snapshot\ndata: {}\n\n")
                self.wfile.flush()
            except OSError:
                return
            return
        try:
            snap = {**router.hub.snapshot_payload(), "control": router.control_state()}
            self.wfile.write(b"event: snapshot\ndata: " + json.dumps(snap, ensure_ascii=True).encode("ascii") + b"\n\n")
            self.wfile.flush()
            while not srv._shutdown_event.is_set() and not _peer_half_closed(self.connection):
                try:
                    ev_type, payload = sub.get(timeout=5.0)
                    self.wfile.write(f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n".encode("ascii"))
                    self.wfile.flush()
                except _queue.Empty:
                    if _peer_half_closed(self.connection):
                        break
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
        except OSError:
            return
        finally:
            router.hub.unsubscribe(sub)

    def _handle_auth_login(self) -> None:
        if not self._peer_allowed():
            self._send_err(403, "loopback_only", close=True)
            return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        try:
            self._require_same_origin_json_post()
            body = self._read_json_object(4096)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return
        if not getattr(srv, "allow_tailnet", False) or not srv.auth_token:
            self._send_json(200, {"ok": True, "auth_required": False})
            return
        peer_ip = str(self.client_address[0] or "")
        throttled = self._throttled_response(peer_ip, "Too many failed login attempts; wait 60s")
        if throttled is not None:
            self._send_json(throttled[0], throttled[1])
            return
        tok = str(body.get("token") or "").strip()
        if not tok or not hmac.compare_digest(tok, srv.auth_token):
            srv.token_store.record_failure(peer_ip)
            self._send_json(401, {"error": "invalid_token", "auth_required": True})
            return
        srv.token_store.reset_ip(peer_ip)
        self._send_json(200, {"ok": True, "authenticated": True}, extra_headers={"Set-Cookie": f"sr_ui_session={srv.make_session_cookie()}; HttpOnly; SameSite=Strict; Path=/"})

    def _handle_auth_logout(self) -> None:
        if not self._peer_allowed():
            self._send_err(403, "loopback_only", close=True)
            return
        try:
            self._require_same_origin_request(is_post=True)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return
        cookie_val = self._session_cookie_value()
        if cookie_val is not None:
            self.server.revoke_session_cookie(cookie_val)
        self._send_json(200, {"ok": True, "authenticated": False}, extra_headers={"Set-Cookie": "sr_ui_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"})

    def _handle_mesh_control_post(self) -> None:
        body = self._guard_json_post(16 * 1024, loopback_only=False)
        if body is None:
            return
        self._invalidate_api_cache()
        try:
            self._send_json(*self.server.provider.apply_mesh_control(body))
        except (ValueError, RuntimeError) as exc:
            self._send_err(400, "invalid_request", exc)

    def _fleet_planner_nodes(self, fo_mod: Any, *, force_demo: bool = False) -> tuple[list[Any], bool]:
        if force_demo:
            return list(fo_mod._default_demo_cluster()[0]), True
        norm: list[dict[str, Any]] = []
        for n in (self.server.provider.get_mesh_topology(refresh=False) or {}).get("nodes") or []:
            if not isinstance(n, dict) or str(n.get("role") or "") not in ("serving", "rpc-worker", "standby"):
                continue
            bud = n.get("safe_budget_gib") or n.get("mem_available_gib") or n.get("ram_gib")
            try:
                bud_f = float(bud) if bud is not None else -1.0
            except (TypeError, ValueError):
                continue
            if not math.isfinite(bud_f) or bud_f <= 0.0:
                continue
            rtt_raw = n.get("link_rtt_ms") if n.get("link_rtt_ms") is not None else n.get("latency_ms")
            try:
                rtt_f = float(rtt_raw) if rtt_raw is not None else 1.5
            except (TypeError, ValueError):
                rtt_f = 1.5
            norm.append({"id": str(n.get("id") or n.get("node_id") or n.get("name") or "node"), "name": str(n.get("name") or n.get("id") or "node"), "safe_budget_gib": bud_f, "mem_bw_gbps": float(n.get("mem_bw_gbps") or n.get("peak_bw_gbs") or 40.0), "link_bw_gbps": float(n.get("link_bw_gbps") or 1.0), "link_rtt_ms": rtt_f if (math.isfinite(rtt_f) and rtt_f >= 0.0) else 1.5, "online": bool(n.get("online", True)) and not bool(n.get("drained", False))})
        return (norm, False) if norm else (list(fo_mod._default_demo_cluster()[0]), True)

    def _handle_failover_drill_post(self) -> None:
        body = self._guard_json_post(16 * 1024, loopback_only=False)
        if body is None:
            return
        try:
            _reject_unknown_fields(body, frozenset({"drop_peer_id", "weights_gib", "mode", "demo"}))
            drop_peer = str(body.get("drop_peer_id") or "").strip()
            w_q = float(body.get("weights_gib", 18.0))
            if not math.isfinite(w_q) or w_q <= 0 or w_q > 2048:
                raise ValueError("weights_gib must be finite and in (0, 2048]")
            fo = _import_local_module("fleet_orchestrator")
            topo_nodes, _ = self._fleet_planner_nodes(fo, force_demo=bool(body.get("demo", False)))
            if not drop_peer and topo_nodes:
                first = topo_nodes[0]
                drop_peer = str(getattr(first, "peer_id", None) or (
                    (first.get("peer_id") or first.get("node_id") or first.get("id") or first.get("name"))
                    if isinstance(first, dict) else ""
                ) or "")
            if not drop_peer:
                raise ValueError("drop_peer_id is required")
            rec = fo.run_deterministic_failover_drill(
                topo_nodes, {"weights_gib": w_q}, drop_peer_id=drop_peer,
                requested_mode=str(body.get("mode") or "auto").strip().lower(),
            )
            self._send_json(200, rec)
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            self._send_json(400, {"error": "invalid_failover_drill", "detail": sanitize_text(str(exc))})
        except ImportError as exc:
            self._send_json(503, {"error": "fleet_planner_unavailable", "detail": sanitize_text(str(exc))})

    def _handle_sessions_post(self, route: str) -> None:
        if self._guard_json_post(0, loopback_only=False, read_body=False) is None:
            return
        self._invalidate_api_cache()
        try:
            ss_mod = _load_session_store()
            if ss_mod is None:
                self._send_json(503, {"error": "session_store_unavailable"})
                return
            parts = [p for p in route[len("/api/sessions/"):].split("/") if p]
            if len(parts) != 2 or parts[1] != "events":
                self._send_json(404, {"error": "not_found"})
                return
            body = self._read_json_object(65536)
            _reject_unknown_fields(body, frozenset({"source", "type", "payload"}))
            ev = ss_mod.append_session_event(
                parts[0], str(body.get("source") or "user"), body.get("payload", {}),
                event_type=str(body.get("type") or "message"),
            )
            self._send_json(200, {"ok": True, "event": ev})
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
        except (OSError, ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})

    def _handle_peers_post(self) -> None:
        body = self._guard_json_post(CODE_MAX_BODY_BYTES, loopback_only=False)
        if body is None:
            return
        self._invalidate_api_cache()
        try:
            _reject_unknown_fields(body, _PEER_FIELDS)
            action, provider = str(body.get("action") or "").strip().lower(), self.server.provider
            if action == "add":
                pair_uri, addr, name, token = body.get("pairing_uri"), body.get("address"), body.get("name"), body.get("token")
                if pair_uri is not None and str(pair_uri).strip():
                    ss_mod = _load_session_store()
                    if ss_mod is None:
                        raise RuntimeError("session_store module unavailable for pairing URI")
                    parsed_pair = ss_mod.parse_pairing_uri(str(pair_uri))
                    addr, name, token = parsed_pair["address"], (name or parsed_pair.get("name")), (token or parsed_pair.get("token"))
                if not isinstance(addr, str) or not addr.strip():
                    raise ValueError("address or pairing_uri is required")
                for key, val in (("name", name), ("token", token), ("control_token", body.get("control_token"))):
                    if val is not None and not isinstance(val, str):
                        raise ValueError(f"{key} must be a string")
                bport = body.get("beacon_port")
                if bport is not None and (isinstance(bport, bool) or not isinstance(bport, int)):
                    raise ValueError("beacon_port must be an integer")
                self._send_json(200, {"ok": True, "action": "added", "peer": provider.add_peer(addr, name=name, token=token, control_token=body.get("control_token"), beacon_port=bport)})
                return
            if action == "remove":
                target = _require_str_field(body, "target")
                self._send_json(200, {"ok": True, "action": "removed", "removed": provider.remove_peer(target)})
                return
            raise ValueError("action must be 'add' or 'remove'")
        except (ValueError, RuntimeError) as exc:
            self._send_err(400, "invalid_request", exc)

    def _handle_runner_models_post(self) -> None:
        body = self._guard_json_post(CODE_MAX_BODY_BYTES, loopback_only=True)
        if body is None:
            return
        try:
            _reject_unknown_fields(body, frozenset({"server_url", "action", "model"}))
            action = str(body.get("action") or "").strip().lower()
            if action not in ("load", "unload"):
                raise ValueError("action must be 'load' or 'unload'")
            model = _validate_code_model(body.get("model"))
            if not model:
                raise ValueError("model is required")
            code, payload = self._proxy_local_runner("POST", f"/models/{action}", body.get("server_url"), timeout_s=15.0, body_obj={"model": model}, ok_statuses=(200, 202))
            self._send_json(code, payload if code != 200 else {"ok": True, "action": action, "model": model, "upstream": payload})
        except ValueError as exc:
            self._send_err(400, "invalid_request", exc)
        except (OSError, http.client.HTTPException) as exc:
            self._send_err(502, "runner_unreachable", type(exc).__name__)

    def _handle_mcp_post(self) -> None:
        body = self._guard_json_post(CODE_MAX_BODY_BYTES, loopback_only=True)
        if body is None:
            return
        try:
            _reject_unknown_fields(body, _MCP_FIELDS)
            bridge = _load_mcp_bridge_module()
            if bridge is None:
                self._send_err(503, "mcp_unavailable", "MCP bridge module unavailable")
                return
            action = _require_str_field(body, "action", "action must be a string").strip().lower()  # type: ignore[union-attr]
            if action not in ("add", "remove", "tools"):
                raise ValueError("action must be 'add', 'remove', or 'tools'")
            name = _require_str_field(body, "name")
            if action == "add":
                t_norm = _require_str_field(body, "transport", "transport is required ('http')").strip().lower()  # type: ignore[union-attr]
                if t_norm == "stdio":
                    raise _RequestError(403, "stdio_cli_only", "Registering stdio MCP servers is CLI-only for security (run 'sandrunes mcp add <name> --transport stdio --cmd ...').")
                if t_norm != "http":
                    raise ValueError("Web GUI MCP registration only supports 'http' transport")
                raw_url = _require_str_field(body, "url", "url must be a non-empty string")
                token = _require_str_field(body, "token", allow_none=True)
                desc = _require_str_field(body, "description", allow_none=True) or ""
                saved = bridge.save_mcp_server(name=name, transport="http", url=raw_url, token=token, allow_public=_validate_code_bool(body.get("allow_public"), "allow_public"), read_only=_validate_code_bool(body.get("read_only"), "read_only"), description=desc)
                self._send_json(200, {"ok": True, "action": "added", "server": saved})
                return
            if action == "remove":
                self._send_json(200, {"ok": True, "action": "removed", "removed": bridge.remove_mcp_server(name)})
                return
            query = _require_str_field(body, "query", allow_none=True)
            timeout_s = _validate_code_timeout(body.get("timeout_s")) if body.get("timeout_s") is not None else 15.0
            disc = bridge.discover_mcp_tools(name, query=query, timeout_s=timeout_s)
            tools = disc.get("tools", []) if isinstance(disc, dict) else list(disc or [])
            out: dict[str, Any] = {"ok": True, "server": name, "tools": tools, "count": len(tools)}
            if isinstance(disc, dict):
                if "total_reported" in disc:
                    out["total_reported"] = disc["total_reported"]
                if disc.get("truncated"):
                    out["truncated"] = True
            self._send_json(200, out)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
        except (ValueError, RuntimeError) as exc:
            self._send_err(400, "invalid_request", exc)

    def _validate_chat_history_payload(self, history: Any) -> list[dict[str, str]]:
        if history is None:
            return []
        if not isinstance(history, list):
            raise ValueError("history must be a list of message objects")
        if len(history) > 40:
            raise ValueError("history exceeds maximum of 40 messages")
        cleaned: list[dict[str, str]] = []
        total_chars = 0
        for item in history:
            if not isinstance(item, dict):
                raise ValueError("history items must be JSON objects")
            role, content = item.get("role"), item.get("content")
            if role not in ("user", "assistant"):
                raise ValueError("history role must be 'user' or 'assistant'")
            text = _validate_code_source(content, "history.content") if content != "" else ""
            if len(text) > 16384:
                raise ValueError("history message exceeds 16384 characters")
            total_chars += len(text)
            entry: dict[str, str] = {"role": role, "content": text}
            raw_rc = item.get("reasoning_content")
            if role == "assistant" and isinstance(raw_rc, str) and raw_rc:
                rc_clean = _validate_code_source(raw_rc, "history.reasoning_content")
                if len(rc_clean) > 32768:
                    raise ValueError("history reasoning_content exceeds 32768 characters")
                total_chars += len(rc_clean)
                entry["reasoning_content"] = rc_clean
            if not text and "reasoning_content" not in entry:
                raise ValueError("history.content must be non-empty")
            if total_chars > 65536:
                raise ValueError("history total length exceeds 65536 characters")
            cleaned.append(entry)
        return cleaned

    def _open_chat_upstream(
        self, resolved_peer: dict[str, Any] | None, target: urllib.parse.SplitResult,
        peer_token: str | None, router: Any = None, allow_pool: bool = True,
    ) -> tuple[http.client.HTTPConnection, dict[str, str], Any, bool]:
        req_headers, pool, reused = {"Content-Type": "application/json"}, None, False
        if resolved_peer:
            mesh_mod = _require_mesh_module()
            if resolved_peer.get("pinned_ip"):
                pinned, conn = resolved_peer, None
                acquire_ex = getattr(getattr(router, "pool", None), "acquire_ex", None)
                if allow_pool and callable(acquire_ex):
                    got = acquire_ex(pinned, timeout_s=60)
                    if isinstance(got, tuple):
                        conn, reused = (got[0] if got else None), (bool(got[1]) if len(got) > 1 else True)
                    elif got is not None:
                        conn, reused = got, True
                    if conn is not None:
                        pool = router.pool
                conn = conn if conn is not None else mesh_mod.open_connection_for_pinned(pinned, timeout_s=60)
            else:
                conn, pinned = mesh_mod.open_pinned_mesh_connection(str(resolved_peer["host"]), int(resolved_peer["port"]), scheme=str(resolved_peer.get("scheme", "http")), timeout_s=60)
            if pinned["pinned_ip"] != pinned["host"]:
                req_headers["Host"] = pinned["host_header"]
        else:
            conn = _open_local_upstream_conn(target.scheme, target.hostname, target.port, timeout_s=60)
        if peer_token:
            req_headers["Authorization"] = f"Bearer {peer_token}"
        return conn, req_headers, pool, reused

    @staticmethod
    def _release_chat_upstream(
        pool: Any, pinned: dict[str, Any] | None, conn: http.client.HTTPConnection | None,
        response: http.client.HTTPResponse | None, *, reusable: bool,
    ) -> bool:
        mesh_mod = _load_mesh_module()
        if mesh_mod is not None and hasattr(mesh_mod, "drain_and_release_pooled_conn"):
            return bool(mesh_mod.drain_and_release_pooled_conn(pool, pinned, conn, response, reusable=reusable))
        if conn is None:
            return False
        if response is not None:
            try:
                response.close()
            except OSError:
                pass
        if pool is not None:
            pool.discard(conn)
        else:
            try:
                conn.close()
            except OSError:
                pass
        return False

    def _parse_chat_request(self, body: dict[str, Any], srv: _SandruneUIHTTPServer, router: Any) -> dict[str, Any] | None:
        _reject_unknown_fields(body, _CHAT_FIELDS)
        req_temp = _validate_bounded_num(body.get("temperature"), "temperature", 0.0, 2.0)
        req_top_p = _validate_bounded_num(body.get("top_p"), "top_p", 0.01, 1.0)
        req_max_tokens = _validate_bounded_num(body.get("max_tokens"), "max_tokens", 1, 32768, as_int=True)
        auto_code = _validate_code_bool(body.get("auto_code"), "auto_code")
        allow_chat = _validate_code_bool(body.get("allow_chat"), "allow_chat")
        allow_mcp = _validate_code_bool(body.get("allow_mcp"), "allow_mcp")
        if (auto_code or allow_chat or allow_mcp) and not _is_loopback_peer(self.client_address[0]):
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only", "detail": "Auto Code Mode and MCP execution require a loopback peer"})
            return None
        history_msgs = self._validate_chat_history_payload(body.get("history"))
        raw_peer_id, raw_route = body.get("peer_id"), str(body.get("route") or "").strip().lower()
        model_name = _validate_code_model(body.get("model")) or "local"
        user_system = _validate_code_source(body["system"], "system") if body.get("system") not in (None, "") else None
        prompt_text = _validate_code_source(body.get("prompt"), "prompt")
        req_session_id = _validate_code_session_id(body.get("session_id"))
        timeout_s = _validate_code_timeout(body.get("timeout_s")) if body.get("timeout_s") is not None else 15.0
        raw_turns = body.get("max_turns")
        max_turns = 5 if raw_turns is None else _validate_bounded_num(raw_turns, "max_turns", 1, 8, as_int=True)

        code_mod, session_key, ephemeral_session = None, req_session_id, False
        effective_allow_mcp = bool(allow_mcp and auto_code)
        messages: list[dict[str, str]] = []
        if auto_code:
            code_mod = _load_code_mode()
            bridge = _load_mcp_bridge_module() if effective_allow_mcp else None
            mcp_servers = bridge.list_mcp_servers_public() if bridge is not None else []
            messages.append({"role": "system", "content": code_mod.build_unified_chat_system_prompt(
                user_system, allow_chat=allow_chat, allow_mcp=effective_allow_mcp, mcp_servers=mcp_servers,
            )})
            if session_key is None:
                session_key, ephemeral_session = secrets.token_hex(16), True
        elif user_system is not None:
            messages.append({"role": "system", "content": user_system})
        messages.extend(history_msgs)
        messages.append({"role": "user", "content": prompt_text})

        try:
            bridge_mod = _load_mesh_bridge_module()
        except RuntimeError as exc:
            raise _RequestError(503, "mesh_bridge_unavailable", sanitize_text(str(exc))) from exc

        route_label, failover_label, peer_token = "local", "", None
        resolved_peer: dict[str, Any] | None = None
        local_url: str | None = None
        auto_candidates: list[Any] = []
        auto_primary_name, topo_nodes = "", []
        if raw_peer_id == "__auto__" or (raw_peer_id in (None, "") and raw_route == "auto"):
            route_label = "auto"
            if router is None:
                raise ValueError("Smart fleet router unavailable")
            topo_nodes = list(srv.provider.get_mesh_topology(refresh=False).get("nodes") or [])
            mesh_mod = _load_mesh_module()
            if mesh_mod is None:
                raise ValueError("Mesh module unavailable")
            cands = router.select_candidates([n for n in topo_nodes if not _is_utility_chat_node(n)], messages=messages, requested_model=model_name, route="default")
            auto_candidates = bridge_mod.build_auto_route_candidates(cands, model_name=model_name, mesh_mod=mesh_mod, trusted_only=True)
            smart_cand = _resolve_smart_router_candidate(mesh_mod, bridge_mod, model_name=model_name, topo_nodes=topo_nodes, allow_tailnet=bool(getattr(srv, "allow_tailnet", False)))
            if smart_cand is not None:
                auto_candidates = [smart_cand, *[c for c in auto_candidates if c.node_id != smart_cand.node_id]]
            if not auto_candidates:
                raise ValueError("No eligible trusted serving mesh nodes available")
            auto_primary_name = auto_candidates[0].name
            if len(cands) > 1 and cands[0].get("circuit") and cands[0]["circuit"].get("half_open"):
                failover_label = f"half-open->{auto_primary_name}"
            url = auto_candidates[0].pinned["base_url"]
        elif raw_peer_id not in (None, ""):
            if not isinstance(raw_peer_id, str):
                raise ValueError("peer_id must be a string")
            route_label = "peer"
            resolved_peer = srv.provider.resolve_mesh_peer(raw_peer_id, trusted_only=(auto_code or allow_chat or allow_mcp))
            url, peer_token = resolved_peer["base_url"], resolved_peer.get("token")
        else:
            url = _validate_local_server_url(body.get("server_url"), CODE_DEFAULT_SERVER_URL)
            local_url = url
        node_id = str(resolved_peer.get("id") if resolved_peer else "local")
        node_name = str(resolved_peer.get("name", resolved_peer.get("host")) if resolved_peer else "Local")
        link = str(resolved_peer.get("link_mode", "self") if resolved_peer else "self")
        return {
            "req_temp": req_temp, "req_top_p": req_top_p, "req_max_tokens": req_max_tokens,
            "auto_code": auto_code, "allow_chat": allow_chat, "effective_allow_mcp": effective_allow_mcp,
            "prompt_text": prompt_text, "req_session_id": req_session_id, "session_key": session_key,
            "ephemeral_session": ephemeral_session, "code_mod": code_mod, "timeout_s": timeout_s,
            "max_turns": max_turns, "messages": messages, "route_label": route_label,
            "local_url": local_url, "auto_candidates": auto_candidates, "auto_primary_name": auto_primary_name,
            "topo_nodes": topo_nodes, "resolved_peer": resolved_peer,
            "single_cand": bridge_mod.AutoRouteCandidate(pinned=resolved_peer or {}, target=urllib.parse.urlsplit(url), token=peer_token, node_id=node_id, name=node_name, link_mode=link, model=model_name),
            "tel": {"node_id": node_id, "node_name": node_name, "link": link, "model": model_name, "failover": failover_label, "t0": time.monotonic(), "ttft_ms": None, "comp_toks": 0, "prompt_toks": 0, "cached_toks": 0},
        }

    def _chat_fail(self, streaming: bool, status: int, error: str, detail: str) -> None:
        if streaming:
            self._chat_event({"error": detail})
        else:
            self._send_err(status, error, detail)

    def _connect_chat_turn(
        self, ctx: dict[str, Any], cand_plan: list[Any], router: Any, streaming: bool,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, Any, dict[str, Any] | None, Any] | None:
        route_label = ctx["route_label"]
        req_body: dict[str, Any] = {"messages": ctx["messages"], "stream": True, "stream_options": {"include_usage": True}}
        for key, field in (("temperature", "req_temp"), ("top_p", "req_top_p"), ("max_tokens", "req_max_tokens")):
            if ctx[field] is not None:
                req_body[key] = ctx[field]
        last_fail_msg = "Expected llama-server SSE"
        for c_idx, cand in enumerate(cand_plan):
            c_pinned, payload = (cand.pinned or None), json.dumps({**req_body, "model": cand.model})
            c_conn = c_resp = c_pool = None
            c_failed = False
            for c_attempt in (1, 2):
                try:
                    c_conn, c_headers, c_pool, c_reused = self._open_chat_upstream(c_pinned, cand.target, cand.token, router=router, allow_pool=(c_attempt == 1))
                except (RuntimeError, ValueError) as exc:
                    if isinstance(exc, RuntimeError) and route_label == "auto" and not streaming and c_idx + 1 < len(cand_plan):
                        if router is not None:
                            router.record_failure(cand.node_id, str(exc))
                        c_failed = True
                        break
                    code, err = (500, "mesh_unavailable") if isinstance(exc, RuntimeError) else (400, "invalid_request")
                    self._chat_fail(streaming, code, err, sanitize_text(str(exc)))
                    return None
                try:
                    c_conn.request("POST", "/v1/chat/completions", payload, c_headers)
                    c_resp = c_conn.getresponse()
                    break
                except (OSError, http.client.HTTPException) as exc:
                    self._release_chat_upstream(c_pool, c_pinned, c_conn, None, reusable=False)
                    c_conn = c_pool = None
                    if c_reused and c_attempt == 1:
                        continue
                    if router is not None:
                        router.record_failure(cand.node_id, type(exc).__name__)
                    last_fail_msg, c_failed = f"Upstream error ({type(exc).__name__})", True
                    break
            if c_failed:
                if route_label == "auto" and not streaming and c_idx + 1 < len(cand_plan):
                    continue
                break
            if c_resp is not None and c_resp.status == 200 and c_resp.headers.get_content_type() == "text/event-stream":
                ctx["tel"].update({"node_id": cand.node_id, "node_name": cand.name, "link": cand.link_mode, "model": cand.model})
                if route_label == "auto" and c_idx > 0:
                    ctx["tel"]["failover"] = f"{ctx['auto_primary_name']}->{cand.name}"
                return c_conn, c_resp, c_pool, c_pinned, cand
            status_code = c_resp.status if c_resp is not None else 0
            last_fail_msg = f"Expected llama-server SSE, got HTTP {status_code}"
            self._release_chat_upstream(c_pool, c_pinned, c_conn, c_resp, reusable=False)
            if status_code >= 500 and router is not None:
                router.record_failure(cand.node_id, f"HTTP {status_code}")
            if route_label == "auto" and not streaming and status_code >= 500 and c_idx + 1 < len(cand_plan):
                continue
            break
        self._chat_fail(streaming, 502, "upstream_error", last_fail_msg)
        return None

    def _emit_route_meta(self, response: http.client.HTTPResponse, ctx: dict[str, Any], resolved_peer: dict[str, Any] | None) -> None:
        tel, route_label = ctx["tel"], ctx["route_label"]
        hdr = lambda name: (response.getheader(name) or "").strip()
        rm, rh = hdr("X-Sandrune-Routed-Model"), (hdr("X-Sandrune-Routed-Host") or hdr("X-Mesh-Node"))
        eff_model = rm or (str(resolved_peer.get("active_model") or "") if isinstance(resolved_peer, dict) else "") or tel["model"]
        eff_host = rh or (_resolve_host_for_model(rm, ctx["topo_nodes"], tel["node_name"]) if rm else tel["node_name"])
        if eff_model and eff_model not in ("auto", "local"):
            tel["model"] = eff_model
        if eff_host:
            tel["node_name"] = eff_host
        if route_label != "local" or rm or rh:
            self._chat_event({"route_meta": {"model": sanitize_text(eff_model), "host": sanitize_text(eff_host), "route": route_label, "task_class": sanitize_text(hdr("X-Sandrune-Task-Class")), "router_source": sanitize_text(hdr("X-Sandrune-Router-Source")), "systemone_ms": sanitize_text(hdr("X-Sandrune-SystemOne-Ms")), "complexity": sanitize_text(hdr("X-Sandrune-Complexity")), "failover": sanitize_text(tel["failover"] or "")}})

    def _log_chat_session_events(self, ctx: dict[str, Any], turn_text: str, turn_rc: str, steps_run: int) -> None:
        req_sid = ctx["req_session_id"]
        if req_sid is None:
            return
        ss_mod = _load_session_store()
        if ss_mod is None:
            return
        tel = ctx["tel"]
        try:
            ss_mod.append_session_event(req_sid, "user", {"text": ctx["prompt_text"], "model": tel["model"]})
            ss_mod.append_session_event(req_sid, "router", {"node": tel["node_name"], "link": tel["link"], "failover": tel["failover"] or ""}, event_type="route")
            if turn_rc:
                ss_mod.append_session_event(req_sid, "model:thinking", {"text": turn_rc}, event_type="thinking")
            ss_mod.append_session_event(req_sid, "assistant", {"text": turn_text, "used_code": steps_run > 0, "node": tel["node_name"]})
        except (OSError, ValueError) as exc:
            print(f"sandrune-ui: session log skipped ({type(exc).__name__})", file=sys.stderr)

    def _handle_chat_stream(self) -> None:
        if not self._peer_allowed():
            self._send_err(403, "loopback_only", close=True)
            return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        router = srv.provider.get_router()
        try:
            self._authorize_json_post()
            ctx = self._parse_chat_request(self._read_json_object(CODE_MAX_BODY_BYTES), srv, router)
            if ctx is None:
                return
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return
        except CodeModeUnavailable as exc:
            self._send_err(503, "code_mode_unavailable", exc)
            return
        except ValueError as exc:
            self._send_err(400, "invalid_request", exc)
            return

        streaming, stream_bytes, steps_run = False, 0, 0
        stream_deadline = time.monotonic() + 300.0
        tel, messages, code_mod = ctx["tel"], ctx["messages"], ctx["code_mod"]
        auto_code, session_key = ctx["auto_code"], ctx["session_key"]
        turns_limit = ctx["max_turns"] if auto_code else 1
        call_id = router.hub.start_call(
            route=ctx["route_label"], node_id=tel["node_id"], node_name=tel["node_name"],
            model=tel["model"], priority="P0", client="web-ui", stream=True,
            link_mode=tel["link"], failover=tel["failover"], prompt_preview=ctx["prompt_text"][:96],
        ) if router is not None else None
        gate = getattr(router, "gate", None) if (router is not None and ctx["route_label"] != "local") else None
        gate_held = False
        if gate is not None:
            gate_held = bool(gate.acquire(priority="P0", timeout_s=30.0))
            if not gate_held:
                if call_id is not None:
                    router.hub.finish_call(call_id, status=503, error="router concurrency queue timed out")
                    call_id = None
                self._send_err(503, "router_busy", "Smart fleet router concurrency queue timed out", close=True)
                return
        try:
            for turn_idx in range(1, turns_limit + 1):
                turn_chunks, turn_rc_chunks = [], []
                cand_plan = ctx["auto_candidates"] if (ctx["route_label"] == "auto" and not streaming and ctx["auto_candidates"]) else [ctx["single_cand"]]
                connected = self._connect_chat_turn(ctx, cand_plan, router, streaming)
                if connected is None:
                    return
                conn, response, pool, pool_pinned, _cand = connected
                stream_ok = False
                try:
                    if not streaming:
                        self.close_connection = True
                        self._send_headers(200, (
                            ("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-store"),
                            ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
                            ("Referrer-Policy", "no-referrer"), ("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"),
                        ))
                        streaming = True
                        if auto_code and session_key is not None:
                            self._chat_event({"auto_code": True, "session_id": session_key})
                    self._emit_route_meta(response, ctx, pool_pinned)
                    while True:
                        if time.monotonic() > stream_deadline:
                            raise ValueError("Chat stream exceeded wall-clock deadline")
                        line = response.readline(CODE_MAX_BODY_BYTES + 1)
                        if not line or len(line) > CODE_MAX_BODY_BYTES:
                            raise ValueError("Incomplete or oversized event")
                        stream_bytes += len(line)
                        if stream_bytes > 4 * 1024 * 1024:
                            raise ValueError("Chat stream exceeded total byte cap")
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            stream_ok = True
                            break
                        event = json.loads(data, parse_constant=_reject_json_constant)
                        if not isinstance(event, dict) or "error" in event or not isinstance(event.get("choices"), list):
                            raise ValueError("Invalid chat event")
                        delta = event["choices"][0].get("delta", {}) if event["choices"] else {}
                        out = {k: delta[k] for k in ("reasoning_content", "content") if isinstance(delta.get(k), str)}
                        if "reasoning_content" in out:
                            turn_rc_chunks.append(out["reasoning_content"])
                            if tel["ttft_ms"] is None:
                                tel["ttft_ms"] = (time.monotonic() - tel["t0"]) * 1000.0
                        if "content" in out:
                            if tel["ttft_ms"] is None:
                                tel["ttft_ms"] = (time.monotonic() - tel["t0"]) * 1000.0
                            turn_chunks.append(out["content"])
                            tel["comp_toks"] += 1
                        usage = event.get("usage") or {}
                        if isinstance(usage.get("completion_tokens"), int):
                            out["completion_tokens"] = tel["comp_toks"] = usage["completion_tokens"]
                        if isinstance(usage.get("prompt_tokens"), int):
                            tel["prompt_toks"] = usage["prompt_tokens"]
                        pdet = usage.get("prompt_tokens_details")
                        if isinstance(pdet, dict) and isinstance(pdet.get("cached_tokens"), int):
                            tel["cached_toks"] = pdet["cached_tokens"]
                        if out:
                            self._chat_event(out)
                finally:
                    self._release_chat_upstream(pool, pool_pinned, conn, response, reusable=stream_ok)
                if not auto_code:
                    call_id = self._finish_router_call(router, call_id, tel, messages)
                    self._chat_event({"done": True})
                    return
                turn_text, turn_rc = "".join(turn_chunks), "".join(turn_rc_chunks)
                blocks = (
                    code_mod.extract_tool_python_blocks(turn_text, require_sdk_ref=(steps_run == 0))
                    if (code_mod is not None and callable(getattr(code_mod, "extract_tool_python_blocks", None)))
                    else (code_mod.extract_python_blocks(turn_text) if code_mod is not None else [])
                )
                if not blocks:
                    self._log_chat_session_events(ctx, turn_text, turn_rc, steps_run)
                    call_id = self._finish_router_call(router, call_id, tel, messages)
                    self._chat_event({"done": True, "used_code": steps_run > 0, "session_id": session_key})
                    return
                code, timeout_s = "\n".join(blocks), ctx["timeout_s"]
                self._chat_event({"status": "running_code", "turn": turn_idx})
                step_deadline, chat_url = min(stream_deadline, time.monotonic() + float(timeout_s)), (ctx["local_url"] if ctx["allow_chat"] else None)
                step_handlers = build_live_host_handlers(code_mod, srv.provider, server_url=chat_url, allow_chat=ctx["allow_chat"], allow_mcp=ctx["effective_allow_mcp"], chat_timeout_s=timeout_s, deadline_fn=lambda: step_deadline)
                report = code_mod.execute_code(code, host_handlers=step_handlers, timeout_s=timeout_s, allow_chat=ctx["allow_chat"], allow_mcp=ctx["effective_allow_mcp"], server_url=chat_url, session_id=session_key)
                steps_run += 1
                self._chat_event({"code_step": {"turn": turn_idx, "code": code, "ok": bool(report.get("ok")), "stdout": report.get("stdout", ""), "stderr": report.get("stderr", ""), "result": report.get("result"), "error": report.get("error"), "calls": report.get("calls", []), "duration_ms": report.get("duration_ms", 0.0), "truncated": bool(report.get("truncated", False))}})
                obs_msg = code_mod.format_observation(report) if callable(getattr(code_mod, "format_observation", None)) else "Observation\n" + json.dumps({k: report.get(k) for k in ("error", "stdout", "stderr", "result", "truncated")}, allow_nan=False, separators=(",", ":"))[:8192]
                asst_msg: dict[str, str] = {"role": "assistant", "content": turn_text}
                if turn_rc:
                    asst_msg["reasoning_content"] = turn_rc
                messages.extend([asst_msg, {"role": "user", "content": obs_msg}])
                if turn_idx < turns_limit:
                    self._chat_event({"turn_reset": turn_idx + 1})
            call_id = self._finish_router_call(router, call_id, tel, messages)
            self._chat_event({"error": "maximum turns reached", "done": True, "used_code": steps_run > 0})
        except (OSError, http.client.HTTPException, ValueError, AttributeError, RecursionError) as exc:
            try:
                self._chat_fail(streaming, 502, "upstream_error", f"Local chat stream failed ({type(exc).__name__})")
            except OSError:
                return
        finally:
            if gate_held and gate is not None:
                gate.release()
            if router is not None and call_id is not None:
                router.hub.finish_call(call_id, status=502, error="stream ended or failed")
            if ctx["ephemeral_session"] and code_mod is not None and session_key is not None:
                try:
                    code_mod.clear_session(session_key)
                except (OSError, KeyError, RuntimeError, ValueError) as exc:
                    sys.stderr.write(f"sandrune-ui: clear_session cleanup failed: {type(exc).__name__}\n")

    def do_POST(self) -> None:
        route = urllib.parse.urlsplit(self.path).path
        if route in _STT_ROUTES:
            try:
                self._handle_stt(route)
            except OSError:
                self.close_connection = True
            return
        handler = {
            "/api/auth/login": self._handle_auth_login, "/api/auth/logout": self._handle_auth_logout,
            "/api/chat/stream": self._handle_chat_stream, "/api/mesh/control": self._handle_mesh_control_post,
            "/api/fleet/failover-drill": self._handle_failover_drill_post, "/api/peers": self._handle_peers_post,
            "/api/runner/models": self._handle_runner_models_post, "/api/mcp": self._handle_mcp_post,
        }.get(route)
        if handler is not None:
            handler()
        elif route.startswith("/api/sessions/"):
            self._handle_sessions_post(route)
        elif route in CODE_POST_ROUTES:
            self._handle_code_post(route)
        else:
            self._reject_write()

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_TRACE = _reject_write


def create_ui_server(
    host: str = "127.0.0.1", port: int = 8090, prefix: str | None = None,
    models_dir: str | None = None, allow_ephemeral_port: bool = False,
    cache_dir: Path | None = None, evolve_dir: Path | None = None,
    allow_tailnet: bool = False, auth_token: str | None = None, control_state_path: Path | None = None,
) -> tuple[_SandruneUIHTTPServer, dict[str, Any]]:
    clean_host = validate_host(host)
    if not (_is_loopback_bind_host(clean_host) or allow_tailnet):
        raise ValueError(f"invalid --host {host!r}: SandRunes Web GUI only binds to loopback addresses (127.0.0.1, ::1, localhost)")
    resolved_token: str | None = None
    if allow_tailnet:
        clean_host = _require_mesh_module().resolve_bind_host_ip(clean_host, tailnet_only=True)
        if auth_token == "auto":
            resolved_token = f"sr_ui_{secrets.token_urlsafe(24)}"
        elif auth_token is not None and str(auth_token).strip():
            resolved_token = reject_control_chars(str(auth_token).strip(), "--auth-token")
        else:
            raise ValueError("--tailnet Web GUI requires a non-empty --auth-token (or 'auto')")
    clean_port, st = validate_port(port, allow_ephemeral=allow_ephemeral_port), ui_status(prefix=prefix)
    if not st.get("installed"):
        raise RuntimeError(f"SandRunes opt-in web GUI is not installed (checked {st['install_dir']}). Run 'sandrunes ui install' first.")
    if not st.get("verified"):
        raise RuntimeError(f"SandRunes web GUI integrity check failed: {st.get('error', 'corrupt installation')}. Run 'sandrunes ui install' to reinstall cleanly.")
    html_bytes = _read_regular_file_nofollow(Path(st["install_dir_abs"]) / INDEX_FILENAME, max_bytes=UI_MAX_BUNDLE_BYTES + 1)
    if not (0 < len(html_bytes) < UI_MAX_BUNDLE_BYTES) or sha256_bytes(html_bytes) != str(st.get("expected_sha256") or st.get("sha256") or ""):
        raise RuntimeError("SandRunes web GUI bundle changed during load (SHA-256 mismatch). Run 'sandrunes ui install' to reinstall cleanly.")
    provider = LiveProbeProvider(ui_meta=st, models_dir=models_dir, cache_dir=cache_dir, evolve_dir=evolve_dir, control_state_path=control_state_path)
    return _SandruneUIHTTPServer((clean_host, clean_port), html_bytes, provider, allow_tailnet=allow_tailnet, auth_token=resolved_token), st


def serve_ui(
    host: str = "127.0.0.1", port: int = 8090, prefix: str | None = None, open_browser: bool = False,
    models_dir: str | None = None, allow_tailnet: bool = False, auth_token: str | None = None,
) -> int:
    httpd, st = create_ui_server(host=host, port=port, prefix=prefix, models_dir=models_dir, allow_tailnet=allow_tailnet, auth_token=auth_token, control_state_path=Path.home() / ".config" / "sandrune" / "mesh_control.json")
    bound_host, bound_port = httpd.server_address[:2]
    host_disp = f"[{bound_host}]" if ":" in str(bound_host) else str(bound_host)
    url = f"http://{host_disp}:{bound_port}/"
    print(f"SandRunes opt-in Web GUI v{st.get('version', UI_VERSION)} ({st.get('bundle_bytes', 0)} bytes)")
    if allow_tailnet and httpd.auth_token:
        print(f"Serving token-gated Tailnet UI at {url}  (Ctrl+C to stop)")
        if auth_token is None or auth_token == "auto":
            print(f"Tailnet UI unlock token: {httpd.auth_token}", file=sys.stderr)
    else:
        print(f"Serving read-only UI at {url}  (Ctrl+C to stop)")
        print("Code Mode, /api/chat/stream and /api/stt/* POST routes require same-origin loopback access.")
    try:
        if open_browser:
            try:
                if not webbrowser.open(url, new=2):
                    print(f"sandrune-ui: could not launch browser automatically; open {url}", file=sys.stderr)
            except Exception as exc:  # noqa: silent-swallow
                print(f"sandrune-ui: browser launch skipped ({sanitize_text(exc)}); open {url}", file=sys.stderr)
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopped SandRunes Web GUI.")
    finally:
        httpd.server_close()
    return 0
