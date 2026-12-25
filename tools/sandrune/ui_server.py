#!/usr/bin/env python3
"""
Opt-in local Web GUI manager and read-only HTTP API server for SandRunes.

Default installs ship CLI + TUI only (0 GUI files installed).
Users explicitly opt in with:
  sandrunes ui install
  sandrunes ui serve

Pure Python 3 standard library -- zero third-party dependencies, zero Electron.
All GET routes are read-only. Chat streaming, Code Mode and offline dictation (/api/stt/*) accept bounded
same-origin POSTs on loopback only.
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

_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}\Z)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z"
)
_ALIAS_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CLI_MODULE_CACHE: Any = None
_CLI_LOAD_LOCK = threading.Lock()
_CODE_LOAD_LOCK = threading.Lock()


def reject_control_chars(value: str, label: str, *, allow_source_whitespace: bool = False) -> str:
    allowed_ws = ("\n", "\r", "\t") if allow_source_whitespace else ()
    if any((ord(c) < 32 and c not in allowed_ws) or ord(c) == 127 for c in value):
        raise ValueError(f"{label} contains disallowed control characters")
    return value


class CodeModeUnavailable(RuntimeError):
    """Raised when the optional code_mode.py SDK module is missing or incompatible."""


class _RequestError(Exception):
    """Control-flow error for the Code Mode POST routes carrying an HTTP status and JSON body."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.payload = {"error": error, "detail": detail}


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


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
        raise CodeModeUnavailable(
            f"{CODE_MODULE_FILENAME} is missing required function(s): {', '.join(missing)}"
        )
    return mod


def _load_code_mode() -> Any:
    """Lazily load the optional code_mode SDK module.

    Search order: an already-imported ``code_mode`` module, the repo tool dir,
    ``$SANDRUNE_PYTHON_DIR``, then the system share directories. Raises
    CodeModeUnavailable (mapped to HTTP 503) when nothing usable is found.
    """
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
                print(
                    f"sandrune-ui: {CODE_MODULE_FILENAME} failed to load from {cand}: {exc!r}",
                    file=sys.stderr,
                )
                raise CodeModeUnavailable(
                    f"{CODE_MODULE_FILENAME} failed to load ({type(exc).__name__}); see server log"
                ) from exc
            return _check_code_mode_interface(mod)
    raise CodeModeUnavailable(
        f"{CODE_MODULE_FILENAME} not found; install the SandRunes python tools or set SANDRUNE_PYTHON_DIR"
    )


def is_local_http_url(url: str) -> bool:
    """SSRF guard: True only for http(s) URLs whose host is localhost, 127.0.0.0/8, or ::1."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.query or parsed.fragment:
            return False
        if parsed.path not in ("", "/", "/v1", "/v1/"):
            return False
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            return False
        host = (parsed.hostname or "").strip().lower()
        return host in ("localhost", "127.0.0.1", "::1")
    except ValueError:
        return False


def _normalize_origin_host(scheme: str, host_hdr: str) -> str:
    host = host_hdr.strip().lower()
    if scheme == "http" and host.endswith(":80"):
        return host[:-3]
    if scheme == "https" and host.endswith(":443"):
        return host[:-4]
    return host


def _is_local_host_header(value: str, expected_port: int | None = None) -> bool:
    host = value.strip().lower()
    port_num: int | None = None
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return False
        rest = host[end + 1 :]
        if rest:
            if not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
                return False
            port_num = int(rest[1:])
        host = host[1:end]
    elif host.count(":") == 1:
        host, _, port = host.partition(":")
        if not (port.isascii() and port.isdigit()):
            return False
        port_num = int(port)
    if host not in ("localhost", "127.0.0.1", "::1"):
        return False
    if expected_port is not None:
        effective_port = 80 if port_num is None else port_num
        if effective_port != int(expected_port):
            return False
    return True


def default_llama_server_url() -> str:
    env_url = os.environ.get("SANDRUNE_SERVER_URL", "").strip()
    return env_url if is_local_http_url(env_url) else CODE_DEFAULT_SERVER_URL


def configured_llama_server_url() -> str:
    env_url = os.environ.get("SANDRUNE_SERVER_URL", "").strip()
    return env_url if is_local_http_url(env_url) else ""


def _validate_code_timeout(value: Any) -> float:
    if value is None:
        return CODE_DEFAULT_TIMEOUT_S
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_s must be a number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0.0 or timeout > CODE_TIMEOUT_MAX_S:
        raise ValueError(f"timeout_s must be finite and within (0, {CODE_TIMEOUT_MAX_S:g}]")
    return timeout


def _validate_code_bool(value: Any, label: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _validate_local_server_url(value: Any, default: str | None = None) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if not isinstance(value, str):
        raise ValueError("server_url must be a string")
    url = value.strip()
    if len(url) > CODE_SHORT_FIELD_MAX_LEN:
        raise ValueError("server_url is too long")
    reject_control_chars(url, "server_url")
    if not is_local_http_url(url):
        raise ValueError(
            "server_url must be an http(s) URL on localhost (127.0.0.1, ::1, or localhost)"
        )
    return url


def _validate_code_session_id(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("session_id must be a string")
    session_id = value.strip()
    if len(session_id) > CODE_SESSION_ID_MAX_LEN:
        raise ValueError("session_id is too long")
    reject_control_chars(session_id, "session_id")
    return session_id or None


def _validate_code_model(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("model must be a string")
    model = value.strip()
    if len(model) > CODE_SHORT_FIELD_MAX_LEN:
        raise ValueError("model is too long")
    reject_control_chars(model, "model")
    return model or None


def _validate_code_source(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return reject_control_chars(value, label, allow_source_whitespace=True)


def _reject_unknown_fields(body: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(str(k) for k in body if k not in allowed)
    if unknown:
        raise ValueError("unknown field(s): " + ", ".join(sanitize_text(k) for k in unknown))


def build_code_exec_request(body: Any) -> dict[str, Any]:
    """Validate a /api/code/exec JSON body into typed execute_code() keyword arguments."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    _reject_unknown_fields(body, CODE_EXEC_FIELDS)
    server_url = _validate_local_server_url(body.get("server_url"))
    return {
        "code": _validate_code_source(body.get("code"), "code"),
        "timeout_s": _validate_code_timeout(body.get("timeout_s")),
        "allow_chat": _validate_code_bool(body.get("allow_chat"), "allow_chat"),
        "allow_mcp": _validate_code_bool(body.get("allow_mcp"), "allow_mcp"),
        "server_url": server_url,
        "session_id": _validate_code_session_id(body.get("session_id")),
    }


def build_code_agent_request(body: Any) -> dict[str, Any]:
    """Validate a /api/code/agent JSON body into typed run_agent_loop() keyword arguments."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    _reject_unknown_fields(body, CODE_AGENT_FIELDS)
    max_turns = body.get("max_turns")
    if max_turns is None:
        max_turns = CODE_AGENT_DEFAULT_TURNS
    elif (
        isinstance(max_turns, bool)
        or not isinstance(max_turns, int)
        or not 1 <= max_turns <= CODE_AGENT_MAX_TURNS
    ):
        raise ValueError(f"max_turns must be an integer within 1..{CODE_AGENT_MAX_TURNS}")
    server_url = _validate_local_server_url(body.get("server_url"), default=default_llama_server_url())
    if server_url is None:
        server_url = CODE_DEFAULT_SERVER_URL
    return {
        "goal": _validate_code_source(body.get("goal"), "goal"),
        "server_url": server_url,
        "model": _validate_code_model(body.get("model")),
        "max_turns": max_turns,
        "timeout_s": _validate_code_timeout(body.get("timeout_s")),
        "allow_chat": _validate_code_bool(body.get("allow_chat"), "allow_chat"),
        "allow_mcp": _validate_code_bool(body.get("allow_mcp"), "allow_mcp"),
        "session_id": _validate_code_session_id(body.get("session_id")),
    }


def _dict_tolerant(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a live provider method so SDK handlers may pass args as kwargs or a single dict."""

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
    try:
        handlers: dict[str, Callable[..., Any]] = dict(
            build_fn(
                server_url=server_url,
                allow_chat=allow_chat,
                allow_mcp=allow_mcp,
                chat_timeout_s=chat_timeout_s,
                models_dir=models_dir,
                deadline_fn=deadline_fn,
            )
        )
    except TypeError:
        try:
            handlers = dict(
                build_fn(
                    server_url=server_url,
                    allow_chat=allow_chat,
                    allow_mcp=allow_mcp,
                    chat_timeout_s=chat_timeout_s,
                    models_dir=models_dir,
                )
            )
        except TypeError:
            try:
                handlers = dict(build_fn(server_url=server_url, allow_chat=allow_chat, chat_timeout_s=chat_timeout_s))
            except TypeError:
                handlers = dict(build_fn(server_url=server_url, allow_chat=allow_chat))
    return handlers


def _load_cli_probe_module() -> Any:
    """Load the sibling sandrune CLI as a module for live VRAM + GGUF metadata probes (cached)."""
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
    raw = addr.split("%", 1)[0].strip()
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _is_loopback_bind_host(host: str) -> bool:
    raw = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    if raw.strip().lower() == "localhost":
        return True
    return _is_loopback_peer(raw)


def _peer_half_closed(sock: socket.socket | None) -> bool:
    """True once the client FIN'd its side (EOF readable, nothing pending) so long polls can stop early."""
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def _quote_display_path(disp_path: str) -> str:
    if disp_path == "~":
        return "~"
    if disp_path.startswith("~/"):
        return "~/" + shlex.quote(disp_path[2:])
    return shlex.quote(disp_path)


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
    candidates = [
        here / "ui_assets" / INDEX_FILENAME,
        here.parent / "share" / "sandrune" / "ui_assets" / INDEX_FILENAME,
        Path("/usr/share/sandrune/ui_assets") / INDEX_FILENAME,
        Path("/opt/sandrune/share/sandrune/ui_assets") / INDEX_FILENAME,
    ]
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load_sandrune_common() -> Any:
    """Resolve sandrune_common.py for both package and SourceFileLoader contexts.

    Script-loaded installs (test_ui_code_mode.py loads this file by path) have no
    parent package and no tools dir on sys.path, so fall back to loading the
    sibling module by file location instead of mutating sys.path globally.
    """
    global _SANDRUNE_COMMON_CACHE
    if _SANDRUNE_COMMON_CACHE is not None:
        return _SANDRUNE_COMMON_CACHE
    _sr_common: Any = None
    try:
        from . import sandrune_common as _pk_common

        _sr_common = _pk_common
    except ImportError:
        try:
            import sandrune_common as _top_common

            _sr_common = _top_common
        except ImportError:
            _sr_common = None
    if _sr_common is None:
        sibling = Path(__file__).resolve().parent / "sandrune_common.py"
        spec = importlib.util.spec_from_file_location("_sandrune_common_sibling", sibling)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot locate sandrune_common.py next to {__file__}")
        _sr_common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_sr_common)
    _SANDRUNE_COMMON_CACHE = _sr_common
    return _sr_common


_SANDRUNE_COMMON_CACHE: Any = None


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    _load_sandrune_common().atomic_write_bytes(target, payload, mode=0o644, refuse_symlink=True)


UI_CSP_HEADER = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self' http://127.0.0.1:* http://localhost:*; "
    "base-uri 'none'; "
    "frame-ancestors 'self'; "
    "form-action 'none'"
)


def _read_regular_file_nofollow(path: Path, max_bytes: int | None = None) -> bytes:
    if path.is_symlink():
        raise OSError(f"Refusing to follow symlink: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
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


def ui_status(prefix: str | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    idx_p = ui_dir / INDEX_FILENAME
    man_p = ui_dir / MANIFEST_FILENAME
    if ui_dir.is_symlink():
        return {
            "installed": True,
            "verified": False,
            "status": "corrupt",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
            "error": "Refusing symlinked UI install directory.",
        }
    if not idx_p.exists() and not idx_p.is_symlink() and not man_p.exists() and not man_p.is_symlink():
        return {
            "installed": False,
            "verified": False,
            "status": "not_installed",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
            "hint": "Run 'sandrunes ui install' to install the opt-in web GUI (< 280 KB, zero Electron).",
        }
    if idx_p.is_symlink() or man_p.is_symlink():
        return {
            "installed": True,
            "verified": False,
            "status": "corrupt",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
            "error": "Refusing symlinked UI asset or manifest. Remove the symlink or run 'sandrunes ui uninstall' before 'sandrunes ui install'.",
        }
    if not idx_p.is_file() or not man_p.is_file():
        return {
            "installed": True,
            "verified": False,
            "status": "corrupt",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
            "error": "Incomplete installation (missing index.html or manifest.json). Run 'sandrunes ui install' to repair.",
        }
    try:
        raw_html = _read_regular_file_nofollow(idx_p, max_bytes=UI_MAX_BUNDLE_BYTES + 1)
        manifest = json.loads(_read_regular_file_nofollow(man_p, max_bytes=65536).decode("utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {
            "installed": True,
            "verified": False,
            "status": "corrupt",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
            "error": f"Failed to read UI installation: {sanitize_text(exc)}",
        }
    actual_sha = sha256_bytes(raw_html)
    expected_sha = str(manifest.get("sha256", "")) if isinstance(manifest, dict) else ""
    size_ok = 0 < len(raw_html) < UI_MAX_BUNDLE_BYTES
    sha_ok = bool(expected_sha) and actual_sha == expected_sha
    verified = size_ok and sha_ok
    out: dict[str, Any] = {
        "installed": True,
        "verified": verified,
        "status": "installed" if verified else "corrupt",
        "install_dir": sanitize_path_display(ui_dir),
        "install_dir_abs": str(ui_dir),
        "bundle_bytes": len(raw_html),
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "version": sanitize_text(manifest.get("version", UI_VERSION)) if isinstance(manifest, dict) else UI_VERSION,
    }
    if not size_ok:
        out["error"] = f"Bundle size {len(raw_html)} bytes violates limit (< {UI_MAX_BUNDLE_BYTES} bytes)"
    elif not sha_ok:
        out["error"] = "SHA-256 verification failed; run 'sandrunes ui install' to reinstall cleanly."
    return out


def ui_install(prefix: str | None = None, source_index: Path | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    if ui_dir.is_symlink():
        raise ValueError(f"Refusing to install UI into symlinked directory: {sanitize_path_display(ui_dir)}")
    if _is_unsafe_uninstall_target(ui_dir):
        raise ValueError(f"Refusing to install UI into protected directory: {sanitize_path_display(ui_dir)}")
    if (ui_dir / INDEX_FILENAME).is_symlink() or (ui_dir / MANIFEST_FILENAME).is_symlink():
        raise ValueError("Refusing to overwrite symlinked UI files in target directory.")
    src = source_index if source_index is not None else find_bundled_index()
    if src is None or not src.is_file():
        raise FileNotFoundError(
            "Bundled SandRunes web GUI asset (ui_assets/index.html) not found."
        )
    raw_html = src.read_bytes()
    if len(raw_html) == 0:
        raise ValueError("Bundled index.html is empty")
    if len(raw_html) >= UI_MAX_BUNDLE_BYTES:
        raise ValueError(
            f"Bundled index.html ({len(raw_html)} bytes) exceeds max limit ({UI_MAX_BUNDLE_BYTES} bytes)"
        )

    digest = sha256_bytes(raw_html)
    manifest = {
        "version": UI_VERSION,
        "index_file": INDEX_FILENAME,
        "size_bytes": len(raw_html),
        "sha256": digest,
        "installed_at": int(time.time()),
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    _atomic_write_bytes(ui_dir / INDEX_FILENAME, raw_html)
    _atomic_write_bytes(ui_dir / MANIFEST_FILENAME, manifest_bytes)

    verified = ui_status(prefix=str(ui_dir))
    if not verified.get("verified"):
        raise RuntimeError(
            f"Post-install SHA-256 verification failed: {verified.get('error', 'unknown error')}"
        )
    return verified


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


def ui_uninstall(prefix: str | None = None) -> dict[str, Any]:
    ui_dir = default_ui_dir(prefix)
    if ui_dir.is_symlink():
        raise ValueError(
            f"Refusing to uninstall through symlinked directory: {sanitize_path_display(ui_dir)}"
        )
    if _is_unsafe_uninstall_target(ui_dir):
        raise ValueError(
            f"Refusing to uninstall from protected path: {sanitize_path_display(ui_dir)}"
        )

    idx_p = ui_dir / INDEX_FILENAME
    man_p = ui_dir / MANIFEST_FILENAME
    if not ui_dir.exists():
        return {
            "removed": False,
            "status": "not_installed",
            "install_dir": sanitize_path_display(ui_dir),
            "install_dir_abs": str(ui_dir),
        }

    removed_any = False
    for p in (idx_p, man_p):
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
        # Directory not empty (e.g. user placed other files); leave intact safely.
        pass

    return {
        "removed": removed_any,
        "status": "uninstalled" if removed_any else "not_installed",
        "install_dir": sanitize_path_display(ui_dir),
        "install_dir_abs": str(ui_dir),
    }


def _load_hardware_module() -> Any:
    try:
        from . import hardware as _hw
        return _hw
    except ImportError:
        pass
    try:
        import hardware as _hw
        return _hw
    except ImportError:
        pass
    hw_path = Path(__file__).resolve().parent / "hardware.py"
    if not hw_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_sandrune_ui_hardware", hw_path)
    if spec is None or spec.loader is None:
        return None
    _hw = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_sandrune_ui_hardware", _hw)
    spec.loader.exec_module(_hw)
    return _hw


_hardware = _load_hardware_module()



def _safe_alias_from_name(display_name: str) -> str:
    stem = Path(display_name).stem.lower()
    cleaned = _ALIAS_CLEAN_RE.sub("-", stem).strip(".-")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = "local-model"
    return cleaned[:48]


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
        self.ui_meta = dict(ui_meta)
        self.models_dir = models_dir
        self.cache_dir = cache_dir
        self.evolve_dir = evolve_dir
        self.control_state_path = control_state_path
        self._cached_vk: Any = None
        self._cached_vk_at: float = 0.0
        self._vk_lock = threading.Lock()
        self._cached_local_entries: list[dict[str, Any]] | None = None
        self._cached_local_entries_at: float = 0.0
        self._entries_lock = threading.Lock()
        self._cached_peers: list[dict[str, Any]] | None = None
        self._cached_peers_at: float = 0.0
        self._peers_lock = threading.Lock()
        self._cached_topo: dict[str, Any] | None = None
        self._cached_topo_at: float = 0.0
        self._topo_lock = threading.Lock()
        self._router: Any = None
        self._router_lock = threading.Lock()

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

    def get_status(self) -> dict[str, Any]:
        tui = _hardware
        if tui is None:
            return {
                "service": "sandrune-ui",
                "timestamp": time.time(),
                "platform": sys.platform,
                "host_online": True,
                "vulkan": {"device": "unknown", "driver": "unknown", "api": "unknown", "coopmat_status": "OFF"},
                "memory": {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0, "safe_budget_gib": 8.0},
                "thermal": {"ac_online": None, "system_w": None, "heatpipe_w": None, "fan_rpms": []},
                "units": [],
                "ui": {
                    "version": self.ui_meta.get("version", UI_VERSION),
                    "bundle_bytes": self.ui_meta.get("bundle_bytes", 0),
                    "sha256": self.ui_meta.get("sha256", ""),
                },
            }
        mem = tui.get_mem_info()
        th = tui.get_thermal_info()
        vk = self._get_vulkan(tui)
        units = tui.get_systemd_units()
        return {
            "service": "sandrune-ui",
            "timestamp": round(time.time(), 3),
            "platform": sys.platform,
            "host_online": True,
            "vulkan": {
                "device": sanitize_text(vk.device),
                "driver": sanitize_text(vk.driver),
                "api": sanitize_text(vk.api),
                "subgroup_size": int(vk.subgroup_size),
                "coopmat_live": bool(vk.coopmat_live),
                "coopmat_status": sanitize_text(vk.coopmat_status),
                "push_descriptor": bool(vk.push_descriptor),
                "peak_bw_gbs": vk.peak_bw_gbs,
                "error": sanitize_text(vk.error) if vk.error else None,
            },
            "memory": {
                "total_gib": round(mem.total_gib, 3),
                "available_gib": round(mem.available_gib, 3),
                "used_gib": round(mem.used_gib, 3),
                "safe_budget_gib": round(mem.safe_budget_gib, 3),
                "swap_total_gib": round(mem.swap_total_gib, 3),
                "swap_used_gib": round(mem.swap_used_gib, 3),
            },
            "thermal": {
                "ac_online": th.ac_online,
                "system_w": round(th.system_w, 2) if th.system_w is not None else None,
                "heatpipe_w": round(th.heatpipe_w, 2) if th.heatpipe_w is not None else None,
                "fan_rpms": [int(r) for r in th.fan_rpms],
            },
            "units": [
                {
                    "name": sanitize_text(u.name),
                    "load": sanitize_text(u.load),
                    "active": sanitize_text(u.active),
                    "sub": sanitize_text(u.sub),
                    "description": sanitize_text(u.description),
                }
                for u in units
            ],
            "ui": {
                "version": sanitize_text(self.ui_meta.get("version", UI_VERSION)),
                "bundle_bytes": int(self.ui_meta.get("bundle_bytes", 0)),
                "sha256": sanitize_text(self.ui_meta.get("sha256", "")),
            },
        }

    def get_models(self) -> dict[str, Any]:
        tui = _hardware
        if tui is None:
            return {"memory": {"total_gib": 0.0, "available_gib": 0.0, "safe_budget_gib": 8.0}, "model_dirs": [], "models": []}
        mem = tui.get_mem_info()
        dirs = tui.resolve_model_dirs(self.models_dir)
        entries = tui.scan_models(dirs, mem)
        models_out = []
        for m in entries:
            disp_path = sanitize_path_display(m.path)
            alias = _safe_alias_from_name(m.display_name)
            models_out.append({
                "display_name": sanitize_text(m.display_name),
                "path_display": disp_path,
                "size_bytes": int(m.size_bytes),
                "size_gib": round(m.size_gib, 3),
                "tag": sanitize_text(m.tag),
                "shards_note": sanitize_text(m.shards_note),
                "advise_cmd": f"sandrunes advise {_quote_display_path(disp_path)}",
                "serve_cmd": f"sandrunes serve {_quote_display_path(disp_path)} --alias {alias} --port 8080 --foreground",
            })
        return {
            "memory": {
                "total_gib": round(mem.total_gib, 3),
                "available_gib": round(mem.available_gib, 3),
                "safe_budget_gib": round(mem.safe_budget_gib, 3),
            },
            "model_dirs": [sanitize_path_display(d) for d in dirs],
            "models": models_out,
        }

    def get_evolve(self) -> dict[str, Any]:
        tui = _hardware
        if tui is None:
            return {
                "has_runs": False,
                "receipt_count": 0,
                "floor_pct": 99.0,
                "goal_pct": 99.9,
                "climb_history": [],
                "entries": [],
            }
        ev = tui.collect_evolve_summary(cache_dir=self.cache_dir, evolve_dir=self.evolve_dir)
        return {
            "has_runs": bool(ev.has_runs),
            "receipt_count": int(ev.receipt_count),
            "latest_source": sanitize_text(ev.latest_source),
            "device": sanitize_text(ev.device),
            "total_candidates": int(ev.total_candidates),
            "eligible_candidates": int(ev.eligible_candidates),
            "failing_candidates": int(ev.failing_candidates),
            "replay_coverage": ev.replay_coverage,
            "held_out_coverage": ev.held_out_coverage,
            "tests_passed": int(ev.tests_passed),
            "tests_failed": int(ev.tests_failed),
            "best_speedup_pct": round(ev.best_speedup_pct, 3) if ev.best_speedup_pct is not None else None,
            "best_regime": sanitize_text(ev.best_regime),
            "best_roof_pct": round(ev.best_roof_pct, 3) if ev.best_roof_pct is not None else None,
            "floor_pct": float(tui.FLOOR_PCT),
            "goal_pct": float(tui.GOAL_PCT),
            "climb_history": [round(float(x), 3) for x in ev.climb_history],
            "entries": [
                {
                    "source": sanitize_text(e.source),
                    "regime": sanitize_text(e.regime),
                    "speedup_pct": round(e.speedup_pct, 3) if e.speedup_pct is not None else None,
                    "roof_pct": round(e.roof_pct, 3) if e.roof_pct is not None else None,
                    "passed": int(e.passed),
                    "failed": int(e.failed),
                    "note": sanitize_text(e.note),
                }
                for e in ev.entries
            ],
        }

    def get_recommend(
        self,
        task: str = "general",
        min_tps: float = 15.0,
        ctx: int = 8192,
        top: int = 3,
        kv_type: str = "auto",
    ) -> dict[str, Any]:
        tool_dir = str(Path(__file__).resolve().parent)
        if tool_dir not in sys.path:
            sys.path.insert(0, tool_dir)
        import model_recommender  # noqa: PLC0415

        status = self.get_status()
        vk_st = status.get("vulkan") or {}
        mem_st = status.get("memory") or {}
        device_name = str(vk_st.get("device") or "unknown")
        vk_stub: dict[str, Any] = {
            "device": device_name,
            "driver": str(vk_st.get("driver") or ""),
            "coopmat": bool(vk_st.get("coopmat_live")),
            "int_dot": vk_st.get("int_dot"),
            "all_devices": vk_st.get("all_devices") or [],
            "selected_id": vk_st.get("selected_id"),
        }
        mem_stub = {
            "total": float(mem_st.get("total_gib") or 0.0),
            "available": float(mem_st.get("available_gib") or 0.0),
        }
        vram_guard: dict[str, Any] = {"backend": "uma", "total_gib": None, "free_gib": None, "gtt_free_gib": None}
        if mem_st.get("vram_total_gib") is not None:
            vram_guard["backend"] = str(mem_st.get("vram_backend") or "uma")
            vram_guard["total_gib"] = mem_st.get("vram_total_gib")
            vram_guard["free_gib"] = mem_st.get("vram_free_gib")
            vram_guard["gtt_free_gib"] = mem_st.get("gtt_free_gib")
        else:
            # Query live NVIDIA/AMD VRAM directly when status does not carry VRAM fields.
            cli_mod = _load_cli_probe_module()
            if cli_mod is not None:
                try:
                    vram_guard = cli_mod.get_live_vram_guard_gib(preferred_device=device_name)
                except Exception as exc:
                    print(f"sandrune-ui: live VRAM guard probe failed: {exc!r}", file=sys.stderr)

        hw = model_recommender.build_hardware_profile(
            vk=vk_stub,
            mem=mem_stub,
            vram_guard=vram_guard,
            platform_name=sys.platform,
        )
        result = model_recommender.recommend_models(
            hw, task=task, min_tps=min_tps, ctx=ctx, kv_type=kv_type, top=top
        )
        result["local_best"] = self._rank_local_best(
            model_recommender, hw, min_tps=min_tps, ctx=ctx, kv_type=kv_type
        )
        return result

    def _rank_local_best(
        self,
        model_recommender: Any,
        hw: Any,
        *,
        min_tps: float,
        ctx: int,
        kv_type: str,
    ) -> dict[str, Any] | None:
        """Best already-downloaded GGUF for this host, or None when no local models qualify."""
        cli_mod = _load_cli_probe_module()
        if cli_mod is None:
            return None
        try:
            discover_fn = getattr(cli_mod, "discover_local_model_entries", None) or cli_mod._discover_local_model_entries  # noqa: SLF001
            with self._entries_lock:
                now = time.monotonic()
                if self._cached_local_entries is None or (now - self._cached_local_entries_at) > 5.0:
                    import inspect

                    if "models_dir" in inspect.signature(discover_fn).parameters:
                        self._cached_local_entries = list(discover_fn(models_dir=self.models_dir))
                    else:
                        self._cached_local_entries = list(discover_fn())
                    self._cached_local_entries_at = now
                entries = list(self._cached_local_entries)
            if not entries:
                return None
            return model_recommender.rank_local_models(
                entries, hw, min_tps=min_tps, ctx=ctx, kv_type=kv_type
            )
        except Exception as exc:
            print(f"sandrune-ui: local model ranking failed: {exc!r}", file=sys.stderr)
            return None

    def get_fleet(self) -> dict[str, Any]:
        tui = _hardware
        machines: list[dict[str, Any]] = []
        if tui is not None:
            vk = self._get_vulkan(tui)
            ev = tui.collect_evolve_summary(cache_dir=self.cache_dir, evolve_dir=self.evolve_dir)
            local_dev = sanitize_text(vk.device if vk.device and vk.device != "unknown" else "Local Host")
            local_bw = vk.peak_bw_gbs
            local_pct = ev.best_roof_pct
            machines.append({
                "id": "local",
                "name": f"Local ({local_dev})",
                "short": local_dev[:16],
                "device": local_dev,
                "is_local": True,
                "roof": local_bw,
                "records": [
                    {
                        "kernel": "live",
                        "bw_gbs": local_bw,
                        "roof_pct": round(local_pct, 2) if local_pct is not None else None,
                        "slc": False,
                    }
                ],
                "title": f"Local host: {local_dev}.",
                "text": (
                    f"Reference DRAM bandwidth is {local_bw:.1f} GB/s. "
                    + (f"Latest evolution receipt reports {local_pct:.1f}% of roof." if local_pct is not None else "Run a local memory-roof probe to measure roof percentage.")
                    if local_bw is not None
                    else "Live local telemetry active. Run 'sandrunes doctor' or 'sandrunes bench' to measure local memory bandwidth."
                ),
                "summary": f"Local \u00b7 {local_dev}" + (f" \u00b7 DRAM ref {local_bw:.1f} GB/s" if local_bw else ""),
            })
            for ref in tui.REFERENCE_FLEET:
                recs = [
                    {
                        "kernel": sanitize_text(ref["kernel"]),
                        "bw_gbs": ref["bw_gbs"],
                        "roof_pct": ref["roof_pct"],
                        "slc": bool(ref["slc"]),
                    }
                ]
                if ref["name"] == "Steam Deck":
                    recs.append({"kernel": "CPU q8_0", "bw_gbs": None, "roof_pct": 99.4, "slc": False})
                elif ref["name"] == "Apple M4 Air":
                    recs.append({"kernel": "q3_K", "bw_gbs": 107.8, "roof_pct": None, "slc": True})
                    recs.append({"kernel": "CPU", "bw_gbs": 92.6, "roof_pct": None, "slc": False})
                machines.append({
                    "id": _safe_alias_from_name(str(ref["name"])),
                    "name": sanitize_text(ref["name"]),
                    "short": sanitize_text(ref["short"]),
                    "device": sanitize_text(ref["device"]),
                    "is_local": False,
                    "roof": ref["roof_gbs"],
                    "records": recs,
                    "title": sanitize_text(f"{ref['name']} ({ref['device']})."),
                    "text": sanitize_text(ref["note"]),
                    "summary": sanitize_text(f"{ref['device']} \u00b7 {ref['note']}"),
                })
        return {"machines": machines, "slc_note": "*SLC marks effective rates assisted by the system-level cache."}

    def get_peers(self, *, refresh: bool = False) -> dict[str, Any]:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            return {"peers": [], "count": 0, "service_type": "_sandrune._tcp"}
        now = time.monotonic()
        with self._peers_lock:
            cached = list(self._cached_peers) if self._cached_peers is not None else None
            age = now - self._cached_peers_at
        # Rate-limit forced refreshes to avoid cross-site/loopback probe storms; never hold _peers_lock across network I/O.
        if cached is not None and ((not refresh and age < 15.0) or (refresh and age < 3.0)):
            peers = cached
        else:
            peers = mesh_mod.discover_mesh_peers(
                include_mdns=True,
                include_tailnet=True,
                include_local=True,
                timeout_s=0.9,
                mdns_timeout_s=0.4,
            )
            with self._peers_lock:
                self._cached_peers = list(peers)
                self._cached_peers_at = time.monotonic()
        enriched_peers: list[dict[str, Any]] = []
        for raw_p in peers:
            p_copy = dict(raw_p)
            util = _is_utility_chat_node(p_copy)
            p_copy["is_utility"] = util
            p_copy["chat_eligible"] = not util
            enriched_peers.append(p_copy)
        return {"peers": enriched_peers, "count": len(enriched_peers), "service_type": mesh_mod.MESH_SERVICE_TYPE}

    def add_peer(
        self,
        address: str,
        *,
        name: str | None = None,
        token: str | None = None,
        control_token: str | None = None,
        beacon_port: int | None = None,
    ) -> dict[str, Any]:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            raise RuntimeError("Mesh module unavailable")
        ep = mesh_mod.parse_mesh_target(address)
        saved = mesh_mod.save_mesh_peer(
            ep["host"],
            ep["port"],
            name=name,
            scheme=ep["scheme"],
            token=token,
            control_token=control_token,
            beacon_port=beacon_port,
        )
        with self._peers_lock:
            self._cached_peers = None
            self._cached_peers_at = 0.0
        with self._topo_lock:
            self._cached_topo = None
            self._cached_topo_at = 0.0
        return saved

    def remove_peer(self, target: str) -> bool:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            raise RuntimeError("Mesh module unavailable")
        removed = mesh_mod.remove_mesh_peer(target)
        with self._peers_lock:
            self._cached_peers = None
            self._cached_peers_at = 0.0
        with self._topo_lock:
            self._cached_topo = None
            self._cached_topo_at = 0.0
        return removed

    def get_mesh_topology(self, *, refresh: bool = False) -> dict[str, Any]:
        mesh_mod = _load_mesh_module()
        router = self.get_router()
        ctrl = router.control_state() if router is not None else {
            "disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}, "circuit_ttl_s": 30.0
        }
        kpi = router.hub.kpi_summary() if router is not None else {
            "active": 0, "window_calls": 0, "ok": 0, "errors": 0, "failovers": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "p50_tps": None, "latest_tps": None, "spark_tps": [], "per_node_ewma_tps": {}, "per_node_stats": {},
        }
        if mesh_mod is None:
            return {
                "generated_at": time.time(),
                "tailscale": {"available": False, "self_ip": None, "online_count": 0, "total_count": 0},
                "counts": {"serving": 0, "standby": 0, "rpc_worker": 0, "client_only": 0, "tailnet_other": 0, "offline": 0, "sandrune_total": 0, "total": 0},
                "nodes": [],
                "control": ctrl,
                "kpi": kpi,
            }
        now = time.monotonic()
        with self._topo_lock:
            cached = self._cached_topo
            age = now - self._cached_topo_at
        if cached is not None and ((not refresh and age < 10.0) or (refresh and age < 2.0)):
            topo = dict(cached)
        else:
            topo = mesh_mod.discover_mesh_topology(
                include_mdns=True,
                include_tailnet=True,
                include_local=True,
                timeout_s=0.7,
                mdns_timeout_s=0.35,
            )
            with self._topo_lock:
                self._cached_topo = dict(topo)
                self._cached_topo_at = time.monotonic()
        disabled = set(ctrl.get("disabled_nodes") or [])
        cb_map = ctrl.get("circuit_breakers") or {}
        per_stats = kpi.get("per_node_stats") or {}
        enriched_nodes: list[dict[str, Any]] = []
        for raw_n in topo.get("nodes") or []:
            nid = str(raw_n.get("id") or "")
            n_copy = dict(raw_n)
            n_copy["drained"] = nid in disabled
            n_copy["circuit"] = cb_map.get(nid)
            n_copy["perf"] = per_stats.get(nid)
            util = _is_utility_chat_node(n_copy)
            n_copy["is_utility"] = util
            n_copy["chat_eligible"] = not util
            enriched_nodes.append(n_copy)
        topo["nodes"] = enriched_nodes
        topo["control"] = ctrl
        topo["kpi"] = kpi
        return topo

    def get_mesh_calls(self) -> dict[str, Any]:
        router = self.get_router()
        if router is None:
            return {"server_time": "", "active": [], "recent": [], "totals": {}, "control": {}}
        snap = router.hub.snapshot_payload()
        snap["control"] = router.control_state()
        return snap

    def get_mesh_placements(
        self,
        *,
        model: str | None = None,
        weights_gib: float | None = None,
        n_ctx: int = 8192,
        kv_type: str = "q8_0",
        strategy: str = "auto",
        allow_derp: bool = False,
        max_nodes: int = 4,
    ) -> dict[str, Any]:
        smod = _load_mesh_split_module()
        if smod is None:
            raise RuntimeError("Mesh split planner module unavailable")
        topo = self.get_mesh_topology(refresh=False)
        nodes = topo.get("nodes") or []
        chosen_name = (model or "").strip() or None
        chosen_weights = weights_gib
        if chosen_name and chosen_weights is None:
            local_models = (self.get_models().get("models") or [])
            for m in local_models:
                if m.get("display_name") == chosen_name:
                    chosen_weights = float(m.get("size_gib") or 0.0) or None
                    break
        if not chosen_name and chosen_weights is None:
            chosen_weights = 20.0
            chosen_name = "example-20GiB-model"
        spec = smod.estimate_model_requirements(
            chosen_name,
            weights_gib=chosen_weights,
            n_ctx=n_ctx,
            kv_type=kv_type,
            model_name=chosen_name,
            allow_fs_probe=False,
        )
        ctrl = topo.get("control") or {}
        disabled = set(ctrl.get("disabled_nodes") or [])
        return smod.plan_mesh_split(
            nodes,
            spec,
            strategy=strategy,
            allow_derp=allow_derp,
            max_nodes=max_nodes,
            disabled_ids=disabled,
        )

    def apply_mesh_control(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action") or "").strip().lower()
        router = self.get_router()
        if action in ("drain", "clear_circuit", "set_override", "reset_overrides"):
            if router is None:
                return 503, {"error": "router_unavailable"}
            try:
                res = router.apply_control(payload)
            except ValueError as exc:
                return 400, {"error": "invalid_request", "detail": sanitize_text(exc)}
            return 200, res

        beacon_routes = {
            "model_start": "/v1/node/model/start",
            "model_stop": "/v1/node/model/stop",
            "model_swap": "/v1/node/model/swap",
            "set_node_role": "/v1/node/role",
            "rpc_start": "/v1/node/rpc/start",
            "rpc_stop": "/v1/node/rpc/stop",
        }
        if action not in beacon_routes:
            return 400, {"error": "invalid_action", "detail": f"Unknown mesh control action: {sanitize_text(action)}"}
        node_id = str(payload.get("node_id") or "").strip()
        if not node_id:
            return 400, {"error": "invalid_request", "detail": "node_id is required"}
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            return 503, {"error": "mesh_unavailable"}
        topo = self.get_mesh_topology(refresh=False)
        node = next(
            (n for n in topo.get("nodes") or [] if n.get("id") == node_id or n.get("node_id") == node_id),
            None,
        )
        if node is None:
            return 404, {"error": "node_not_found", "detail": "Target mesh node not found"}
        if not node.get("control_enabled"):
            return 403, {"error": "control_disabled", "detail": "Remote node beacon does not have control enabled"}
        bport = int(node.get("beacon_port") or mesh_mod.MESH_NODE_DEFAULT_PORT)
        try:
            pinned = mesh_mod.resolve_and_pin_mesh_host(
                str(node["host"]), bport, scheme=str(node.get("scheme", "http"))
            )
        except ValueError as exc:
            return 400, {"error": "invalid_node_host", "detail": sanitize_text(exc)}

        bridge = _load_mesh_bridge_module()
        ctrl_token, quarantined, token_err = bridge.resolve_control_token_for_node(
            node, pinned, mesh_mod, node_mod=_load_mesh_node_module()
        )
        if quarantined:
            return 403, {"error": "token_quarantined", "detail": "Saved control token quarantined (IP/scheme mismatch)"}
        if not ctrl_token:
            return 401, {"error": "control_token_required", "detail": "Save node --control-token with `sandrunes peers --add` first"}

        fwd: dict[str, Any] = {}
        if action in ("model_start", "model_swap"):
            for k in ("model", "port", "alias", "ctx", "kv_type"):
                if payload.get(k) is not None:
                    fwd[k] = payload[k]
        elif action == "model_stop":
            if payload.get("port") is not None:
                fwd["port"] = payload["port"]
        elif action == "set_node_role":
            fwd["role_mode"] = str(payload.get("role_mode") or "auto")
        elif action == "rpc_start":
            for k in ("port", "use_cache", "device", "threads"):
                if payload.get(k) is not None:
                    fwd[k] = payload[k]

        try:
            code, body = mesh_mod._http_post_json_pinned(
                pinned, beacon_routes[action], fwd, token=ctrl_token, timeout_s=15.0
            )
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return 502, {"error": "beacon_unreachable", "detail": sanitize_text(exc)}

        with self._topo_lock:
            self._cached_topo = None
            self._cached_topo_at = 0.0
        if router is not None:
            router.hub.publish("topology", {"refresh": True})
        return code, (body if isinstance(body, dict) else {"ok": 200 <= code < 300})

    def resolve_mesh_peer(self, peer_id: str, *, trusted_only: bool = False) -> dict[str, Any]:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            raise ValueError("Mesh module unavailable")
        validator = getattr(mesh_mod, "is_valid_peer_selector", mesh_mod.is_valid_peer_id)
        if not validator(peer_id):
            raise ValueError("invalid peer_id")
        peers = self.get_peers(refresh=False).get("peers") or []
        try:
            return mesh_mod.resolve_peer_for_chat(peer_id, peers, trusted_only=trusted_only)
        except ValueError:
            peers = self.get_peers(refresh=True).get("peers") or []
            return mesh_mod.resolve_peer_for_chat(peer_id, peers, trusted_only=trusted_only)


_mesh_import_lock = threading.Lock()
_mesh_router_lock = threading.Lock()
_mesh_split_lock = threading.Lock()
_mesh_node_lock = threading.Lock()
_mesh_bridge_lock = threading.Lock()
_mcp_import_lock = threading.Lock()


UTILITY_CHAT_ROLE_TOKENS: tuple[str, ...] = ("d1-", "d1_", "reranker", "bge-reranker", "compaction")


def _is_utility_chat_node(node: dict[str, Any]) -> bool:
    """Return True for utility endpoints (System-1 d1, reranker, compaction) excluded from general chat."""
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
    for text in (name_low, active_low):
        if text and any(tok in text for tok in UTILITY_CHAT_ROLE_TOKENS):
            return True
    if models and all(any(tok in m for tok in UTILITY_CHAT_ROLE_TOKENS) for m in models):
        return True
    return False


def _resolve_smart_router_candidate(
    mesh_mod: Any,
    bridge_mod: Any,
    *,
    model_name: str,
    topo_nodes: list[dict[str, Any]],
    allow_tailnet: bool,
) -> Any | None:
    """Resolve an upstream smart fleet router (:8088) candidate for __auto__ chat routing."""
    req_model = "auto" if str(model_name or "").strip().lower() in ("", "local", "auto", "default") else str(model_name)
    env_url = (os.environ.get("SANDRUNE_SMART_ROUTER_URL") or "").strip()
    host = ""
    port = 8088
    scheme = "http"
    token: str | None = None
    name = "smart-router"

    if env_url:
        parsed = urllib.parse.urlsplit(env_url)
        if parsed.hostname:
            host = parsed.hostname
            port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
            scheme = parsed.scheme or "http"
            tok_path = Path.home() / ".config" / "sandrune" / "router.token"
            if tok_path.is_file():
                try:
                    token = tok_path.read_text(encoding="utf-8").strip() or None
                except OSError:
                    token = None
    else:
        topo_ids = {str(n.get("id") or "") for n in topo_nodes}
        saved_peers = mesh_mod.load_saved_peers() if hasattr(mesh_mod, "load_saved_peers") else []
        for sp in saved_peers:
            sp_name = str(sp.get("name") or "").lower()
            if (int(sp.get("port") or 0) == 8088 or "router" in sp_name) and sp.get("token"):
                if allow_tailnet or sp.get("id") in topo_ids:
                    host = str(sp.get("host") or "")
                    port = int(sp.get("port") or 8088)
                    scheme = str(sp.get("scheme") or "http")
                    token = str(sp.get("token"))
                    name = str(sp.get("name") or "smart-router")
                    break
        if not host and allow_tailnet:
            tok_path = Path.home() / ".config" / "sandrune" / "router.token"
            if tok_path.is_file():
                try:
                    tok_val = tok_path.read_text(encoding="utf-8").strip()
                except OSError:
                    tok_val = ""
                if tok_val:
                    ts_ip = mesh_mod.detect_local_tailnet_ip() if hasattr(mesh_mod, "detect_local_tailnet_ip") else None
                    host = ts_ip or "127.0.0.1"
                    port = 8088
                    scheme = "http"
                    token = tok_val
                    name = "smart-router"
    if not host:
        return None
    try:
        pinned = mesh_mod.resolve_and_pin_mesh_host(host, port, scheme=scheme)
    except (ValueError, TypeError, OSError):
        return None
    pinned["name"] = name
    pinned["link_mode"] = "self" if host in ("127.0.0.1", "::1", "localhost") else "direct"
    return bridge_mod.AutoRouteCandidate(
        pinned=pinned,
        target=urllib.parse.urlsplit(pinned["base_url"]),
        token=token,
        node_id=pinned["id"],
        name=name,
        link_mode=pinned["link_mode"],
        model=req_model,
    )


def _resolve_host_for_model(routed_model: str, topo_nodes: list[dict[str, Any]], fallback_host: str) -> str:
    """Resolve the physical host label serving a routed model for route_meta attribution."""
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


@functools.lru_cache(maxsize=1)
def _load_mesh_module():
    with _mesh_import_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "mesh.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_mesh", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
        return None


@functools.lru_cache(maxsize=1)
def _load_mesh_router_module():
    with _mesh_router_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "mesh_router.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_mesh_router", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
        return None


@functools.lru_cache(maxsize=1)
def _load_mesh_split_module():
    with _mesh_split_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "mesh_split.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_mesh_split", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
        return None


@functools.lru_cache(maxsize=1)
def _load_mesh_node_module():
    with _mesh_node_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "mesh_node.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_mesh_node", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
        return None


@functools.lru_cache(maxsize=1)
def _load_mesh_bridge_module() -> Any:
    """Load the sibling ui_mesh_bridge.py (session store + auto-route helpers); fail closed when absent."""
    with _mesh_bridge_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "ui_mesh_bridge.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_ui_mesh_bridge", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = module
                    spec.loader.exec_module(module)
                    return module
    raise RuntimeError("ui_mesh_bridge.py not found; reinstall the SandRunes python tools")


@functools.lru_cache(maxsize=1)
def _load_mcp_bridge_module():
    with _mcp_import_lock:
        for directory in _code_mode_search_dirs():
            path = Path(directory) / "mcp_bridge.py"
            if path.is_file():
                spec = importlib.util.spec_from_file_location("_sandrune_mcp_bridge", path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
        return None


_stt_import_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _recognizer_class():
    for directory in _code_mode_search_dirs():
        path = Path(directory) / "local_stt.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("local_stt", path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module.Recognizer
    raise RuntimeError("Local speech module unavailable")


def _new_recognizer():
    with _stt_import_lock:
        recognizer = _recognizer_class()
    return recognizer()


class _SandruneUIHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        index_html: bytes,
        provider: LiveProbeProvider,
        *,
        allow_tailnet: bool = False,
        auth_token: str | None = None,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in str(server_address[0]) else socket.AF_INET
        self.stt_lock = threading.Lock()
        self.stt_sessions = {}
        self.index_html = index_html
        self.index_html_gz = gzip.compress(index_html, compresslevel=6)
        self.index_etag = '"' + hashlib.sha256(index_html).hexdigest()[:16] + '"'
        self._api_cache_lock = threading.Lock()
        self._api_cache: dict[str, tuple[float, bytes]] = {}
        self.provider = provider
        self.allow_tailnet = bool(allow_tailnet)
        self.auth_token = auth_token
        mesh_mod = _load_mesh_module() if self.allow_tailnet else None
        self.tailnet_dns_name: str | None = (
            mesh_mod.detect_self_tailnet_dns() if (self.allow_tailnet and mesh_mod is not None) else None
        )
        self._tailnet_dns_lock = threading.Lock()
        self._tailnet_dns_checked_at = time.monotonic()
        self.token_store = _load_mesh_bridge_module().SessionTokenStore()
        self._shutdown_event = threading.Event()
        super().__init__(server_address, _SandruneUIRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def get_tailnet_dns_name(self) -> str | None:
        """Return this host's MagicDNS name, re-detecting at most every 60s so a late Tailscale start is honored."""
        if not self.allow_tailnet:
            return None
        if self.tailnet_dns_name is not None:
            return self.tailnet_dns_name
        now = time.monotonic()
        if now - self._tailnet_dns_checked_at < 60.0:
            return None
        with self._tailnet_dns_lock:
            if self.tailnet_dns_name is not None:
                return self.tailnet_dns_name
            if time.monotonic() - self._tailnet_dns_checked_at < 60.0:
                return None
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
        if not self.auth_token:
            return False
        return self.token_store.verify_cookie(value)

    def revoke_session_cookie(self, value: str) -> None:
        self.token_store.revoke_cookie(value)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        super().shutdown()

    def feed_stt(self, token, pcm):
        expired = 404, {"error": "stt_expired"}
        with self.stt_lock:
            session = self.stt_sessions.get(token)
        if session is None:
            return expired
        decoder, _, decode_lock = session
        # Serialize only this decoder. Close and eviction must not wait on audio.
        with decode_lock:
            with self.stt_lock:
                if token not in self.stt_sessions:
                    return expired
            try:
                result = decoder.feed(pcm)
            except Exception as exc:
                # Backend errors may contain private speech; record only class count.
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

    def service_actions(self):
        # Reclaim abandoned sessions even if the tab dies during model loading.
        if self.stt_lock.acquire(blocking=False):
            try:
                for token, (_, last, _) in list(self.stt_sessions.items()):
                    if time.monotonic() - last > 120:
                        del self.stt_sessions[token]
            finally:
                self.stt_lock.release()


class _SandruneUIRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status_code: int, content_type: str, body: bytes, head_only: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status_code)
        for k, v in (
            ("Content-Type", content_type), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
            ("Content-Security-Policy", UI_CSP_HEADER), ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "SAMEORIGIN"), ("Referrer-Policy", "no-referrer"),
        ):
            self.send_header(k, v)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_json(self, status_code: int, obj: Any, head_only: bool = False, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self._send_bytes(status_code, "application/json; charset=utf-8", body, head_only=head_only, extra_headers=extra_headers)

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
        h = host_hdr.strip().lower()
        port_num: int | None = None
        if h.startswith("["):
            end = h.find("]")
            if end < 0:
                return False
            rest = h[end + 1 :]
            if rest:
                if not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
                    return False
                port_num = int(rest[1:])
            h = h[1:end]
        elif h.count(":") == 1:
            h, _, port_s = h.partition(":")
            if not (port_s.isascii() and port_s.isdigit()):
                return False
            port_num = int(port_s)
        if srv_port is not None and (80 if port_num is None else port_num) != int(srv_port):
            return False
        bound_host = str(srv.server_address[0]).strip().lower()
        if h == bound_host:
            return True
        dns_name = srv.get_tailnet_dns_name()
        return bool(dns_name and h == dns_name)

    def _check_tailnet_auth(self) -> tuple[int, dict[str, Any]] | None:
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        if not getattr(srv, "allow_tailnet", False) or not srv.auth_token:
            return None
        peer_ip = str(self.client_address[0] or "")
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if auth_hdr.startswith("Bearer "):
            if srv.token_store.is_throttled(peer_ip):
                self.close_connection = True
                return 403, {
                    "error": "login_throttled",
                    "detail": "Too many failed auth attempts; wait 60s",
                    "auth_required": True,
                }
            provided = auth_hdr[7:].strip()
            if provided and hmac.compare_digest(provided, srv.auth_token):
                srv.token_store.reset_ip(peer_ip)
                return None
            srv.token_store.record_failure(peer_ip)
            return 401, {"error": "auth_required", "auth_required": True, "detail": "UI bearer token required"}
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(raw_cookie)
                morsel = jar.get("sr_ui_session")
                if morsel is not None and srv.verify_session_cookie(morsel.value):
                    return None
            except http.cookies.CookieError:
                pass
        if srv.token_store.is_throttled(peer_ip):
            self.close_connection = True
            return 403, {
                "error": "login_throttled",
                "detail": "Too many failed auth attempts; wait 60s",
                "auth_required": True,
            }
        return 401, {"error": "auth_required", "auth_required": True, "detail": "UI bearer token required"}

    def _is_tailnet_authenticated(self) -> bool:
        return self._check_tailnet_auth() is None

    def _handle_read(self, head_only: bool = False) -> None:
        if not self._peer_allowed():
            self.close_connection = True
            self._send_json(
                403,
                {"error": "loopback_only", "detail": "Requests require a loopback peer"},
                head_only=head_only,
            )
            return
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not self._host_header_allowed(host_hdr):
            self._send_json(
                403,
                {"error": "forbidden_host", "detail": "Requests require a matching Host header for this port"},
                head_only=head_only,
            )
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
        try:
            if route in ("/", "/index.html"):
                inm = (self.headers.get("If-None-Match") or "").strip()
                if inm and inm == srv.index_etag:
                    self._send_bytes(304, "text/html; charset=utf-8", b"", head_only=True, extra_headers={"ETag": srv.index_etag, "Vary": "Accept-Encoding"})
                elif "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
                    self._send_bytes(200, "text/html; charset=utf-8", srv.index_html_gz, head_only=head_only, extra_headers={"Content-Encoding": "gzip", "ETag": srv.index_etag, "Vary": "Accept-Encoding"})
                else:
                    self._send_bytes(200, "text/html; charset=utf-8", srv.index_html, head_only=head_only, extra_headers={"ETag": srv.index_etag, "Vary": "Accept-Encoding"})
            elif route == "/api/health":
                self._send_json(200, {
                    "ok": True,
                    "service": "sandrune-ui",
                    "version": UI_VERSION,
                    "auth_required": bool(getattr(srv, "allow_tailnet", False) and srv.auth_token),
                    "loopback_client": _is_loopback_peer(self.client_address[0]),
                    "default_server_url": default_llama_server_url(),
                    "configured_server_url": configured_llama_server_url(),
                }, head_only=head_only)
            elif route == "/api/runner/models":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                raw_url = (qs.get("server_url") or [""])[0].strip() or None
                try:
                    target_url = _validate_local_server_url(raw_url, default=default_llama_server_url())
                except ValueError as exc:
                    self._send_json(
                        400,
                        {"error": "invalid_server_url", "detail": sanitize_text(exc)},
                        head_only=head_only,
                    )
                    return
                if not target_url:
                    target_url = default_llama_server_url()
                base_u = target_url.rstrip("/")
                if base_u.endswith("/v1"):
                    base_u = base_u[:-3]
                parsed_t = urllib.parse.urlsplit(base_u)
                host_t = parsed_t.hostname or "127.0.0.1"
                port_t = parsed_t.port or (443 if parsed_t.scheme == "https" else 80)
                prefix_t = parsed_t.path.rstrip("/")
                conn_cls = http.client.HTTPSConnection if parsed_t.scheme == "https" else http.client.HTTPConnection
                conn = conn_cls(host_t, port_t, timeout=3.0)
                try:
                    conn.request("GET", f"{prefix_t}/v1/models", headers={"Accept": "application/json", "Connection": "close"})
                    resp = conn.getresponse()
                    raw = resp.read(256 * 1024 + 1)
                    if len(raw) > 256 * 1024:
                        raise ValueError("upstream_response_too_large")
                    if resp.status != 200:
                        self._send_json(
                            502,
                            {"error": "runner_http_error", "detail": f"HTTP {resp.status}"},
                            head_only=head_only,
                        )
                        return
                    payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
                    if not isinstance(payload, dict):
                        raise ValueError("upstream_not_object")
                    if "data" not in payload and isinstance(payload.get("models"), list):
                        payload["data"] = [
                            {"id": str(m.get("model") or m.get("name") or "")}
                            for m in payload["models"]
                            if isinstance(m, dict) and (m.get("model") or m.get("name"))
                        ]
                except Exception as exc:
                    self._send_json(
                        502,
                        {"error": "runner_unreachable", "detail": sanitize_text(type(exc).__name__)},
                        head_only=head_only,
                    )
                    return
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._send_json(200, payload, head_only=head_only)
            elif route == "/api/sessions":
                ss_mod = _load_session_store()
                if ss_mod is None:
                    self._send_json(503, {"error": "session_store_unavailable"}, head_only=head_only)
                    return
                self._send_json(200, {"sessions": ss_mod.list_sessions()}, head_only=head_only)
            elif route.startswith("/api/sessions/"):
                ss_mod = _load_session_store()
                if ss_mod is None:
                    self._send_json(503, {"error": "session_store_unavailable"}, head_only=head_only)
                    return
                sid_raw = route[len("/api/sessions/"):].strip("/")
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                raw_after = (qs.get("after_seq") or ["0"])[0].strip()
                if not raw_after.isdigit():
                    self._send_json(400, {"error": "invalid_after_seq"}, head_only=head_only)
                    return
                try:
                    data = ss_mod.read_session_events(sid_raw, after_seq=int(raw_after))
                except ValueError as exc:
                    self._send_json(400, {"error": "invalid_session", "detail": sanitize_text(str(exc))}, head_only=head_only)
                    return
                self._send_json(200, data, head_only=head_only)
            elif route == "/api/status":
                self._send_cached_json("status", srv.provider.get_status, head_only=head_only)
            elif route == "/api/models":
                self._send_cached_json("models", srv.provider.get_models, head_only=head_only)
            elif route == "/api/fleet":
                self._send_cached_json("fleet", srv.provider.get_fleet, head_only=head_only)
            elif route == "/api/state":
                self._send_cached_json("state", lambda: {"status": srv.provider.get_status(), "models": srv.provider.get_models(), "fleet": srv.provider.get_fleet()}, head_only=head_only)
            elif route == "/api/peers":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                refresh = (qs.get("refresh") or ["0"])[0].strip().lower() in ("1", "true", "yes")
                self._send_json(200, srv.provider.get_peers(refresh=refresh), head_only=head_only)
            elif route == "/api/mesh/topology":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                refresh = (qs.get("refresh") or ["0"])[0].strip().lower() in ("1", "true", "yes")
                self._send_json(200, srv.provider.get_mesh_topology(refresh=refresh), head_only=head_only)
            elif route == "/api/mesh/calls":
                self._send_json(200, srv.provider.get_mesh_calls(), head_only=head_only)
            elif route == "/api/mesh/placements":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                model_q = (qs.get("model") or [""])[0].strip() or None
                strategy_q = (qs.get("strategy") or ["auto"])[0].strip().lower()
                kv_q = (qs.get("kv") or ["q8_0"])[0].strip().lower()
                allow_derp = (qs.get("allow_derp") or ["0"])[0].strip().lower() in ("1", "true", "yes")
                raw_wg = (qs.get("weights_gib") or [""])[0].strip()
                raw_ctx = (qs.get("ctx") or ["8192"])[0].strip()
                raw_max = (qs.get("max_nodes") or ["4"])[0].strip()
                try:
                    wg = float(raw_wg) if raw_wg else None
                    ctx_v = int(raw_ctx)
                    max_n = int(raw_max)
                except (ValueError, OverflowError):
                    self._send_json(400, {"error": "invalid_query_params"}, head_only=head_only)
                    return
                try:
                    plan = srv.provider.get_mesh_placements(
                        model=model_q, weights_gib=wg, n_ctx=ctx_v, kv_type=kv_q,
                        strategy=strategy_q, allow_derp=allow_derp, max_nodes=max_n,
                    )
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": sanitize_text(exc)}, head_only=head_only)
                    return
                self._send_json(200, plan, head_only=head_only)
            elif route == "/api/constrained-plan":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                try:
                    tools_dir = str(Path(__file__).resolve().parent)
                    if tools_dir not in sys.path:
                        sys.path.insert(0, tools_dir)
                    import autoconfig_serve as _acfg  # noqa: PLC0415
                    import constrained_proof as _cp  # noqa: PLC0415

                    hw = _acfg.probe_host_profile()
                    raw_ram = (qs.get("ram_gib") or [""])[0].strip()
                    ram_q = float(raw_ram) if raw_ram else float(hw.total_ram_gib)
                    ctx_q = int((qs.get("ctx") or ["8192"])[0])
                    kv_q = (qs.get("kv_type") or ["q8_0"])[0].strip().lower()
                    if not math.isfinite(ram_q) or ram_q <= 0 or ram_q > 4096:
                        raise ValueError("ram_gib must be finite and in (0, 4096]")
                    if ctx_q < 256 or ctx_q > 262144:
                        raise ValueError("ctx must be in [256, 262144]")
                    mat = _cp.recommend_constrained_matrix(
                        ram_gib=ram_q,
                        is_uma=bool(hw.is_uma),
                        n_ctx=ctx_q,
                        kv_type=kv_q,
                        hardware_label=hw.label,
                    )
                except (ValueError, OverflowError, TypeError) as exc:
                    self._send_json(400, {"error": "invalid_query_params", "detail": sanitize_text(str(exc))}, head_only=head_only)
                    return
                except ImportError as exc:
                    self._send_json(503, {"error": "constrained_plan_unavailable", "detail": sanitize_text(str(exc))}, head_only=head_only)
                    return
                self._send_json(200, mat, head_only=head_only)
            elif route == "/api/fleet/plan":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                try:
                    tools_dir = str(Path(__file__).resolve().parent)
                    if tools_dir not in sys.path:
                        sys.path.insert(0, tools_dir)
                    import fleet_orchestrator as _fo  # noqa: PLC0415

                    mode_q = (qs.get("mode") or ["auto"])[0].strip().lower()
                    w_q = float((qs.get("weights_gib") or ["18.0"])[0])
                    use_demo = (qs.get("demo") or ["0"])[0].strip().lower() in ("1", "true", "yes")
                    if not math.isfinite(w_q) or w_q <= 0 or w_q > 2048:
                        raise ValueError("weights_gib must be finite and in (0, 2048]")
                    topo_nodes, demo_used = self._fleet_planner_nodes(_fo, force_demo=use_demo)
                    plan = _fo.plan_fleet_execution(topo_nodes, {"weights_gib": w_q}, requested_mode=mode_q)
                    if isinstance(plan, dict):
                        plan = dict(plan)
                        plan["demo_cluster"] = demo_used
                except (ValueError, OverflowError, TypeError) as exc:
                    self._send_json(400, {"error": "invalid_fleet_plan", "detail": sanitize_text(str(exc))}, head_only=head_only)
                    return
                except ImportError as exc:
                    self._send_json(503, {"error": "fleet_planner_unavailable", "detail": sanitize_text(str(exc))}, head_only=head_only)
                    return
                self._send_json(200, plan, head_only=head_only)
            elif route == "/api/mesh/stream":
                if head_only:
                    self._send_bytes(200, "text/event-stream; charset=utf-8", b"", head_only=True)
                    return
                self._handle_mesh_sse()
                return
            elif route == "/api/mcp":
                bridge = _load_mcp_bridge_module()
                servers = bridge.list_mcp_servers_public() if bridge is not None else []
                self._send_json(200, {"servers": servers, "count": len(servers)}, head_only=head_only)
            elif route == "/api/evolve":
                self._send_json(200, srv.provider.get_evolve(), head_only=head_only)
            elif route == "/api/recommend":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                task = (qs.get("task") or ["general"])[0].strip().lower()
                kv_type = (qs.get("kv") or ["auto"])[0].strip().lower()
                try:
                    min_tps = float((qs.get("min_tps") or ["15"])[0])
                    ctx = int((qs.get("ctx") or ["8192"])[0])
                    top = int((qs.get("top") or ["3"])[0])
                except (ValueError, OverflowError):
                    self._send_json(400, {"error": "invalid_query_params"}, head_only=head_only)
                    return
                if not math.isfinite(min_tps) or min_tps <= 0:
                    self._send_json(
                        400,
                        {"error": "invalid_query_params", "detail": "min_tps must be finite and > 0"},
                        head_only=head_only,
                    )
                    return
                try:
                    rec = srv.provider.get_recommend(
                        task=task, min_tps=min_tps, ctx=ctx, top=max(1, min(top, 10)), kv_type=kv_type
                    )
                except (ValueError, OverflowError) as exc:
                    self._send_json(400, {"error": sanitize_text(str(exc))}, head_only=head_only)
                    return
                self._send_json(200, rec, head_only=head_only)
            elif route == CODE_SDK_ROUTE:
                try:
                    _cm = _load_code_mode()
                    manifest = dict(_cm.get_sdk_manifest())
                    if hasattr(_cm, "sandbox_capabilities"):
                        _sb = _cm.sandbox_capabilities()
                        manifest["sandbox"] = _sb
                        manifest["usable"] = bool(_sb.get("usable", False))
                except CodeModeUnavailable as exc:
                    self._send_json(
                        503,
                        {"error": "code_mode_unavailable", "detail": sanitize_text(str(exc))},
                        head_only=head_only,
                    )
                    return
                self._send_json(200, manifest, head_only=head_only)
            elif route in CODE_POST_ROUTES or route in ("/api/chat/stream", "/api/peers", "/api/mcp", "/api/mesh/control", "/api/fleet/failover-drill", "/api/auth/login", "/api/auth/logout"):
                self._send_json(
                    405,
                    {"error": "method_not_allowed", "detail": "This route requires POST with a JSON body"},
                    head_only=head_only,
                    extra_headers={"Allow": "POST"},
                )
            else:
                self._send_json(404, {"error": "not_found", "path": sanitize_text(route)}, head_only=head_only)
        except Exception as exc:
            print(
                f"sandrune-ui: 500 {sanitize_text(route)}: {sanitize_text(exc)!r}",
                file=sys.stderr,
            )
            try:
                self._send_json(
                    500,
                    {"error": "internal_error", "detail": type(exc).__name__},
                    head_only=head_only,
                )
            except OSError:
                pass

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        del explain
        extra: dict[str, str] | None = {"Allow": "GET, HEAD"} if code in (405, 501) else None
        head_only = getattr(self, "command", "") == "HEAD"
        self.close_connection = True
        try:
            self._send_json(
                int(code),
                {"error": "http_error", "code": int(code), "detail": sanitize_text(message or "Request error")},
                head_only=head_only,
                extra_headers=extra,
            )
        except OSError:
            pass

    def do_GET(self) -> None:
        self._handle_read(head_only=False)

    def do_HEAD(self) -> None:
        self._handle_read(head_only=True)

    def _reject_write(self) -> None:
        self._send_json(
            405,
            {
                "error": "method_not_allowed",
                "detail": "Only /api/chat/stream, /api/runner/models, /api/peers, /api/mcp, /api/code/exec, /api/code/agent and /api/stt/* accept POST",
            },
            extra_headers={"Allow": "GET, HEAD"},
        )

    def _require_same_origin_request(self, *, is_post: bool) -> str:
        """Shared Host, Origin, and Sec-Fetch-Site guard for API GET and POST routes."""
        label = "POST" if is_post else "API read"
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not self._host_header_allowed(host_hdr):
            detail = f"{'POST' if is_post else 'Requests'} require a matching Host header for this port"
            raise _RequestError(403, "forbidden_host", detail)
        origin = (self.headers.get("Origin") or "").strip().lower()
        allowed_origins = {f"http://{host_hdr}", f"http://{_normalize_origin_host('http', host_hdr)}"}
        if origin and origin not in allowed_origins:
            raise _RequestError(403, "forbidden_origin", f"Cross-origin {label} is not allowed")
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            raise _RequestError(403, "forbidden_cross_site", f"Cross-site {label} is not allowed")
        return host_hdr

    def _require_same_origin_json_post(self) -> None:
        """CSRF + DNS-rebinding guard for the only state-changing routes.

        The request must target a localhost Host header, carry a same-origin
        Origin (when the browser sends one), a non-cross-site Sec-Fetch-Site,
        and a JSON content type.
        """
        self._require_same_origin_request(is_post=True)
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise _RequestError(415, "unsupported_media_type", "Content-Type must be application/json")

    def _read_json_object(self, max_bytes: int) -> dict[str, Any]:
        """Read a size-bounded JSON object body (NaN/Infinity tokens rejected at parse time)."""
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
        # RecursionError: the JSON scanner still recurses on interpreters before 3.15, so a
        # deeply nested body raises instead of returning.
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise _RequestError(400, "invalid_json", f"Body is not valid JSON ({sanitize_text(str(exc))})") from exc
        if not isinstance(body, dict):
            raise _RequestError(400, "invalid_body", "JSON body must be an object")
        return body

    def _handle_code_post(self, route: str) -> None:
        if not _is_loopback_peer(self.client_address[0]):
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
            return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        try:
            self._require_same_origin_json_post()
            auth_err = self._check_tailnet_auth()
            if auth_err is not None:
                raise _RequestError(auth_err[0], auth_err[1]["error"], auth_err[1]["detail"])
            body = self._read_json_object(CODE_MAX_BODY_BYTES)
            if route == CODE_EXEC_ROUTE:
                req = build_code_exec_request(body)
            else:
                req = build_code_agent_request(body)
            code_mod = _load_code_mode()
            exec_deadline = time.monotonic() + float(req["timeout_s"])
            handlers = build_live_host_handlers(
                code_mod,
                srv.provider,
                server_url=req["server_url"],
                allow_chat=req["allow_chat"],
                allow_mcp=req["allow_mcp"],
                chat_timeout_s=req["timeout_s"],
                deadline_fn=(lambda: exec_deadline) if route == CODE_EXEC_ROUTE else None,
            )
            if route == CODE_EXEC_ROUTE:
                exec_kw: dict[str, Any] = {
                    "host_handlers": handlers,
                    "timeout_s": req["timeout_s"],
                    "allow_chat": req["allow_chat"],
                    "server_url": req["server_url"],
                    "session_id": req["session_id"],
                }
                if req["allow_mcp"]:
                    exec_kw["allow_mcp"] = True
                receipt = code_mod.execute_code(req["code"], **exec_kw)
            else:
                agent_kw: dict[str, Any] = {
                    "server_url": req["server_url"],
                    "model": req["model"],
                    "host_handlers": handlers,
                    "max_turns": req["max_turns"],
                    "timeout_s": req["timeout_s"],
                    "allow_chat": req["allow_chat"],
                    "session_id": req["session_id"],
                }
                if req["allow_mcp"]:
                    agent_kw["allow_mcp"] = True
                receipt = code_mod.run_agent_loop(req["goal"], **agent_kw)
            self._send_json(200, receipt)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
        except CodeModeUnavailable as exc:
            self._send_json(503, {"error": "code_mode_unavailable", "detail": sanitize_text(str(exc))})
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})
        except Exception as exc:
            print(f"sandrune-ui: 500 {sanitize_text(route)}: {sanitize_text(exc)!r}", file=sys.stderr)
            try:
                self._send_json(500, {"error": "internal_error", "detail": type(exc).__name__})
            except OSError:
                pass

    def _handle_stt(self, route):
        port = self.server.server_port
        allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        if (self.client_address[0] != "127.0.0.1" or self.server.server_address[0] != "127.0.0.1"
                or not any(self.headers.get_all("Host") == [h] and self.headers.get_all("Origin") == ["http://" + h] for h in allowed_hosts)
                or self.headers.get_all("X-Sandrune-STT") != ["1"]
                or self.headers.get_all("Content-Type") != ["application/octet-stream"]
                or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch("[0-9]{1,5}", lengths[0])):
            self.close_connection = True
            self._send_json(400, {"error": "invalid_length"})
            return
        size = int(lengths[0])
        chunk = route == "/api/stt/chunk"
        if size % 2 or size > 32000 or bool(size) != chunk:
            self.close_connection = True
            self._send_json(400, {"error": "invalid_pcm"})
            return
        pcm = self.rfile.read(size)
        if len(pcm) != size:
            self.close_connection = True
            self._send_json(400, {"error": "truncated_body"})
            return
        token = self.headers.get("X-STT-Session", "")
        sessions = self.server.stt_sessions
        status, result = 200, {}
        if route == "/api/stt/start":
            try:
                decoder = _new_recognizer()
            except Exception:
                status, result = 503, {"error": "local_unavailable"}
            else:
                token = secrets.token_urlsafe(24)
                with self.server.stt_lock:
                    if len(sessions) >= 2:
                        del sessions[next(iter(sessions))]
                    sessions[token] = (decoder, time.monotonic(), threading.Lock())
                result = {"session": token}
        elif chunk:
            status, result = self.server.feed_stt(token, pcm)
        else:
            with self.server.stt_lock:
                sessions.pop(token, None)
        self._send_json(status, result)

    def _finish_router_call(
        self,
        router: Any,
        call_id: str | None,
        *,
        node_id_tel: str,
        node_name_tel: str,
        model_name: str,
        link_tel: str,
        failover_label: str,
        call_t0: float,
        call_ttft_ms: float | None,
        call_prompt_toks: int,
        call_comp_toks: int,
        call_cached_toks: int,
        messages: list[dict[str, str]],
    ) -> None:
        if router is None or call_id is None:
            return None
        lat_ms = (time.monotonic() - call_t0) * 1000.0
        dec_s = max(0.001, (lat_ms - (call_ttft_ms or 0.0)) / 1000.0)
        tps = (call_comp_toks / dec_s) if call_comp_toks > 0 else None
        router.hub.finish_call(
            call_id, status=200, node_id=node_id_tel, node_name=node_name_tel,
            model=model_name, link_mode=link_tel, failover=failover_label,
            ttft_ms=call_ttft_ms, latency_ms=lat_ms,
            tok_per_sec=tps, prompt_tokens=call_prompt_toks,
            completion_tokens=call_comp_toks, cached_tokens=call_cached_toks,
        )
        rmod = _load_mesh_router_module()
        ph = rmod.compute_prefix_hash(messages) if rmod is not None else ""
        router.record_success(node_id_tel, prefix_hash=ph, model=model_name)
        return None

    def _chat_event(self, event: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(event).encode("ascii") + b"\n\n")
        self.wfile.flush()

    def _handle_mesh_sse(self) -> None:
        import queue as _queue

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
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        if router is None or sub is None:
            try:
                self.wfile.write(b"event: snapshot\ndata: {}\n\n")
                self.wfile.flush()
            except OSError:
                return
            return
        try:
            snap = router.hub.snapshot_payload()
            snap["control"] = router.control_state()
            self.wfile.write(b"event: snapshot\ndata: " + json.dumps(snap, ensure_ascii=True).encode("ascii") + b"\n\n")
            self.wfile.flush()
            while not srv._shutdown_event.is_set() and not _peer_half_closed(self.connection):
                try:
                    ev_type, payload = sub.get(timeout=5.0)
                    frame = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n".encode("ascii")
                    self.wfile.write(frame)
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
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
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
        if srv.token_store.is_throttled(peer_ip):
            self.close_connection = True
            self._send_json(
                403,
                {"error": "login_throttled", "detail": "Too many failed login attempts; wait 60s", "auth_required": True},
            )
            return
        tok = str(body.get("token") or "").strip()
        if not tok or not hmac.compare_digest(tok, srv.auth_token):
            srv.token_store.record_failure(peer_ip)
            self._send_json(401, {"error": "invalid_token", "auth_required": True})
            return
        srv.token_store.reset_ip(peer_ip)
        cookie = f"sr_ui_session={srv.make_session_cookie()}; HttpOnly; SameSite=Strict; Path=/"
        self._send_json(200, {"ok": True, "authenticated": True}, extra_headers={"Set-Cookie": cookie})

    def _handle_auth_logout(self) -> None:
        if not self._peer_allowed():
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
            return
        try:
            self._require_same_origin_request(is_post=True)
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(raw_cookie)
                morsel = jar.get("sr_ui_session")
                if morsel is not None:
                    srv.revoke_session_cookie(morsel.value)
            except http.cookies.CookieError:
                pass
        cookie = "sr_ui_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
        self._send_json(200, {"ok": True, "authenticated": False}, extra_headers={"Set-Cookie": cookie})

    def _guard_json_post(self, max_bytes: int, *, loopback_only: bool, read_body: bool = True) -> dict[str, Any] | None:
        """Shared prologue for JSON POST routes: peer gate, same-origin check, tailnet auth and
        the object body read (skipped when read_body is False, for routes that must classify the
        URL before touching the body). Denials are answered here and reported as None; callers
        then handle only their own domain errors."""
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

    def _handle_mesh_control_post(self) -> None:
        body = self._guard_json_post(16 * 1024, loopback_only=False)
        if body is None:
            return
        self._invalidate_api_cache()
        try:
            srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
            code, payload = srv.provider.apply_mesh_control(body)
            self._send_json(code, payload)
        except (ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})

    def _fleet_planner_nodes(self, fo_mod: Any, *, force_demo: bool = False) -> tuple[list[Any], bool]:
        if force_demo:
            demo_nodes, _dm = fo_mod._default_demo_cluster()
            return list(demo_nodes), True
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        raw_nodes = list((srv.provider.get_mesh_topology(refresh=False) or {}).get("nodes") or [])
        norm: list[dict[str, Any]] = []
        for n in raw_nodes:
            if not isinstance(n, dict):
                continue
            role = str(n.get("role") or "")
            if role not in ("serving", "rpc-worker", "standby"):
                continue
            bud = n.get("safe_budget_gib") or n.get("mem_available_gib") or n.get("ram_gib")
            if bud is None:
                continue
            try:
                bud_f = float(bud)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(bud_f) or bud_f <= 0.0:
                continue
            rtt_raw = n.get("link_rtt_ms")
            if rtt_raw is None:
                rtt_raw = n.get("latency_ms")
            try:
                rtt_f = float(rtt_raw) if rtt_raw is not None else 1.5
            except (TypeError, ValueError):
                rtt_f = 1.5
            if not math.isfinite(rtt_f) or rtt_f < 0.0:
                rtt_f = 1.5
            norm.append({
                "id": str(n.get("id") or n.get("node_id") or n.get("name") or "node"),
                "name": str(n.get("name") or n.get("id") or "node"),
                "safe_budget_gib": bud_f,
                "mem_bw_gbps": float(n.get("mem_bw_gbps") or n.get("peak_bw_gbs") or 40.0),
                "link_bw_gbps": float(n.get("link_bw_gbps") or 1.0),
                "link_rtt_ms": rtt_f,
                "online": bool(n.get("online", True)) and not bool(n.get("drained", False)),
            })
        if not norm:
            demo_nodes, _dm = fo_mod._default_demo_cluster()
            return list(demo_nodes), True
        return norm, False

    def _handle_failover_drill_post(self) -> None:
        body = self._guard_json_post(16 * 1024, loopback_only=False)
        if body is None:
            return
        try:
            _reject_unknown_fields(body, frozenset({"drop_peer_id", "weights_gib", "mode", "demo"}))
            drop_peer = str(body.get("drop_peer_id") or "").strip()
            mode_q = str(body.get("mode") or "auto").strip().lower()
            w_q = float(body.get("weights_gib", 18.0))
            use_demo = bool(body.get("demo", False))
            if not math.isfinite(w_q) or w_q <= 0 or w_q > 2048:
                raise ValueError("weights_gib must be finite and in (0, 2048]")
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import fleet_orchestrator as _fo  # noqa: PLC0415

            topo_nodes, _demo_used = self._fleet_planner_nodes(_fo, force_demo=use_demo)
            if not drop_peer and topo_nodes:
                first = topo_nodes[0]
                drop_peer = str(
                    getattr(first, "peer_id", None)
                    or (first.get("peer_id") or first.get("node_id") or first.get("id") or first.get("name") if isinstance(first, dict) else "")
                    or ""
                )
            if not drop_peer:
                raise ValueError("drop_peer_id is required")
            rec = _fo.run_deterministic_failover_drill(
                topo_nodes,
                {"weights_gib": w_q},
                drop_peer_id=drop_peer,
                requested_mode=mode_q,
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
            sid = parts[0]
            body = self._read_json_object(65536)
            _reject_unknown_fields(body, frozenset({"source", "type", "payload"}))
            ev = ss_mod.append_session_event(
                sid,
                str(body.get("source") or "user"),
                body.get("payload", {}),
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
            _reject_unknown_fields(
                body,
                frozenset({"action", "address", "name", "token", "control_token", "beacon_port", "target", "pairing_uri"}),
            )
            action = str(body.get("action") or "").strip().lower()
            srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
            if action == "add":
                pair_uri = body.get("pairing_uri")
                addr = body.get("address")
                name = body.get("name")
                token = body.get("token")
                if pair_uri is not None and str(pair_uri).strip():
                    ss_mod = _load_session_store()
                    if ss_mod is None:
                        raise RuntimeError("session_store module unavailable for pairing URI")
                    parsed_pair = ss_mod.parse_pairing_uri(str(pair_uri))
                    addr = parsed_pair["address"]
                    if not name and parsed_pair.get("name"):
                        name = parsed_pair["name"]
                    if not token and parsed_pair.get("token"):
                        token = parsed_pair["token"]
                if not isinstance(addr, str) or not addr.strip():
                    raise ValueError("address or pairing_uri is required")
                if name is not None and not isinstance(name, str):
                    raise ValueError("name must be a string")
                if token is not None and not isinstance(token, str):
                    raise ValueError("token must be a string")
                ctrl_tok = body.get("control_token")
                if ctrl_tok is not None and not isinstance(ctrl_tok, str):
                    raise ValueError("control_token must be a string")
                bport = body.get("beacon_port")
                if bport is not None and (isinstance(bport, bool) or not isinstance(bport, int)):
                    raise ValueError("beacon_port must be an integer")
                saved = srv.provider.add_peer(
                    addr, name=name, token=token, control_token=ctrl_tok, beacon_port=bport
                )
                self._send_json(200, {"ok": True, "action": "added", "peer": saved})
                return
            if action == "remove":
                target = body.get("target")
                if not isinstance(target, str) or not target.strip():
                    raise ValueError("target is required")
                removed = srv.provider.remove_peer(target)
                self._send_json(200, {"ok": True, "action": "removed", "removed": removed})
                return
            raise ValueError("action must be 'add' or 'remove'")
        except (ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})

    def _handle_runner_models_post(self) -> None:
        body = self._guard_json_post(CODE_MAX_BODY_BYTES, loopback_only=True)
        if body is None:
            return
        try:
            _reject_unknown_fields(body, frozenset({"server_url", "action", "model"}))
            raw_action = body.get("action")
            action = str(raw_action or "").strip().lower()
            if action not in ("load", "unload"):
                raise ValueError("action must be 'load' or 'unload'")
            model = _validate_code_model(body.get("model"))
            if not model:
                raise ValueError("model is required")
            target_url = (
                _validate_local_server_url(body.get("server_url"), default=default_llama_server_url())
                or default_llama_server_url()
            )
            base_u = target_url.rstrip("/")
            if base_u.endswith("/v1"):
                base_u = base_u[:-3]
            parsed_t = urllib.parse.urlsplit(base_u)
            host_t = parsed_t.hostname or "127.0.0.1"
            port_t = parsed_t.port or (443 if parsed_t.scheme == "https" else 80)
            prefix_t = parsed_t.path.rstrip("/")
            conn_cls = http.client.HTTPSConnection if parsed_t.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host_t, port_t, timeout=15.0)
            req_bytes = json.dumps({"model": model}).encode("utf-8")
            try:
                conn.request(
                    "POST",
                    f"{prefix_t}/models/{action}",
                    body=req_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "Content-Length": str(len(req_bytes)),
                        "Connection": "close",
                    },
                )
                resp = conn.getresponse()
                raw = resp.read(256 * 1024 + 1)
                if len(raw) > 256 * 1024:
                    raise ValueError("upstream_response_too_large")
                if resp.status not in (200, 202):
                    self._send_json(
                        502,
                        {"error": "runner_http_error", "detail": f"HTTP {resp.status}"},
                    )
                    return
                if raw.strip():
                    payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
                    if not isinstance(payload, dict):
                        raise ValueError("upstream_not_object")
                else:
                    payload = {}
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
            self._send_json(200, {"ok": True, "action": action, "model": model, "upstream": payload})
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})
        except (OSError, http.client.HTTPException) as exc:
            self._send_json(502, {"error": "runner_unreachable", "detail": sanitize_text(type(exc).__name__)})

    def _handle_mcp_post(self) -> None:
        body = self._guard_json_post(CODE_MAX_BODY_BYTES, loopback_only=True)
        if body is None:
            return
        try:
            _reject_unknown_fields(
                body,
                frozenset({
                    "action", "name", "transport", "url",
                    "token", "allow_public", "read_only", "description", "query", "timeout_s",
                }),
            )
            bridge = _load_mcp_bridge_module()
            if bridge is None:
                self._send_json(503, {"error": "mcp_unavailable", "detail": "MCP bridge module unavailable"})
                return
            raw_action = body.get("action")
            if not isinstance(raw_action, str):
                raise ValueError("action must be a string")
            action = raw_action.strip().lower()
            if action == "add":
                name = body.get("name")
                transport = body.get("transport")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("name is required")
                if not isinstance(transport, str) or not transport.strip():
                    raise ValueError("transport is required ('http')")
                t_norm = transport.strip().lower()
                if t_norm == "stdio":
                    raise _RequestError(
                        403,
                        "stdio_cli_only",
                        "Registering stdio MCP servers is CLI-only for security (run 'sandrunes mcp add <name> --transport stdio --cmd ...').",
                    )
                if t_norm != "http":
                    raise ValueError("Web GUI MCP registration only supports 'http' transport")
                raw_url = body.get("url")
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise ValueError("url must be a non-empty string")
                raw_token = body.get("token")
                if raw_token is not None and not isinstance(raw_token, str):
                    raise ValueError("token must be a string")
                raw_desc = body.get("description")
                if raw_desc is not None and not isinstance(raw_desc, str):
                    raise ValueError("description must be a string")
                saved = bridge.save_mcp_server(
                    name=name,
                    transport="http",
                    url=raw_url,
                    token=raw_token,
                    allow_public=_validate_code_bool(body.get("allow_public"), "allow_public"),
                    read_only=_validate_code_bool(body.get("read_only"), "read_only"),
                    description=raw_desc or "",
                )
                self._send_json(200, {"ok": True, "action": "added", "server": saved})
                return
            if action == "remove":
                name = body.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("name is required")
                removed = bridge.remove_mcp_server(name)
                self._send_json(200, {"ok": True, "action": "removed", "removed": removed})
                return
            if action == "tools":
                name = body.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("name is required")
                query = body.get("query")
                if query is not None and not isinstance(query, str):
                    raise ValueError("query must be a string")
                timeout_s = _validate_code_timeout(body.get("timeout_s")) if body.get("timeout_s") is not None else 15.0
                disc = bridge.discover_mcp_tools(name, query=query, timeout_s=timeout_s)
                tools = disc.get("tools", []) if isinstance(disc, dict) else list(disc or [])
                out_disc: dict[str, Any] = {"ok": True, "server": name, "tools": tools, "count": len(tools)}
                if isinstance(disc, dict):
                    if "total_reported" in disc:
                        out_disc["total_reported"] = disc["total_reported"]
                    if disc.get("truncated"):
                        out_disc["truncated"] = True
                self._send_json(200, out_disc)
                return
            raise ValueError("action must be 'add', 'remove', or 'tools'")
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
        except (ValueError, RuntimeError) as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})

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
            role = item.get("role")
            content = item.get("content")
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
        self,
        resolved_peer: dict[str, Any] | None,
        target: urllib.parse.SplitResult,
        peer_token: str | None,
        router: Any = None,
        allow_pool: bool = True,
    ) -> tuple[http.client.HTTPConnection, dict[str, str], Any, bool]:
        """Open the chat upstream socket and build its request headers.

        A pinned mesh peer borrows a keep-alive connection from the router pool when
        ``acquire_ex`` is available (``allow_pool=False`` forces a fresh pinned socket for the
        single stale-socket retry); without ``acquire_ex`` the pinned path stays unpooled. The
        local path is never pooled. Returns ``(conn, headers, pool, reused)``: ``pool`` is the
        lender the socket must be handed back to via release/discard, or ``None`` when the
        caller owns the socket; ``reused`` marks a pooled socket that may have gone stale.
        """
        req_headers = {"Content-Type": "application/json"}
        pool: Any = None
        reused = False
        if resolved_peer:
            mesh_mod = _load_mesh_module()
            if mesh_mod is None:
                raise RuntimeError("Mesh module unavailable")
            if resolved_peer.get("pinned_ip"):
                pinned = resolved_peer
                conn = None
                acquire_ex = getattr(getattr(router, "pool", None), "acquire_ex", None)
                if allow_pool and callable(acquire_ex):
                    got = acquire_ex(pinned, timeout_s=60)
                    if isinstance(got, tuple):
                        conn = got[0] if got else None
                        reused = bool(got[1]) if len(got) > 1 else True
                    elif got is not None:
                        conn = got
                        reused = True
                    if conn is not None:
                        pool = router.pool
                if conn is None:
                    conn = mesh_mod.open_connection_for_pinned(pinned, timeout_s=60)
            else:
                conn, pinned = mesh_mod.open_pinned_mesh_connection(
                    str(resolved_peer["host"]),
                    int(resolved_peer["port"]),
                    scheme=str(resolved_peer.get("scheme", "http")),
                    timeout_s=60,
                )
            if pinned["pinned_ip"] != pinned["host"]:
                req_headers["Host"] = pinned["host_header"]
        else:
            transport = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
            target_host = "127.0.0.1" if (target.hostname or "").lower() == "localhost" else target.hostname
            conn = transport(target_host, target.port, timeout=60)
        if peer_token:
            req_headers["Authorization"] = f"Bearer {peer_token}"
        return conn, req_headers, pool, reused

    @staticmethod
    def _release_chat_upstream(
        pool: Any,
        pinned: dict[str, Any] | None,
        conn: http.client.HTTPConnection | None,
        response: http.client.HTTPResponse | None,
        *,
        reusable: bool,
    ) -> bool:
        """Close a finished chat exchange and hand a clean keep-alive socket back to the pool.

        Delegates to mesh.drain_and_release_pooled_conn() so framing verification,
        short drain timeout, and TLS pending-byte checks live in one choke point.
        """
        mesh_mod = _load_mesh_module()
        if mesh_mod is not None and hasattr(mesh_mod, "drain_and_release_pooled_conn"):
            return bool(mesh_mod.drain_and_release_pooled_conn(
                pool, pinned, conn, response, reusable=reusable
            ))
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

    def _handle_chat_stream(self) -> None:
        if not self._peer_allowed():
            self.close_connection = True
            self._send_json(403, {"error": "loopback_only"})
            return
        peer_token: str | None = None
        resolved_peer: dict[str, Any] | None = None
        route_label = "local"
        failover_label = ""
        srv: _SandruneUIHTTPServer = self.server  # type: ignore[assignment]
        router = srv.provider.get_router()
        try:
            self._require_same_origin_json_post()
            auth_err = self._check_tailnet_auth()
            if auth_err is not None:
                raise _RequestError(auth_err[0], auth_err[1]["error"], auth_err[1]["detail"])
            body = self._read_json_object(CODE_MAX_BODY_BYTES)
            _reject_unknown_fields(
                body,
                frozenset({
                    "server_url", "peer_id", "route", "model", "system", "prompt",
                    "auto_code", "history", "session_id", "max_turns", "timeout_s", "allow_chat", "allow_mcp",
                    "temperature", "top_p", "max_tokens",
                }),
            )
            raw_temp = body.get("temperature")
            if raw_temp is None:
                req_temp: float | None = None
            elif isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(float(raw_temp)) or not 0.0 <= float(raw_temp) <= 2.0:
                raise ValueError("temperature must be a finite number within 0.0..2.0")
            else:
                req_temp = float(raw_temp)
            raw_top_p = body.get("top_p")
            if raw_top_p is None:
                req_top_p: float | None = None
            elif isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)) or not math.isfinite(float(raw_top_p)) or not 0.01 <= float(raw_top_p) <= 1.0:
                raise ValueError("top_p must be a finite number within 0.01..1.0")
            else:
                req_top_p = float(raw_top_p)
            raw_max_tok = body.get("max_tokens")
            if raw_max_tok is None:
                req_max_tokens: int | None = None
            elif isinstance(raw_max_tok, bool) or not isinstance(raw_max_tok, int) or not 1 <= raw_max_tok <= 32768:
                raise ValueError("max_tokens must be an integer within 1..32768")
            else:
                req_max_tokens = raw_max_tok
            auto_code = _validate_code_bool(body.get("auto_code"), "auto_code")
            allow_chat = _validate_code_bool(body.get("allow_chat"), "allow_chat")
            allow_mcp = _validate_code_bool(body.get("allow_mcp"), "allow_mcp")
            if (auto_code or allow_chat or allow_mcp) and not _is_loopback_peer(self.client_address[0]):
                self.close_connection = True
                self._send_json(
                    403,
                    {"error": "loopback_only", "detail": "Auto Code Mode and MCP execution require a loopback peer"},
                )
                return
            history_msgs = self._validate_chat_history_payload(body.get("history"))
            raw_peer_id = body.get("peer_id")
            raw_route = str(body.get("route") or "").strip().lower()
            model_name = _validate_code_model(body.get("model")) or "local"
            user_system = (
                _validate_code_source(body["system"], "system")
                if body.get("system") not in (None, "")
                else None
            )
            prompt_text = _validate_code_source(body.get("prompt"), "prompt")
            req_session_id = _validate_code_session_id(body.get("session_id"))
            timeout_s = _validate_code_timeout(body.get("timeout_s")) if body.get("timeout_s") is not None else 15.0
            raw_max_turns = body.get("max_turns")
            if raw_max_turns is None:
                max_turns = 5
            elif isinstance(raw_max_turns, bool) or not isinstance(raw_max_turns, int) or not 1 <= raw_max_turns <= 8:
                raise ValueError("max_turns must be an integer within 1..8")
            else:
                max_turns = raw_max_turns

            code_mod = None
            session_key = req_session_id
            ephemeral_session = False
            effective_allow_mcp = bool(allow_mcp and auto_code)
            messages: list[dict[str, str]] = []
            if auto_code:
                code_mod = _load_code_mode()
                mcp_servers: list[dict[str, Any]] = []
                if effective_allow_mcp:
                    bridge = _load_mcp_bridge_module()
                    mcp_servers = bridge.list_mcp_servers_public() if bridge is not None else []
                sys_prompt = code_mod.build_unified_chat_system_prompt(
                    user_system, allow_chat=allow_chat, allow_mcp=effective_allow_mcp, mcp_servers=mcp_servers,
                )
                messages.append({"role": "system", "content": sys_prompt})
                if session_key is None:
                    session_key = secrets.token_hex(16)
                    ephemeral_session = True
            elif user_system is not None:
                messages.append({"role": "system", "content": user_system})
            messages.extend(history_msgs)
            messages.append({"role": "user", "content": prompt_text})
            # Routing sees the exact request the upstream receives so KV-prefix affinity in
            # select_candidates() and _finish_router_call() hashes the same message list.
            try:
                bridge_mod = _load_mesh_bridge_module()
            except RuntimeError as exc:
                raise _RequestError(503, "mesh_bridge_unavailable", sanitize_text(str(exc))) from exc
            local_url: str | None = None
            auto_candidates: list[Any] = []
            auto_primary_name = ""
            topo_nodes: list[dict[str, Any]] = []
            if raw_peer_id == "__auto__" or (raw_peer_id in (None, "") and raw_route == "auto"):
                route_label = "auto"
                if router is None:
                    raise ValueError("Smart fleet router unavailable")
                topo = srv.provider.get_mesh_topology(refresh=False)
                topo_nodes = list(topo.get("nodes") or [])
                mesh_mod = _load_mesh_module()
                if mesh_mod is None:
                    raise ValueError("Mesh module unavailable")
                cands = router.select_candidates(
                    [n for n in topo_nodes if not _is_utility_chat_node(n)],
                    messages=messages,
                    requested_model=model_name,
                    route="default",
                )
                auto_candidates = bridge_mod.build_auto_route_candidates(
                    cands, model_name=model_name, mesh_mod=mesh_mod,
                    trusted_only=True,
                )
                smart_cand = _resolve_smart_router_candidate(
                    mesh_mod,
                    bridge_mod,
                    model_name=model_name,
                    topo_nodes=topo_nodes,
                    allow_tailnet=bool(getattr(srv, "allow_tailnet", False)),
                )
                if smart_cand is not None:
                    auto_candidates = [
                        smart_cand,
                        *[c for c in auto_candidates if c.node_id != smart_cand.node_id],
                    ]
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
                resolved_peer = srv.provider.resolve_mesh_peer(
                    raw_peer_id, trusted_only=(auto_code or allow_chat or allow_mcp)
                )
                url = resolved_peer["base_url"]
                peer_token = resolved_peer.get("token")
            else:
                url = _validate_local_server_url(body.get("server_url"), CODE_DEFAULT_SERVER_URL)
                local_url = url
            target = urllib.parse.urlsplit(url)
            node_id_tel = str(resolved_peer.get("id") if resolved_peer else "local")
            node_name_tel = str(resolved_peer.get("name", resolved_peer.get("host")) if resolved_peer else "Local")
            link_tel = str(resolved_peer.get("link_mode", "self") if resolved_peer else "self")
            single_cand = bridge_mod.AutoRouteCandidate(
                pinned=resolved_peer or {},
                target=target,
                token=peer_token,
                node_id=node_id_tel,
                name=node_name_tel,
                link_mode=link_tel,
                model=model_name,
            )
        except _RequestError as exc:
            self._send_json(exc.status_code, exc.payload)
            return
        except CodeModeUnavailable as exc:
            self._send_json(503, {"error": "code_mode_unavailable", "detail": sanitize_text(str(exc))})
            return
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})
            return

        streaming = False
        stream_deadline = time.monotonic() + 300.0
        max_stream_bytes = 4 * 1024 * 1024
        stream_bytes = 0
        steps_run = 0
        turns_limit = max_turns if auto_code else 1
        call_id: str | None = None
        call_t0 = time.monotonic()
        call_ttft_ms: float | None = None
        call_comp_toks = 0
        call_prompt_toks = 0
        call_cached_toks = 0
        if router is not None:
            call_id = router.hub.start_call(
                route=route_label,
                node_id=node_id_tel,
                node_name=node_name_tel,
                model=model_name,
                priority="P0",
                client="web-ui",
                stream=True,
                link_mode=link_tel,
                failover=failover_label,
                prompt_preview=prompt_text[:96],
            )
        # Routed (pinned peer / auto) calls share the fleet concurrency gate; the local path is ungated.
        gate = getattr(router, "gate", None) if (router is not None and route_label != "local") else None
        gate_held = False
        if gate is not None:
            gate_held = bool(gate.acquire(priority="P0", timeout_s=30.0))
            if not gate_held:
                if call_id is not None:
                    router.hub.finish_call(call_id, status=503, error="router concurrency queue timed out")
                    call_id = None
                self.close_connection = True
                self._send_json(503, {"error": "router_busy", "detail": "Smart fleet router concurrency queue timed out"})
                return
        try:
            for turn_idx in range(1, turns_limit + 1):
                turn_chunks: list[str] = []
                turn_reasoning_chunks: list[str] = []
                cand_plan: list[Any] = (
                    auto_candidates
                    if (route_label == "auto" and not streaming and auto_candidates)
                    else [single_cand]
                )
                conn = None
                response = None
                pool: Any = None
                pool_pinned: dict[str, Any] | None = None
                last_fail_code = 502
                last_fail_msg = "Expected llama-server SSE"
                for c_idx, cand in enumerate(cand_plan):
                    c_pinned = cand.pinned or None
                    req_body: dict[str, Any] = {
                        "model": cand.model,
                        "messages": messages,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    if req_temp is not None:
                        req_body["temperature"] = req_temp
                    if req_top_p is not None:
                        req_body["top_p"] = req_top_p
                    if req_max_tokens is not None:
                        req_body["max_tokens"] = req_max_tokens
                    payload = json.dumps(req_body)
                    c_conn: http.client.HTTPConnection | None = None
                    c_resp: http.client.HTTPResponse | None = None
                    c_pool: Any = None
                    c_reused = False
                    c_failed = False
                    for c_attempt in (1, 2):
                        try:
                            c_conn, c_headers, c_pool, c_reused = self._open_chat_upstream(
                                c_pinned, cand.target, cand.token, router=router, allow_pool=(c_attempt == 1),
                            )
                        except RuntimeError as exc:
                            if route_label == "auto" and not streaming and c_idx + 1 < len(cand_plan):
                                if router is not None:
                                    router.record_failure(cand.node_id, str(exc))
                                c_failed = True
                                break
                            if streaming:
                                self._chat_event({"error": sanitize_text(str(exc))})
                            else:
                                self._send_json(500, {"error": "mesh_unavailable", "detail": sanitize_text(str(exc))})
                            return
                        except ValueError as exc:
                            if streaming:
                                self._chat_event({"error": sanitize_text(str(exc))})
                            else:
                                self._send_json(400, {"error": "invalid_request", "detail": sanitize_text(str(exc))})
                            return
                        try:
                            c_conn.request("POST", "/v1/chat/completions", payload, c_headers)
                            c_resp = c_conn.getresponse()
                            break
                        except (OSError, http.client.HTTPException) as exc:
                            # An idle pooled keep-alive socket may have been closed by the peer. Before any
                            # response headers exist nothing reached the browser, so one fresh retry is safe.
                            self._release_chat_upstream(c_pool, c_pinned, c_conn, None, reusable=False)
                            c_conn, c_pool = None, None
                            if c_reused and c_attempt == 1:
                                continue
                            if router is not None:
                                router.record_failure(cand.node_id, type(exc).__name__)
                            last_fail_msg = f"Upstream error ({type(exc).__name__})"
                            c_failed = True
                            break
                    if c_failed:
                        if route_label == "auto" and not streaming and c_idx + 1 < len(cand_plan):
                            continue
                        break
                    if c_resp.status == 200 and c_resp.headers.get_content_type() == "text/event-stream":
                        conn, response, pool, pool_pinned = c_conn, c_resp, c_pool, c_pinned
                        resolved_peer, target, peer_token = c_pinned, cand.target, cand.token
                        node_id_tel, node_name_tel, link_tel, model_name = cand.node_id, cand.name, cand.link_mode, cand.model
                        if route_label == "auto" and c_idx > 0:
                            failover_label = f"{auto_primary_name}->{cand.name}"
                        break
                    last_fail_msg = f"Expected llama-server SSE, got HTTP {c_resp.status}"
                    last_fail_code = 502
                    self._release_chat_upstream(c_pool, c_pinned, c_conn, c_resp, reusable=False)
                    if c_resp.status >= 500 and router is not None:
                        router.record_failure(cand.node_id, f"HTTP {c_resp.status}")
                    if route_label == "auto" and not streaming and c_resp.status >= 500 and c_idx + 1 < len(cand_plan):
                        continue
                    break

                if conn is None or response is None:
                    if streaming:
                        self._chat_event({"error": last_fail_msg})
                    else:
                        self._send_json(last_fail_code, {"error": "upstream_error", "detail": last_fail_msg})
                    return

                stream_ok = False
                try:
                    if not streaming:
                        self.close_connection = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.send_header("X-Frame-Options", "DENY")
                        self.send_header("Referrer-Policy", "no-referrer")
                        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        streaming = True
                        if auto_code and session_key is not None:
                            self._chat_event({"auto_code": True, "session_id": session_key})
                    routed_model_hdr = (response.getheader("X-Sandrune-Routed-Model") or "").strip()
                    routed_host_hdr = (
                        response.getheader("X-Sandrune-Routed-Host")
                        or response.getheader("X-Mesh-Node")
                        or ""
                    ).strip()
                    task_class_hdr = (response.getheader("X-Sandrune-Task-Class") or "").strip()
                    router_src_hdr = (response.getheader("X-Sandrune-Router-Source") or "").strip()
                    s1_ms_hdr = (response.getheader("X-Sandrune-SystemOne-Ms") or "").strip()
                    complexity_hdr = (response.getheader("X-Sandrune-Complexity") or "").strip()
                    eff_model = routed_model_hdr or (
                        str(resolved_peer.get("active_model") or "") if isinstance(resolved_peer, dict) else ""
                    ) or model_name
                    if routed_host_hdr:
                        eff_host = routed_host_hdr
                    elif routed_model_hdr:
                        eff_host = _resolve_host_for_model(routed_model_hdr, topo_nodes, node_name_tel)
                    else:
                        eff_host = node_name_tel
                    if eff_model and eff_model not in ("auto", "local"):
                        model_name = eff_model
                    if eff_host:
                        node_name_tel = eff_host
                    if route_label != "local" or routed_model_hdr or routed_host_hdr:
                        self._chat_event({
                            "route_meta": {
                                "model": sanitize_text(eff_model),
                                "host": sanitize_text(eff_host),
                                "route": route_label,
                                "task_class": sanitize_text(task_class_hdr),
                                "router_source": sanitize_text(router_src_hdr),
                                "systemone_ms": sanitize_text(s1_ms_hdr),
                                "complexity": sanitize_text(complexity_hdr),
                                "failover": sanitize_text(failover_label or ""),
                            }
                        })
                    while True:
                        if time.monotonic() > stream_deadline:
                            raise ValueError("Chat stream exceeded wall-clock deadline")
                        line = response.readline(CODE_MAX_BODY_BYTES + 1)
                        if not line or len(line) > CODE_MAX_BODY_BYTES:
                            raise ValueError("Incomplete or oversized event")
                        stream_bytes += len(line)
                        if stream_bytes > max_stream_bytes:
                            raise ValueError("Chat stream exceeded total byte cap")
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            stream_ok = True
                            break
                        event = json.loads(data, parse_constant=_reject_json_constant)
                        if not isinstance(event, dict) or "error" in event:
                            raise ValueError("Invalid chat event")
                        choices = event.get("choices")
                        if not isinstance(choices, list):
                            raise ValueError("Missing chat choices")
                        delta = choices[0].get("delta", {}) if choices else {}
                        # Forward text only, never raw tool calls or executable instructions.
                        out = {k: delta[k] for k in ("reasoning_content", "content") if isinstance(delta.get(k), str)}
                        if "reasoning_content" in out:
                            turn_reasoning_chunks.append(out["reasoning_content"])
                            if call_ttft_ms is None:
                                call_ttft_ms = (time.monotonic() - call_t0) * 1000.0
                        if "content" in out:
                            if call_ttft_ms is None:
                                call_ttft_ms = (time.monotonic() - call_t0) * 1000.0
                            turn_chunks.append(out["content"])
                            call_comp_toks += 1
                        usage = event.get("usage") or {}
                        if isinstance(usage.get("completion_tokens"), int):
                            out["completion_tokens"] = usage["completion_tokens"]
                            call_comp_toks = usage["completion_tokens"]
                        if isinstance(usage.get("prompt_tokens"), int):
                            call_prompt_toks = usage["prompt_tokens"]
                        pdet = usage.get("prompt_tokens_details")
                        if isinstance(pdet, dict) and isinstance(pdet.get("cached_tokens"), int):
                            call_cached_toks = pdet["cached_tokens"]
                        if out:
                            self._chat_event(out)
                finally:
                    # Only a fully consumed body goes back to the pool (after a bounded leftover drain).
                    self._release_chat_upstream(pool, pool_pinned, conn, response, reusable=stream_ok)

                if not auto_code:
                    call_id = self._finish_router_call(
                        router, call_id, node_id_tel=node_id_tel, node_name_tel=node_name_tel,
                        model_name=model_name, link_tel=link_tel, failover_label=failover_label,
                        call_t0=call_t0, call_ttft_ms=call_ttft_ms,
                        call_prompt_toks=call_prompt_toks, call_comp_toks=call_comp_toks,
                        call_cached_toks=call_cached_toks, messages=messages,
                    )
                    self._chat_event({"done": True})
                    return

                turn_text = "".join(turn_chunks)
                if code_mod is not None and callable(getattr(code_mod, "extract_tool_python_blocks", None)):
                    blocks = code_mod.extract_tool_python_blocks(turn_text, require_sdk_ref=(steps_run == 0))
                elif code_mod is not None:
                    blocks = code_mod.extract_python_blocks(turn_text)
                else:
                    blocks = []
                if not blocks:
                    if req_session_id is not None:
                        ss_mod = _load_session_store()
                        if ss_mod is not None:
                            try:
                                ss_mod.append_session_event(
                                    req_session_id, "user", {"text": prompt_text, "model": model_name}
                                )
                                ss_mod.append_session_event(
                                    req_session_id, "router",
                                    {"node": node_name_tel, "link": link_tel, "failover": failover_label or ""},
                                    event_type="route",
                                )
                                turn_rc_txt = "".join(turn_reasoning_chunks)
                                if turn_rc_txt:
                                    ss_mod.append_session_event(
                                        req_session_id, "model:thinking", {"text": turn_rc_txt}, event_type="thinking"
                                    )
                                ss_mod.append_session_event(
                                    req_session_id, "assistant",
                                    {"text": turn_text, "used_code": steps_run > 0, "node": node_name_tel},
                                )
                            except (OSError, ValueError) as exc:
                                print(f"sandrune-ui: session log skipped ({type(exc).__name__})", file=sys.stderr)
                    call_id = self._finish_router_call(
                        router, call_id, node_id_tel=node_id_tel, node_name_tel=node_name_tel,
                        model_name=model_name, link_tel=link_tel, failover_label=failover_label,
                        call_t0=call_t0, call_ttft_ms=call_ttft_ms,
                        call_prompt_toks=call_prompt_toks, call_comp_toks=call_comp_toks,
                        call_cached_toks=call_cached_toks, messages=messages,
                    )
                    self._chat_event({
                        "done": True,
                        "used_code": steps_run > 0,
                        "session_id": session_key,
                    })
                    return

                code = "\n".join(blocks)
                self._chat_event({"status": "running_code", "turn": turn_idx})
                step_deadline = min(stream_deadline, time.monotonic() + float(timeout_s))
                step_handlers = build_live_host_handlers(
                    code_mod,
                    srv.provider,
                    server_url=local_url if allow_chat else None,
                    allow_chat=allow_chat,
                    allow_mcp=effective_allow_mcp,
                    chat_timeout_s=timeout_s,
                    deadline_fn=lambda: step_deadline,
                )
                report = code_mod.execute_code(
                    code,
                    host_handlers=step_handlers,
                    timeout_s=timeout_s,
                    allow_chat=allow_chat,
                    allow_mcp=effective_allow_mcp,
                    server_url=local_url if allow_chat else None,
                    session_id=session_key,
                )
                steps_run += 1
                self._chat_event({
                    "code_step": {
                        "turn": turn_idx,
                        "code": code,
                        "ok": bool(report.get("ok")),
                        "stdout": report.get("stdout", ""),
                        "stderr": report.get("stderr", ""),
                        "result": report.get("result"),
                        "error": report.get("error"),
                        "calls": report.get("calls", []),
                        "duration_ms": report.get("duration_ms", 0.0),
                        "truncated": bool(report.get("truncated", False)),
                    }
                })
                obs_msg = (
                    code_mod.format_observation(report)
                    if callable(getattr(code_mod, "format_observation", None))
                    else "Observation\n" + json.dumps(
                        {k: report.get(k) for k in ("error", "stdout", "stderr", "result", "truncated")},
                        allow_nan=False,
                        separators=(",", ":"),
                    )[:8192]
                )
                asst_turn_msg: dict[str, str] = {"role": "assistant", "content": turn_text}
                turn_reasoning_text = "".join(turn_reasoning_chunks)
                if turn_reasoning_text:
                    asst_turn_msg["reasoning_content"] = turn_reasoning_text
                messages.append(asst_turn_msg)
                messages.append({"role": "user", "content": obs_msg})
                if turn_idx < turns_limit:
                    self._chat_event({"turn_reset": turn_idx + 1})
            # Every upstream turn succeeded; close the ledger entry as 200 so finally: does not log a 502.
            call_id = self._finish_router_call(
                router, call_id, node_id_tel=node_id_tel, node_name_tel=node_name_tel,
                model_name=model_name, link_tel=link_tel, failover_label=failover_label,
                call_t0=call_t0, call_ttft_ms=call_ttft_ms,
                call_prompt_toks=call_prompt_toks, call_comp_toks=call_comp_toks,
                call_cached_toks=call_cached_toks, messages=messages,
            )
            self._chat_event({"error": "maximum turns reached", "done": True, "used_code": steps_run > 0})
        except (OSError, http.client.HTTPException, ValueError, AttributeError, RecursionError) as exc:
            # Neither diagnostics nor logs may include transcript text.
            detail = "Local chat stream failed (" + type(exc).__name__ + ")"
            try:
                if streaming:
                    self._chat_event({"error": detail})
                else:
                    self._send_json(502, {"error": "upstream_error", "detail": detail})
            except OSError:
                return  # Browser disconnected.
        finally:
            if gate_held and gate is not None:
                gate.release()
            if router is not None and call_id is not None:
                router.hub.finish_call(call_id, status=502, error="stream ended or failed")
            if ephemeral_session and code_mod is not None and session_key is not None:
                try:
                    code_mod.clear_session(session_key)
                except (OSError, KeyError, RuntimeError, ValueError) as exc:
                    sys.stderr.write(
                        f"sandrune-ui: clear_session cleanup failed: {type(exc).__name__}\n"
                    )

    def do_POST(self) -> None:
        route = urllib.parse.urlsplit(self.path).path
        if route in ("/api/stt/start", "/api/stt/chunk", "/api/stt/close"):
            # A browser abort may close the socket during either read or reply.
            try:
                self._handle_stt(route)
            except OSError:
                self.close_connection = True
            return
        if route == "/api/auth/login":
            self._handle_auth_login()
            return
        if route == "/api/auth/logout":
            self._handle_auth_logout()
            return
        if route == "/api/chat/stream":
            self._handle_chat_stream()
            return
        if route == "/api/mesh/control":
            self._handle_mesh_control_post()
            return
        if route == "/api/fleet/failover-drill":
            self._handle_failover_drill_post()
            return
        if route == "/api/peers":
            self._handle_peers_post()
            return
        if route.startswith("/api/sessions/"):
            self._handle_sessions_post(route)
            return
        if route == "/api/runner/models":
            self._handle_runner_models_post()
            return
        if route == "/api/mcp":
            self._handle_mcp_post()
            return
        if route in CODE_POST_ROUTES:
            self._handle_code_post(route)
            return
        self._reject_write()

    def do_PUT(self) -> None:
        self._reject_write()

    def do_DELETE(self) -> None:
        self._reject_write()

    def do_PATCH(self) -> None:
        self._reject_write()

    def do_OPTIONS(self) -> None:
        self._reject_write()

    def do_TRACE(self) -> None:
        self._reject_write()


def _load_session_store() -> Any:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import session_store  # noqa: PLC0415
        return session_store
    except ImportError as exc:
        print(f"sandrune-ui: session_store unavailable ({type(exc).__name__})", file=sys.stderr)
        return None


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    prefix: str | None = None,
    models_dir: str | None = None,
    allow_ephemeral_port: bool = False,
    cache_dir: Path | None = None,
    evolve_dir: Path | None = None,
    allow_tailnet: bool = False,
    auth_token: str | None = None,
    control_state_path: Path | None = None,
) -> tuple[_SandruneUIHTTPServer, dict[str, Any]]:
    """Fail-closed constructor: requires verified opt-in UI installation before binding."""
    clean_host = validate_host(host)
    if not (_is_loopback_bind_host(clean_host) or allow_tailnet):
        raise ValueError(
            f"invalid --host {host!r}: SandRunes Web GUI only binds to loopback addresses (127.0.0.1, ::1, localhost)"
        )
    resolved_token: str | None = None
    if allow_tailnet:
        mesh_mod = _load_mesh_module()
        if mesh_mod is None:
            raise RuntimeError("Mesh module required for --tailnet UI binding")
        clean_host = mesh_mod.resolve_bind_host_ip(clean_host, tailnet_only=True)
        if auth_token == "auto":
            resolved_token = f"sr_ui_{secrets.token_urlsafe(24)}"
        elif auth_token is not None and str(auth_token).strip():
            resolved_token = reject_control_chars(str(auth_token).strip(), "--auth-token")
        else:
            raise ValueError("--tailnet Web GUI requires a non-empty --auth-token (or 'auto')")
    clean_port = validate_port(port, allow_ephemeral=allow_ephemeral_port)

    st = ui_status(prefix=prefix)
    if not st.get("installed"):
        raise RuntimeError(
            "SandRunes opt-in web GUI is not installed "
            f"(checked {st['install_dir']}). Run 'sandrunes ui install' first."
        )
    if not st.get("verified"):
        raise RuntimeError(
            f"SandRunes web GUI integrity check failed: {st.get('error', 'corrupt installation')}. "
            "Run 'sandrunes ui install' to reinstall cleanly."
        )

    idx_path = Path(st["install_dir_abs"]) / INDEX_FILENAME
    html_bytes = _read_regular_file_nofollow(idx_path, max_bytes=UI_MAX_BUNDLE_BYTES + 1)
    expected_sha = str(st.get("expected_sha256") or st.get("sha256") or "")
    if not (0 < len(html_bytes) < UI_MAX_BUNDLE_BYTES) or sha256_bytes(html_bytes) != expected_sha:
        raise RuntimeError(
            "SandRunes web GUI bundle changed during load (SHA-256 mismatch). "
            "Run 'sandrunes ui install' to reinstall cleanly."
        )
    provider = LiveProbeProvider(
        ui_meta=st,
        models_dir=models_dir,
        cache_dir=cache_dir,
        evolve_dir=evolve_dir,
        control_state_path=control_state_path,
    )
    httpd = _SandruneUIHTTPServer(
        (clean_host, clean_port),
        html_bytes,
        provider,
        allow_tailnet=allow_tailnet,
        auth_token=resolved_token,
    )
    return httpd, st


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8090,
    prefix: str | None = None,
    open_browser: bool = False,
    models_dir: str | None = None,
    allow_tailnet: bool = False,
    auth_token: str | None = None,
) -> int:
    httpd, st = create_ui_server(
        host=host,
        port=port,
        prefix=prefix,
        models_dir=models_dir,
        allow_tailnet=allow_tailnet,
        auth_token=auth_token,
        control_state_path=Path.home() / ".config" / "sandrune" / "mesh_control.json",
    )
    bound_host, bound_port = httpd.server_address[:2]
    host_disp = f"[{bound_host}]" if ":" in str(bound_host) else str(bound_host)
    url = f"http://{host_disp}:{bound_port}/"
    print(f"SandRunes opt-in Web GUI v{st.get('version', UI_VERSION)} ({st.get('bundle_bytes', 0)} bytes)")
    ephemeral_token = auth_token is None or auth_token == "auto"
    if allow_tailnet and httpd.auth_token:
        print(f"Serving token-gated Tailnet UI at {url}  (Ctrl+C to stop)")
        if ephemeral_token:
            print(f"Tailnet UI unlock token: {httpd.auth_token}", file=sys.stderr)
    else:
        print(f"Serving read-only UI at {url}  (Ctrl+C to stop)")
        print("Code Mode, /api/chat/stream and /api/stt/* POST routes require same-origin loopback access.")
    try:
        if open_browser:
            try:
                opened = webbrowser.open(url, new=2)
                if not opened:
                    print(
                        f"sandrune-ui: could not launch browser automatically; open {url}",
                        file=sys.stderr,
                    )
            except Exception as exc:
                print(
                    f"sandrune-ui: browser launch skipped ({sanitize_text(exc)}); open {url}",
                    file=sys.stderr,
                )
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopped SandRunes Web GUI.")
    finally:
        httpd.server_close()
    return 0
