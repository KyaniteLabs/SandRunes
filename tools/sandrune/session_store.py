#!/usr/bin/env python3
"""SandRunes durable cross-device session store and 2-role pairing URIs."""

from __future__ import annotations

import errno
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time
from typing import Any
import urllib.parse

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
ALLOWED_EVENT_SOURCES = frozenset(_pb.load_planner_catalog("session_store_allowed_event_sources"))
ALLOWED_PAIR_ROLES = frozenset(_pb.load_planner_catalog("session_store_allowed_pair_roles"))
MAX_EVENT_BYTES = 65536
MAX_SESSION_READ_LIMIT = 500
MAX_LIST_SESSIONS = 100
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def default_sessions_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return (Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")) / "sandrune" / "sessions"


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a string")
    clean = session_id.strip()
    if ".." in clean or not SESSION_ID_RE.fullmatch(clean):
        raise ValueError("session_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63} without '..'")
    return clean


def _ignore_perm_err(fn: Any, *args: Any) -> None:
    try:
        fn(*args)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EINVAL):
            raise


def _ensure_sessions_dir(sessions_dir: Path | None = None) -> Path:
    root = Path(sessions_dir) if sessions_dir is not None else default_sessions_dir()
    if root.is_symlink():
        raise ValueError(f"refusing symlinked sessions directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    _ignore_perm_err(os.chmod, root, 0o700)
    return root


def _session_path(session_id: str, sessions_dir: Path | None = None, *, create_dir: bool = True) -> Path:
    clean_id = validate_session_id(session_id)
    root = _ensure_sessions_dir(sessions_dir) if create_dir else (Path(sessions_dir) if sessions_dir is not None else default_sessions_dir())
    base_real = os.path.realpath(str(root))
    candidate = os.path.join(base_real, f"{clean_id}.jsonl")
    if os.path.islink(candidate):
        raise ValueError(f"refusing symlinked session file: {clean_id}.jsonl")
    target_real = os.path.realpath(candidate)
    if os.path.commonpath([base_real, target_real]) != base_real or os.path.dirname(target_real) != base_real:
        raise ValueError(f"session path escapes sessions directory: {clean_id!r}")
    return Path(target_real)


def _open_nofollow(path: Path, flags: int, mode: int = 0o600, *, base_dir: Path | None = None) -> int:
    target_real = os.path.realpath(str(path))
    if base_dir is not None:
        base_real = os.path.realpath(str(base_dir))
        if os.path.commonpath([base_real, target_real]) != base_real or os.path.dirname(target_real) != base_real:
            raise ValueError(f"session path escapes sessions directory: {path.name!r}")
    return os.open(target_real, flags | getattr(os, "O_NOFOLLOW", 0), mode)


def _sanitize_payload(payload: Any) -> Any:
    encoded = _pb.dumps_strict_json(payload, indent=None)
    if len(encoded.encode("utf-8")) > MAX_EVENT_BYTES:
        raise ValueError(f"session event payload exceeds {MAX_EVENT_BYTES} bytes")
    return json.loads(encoded)


def _read_lines_locked(fd: int) -> list[dict[str, Any]]:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while (chunk := os.read(fd, 65536)):
        chunks.append(chunk)
    events: list[dict[str, Any]] = []
    for line in b"".join(chunks).decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("seq"), int):
            events.append(obj)
    return events


def _validate_host(host: str, label: str = "host") -> str:
    clean = _pb.reject_control_chars(str(host or "").strip(), label)
    if not clean or any(ch in clean for ch in ("/", "\\", "@", "?", "#", " ")):
        raise ValueError(f"invalid {label} for pairing URI: {clean!r}")
    return clean


def append_session_event(
    session_id: str,
    source: str,
    payload: Any,
    *,
    event_type: str = "message",
    sessions_dir: Path | None = None,
) -> dict[str, Any]:
    """Append one source-attributed event with a monotonic seq number."""
    clean_id = validate_session_id(session_id)
    clean_src = _pb.reject_control_chars(str(source or "").strip().lower(), "source")
    if clean_src not in ALLOWED_EVENT_SOURCES:
        raise ValueError(f"unsupported event source {clean_src!r}; expected one of {sorted(ALLOWED_EVENT_SOURCES)}")
    clean_type = _pb.reject_control_chars(str(event_type or "message").strip().lower(), "event_type")
    if not clean_type or len(clean_type) > 48:
        raise ValueError("event_type must be 1..48 printable characters")
    clean_payload = _sanitize_payload(payload)
    root = _ensure_sessions_dir(sessions_dir)
    path = _session_path(clean_id, sessions_dir=root, create_dir=True)
    fd = _open_nofollow(path, os.O_RDWR | os.O_CREAT, 0o600, base_dir=root)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"session path is not a regular file: {path.name}")
        _ignore_perm_err(os.fchmod, fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            next_seq = max((ev["seq"] for ev in _read_lines_locked(fd)), default=0) + 1
            record: dict[str, Any] = {
                "seq": next_seq,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "session_id": clean_id,
                "source": clean_src,
                "type": clean_type,
                "payload": clean_payload,
            }
            line_bytes = (_pb.dumps_strict_json(record, indent=None) + "\n").encode("utf-8")
            os.lseek(fd, 0, os.SEEK_END)
            view, written = memoryview(line_bytes), 0
            while written < len(line_bytes):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write appending session event")
                written += n
            os.fsync(fd)
            return record
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_session_events(
    session_id: str,
    *,
    after_seq: int = 0,
    limit: int = 200,
    sessions_dir: Path | None = None,
) -> dict[str, Any]:
    """Read events with seq > after_seq in ascending monotonic order."""
    clean_id = validate_session_id(session_id)
    _pb.require_int(after_seq, "after_seq", min_value=0)
    _pb.require_int(limit, "limit", min_value=1, max_value=MAX_SESSION_READ_LIMIT)
    root = Path(sessions_dir) if sessions_dir is not None else default_sessions_dir()
    base_real = os.path.realpath(str(root))
    path = _session_path(clean_id, sessions_dir=root, create_dir=False)
    path_real = os.path.realpath(str(path))
    if os.path.commonpath([base_real, path_real]) != base_real or os.path.dirname(path_real) != base_real:
        raise ValueError(f"session path escapes sessions directory: {clean_id!r}")
    if not os.path.isfile(path_real):
        return {"session_id": clean_id, "events": [], "next_seq": after_seq, "latest_seq": 0, "exists": False}
    fd = _open_nofollow(Path(path_real), os.O_RDONLY, 0o600, base_dir=Path(base_real))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"session path is not a regular file: {path.name}")
        fcntl.flock(fd, fcntl.LOCK_SH)
        try:
            all_events = _read_lines_locked(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    latest_seq = max((ev["seq"] for ev in all_events), default=0)
    filtered = [ev for ev in all_events if ev["seq"] > after_seq]
    page = filtered[:limit]
    return {
        "session_id": clean_id,
        "events": page,
        "next_seq": page[-1]["seq"] if page else after_seq,
        "latest_seq": latest_seq,
        "truncated": len(filtered) > limit,
        "exists": True,
    }


def list_sessions(*, limit: int = 50, sessions_dir: Path | None = None) -> list[dict[str, Any]]:
    """List durable sessions ordered by most recent modification time."""
    _pb.require_int(limit, "limit", min_value=1, max_value=MAX_LIST_SESSIONS)
    root = Path(sessions_dir) if sessions_dir is not None else default_sessions_dir()
    if not root.is_dir() or root.is_symlink():
        return []
    candidates: list[tuple[float, Path]] = []
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_file() or not entry.name.endswith(".jsonl"):
            continue
        stem = entry.name[:-6]
        if not SESSION_ID_RE.fullmatch(stem) or ".." in stem:
            continue
        try:
            candidates.append((entry.stat().st_mtime, entry))
        except OSError:
            continue
    candidates.sort(key=lambda item: item[0], reverse=True)
    out: list[dict[str, Any]] = []
    for mtime, path in candidates[:limit]:
        sid = path.name[:-6]
        try:
            res = read_session_events(sid, after_seq=0, limit=MAX_SESSION_READ_LIMIT, sessions_dir=root)
        except (OSError, ValueError):
            continue
        evs = res["events"]
        title = sid
        for ev in evs:
            if ev.get("source") == "user":
                pl = ev.get("payload")
                txt = pl.get("text") if isinstance(pl, dict) else (pl if isinstance(pl, str) else "")
                if isinstance(txt, str) and txt.strip():
                    clean_t = _CTRL_RE.sub(" ", txt).strip()
                    title = clean_t[:48] + ("..." if len(clean_t) > 48 else "")
                    break
        out.append({
            "session_id": sid,
            "title": title,
            "event_count": len(evs),
            "latest_seq": res["latest_seq"],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(mtime)),
            "sources": sorted({str(ev.get("source") or "") for ev in evs if ev.get("source")}),
        })
    return out


def new_session_id(prefix: str = "sr") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", str(prefix or "sr")).strip("-.") or "sr"
    return f"{clean[:20]}-{secrets.token_hex(6)}"


def build_pairing_uri(
    *,
    host: str,
    port: int,
    role: str = "chat",
    token: str | None = None,
    name: str | None = None,
    scheme: str = "http",
) -> str:
    """Build a 2-role SandRunes pairing URI (chat or admin)."""
    clean_host = _validate_host(host, "host")
    _pb.require_int(port, "port", min_value=1, max_value=65535)
    clean_role = _pb.reject_control_chars(str(role or "chat").strip().lower(), "role")
    if clean_role not in ALLOWED_PAIR_ROLES:
        raise ValueError("role must be 'chat' or 'admin'")
    clean_scheme = _pb.reject_control_chars(str(scheme or "http").strip().lower(), "scheme")
    if clean_scheme not in ("http", "https"):
        raise ValueError("scheme must be 'http' or 'https'")
    params = {"host": clean_host, "port": str(port), "role": clean_role, "scheme": clean_scheme}
    if token is not None and str(token).strip():
        params["token"] = _pb.reject_control_chars(str(token).strip(), "token")
    if name is not None and str(name).strip():
        params["name"] = _pb.reject_control_chars(str(name).strip(), "name")[:64]
    return "sandrunes://pair?" + urllib.parse.urlencode(params)


def parse_pairing_uri(uri: str) -> dict[str, Any]:
    """Validate and parse a sandrunes://pair?... capability URI."""
    raw = _pb.reject_control_chars(str(uri or "").strip(), "pairing URI")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "sandrunes" or parsed.netloc.lower() != "pair":
        raise ValueError("pairing URI must start with sandrunes://pair?")
    if parsed.fragment or parsed.username is not None or parsed.password is not None:
        raise ValueError("pairing URI must not contain userinfo or fragment")
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
    host = _validate_host((qs.get("host") or [""])[0], "pairing URI host")
    raw_port = (qs.get("port") or [""])[0].strip()
    if not raw_port.isdigit():
        raise ValueError("pairing URI missing valid numeric port")
    port = int(raw_port)
    if not (1 <= port <= 65535):
        raise ValueError("pairing URI port out of range (1..65535)")
    role = (qs.get("role") or ["chat"])[0].strip().lower()
    if role not in ALLOWED_PAIR_ROLES:
        raise ValueError("pairing URI role must be 'chat' or 'admin'")
    scheme = (qs.get("scheme") or ["http"])[0].strip().lower()
    if scheme not in ("http", "https"):
        raise ValueError("pairing URI scheme must be 'http' or 'https'")
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return {
        "host": host,
        "port": port,
        "scheme": scheme,
        "role": role,
        "address": f"{scheme}://{host_fmt}:{port}",
        "token": (qs.get("token") or [""])[0].strip() or None,
        "name": (qs.get("name") or [""])[0].strip()[:64] or None,
    }
