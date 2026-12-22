#!/usr/bin/env python3
"""SandRunes durable cross-device session store and 2-role pairing URIs.

Pure Python 3 standard library. Provides:
  - Append-only JSONL sessions under ~/.local/share/sandrune/sessions/<id>.jsonl
    with 0700 directory, 0600 files, O_NOFOLLOW writes, fcntl.flock serialization,
    validated session IDs, monotonic seq numbers, and source-attributed events
    (user, assistant, router, systemone, model:thinking, sandbox:sr, mcp, receipt).
  - 2-role capability-scoped pairing URIs:
      sandrunes://pair?host=...&port=...&role=chat|admin&token=...&name=...&scheme=...
"""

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

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
ALLOWED_EVENT_SOURCES = frozenset({
    "user",
    "assistant",
    "router",
    "systemone",
    "model:thinking",
    "sandbox:sr",
    "mcp",
    "receipt",
})
ALLOWED_PAIR_ROLES = frozenset({"chat", "admin"})
MAX_EVENT_BYTES = 65536
MAX_SESSION_READ_LIMIT = 500
MAX_LIST_SESSIONS = 100
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def default_sessions_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "sandrune" / "sessions"


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a string")
    clean = session_id.strip()
    if ".." in clean or not SESSION_ID_RE.fullmatch(clean):
        raise ValueError("session_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63} without '..'")
    return clean


def _reject_ctrl(val: str, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string")
    if _CTRL_RE.search(val):
        raise ValueError(f"{label} must not contain control characters")
    return val


def _ensure_sessions_dir(sessions_dir: Path | None = None) -> Path:
    root = Path(sessions_dir) if sessions_dir is not None else default_sessions_dir()
    if root.is_symlink():
        raise ValueError(f"refusing symlinked sessions directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EINVAL):
            raise
    return root


def _session_path(session_id: str, sessions_dir: Path | None = None) -> Path:
    clean_id = validate_session_id(session_id)
    root = _ensure_sessions_dir(sessions_dir)
    path = root / f"{clean_id}.jsonl"
    if path.is_symlink():
        raise ValueError(f"refusing symlinked session file: {path.name}")
    return path


def _open_nofollow(path: Path, flags: int, mode: int = 0o600) -> int:
    open_flags = flags | getattr(os, "O_NOFOLLOW", 0)
    return os.open(str(path), open_flags, mode)


def _sanitize_payload(payload: Any) -> Any:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if len(encoded.encode("utf-8")) > MAX_EVENT_BYTES:
        raise ValueError(f"session event payload exceeds {MAX_EVENT_BYTES} bytes")
    return json.loads(encoded)


def _read_lines_locked(fd: int) -> list[dict[str, Any]]:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    raw = b"".join(chunks).decode("utf-8", errors="replace")
    events: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("seq"), int):
            events.append(obj)
    return events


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
    clean_src = _reject_ctrl(str(source or "").strip().lower(), "source")
    if clean_src not in ALLOWED_EVENT_SOURCES:
        raise ValueError(
            f"unsupported event source {clean_src!r}; expected one of {sorted(ALLOWED_EVENT_SOURCES)}"
        )
    clean_type = _reject_ctrl(str(event_type or "message").strip().lower(), "event_type")
    if not clean_type or len(clean_type) > 48:
        raise ValueError("event_type must be 1..48 printable characters")
    clean_payload = _sanitize_payload(payload)
    path = _session_path(clean_id, sessions_dir=sessions_dir)
    fd = _open_nofollow(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"session path is not a regular file: {path.name}")
        try:
            os.fchmod(fd, 0o600)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EINVAL):
                raise
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            existing = _read_lines_locked(fd)
            next_seq = (max((ev["seq"] for ev in existing), default=0)) + 1
            record: dict[str, Any] = {
                "seq": next_seq,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "session_id": clean_id,
                "source": clean_src,
                "type": clean_type,
                "payload": clean_payload,
            }
            line_bytes = (json.dumps(record, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
            os.lseek(fd, 0, os.SEEK_END)
            view = memoryview(line_bytes)
            written = 0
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
    if isinstance(after_seq, bool) or not isinstance(after_seq, int) or after_seq < 0:
        raise ValueError("after_seq must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_SESSION_READ_LIMIT):
        raise ValueError(f"limit must be an integer in 1..{MAX_SESSION_READ_LIMIT}")
    root = Path(sessions_dir) if sessions_dir is not None else default_sessions_dir()
    path = root / f"{clean_id}.jsonl"
    if path.is_symlink():
        raise ValueError(f"refusing symlinked session file: {path.name}")
    if not path.is_file():
        return {"session_id": clean_id, "events": [], "next_seq": after_seq, "latest_seq": 0, "exists": False}
    fd = _open_nofollow(path, os.O_RDONLY, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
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
    next_seq = page[-1]["seq"] if page else after_seq
    return {
        "session_id": clean_id,
        "events": page,
        "next_seq": next_seq,
        "latest_seq": latest_seq,
        "truncated": len(filtered) > limit,
        "exists": True,
    }


def list_sessions(
    *,
    limit: int = 50,
    sessions_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """List durable sessions ordered by most recent modification time."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIST_SESSIONS):
        raise ValueError(f"limit must be an integer in 1..{MAX_LIST_SESSIONS}")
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
    clean_host = _reject_ctrl(str(host or "").strip(), "host")
    if not clean_host:
        raise ValueError("host is required")
    if any(ch in clean_host for ch in ("/", "\\", "@", "?", "#", " ")):
        raise ValueError(f"invalid host for pairing URI: {clean_host!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError("port must be an integer in 1..65535")
    clean_role = _reject_ctrl(str(role or "chat").strip().lower(), "role")
    if clean_role not in ALLOWED_PAIR_ROLES:
        raise ValueError("role must be 'chat' or 'admin'")
    clean_scheme = _reject_ctrl(str(scheme or "http").strip().lower(), "scheme")
    if clean_scheme not in ("http", "https"):
        raise ValueError("scheme must be 'http' or 'https'")
    params: dict[str, str] = {
        "host": clean_host,
        "port": str(port),
        "role": clean_role,
        "scheme": clean_scheme,
    }
    if token is not None and str(token).strip():
        clean_tok = _reject_ctrl(str(token).strip(), "token")
        params["token"] = clean_tok
    if name is not None and str(name).strip():
        clean_name = _reject_ctrl(str(name).strip(), "name")[:64]
        params["name"] = clean_name
    return "sandrunes://pair?" + urllib.parse.urlencode(params)


def parse_pairing_uri(uri: str) -> dict[str, Any]:
    """Validate and parse a sandrunes://pair?... capability URI."""
    raw = _reject_ctrl(str(uri or "").strip(), "pairing URI")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "sandrunes" or parsed.netloc.lower() != "pair":
        raise ValueError("pairing URI must start with sandrunes://pair?")
    if parsed.fragment or parsed.username is not None or parsed.password is not None:
        raise ValueError("pairing URI must not contain userinfo or fragment")
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
    host = (qs.get("host") or [""])[0].strip()
    if not host or any(ch in host for ch in ("/", "\\", "@", "?", "#", " ")):
        raise ValueError("pairing URI missing valid host")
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
    token_raw = (qs.get("token") or [""])[0].strip()
    name_raw = (qs.get("name") or [""])[0].strip()
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return {
        "host": host,
        "port": port,
        "scheme": scheme,
        "role": role,
        "address": f"{scheme}://{host_fmt}:{port}",
        "token": token_raw or None,
        "name": name_raw[:64] or None,
    }
