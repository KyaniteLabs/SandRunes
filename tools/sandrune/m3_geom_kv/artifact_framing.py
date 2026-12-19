"""Stdlib-only base64 + SHA-256 framed stdout artifact emitter and atomic verifier."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024

_BEGIN_RE = re.compile(
    r"^===M3_ARTIFACT_BEGIN name=([A-Za-z0-9._-]+) bytes=(\d+) sha256=([0-9a-f]{64})===$"
)
_END_RE = re.compile(r"^===M3_ARTIFACT_END name=([A-Za-z0-9._-]+)===$")


def format_framed_artifact(name: str, payload_bytes: bytes, line_width: int = 120) -> str:
    """Wrap raw payload bytes in a base64 + length + SHA-256 stdout frame."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(f"Unsafe artifact name: {name!r}")
    digest = hashlib.sha256(payload_bytes).hexdigest()
    b64 = base64.b64encode(payload_bytes).decode("ascii")
    chunks = [b64[i : i + line_width] for i in range(0, len(b64), line_width)] or [""]
    lines = [f"===M3_ARTIFACT_BEGIN name={name} bytes={len(payload_bytes)} sha256={digest}==="]
    lines.extend(chunks)
    lines.append(f"===M3_ARTIFACT_END name={name}===")
    return "\n".join(lines)


def emit_json_artifact(name: str, obj: Any) -> tuple[int, str]:
    """Serialize JSON and print framed artifact block to stdout; return (n_bytes, sha256)."""
    raw = (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    print(format_framed_artifact(name, raw), flush=True)
    return len(raw), digest


def parse_framed_artifacts(
    stdout_text: str,
    *,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
) -> dict[str, bytes]:
    """Parse and SHA-256 verify all framed artifacts from captured stdout."""
    if max_artifact_bytes <= 0:
        raise ValueError(f"max_artifact_bytes must be positive, got {max_artifact_bytes}")
    artifacts: dict[str, bytes] = {}
    cur_name: str | None = None
    cur_bytes: int = 0
    cur_sha: str = ""
    cur_chunks: list[str] = []
    cur_b64_len: int = 0
    max_b64_len: int = 0

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if cur_name is None:
            m = _BEGIN_RE.match(line)
            if m:
                cur_name = m.group(1)
                if cur_name in artifacts:
                    raise ValueError(f"Duplicate artifact frame name: {cur_name!r}")
                cur_bytes = int(m.group(2))
                if cur_bytes > max_artifact_bytes:
                    raise ValueError(
                        f"Artifact {cur_name!r} declared size {cur_bytes} exceeds cap {max_artifact_bytes}"
                    )
                cur_sha = m.group(3)
                cur_chunks = []
                cur_b64_len = 0
                max_b64_len = ((cur_bytes + 2) // 3) * 4
            elif "===M3_ARTIFACT_BEGIN" in line or "===M3_ARTIFACT_END" in line:
                raise ValueError(f"Malformed artifact marker line: {line!r}")
            continue

        m_end = _END_RE.match(line)
        if m_end:
            end_name = m_end.group(1)
            if end_name != cur_name:
                raise ValueError(f"Mismatched artifact end tag: expected {cur_name!r}, got {end_name!r}")
            decoded = base64.b64decode("".join(cur_chunks).encode("ascii"), validate=True)
            if len(decoded) != cur_bytes:
                raise ValueError(
                    f"Artifact {cur_name!r} byte length mismatch: expected {cur_bytes}, got {len(decoded)}"
                )
            actual_sha = hashlib.sha256(decoded).hexdigest()
            if actual_sha != cur_sha:
                raise ValueError(
                    f"Artifact {cur_name!r} SHA-256 mismatch: expected {cur_sha}, got {actual_sha}"
                )
            artifacts[cur_name] = decoded
            cur_name = None
            cur_chunks = []
            cur_b64_len = 0
            max_b64_len = 0
            continue

        cur_b64_len += len(line)
        if cur_b64_len > max_b64_len or cur_b64_len > ((max_artifact_bytes + 2) // 3) * 4:
            raise ValueError(
                f"Artifact {cur_name!r} body size {cur_b64_len} base64 chars exceeds cap {max_b64_len}"
            )
        cur_chunks.append(line)

    if cur_name is not None:
        raise ValueError(f"Truncated artifact frame for {cur_name!r} (missing END marker)")

    return artifacts


def _load_atomic_write_bytes():
    """Import shared atomic_write_bytes lazily so flat Colab bundles stay stdlib-only."""
    try:
        from ..sandrune_common import atomic_write_bytes
    except ImportError:
        from sandrune_common import atomic_write_bytes
    return atomic_write_bytes


def write_verified_artifacts(stdout_text: str, out_dir: Path) -> dict[str, dict[str, Any]]:
    """Extract, verify, and atomically write artifacts to out_dir; return manifest."""
    atomic_write_bytes = _load_atomic_write_bytes()
    parsed = parse_framed_artifacts(stdout_text)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}
    for name, raw in sorted(parsed.items()):
        dest = (out_dir / name).resolve()
        if dest.parent != out_dir.resolve():
            raise ValueError(f"Refusing path escape for artifact {name!r}")
        atomic_write_bytes(dest, raw, mode=0o644)
        sha = hashlib.sha256(raw).hexdigest()
        # Verify written file round-trip from disk.
        disk_raw = dest.read_bytes()
        if len(disk_raw) != len(raw) or hashlib.sha256(disk_raw).hexdigest() != sha:
            raise IOError(f"Post-write verification failed for {dest}")
        manifest[name] = {"path": dest.name, "bytes": len(raw), "sha256": sha}
    return manifest
