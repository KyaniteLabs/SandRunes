#!/usr/bin/env python3
"""Build, cryptographically validate, and schedule QWEN4_MTP_VOCAB_IDS_PATH maps.

Pairs two cross-lab MTP optimizations in pure Python stdlib:
  1. Gemma4 MTP TVD vocab-tail bound (google-research/gemma4-mtp-drafter-domain-adaptation):
     Builds corpus-frequency-sorted top-M token ID maps S_freq (descending count,
     tie-broken by ascending token ID) in both self-verifying QMTPVOC1 binary
     and SHA-256-tagged text formats matching src/models/qwen4exp.cpp bit-for-bit.
  2. DeepInfer variable-length MTP scheduler bridge (deepseek-ai/DeepInfer):
     Couples per-request S_freq subset probability mass p_i(S) with
     tools/sandrune/mtp_varlen_scheduler.py (schedule_mtp_varlen / MtpBatchState)
     so step acceptance bounds respect P(accept) <= 1 - D_TV(p, q) <= p(S).

Zero external dependencies. Zero GPU usage. Strict ASCII.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mtp_tvd_audit import (  # noqa: E402
    build_prefix_subset,
    vocab_subset_metrics,
)
from mtp_varlen_scheduler import (  # noqa: E402
    MtpBatchState,
    MtpScheduleResult,
    clamp_confidence,
    schedule_mtp_varlen,
)

BINARY_MAGIC = b"QMTPVOC1"
BINARY_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIIII32s")
HEADER_SIZE = HEADER_STRUCT.size  # 56 bytes
MAX_MAP_FILE_BYTES = 64 * 1024 * 1024
INT32_MAX = 0x7FFFFFFF


class VocabMapError(ValueError):
    """Fail-closed validation error for QWEN4_MTP_VOCAB_IDS_PATH artifacts."""


def validate_vocab_ids(
    vocab_ids: Sequence[int],
    *,
    vocab_size: int | None = None,
) -> list[int]:
    """Validate non-empty, strictly deduplicated, in-bounds int32 token IDs."""
    if isinstance(vocab_ids, (str, bytes, bytearray)):
        raise VocabMapError("vocab_ids must be a sequence of ints, not str/bytes")
    if vocab_size is not None and (isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0):
        raise VocabMapError(f"vocab_size must be a positive int, got {vocab_size!r}")

    out: list[int] = []
    seen: set[int] = set()
    for idx, raw in enumerate(vocab_ids):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise VocabMapError(f"vocab_ids[{idx}] must be int, got {raw!r}")
        if raw < 0 or raw > INT32_MAX:
            raise VocabMapError(f"vocab_ids[{idx}]={raw} out of int32 non-negative range [0, {INT32_MAX}]")
        if vocab_size is not None and raw >= vocab_size:
            raise VocabMapError(f"vocab_ids[{idx}]={raw} out of bounds [0, {vocab_size})")
        if raw in seen:
            raise VocabMapError(f"duplicate token id {raw} at index {idx}")
        seen.add(raw)
        out.append(raw)

    if not out:
        raise VocabMapError("vocab_ids must be non-empty")
    return out


def pack_vocab_ids_le(vocab_ids: Sequence[int]) -> bytes:
    """Pack validated token IDs into little-endian int32 payload bytes."""
    validated = validate_vocab_ids(vocab_ids)
    return struct.pack(f"<{len(validated)}i", *validated)


def compute_payload_sha256(vocab_ids: Sequence[int]) -> bytes:
    """Compute SHA-256 digest of little-endian int32 payload bytes."""
    return hashlib.sha256(pack_vocab_ids_le(vocab_ids)).digest()


def compute_payload_sha256_hex(vocab_ids: Sequence[int]) -> str:
    """Compute lowercase hex SHA-256 digest of little-endian int32 payload bytes."""
    return compute_payload_sha256(vocab_ids).hex()


def build_freq_sorted_ids(
    token_counts: Mapping[int, int] | Sequence[int] | Counter[int],
    limit: int,
    vocab_size: int,
    *,
    pad_low_ids: bool = True,
) -> list[int]:
    """Build deterministic top-M S_freq IDs sorted by (-count, +token_id).

    Matches tools/sandrune/mtp_tvd_audit.build_freq_subset tie-breaking and
    padding semantics while validating strict int types and non-negative counts.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise VocabMapError(f"vocab_size must be a positive int, got {vocab_size!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise VocabMapError(f"limit must be a non-negative int, got {limit!r}")

    counts: dict[int, int] = {}
    if isinstance(token_counts, Mapping):
        for raw_tok, raw_cnt in token_counts.items():
            if isinstance(raw_tok, bool) or not isinstance(raw_tok, int):
                raise VocabMapError(f"token id must be int, got {raw_tok!r}")
            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < 0:
                raise VocabMapError(f"count for token {raw_tok} must be non-negative int, got {raw_cnt!r}")
            if raw_tok < 0 or raw_tok >= vocab_size:
                raise VocabMapError(f"token id {raw_tok} out of bounds [0, {vocab_size})")
            if raw_cnt > 0:
                counts[raw_tok] = raw_cnt
    else:
        for tok, raw_cnt in enumerate(token_counts):
            if tok >= vocab_size:
                raise VocabMapError(f"count array length exceeds vocab_size {vocab_size}")
            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < 0:
                raise VocabMapError(f"count[{tok}] must be non-negative int, got {raw_cnt!r}")
            if raw_cnt > 0:
                counts[tok] = raw_cnt

    ranked = sorted(counts.keys(), key=lambda tok: (-counts[tok], tok))
    target_m = vocab_size if (limit == 0 or limit >= vocab_size) else limit
    selected = ranked[:target_m]

    if pad_low_ids and len(selected) < target_m:
        seen = set(selected)
        for tok in range(vocab_size):
            if tok not in seen:
                selected.append(tok)
                if len(selected) == target_m:
                    break

    return validate_vocab_ids(selected, vocab_size=vocab_size)


def encode_vocab_map_binary(vocab_ids: Sequence[int], *, vocab_size: int = 0) -> bytes:
    """Serialize QMTPVOC1 self-verifying binary map matching qwen4exp.cpp."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 0:
        raise VocabMapError(f"vocab_size must be >= 0, got {vocab_size!r}")
    expected_v = vocab_size if vocab_size > 0 else None
    validated = validate_vocab_ids(vocab_ids, vocab_size=expected_v)
    payload = struct.pack(f"<{len(validated)}i", *validated)
    digest = hashlib.sha256(payload).digest()
    header = HEADER_STRUCT.pack(
        BINARY_MAGIC,
        BINARY_VERSION,
        len(validated),
        vocab_size,
        0,
        digest,
    )
    return header + payload


def encode_vocab_map_text(
    vocab_ids: Sequence[int],
    *,
    vocab_size: int = 0,
    include_header: bool = True,
) -> str:
    """Serialize SHA-256-tagged ASCII text map matching qwen4exp.cpp."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 0:
        raise VocabMapError(f"vocab_size must be >= 0, got {vocab_size!r}")
    expected_v = vocab_size if vocab_size > 0 else None
    validated = validate_vocab_ids(vocab_ids, vocab_size=expected_v)
    digest_hex = compute_payload_sha256_hex(validated)
    lines: list[str] = []
    if include_header:
        lines.append(
            f"# qwen4_mtp_vocab_map v1 count={len(validated)} "
            f"vocab_size={vocab_size} payload_sha256={digest_hex}"
        )
    lines.extend(str(tok) for tok in validated)
    return "\n".join(lines) + "\n"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_vocab_map_binary(
    path: Path,
    vocab_ids: Sequence[int],
    *,
    vocab_size: int = 0,
) -> dict[str, Any]:
    """Atomically write and return metadata receipt for a QMTPVOC1 binary map."""
    blob = encode_vocab_map_binary(vocab_ids, vocab_size=vocab_size)
    _atomic_write_bytes(path, blob)
    digest_hex = blob[24:56].hex()
    return {
        "path": str(path),
        "format": "binary",
        "count": len(vocab_ids),
        "vocab_size": vocab_size,
        "bytes": len(blob),
        "payload_sha256": digest_hex,
    }


def write_vocab_map_text(
    path: Path,
    vocab_ids: Sequence[int],
    *,
    vocab_size: int = 0,
    include_header: bool = True,
) -> dict[str, Any]:
    """Atomically write and return metadata receipt for a text vocab map."""
    text = encode_vocab_map_text(vocab_ids, vocab_size=vocab_size, include_header=include_header)
    raw = text.encode("ascii")
    _atomic_write_bytes(path, raw)
    return {
        "path": str(path),
        "format": "text",
        "count": len(vocab_ids),
        "vocab_size": vocab_size,
        "bytes": len(raw),
        "payload_sha256": compute_payload_sha256_hex(vocab_ids),
    }


def _parse_strict_uint(token: str, label: str) -> int:
    if not token or not token.isascii() or not token.isdigit():
        raise VocabMapError(f"malformed {label}: {token!r}")
    return int(token, 10)


def parse_vocab_map_bytes(
    raw: bytes,
    *,
    expected_vocab_size: int | None = None,
    require_hash: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    """Parse and cryptographically verify binary QMTPVOC1 or text vocab maps."""
    if not raw:
        raise VocabMapError("empty vocab map")
    if len(raw) > MAX_MAP_FILE_BYTES:
        raise VocabMapError(f"vocab map exceeds {MAX_MAP_FILE_BYTES} bytes cap")
    if expected_vocab_size is not None and (
        isinstance(expected_vocab_size, bool) or not isinstance(expected_vocab_size, int) or expected_vocab_size <= 0
    ):
        raise VocabMapError(f"expected_vocab_size must be a positive int, got {expected_vocab_size!r}")

    if raw[:8] == BINARY_MAGIC:
        if len(raw) < HEADER_SIZE:
            raise VocabMapError("truncated QMTPVOC1 header")
        magic, version, count, hdr_vocab_size, flags, expected_sha = HEADER_STRUCT.unpack(raw[:HEADER_SIZE])
        if magic != BINARY_MAGIC:
            raise VocabMapError("invalid QMTPVOC1 magic")
        if version != BINARY_VERSION:
            raise VocabMapError(f"unsupported QMTPVOC1 version {version}")
        if flags != 0:
            raise VocabMapError(f"unsupported QMTPVOC1 flags 0x{flags:x}")
        if count == 0:
            raise VocabMapError("empty QMTPVOC1 token id list")
        expected_len = HEADER_SIZE + count * 4
        if len(raw) != expected_len:
            raise VocabMapError(f"QMTPVOC1 size mismatch: got {len(raw)}, expected {expected_len}")
        if expected_vocab_size is not None and hdr_vocab_size != 0 and hdr_vocab_size != expected_vocab_size:
            raise VocabMapError(
                f"QMTPVOC1 vocab_size {hdr_vocab_size} != expected {expected_vocab_size}"
            )

        payload = raw[HEADER_SIZE:]
        actual_sha = hashlib.sha256(payload).digest()
        if actual_sha != expected_sha:
            raise VocabMapError("QMTPVOC1 payload SHA-256 mismatch")

        unpacked = list(struct.unpack(f"<{count}i", payload))
        effective_v = expected_vocab_size if expected_vocab_size is not None else (hdr_vocab_size or None)
        validated = validate_vocab_ids(unpacked, vocab_size=effective_v)
        return validated, {
            "format": "binary",
            "count": len(validated),
            "vocab_size": hdr_vocab_size,
            "payload_sha256": actual_sha.hex(),
            "hash_verified": True,
        }

    if b"\x00" in raw:
        raise VocabMapError("unexpected NUL byte in text vocab map")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VocabMapError(f"non-UTF-8 bytes in text vocab map: {exc}") from exc

    meta_count: int | None = None
    meta_vocab: int | None = None
    meta_sha256: str | None = None
    parsed_ids: list[int] = []

    for line in text.splitlines():
        if "#" in line:
            body, comment = line.split("#", 1)
            for kv in comment.split():
                if "=" not in kv:
                    continue
                k, v = kv.split("=", 1)
                if k == "count":
                    if meta_count is not None:
                        raise VocabMapError("duplicate # count= metadata")
                    meta_count = _parse_strict_uint(v, "# count=")
                elif k == "vocab_size":
                    if meta_vocab is not None:
                        raise VocabMapError("duplicate # vocab_size= metadata")
                    meta_vocab = _parse_strict_uint(v, "# vocab_size=")
                elif k == "payload_sha256":
                    if meta_sha256 is not None:
                        raise VocabMapError("duplicate # payload_sha256= metadata")
                    if len(v) != 64 or not v.isascii():
                        raise VocabMapError("malformed # payload_sha256= metadata")
                    try:
                        bytes.fromhex(v)
                    except ValueError as exc:
                        raise VocabMapError("non-hex # payload_sha256= metadata") from exc
                    meta_sha256 = v.lower()
        else:
            body = line

        for tok in body.split():
            val = _parse_strict_uint(tok, "token id")
            if val > INT32_MAX:
                raise VocabMapError(f"token id {val} exceeds INT32_MAX")
            parsed_ids.append(val)

    effective_v = expected_vocab_size if expected_vocab_size is not None else (meta_vocab or None)
    validated = validate_vocab_ids(parsed_ids, vocab_size=effective_v)

    if meta_count is not None and meta_count != len(validated):
        raise VocabMapError(f"metadata count={meta_count} != parsed count {len(validated)}")
    if expected_vocab_size is not None and meta_vocab is not None and meta_vocab != 0 and meta_vocab != expected_vocab_size:
        raise VocabMapError(f"metadata vocab_size={meta_vocab} != expected {expected_vocab_size}")

    actual_sha_hex = compute_payload_sha256_hex(validated)
    if meta_sha256 is not None:
        if actual_sha_hex != meta_sha256:
            raise VocabMapError("text vocab map payload_sha256 mismatch")
    elif require_hash:
        raise VocabMapError("text vocab map missing required # payload_sha256= metadata")

    return validated, {
        "format": "text",
        "count": len(validated),
        "vocab_size": meta_vocab or 0,
        "payload_sha256": actual_sha_hex,
        "hash_verified": meta_sha256 is not None,
    }


def read_and_verify_vocab_map(
    path: Path,
    *,
    expected_vocab_size: int | None = None,
    require_hash: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    """Read a vocab map file from disk and fail closed on any integrity error."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise VocabMapError(f"unable to read vocab map {path}: {exc}") from exc
    ids, meta = parse_vocab_map_bytes(
        raw,
        expected_vocab_size=expected_vocab_size,
        require_hash=require_hash,
    )
    meta["path"] = str(path)
    return ids, meta


def compare_sfreq_vs_prefix(
    teacher_probs: Sequence[Sequence[float]],
    token_counts: Mapping[int, int] | Sequence[int] | Counter[int],
    limit: int,
    vocab_size: int,
) -> dict[str, Any]:
    """Compare exact acceptance ceiling p(S) for S_freq vs raw S_prefix=[0..M-1]."""
    if not teacher_probs:
        raise ValueError("teacher_probs must be non-empty")
    s_freq = build_freq_sorted_ids(token_counts, limit, vocab_size)
    s_pref = build_prefix_subset(limit, vocab_size)
    freq_set = set(s_freq)
    pref_set = set(s_pref)

    freq_rows = [vocab_subset_metrics(p, freq_set) for p in teacher_probs]
    pref_rows = [vocab_subset_metrics(p, pref_set) for p in teacher_probs]
    n = float(len(teacher_probs))
    freq_avg = {k: sum(r[k] for r in freq_rows) / n for k in freq_rows[0]}
    pref_avg = {k: sum(r[k] for r in pref_rows) / n for k in pref_rows[0]}

    return {
        "vocab_size": vocab_size,
        "limit": len(s_freq),
        "n_positions": len(teacher_probs),
        "s_freq": freq_avg,
        "s_prefix": pref_avg,
        "accept_ceiling_gain": freq_avg["max_accept_prob"] - pref_avg["max_accept_prob"],
        "tail_mass_reduction": pref_avg["excluded_tail_mass"] - freq_avg["excluded_tail_mass"],
    }


def compute_request_vocab_mass(
    request_teacher_probs: Sequence[Sequence[float]],
    vocab_subset_ids: Sequence[int],
    *,
    vocab_size: int | None = None,
) -> list[float]:
    """Compute exact per-request subset probability mass p_i(S) in [0.0, 1.0]."""
    validated_ids = validate_vocab_ids(vocab_subset_ids, vocab_size=vocab_size)
    allowed = set(validated_ids)
    masses: list[float] = []
    for req_idx, probs in enumerate(request_teacher_probs):
        if not probs:
            raise ValueError(f"request_teacher_probs[{req_idx}] must be non-empty")
        metrics = vocab_subset_metrics(probs, allowed)
        masses.append(float(metrics["subset_mass"]))
    return masses


def apply_vocab_tail_bound(
    confidences: Sequence[Sequence[float]],
    request_vocab_mass: Sequence[float],
    *,
    mode: str = "tvd_cap",
) -> list[list[float]]:
    """Bound per-step drafter confidences by each request's vocab mass p_i(S).

    By the Gemma4 TVD vocab-tail theorem:
      D_TV(p, q) >= 1 - p(S)  =>  P(accept) = 1 - D_TV(p, q) <= p(S).
    Modes:
      - "tvd_cap": c_eff[i, t] = min(clamp(c[i, t]), p_i(S))
      - "scale":   c_eff[i, t] = clamp(c[i, t]) * p_i(S)
    """
    if len(confidences) != len(request_vocab_mass):
        raise ValueError(
            f"batch length mismatch: {len(confidences)} confidences vs {len(request_vocab_mass)} masses"
        )
    if mode not in ("tvd_cap", "scale"):
        raise ValueError(f"unknown vocab-tail bound mode {mode!r}; expected 'tvd_cap' or 'scale'")

    bounded: list[list[float]] = []
    for req_idx, (row, raw_mass) in enumerate(zip(confidences, request_vocab_mass)):
        mass = float(raw_mass)
        if not math.isfinite(mass) or mass < -1e-9 or mass > 1.0 + 1e-9:
            raise ValueError(f"request_vocab_mass[{req_idx}] out of [0, 1]: {raw_mass!r}")
        mass = clamp_confidence(mass)
        out_row: list[float] = []
        for raw_c in row:
            c = clamp_confidence(raw_c)
            eff = min(c, mass) if mode == "tvd_cap" else (c * mass)
            out_row.append(clamp_confidence(eff))
        bounded.append(out_row)
    return bounded


@dataclass(frozen=True)
class SfreqVarlenSchedule:
    """Coupled S_freq TVD-bounded + DeepInfer variable-length schedule result."""

    vocab_count: int
    vocab_sha256: str
    bound_mode: str
    per_request_vocab_mass: tuple[float, ...]
    per_request_tail_bound: tuple[float, ...]
    effective_confidences: tuple[tuple[float, ...], ...]
    schedule: MtpScheduleResult
    expected_accepted_upper_bound: float


def schedule_sfreq_varlen_batch(
    vocab_subset_ids: Sequence[int],
    request_confidences: Sequence[Sequence[float]],
    total_draft_budget: int,
    *,
    request_vocab_mass: Sequence[float] | None = None,
    request_teacher_probs: Sequence[Sequence[float]] | None = None,
    vocab_size: int | None = None,
    max_depth: int | None = None,
    bound_mode: str = "tvd_cap",
) -> SfreqVarlenSchedule:
    """Bridge S_freq vocab selection into DeepInfer's schedule_mtp_varlen().

    Validates the S_freq subset, derives or validates per-request p_i(S), applies
    the TVD vocab-tail acceptance bound, and allocates variable draft depths
    under total_draft_budget via tools/sandrune/mtp_varlen_scheduler.py.
    """
    validated_ids = validate_vocab_ids(vocab_subset_ids, vocab_size=vocab_size)
    sha_hex = compute_payload_sha256_hex(validated_ids)

    batch_size = len(request_confidences)
    if request_vocab_mass is not None and request_teacher_probs is not None:
        raise ValueError("Specify at most one of request_vocab_mass or request_teacher_probs")

    if request_teacher_probs is not None:
        masses = compute_request_vocab_mass(
            request_teacher_probs, validated_ids, vocab_size=vocab_size
        )
    elif request_vocab_mass is not None:
        masses = [clamp_confidence(m) for m in request_vocab_mass]
    else:
        masses = [1.0] * batch_size

    eff_confs = apply_vocab_tail_bound(request_confidences, masses, mode=bound_mode)
    sched = schedule_mtp_varlen(
        eff_confs,
        total_draft_budget=total_draft_budget,
        max_depth=max_depth,
    )

    expected_upper = 0.0
    for req_idx, depth_1based in sched.selected_slots:
        expected_upper += sched.cumulative_probs[req_idx][depth_1based - 1]

    return SfreqVarlenSchedule(
        vocab_count=len(validated_ids),
        vocab_sha256=sha_hex,
        bound_mode=bound_mode,
        per_request_vocab_mass=tuple(masses),
        per_request_tail_bound=tuple(1.0 - m for m in masses),
        effective_confidences=tuple(tuple(r) for r in eff_confs),
        schedule=sched,
        expected_accepted_upper_bound=expected_upper,
    )


def schedule_sfreq_varlen_state(
    batch_state: MtpBatchState,
    active_request_ids: Sequence[str],
    vocab_subset_ids: Sequence[int],
    total_draft_budget: int,
    *,
    request_vocab_mass: Sequence[float] | None = None,
    request_teacher_probs: Sequence[Sequence[float]] | None = None,
    vocab_size: int | None = None,
    evict_missing: bool = True,
    bound_mode: str = "tvd_cap",
) -> SfreqVarlenSchedule:
    """Stateful DeepInfer MtpBatchState bridge bounded by S_freq vocab mass."""
    confs = batch_state.get_confidences(active_request_ids, evict_missing=evict_missing)
    return schedule_sfreq_varlen_batch(
        vocab_subset_ids=vocab_subset_ids,
        request_confidences=confs,
        total_draft_budget=total_draft_budget,
        request_vocab_mass=request_vocab_mass,
        request_teacher_probs=request_teacher_probs,
        vocab_size=vocab_size,
        max_depth=batch_state.max_depth,
        bound_mode=bound_mode,
    )


def _load_counts_input(
    counts_path: Path | None,
    tokens_path: Path | None,
    vocab_size: int,
) -> Counter[int]:
    if (counts_path is None) == (tokens_path is None):
        raise VocabMapError("Specify exactly one of --counts or --tokens")

    counts: Counter[int] = Counter()
    if counts_path is not None:
        data = json.loads(counts_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                tok = _parse_strict_uint(str(k), "token key")
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise VocabMapError(f"invalid count for token {tok}: {v!r}")
                if tok >= vocab_size:
                    raise VocabMapError(f"token {tok} out of bounds [0, {vocab_size})")
                if v > 0:
                    counts[tok] += v
        elif isinstance(data, list):
            if data and isinstance(data[0], list):
                for pair in data:
                    if not isinstance(pair, list) or len(pair) != 2:
                        raise VocabMapError(f"expected [token_id, count] pair, got {pair!r}")
                    tok, v = pair
                    if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 or tok >= vocab_size:
                        raise VocabMapError(f"token {tok!r} out of bounds [0, {vocab_size})")
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        raise VocabMapError(f"invalid count {v!r}")
                    if v > 0:
                        counts[tok] += v
            else:
                for tok, v in enumerate(data):
                    if tok >= vocab_size:
                        raise VocabMapError(f"counts list length exceeds vocab_size {vocab_size}")
                    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                        raise VocabMapError(f"invalid count[{tok}]={v!r}")
                    if v > 0:
                        counts[tok] += v
        else:
            raise VocabMapError("--counts JSON must be object, list of counts, or list of [id, count]")
        return counts

    if tokens_path is None:
        raise VocabMapError("Specify exactly one of --counts or --tokens")
    text = tokens_path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        arr = json.loads(text)
        if not isinstance(arr, list):
            raise VocabMapError("JSON token file starting with '[' must decode to list")
        for tok in arr:
            if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 or tok >= vocab_size:
                raise VocabMapError(f"token {tok!r} out of bounds [0, {vocab_size})")
            counts[tok] += 1
        return counts

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("["):
            arr = json.loads(s)
            if not isinstance(arr, list):
                raise VocabMapError("JSONL token line must be a list of ints")
            for tok in arr:
                if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 or tok >= vocab_size:
                    raise VocabMapError(f"token {tok!r} out of bounds [0, {vocab_size})")
                counts[tok] += 1
        else:
            for raw_tok in s.replace(",", " ").split():
                tok = _parse_strict_uint(raw_tok, "token id")
                if tok >= vocab_size:
                    raise VocabMapError(f"token {tok} out of bounds [0, {vocab_size})")
                counts[tok] += 1
    return counts


def run_self_check() -> dict[str, Any]:
    """Run pure-Python deterministic self-check across map encoding and DeepInfer bridge."""
    vocab_size = 16
    limit = 4
    counts = {12: 500, 14: 250, 9: 250, 15: 100, 1: 10}
    s_freq = build_freq_sorted_ids(counts, limit, vocab_size)
    if s_freq != [12, 9, 14, 15]:
        raise VocabMapError(f"tie-break failure: got {s_freq}")

    bin_blob = encode_vocab_map_binary(s_freq, vocab_size=vocab_size)
    txt_blob = encode_vocab_map_text(s_freq, vocab_size=vocab_size).encode("ascii")
    ids_b, meta_b = parse_vocab_map_bytes(bin_blob, expected_vocab_size=vocab_size)
    ids_t, meta_t = parse_vocab_map_bytes(txt_blob, expected_vocab_size=vocab_size, require_hash=True)
    if ids_b != s_freq or ids_t != s_freq or meta_b["payload_sha256"] != meta_t["payload_sha256"]:
        raise VocabMapError("binary vs text round-trip mismatch")

    p_code = [0.01] * 12 + [0.40, 0.02, 0.30, 0.21]
    p_rare = [0.20] * 4 + [0.01] * 12
    for p in (p_code, p_rare):
        s = sum(p)
        for i in range(len(p)):
            p[i] /= s

    cmp_stats = compare_sfreq_vs_prefix([p_code], counts, limit, vocab_size)
    sched = schedule_sfreq_varlen_batch(
        s_freq,
        request_confidences=[[0.90, 0.90, 0.90, 0.90], [0.90, 0.90, 0.90, 0.90]],
        total_draft_budget=4,
        request_teacher_probs=[p_code, p_rare],
        vocab_size=vocab_size,
    )
    if not sched.schedule.prefix_contiguous or sched.schedule.allocated_depths[0] <= sched.schedule.allocated_depths[1]:
        raise VocabMapError(f"unexpected S_freq DeepInfer allocation: {sched.schedule.allocated_depths}")

    return {
        "status": "PASS",
        "s_freq": s_freq,
        "payload_sha256": meta_b["payload_sha256"],
        "sfreq_vs_prefix": cmp_stats,
        "allocated_depths": list(sched.schedule.allocated_depths),
        "expected_accepted_upper_bound": round(sched.expected_accepted_upper_bound, 6),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build and verify frequency-sorted QWEN4_MTP_VOCAB_IDS_PATH maps."
    )
    sub = ap.add_subparsers(dest="cmd")

    p_build = sub.add_parser("build", help="Build a binary or text vocab map from token counts/tokens")
    p_build.add_argument("--counts", type=Path, default=None, help="JSON file of token frequency counts")
    p_build.add_argument("--tokens", type=Path, default=None, help="Token ID stream (.txt/.json/.jsonl)")
    p_build.add_argument("--vocab-size", type=int, required=True, help="Full model vocabulary size n_vocab")
    p_build.add_argument("--limit", type=int, required=True, help="Target subset size M")
    p_build.add_argument("--out", type=Path, required=True, help="Output map path (.kvoc/.bin or .txt)")
    p_build.add_argument("--format", choices=("auto", "binary", "text"), default="auto")
    p_build.add_argument("--no-pad", action="store_true", help="Do not pad sparse vocab counts with low IDs")
    p_build.add_argument("--verify", action="store_true", help="Re-read and verify output file after writing")

    p_verify = sub.add_parser("verify", help="Verify an existing binary/text vocab map")
    p_verify.add_argument("--map", type=Path, required=True, help="Path to vocab map file")
    p_verify.add_argument("--vocab-size", type=int, default=None, help="Optional expected model n_vocab")
    p_verify.add_argument("--strict-hash", action="store_true", help="Require SHA-256 metadata in text mode")

    sub.add_parser("self-check", help="Run built-in pure-Python verification")
    ap.add_argument("--self-check", action="store_true", help="Run built-in pure-Python verification")

    args = ap.parse_args(argv)
    if args.self_check or args.cmd == "self-check":
        res = run_self_check()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if args.cmd == "build":
        counts = _load_counts_input(args.counts, args.tokens, args.vocab_size)
        ids = build_freq_sorted_ids(
            counts,
            limit=args.limit,
            vocab_size=args.vocab_size,
            pad_low_ids=not args.no_pad,
        )
        fmt = args.format
        if fmt == "auto":
            fmt = "text" if args.out.suffix.lower() in (".txt", ".ids") else "binary"
        if fmt == "binary":
            receipt = write_vocab_map_binary(args.out, ids, vocab_size=args.vocab_size)
        else:
            receipt = write_vocab_map_text(args.out, ids, vocab_size=args.vocab_size)
        if args.verify:
            read_ids, meta = read_and_verify_vocab_map(
                args.out,
                expected_vocab_size=args.vocab_size,
                require_hash=(fmt == "text"),
            )
            if read_ids != ids:
                raise VocabMapError("post-write verification mismatch")
            receipt["verified"] = meta["hash_verified"]
        print(json.dumps(receipt, indent=2, allow_nan=False))
        return 0

    if args.cmd == "verify":
        ids, meta = read_and_verify_vocab_map(
            args.map,
            expected_vocab_size=args.vocab_size,
            require_hash=args.strict_hash,
        )
        meta["first_5_ids"] = ids[:5]
        print(json.dumps(meta, indent=2, allow_nan=False))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
