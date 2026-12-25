#!/usr/bin/env python3
"""Build, cryptographically validate, and schedule QWEN4_MTP_VOCAB_IDS_PATH maps."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from . import _lab_common as _lc
except ImportError:
    import _lab_common as _lc  # type: ignore[no-redef]
from mtp_tvd_audit import build_prefix_subset, vocab_subset_metrics  # noqa: E402
from mtp_varlen_scheduler import (  # noqa: E402
    MtpBatchState,
    MtpScheduleResult,
    clamp_confidence,
    schedule_mtp_varlen,
)

BINARY_MAGIC = b"QMTPVOC1"
BINARY_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIIII32s")
HEADER_SIZE = HEADER_STRUCT.size
MAX_MAP_FILE_BYTES = 64 * 1024 * 1024
INT32_MAX = 0x7FFFFFFF


class VocabMapError(ValueError):
    """Fail-closed validation error for QWEN4_MTP_VOCAB_IDS_PATH artifacts."""


def _chk_int(val: Any, label: str, *, min_v: int = 0, max_v: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_v or (max_v is not None and val > max_v):
        raise VocabMapError(f"{label} invalid int: {val!r}")
    return val


def validate_vocab_ids(vocab_ids: Sequence[int], *, vocab_size: int | None = None) -> list[int]:
    if isinstance(vocab_ids, (str, bytes, bytearray)):
        raise VocabMapError("vocab_ids must be a sequence of ints, not str/bytes")
    if vocab_size is not None:
        _chk_int(vocab_size, "vocab_size", min_v=1)
    out: list[int] = []
    seen: set[int] = set()
    for idx, raw in enumerate(vocab_ids):
        tok = _chk_int(raw, f"vocab_ids[{idx}]", min_v=0, max_v=INT32_MAX)
        if vocab_size is not None and tok >= vocab_size:
            raise VocabMapError(f"vocab_ids[{idx}]={tok} out of bounds [0, {vocab_size})")
        if tok in seen:
            raise VocabMapError(f"duplicate token id {tok} at index {idx}")
        seen.add(tok)
        out.append(tok)
    if not out:
        raise VocabMapError("vocab_ids must be non-empty")
    return out


def pack_vocab_ids_le(vocab_ids: Sequence[int]) -> bytes:
    validated = validate_vocab_ids(vocab_ids)
    return struct.pack(f"<{len(validated)}i", *validated)


def compute_payload_sha256(vocab_ids: Sequence[int]) -> bytes:
    return hashlib.sha256(pack_vocab_ids_le(vocab_ids)).digest()


def compute_payload_sha256_hex(vocab_ids: Sequence[int]) -> str:
    return compute_payload_sha256(vocab_ids).hex()


def build_freq_sorted_ids(
    token_counts: Mapping[int, int] | Sequence[int] | Counter[int],
    limit: int,
    vocab_size: int,
    *,
    pad_low_ids: bool = True,
) -> list[int]:
    _chk_int(vocab_size, "vocab_size", min_v=1)
    _chk_int(limit, "limit", min_v=0)
    counts: dict[int, int] = {}
    items = token_counts.items() if isinstance(token_counts, Mapping) else enumerate(token_counts)
    for raw_tok, raw_cnt in items:
        tok = _chk_int(raw_tok, "token id", min_v=0, max_v=vocab_size - 1)
        cnt = _chk_int(raw_cnt, f"count[{tok}]", min_v=0)
        if cnt > 0:
            counts[tok] = cnt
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
    _chk_int(vocab_size, "vocab_size", min_v=0)
    validated = validate_vocab_ids(vocab_ids, vocab_size=vocab_size or None)
    payload = struct.pack(f"<{len(validated)}i", *validated)
    header = HEADER_STRUCT.pack(BINARY_MAGIC, BINARY_VERSION, len(validated), vocab_size, 0, hashlib.sha256(payload).digest())
    return header + payload


def encode_vocab_map_text(vocab_ids: Sequence[int], *, vocab_size: int = 0, include_header: bool = True) -> str:
    _chk_int(vocab_size, "vocab_size", min_v=0)
    validated = validate_vocab_ids(vocab_ids, vocab_size=vocab_size or None)
    lines: list[str] = []
    if include_header:
        lines.append(f"# qwen4_mtp_vocab_map v1 count={len(validated)} vocab_size={vocab_size} payload_sha256={compute_payload_sha256_hex(validated)}")
    lines.extend(str(tok) for tok in validated)
    return "\n".join(lines) + "\n"


def write_vocab_map_binary(path: Path, vocab_ids: Sequence[int], *, vocab_size: int = 0) -> dict[str, Any]:
    blob = encode_vocab_map_binary(vocab_ids, vocab_size=vocab_size)
    _lc.atomic_write_bytes(path, blob, mode=0o644)
    return {"path": str(path), "format": "binary", "count": len(vocab_ids), "vocab_size": vocab_size, "bytes": len(blob), "payload_sha256": blob[24:56].hex()}


def write_vocab_map_text(path: Path, vocab_ids: Sequence[int], *, vocab_size: int = 0, include_header: bool = True) -> dict[str, Any]:
    raw = encode_vocab_map_text(vocab_ids, vocab_size=vocab_size, include_header=include_header).encode("ascii")
    _lc.atomic_write_bytes(path, raw, mode=0o644)
    return {"path": str(path), "format": "text", "count": len(vocab_ids), "vocab_size": vocab_size, "bytes": len(raw), "payload_sha256": compute_payload_sha256_hex(vocab_ids)}


def _parse_strict_uint(token: str, label: str) -> int:
    if not token or not token.isascii() or not token.isdigit():
        raise VocabMapError(f"malformed {label}: {token!r}")
    return int(token, 10)


def parse_vocab_map_bytes(
    raw: bytes, *, expected_vocab_size: int | None = None, require_hash: bool = False
) -> tuple[list[int], dict[str, Any]]:
    if not raw:
        raise VocabMapError("empty vocab map")
    if len(raw) > MAX_MAP_FILE_BYTES:
        raise VocabMapError(f"vocab map exceeds {MAX_MAP_FILE_BYTES} bytes cap")
    if expected_vocab_size is not None:
        _chk_int(expected_vocab_size, "expected_vocab_size", min_v=1)
    if raw[:8] == BINARY_MAGIC:
        if len(raw) < HEADER_SIZE:
            raise VocabMapError("truncated QMTPVOC1 header")
        magic, version, count, hdr_v, flags, exp_sha = HEADER_STRUCT.unpack(raw[:HEADER_SIZE])
        if magic != BINARY_MAGIC or version != BINARY_VERSION or flags != 0 or count == 0:
            raise VocabMapError("invalid QMTPVOC1 header fields")
        if len(raw) != HEADER_SIZE + count * 4:
            raise VocabMapError(f"QMTPVOC1 size mismatch: got {len(raw)}, expected {HEADER_SIZE + count * 4}")
        if expected_vocab_size is not None and hdr_v != 0 and hdr_v != expected_vocab_size:
            raise VocabMapError(f"QMTPVOC1 vocab_size {hdr_v} != expected {expected_vocab_size}")
        payload = raw[HEADER_SIZE:]
        actual_sha = hashlib.sha256(payload).digest()
        if actual_sha != exp_sha:
            raise VocabMapError("QMTPVOC1 payload SHA-256 mismatch")
        validated = validate_vocab_ids(list(struct.unpack(f"<{count}i", payload)), vocab_size=expected_vocab_size or hdr_v or None)
        return validated, {"format": "binary", "count": len(validated), "vocab_size": hdr_v, "payload_sha256": actual_sha.hex(), "hash_verified": True}

    if b"\x00" in raw:
        raise VocabMapError("unexpected NUL byte in text vocab map")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VocabMapError(f"non-UTF-8 bytes in text vocab map: {exc}") from exc
    meta_count: int | None = None
    meta_vocab: int | None = None
    meta_sha: str | None = None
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
                    if meta_sha is not None:
                        raise VocabMapError("duplicate # payload_sha256= metadata")
                    if len(v) != 64 or not v.isascii():
                        raise VocabMapError("malformed # payload_sha256= metadata")
                    try:
                        bytes.fromhex(v)
                    except ValueError as exc:
                        raise VocabMapError("non-hex # payload_sha256= metadata") from exc
                    meta_sha = v.lower()
        else:
            body = line
        for tok in body.split():
            val = _parse_strict_uint(tok, "token id")
            if val > INT32_MAX:
                raise VocabMapError(f"token id {val} exceeds INT32_MAX")
            parsed_ids.append(val)
    validated = validate_vocab_ids(parsed_ids, vocab_size=expected_vocab_size or meta_vocab or None)
    if meta_count is not None and meta_count != len(validated):
        raise VocabMapError(f"metadata count={meta_count} != parsed count {len(validated)}")
    if expected_vocab_size is not None and meta_vocab and meta_vocab != expected_vocab_size:
        raise VocabMapError(f"metadata vocab_size={meta_vocab} != expected {expected_vocab_size}")
    actual_sha_hex = compute_payload_sha256_hex(validated)
    if meta_sha is not None:
        if actual_sha_hex != meta_sha:
            raise VocabMapError("text vocab map payload_sha256 mismatch")
    elif require_hash:
        raise VocabMapError("text vocab map missing required # payload_sha256= metadata")
    return validated, {"format": "text", "count": len(validated), "vocab_size": meta_vocab or 0, "payload_sha256": actual_sha_hex, "hash_verified": meta_sha is not None}


def read_and_verify_vocab_map(
    path: Path, *, expected_vocab_size: int | None = None, require_hash: bool = False
) -> tuple[list[int], dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise VocabMapError(f"unable to read vocab map {path}: {exc}") from exc
    ids, meta = parse_vocab_map_bytes(raw, expected_vocab_size=expected_vocab_size, require_hash=require_hash)
    meta["path"] = str(path)
    return ids, meta


def compare_sfreq_vs_prefix(
    teacher_probs: Sequence[Sequence[float]],
    token_counts: Mapping[int, int] | Sequence[int] | Counter[int],
    limit: int,
    vocab_size: int,
) -> dict[str, Any]:
    if not teacher_probs:
        raise ValueError("teacher_probs must be non-empty")
    s_freq = build_freq_sorted_ids(token_counts, limit, vocab_size)
    s_pref = build_prefix_subset(limit, vocab_size)
    n = float(len(teacher_probs))
    freq_rows = [vocab_subset_metrics(p, set(s_freq)) for p in teacher_probs]
    pref_rows = [vocab_subset_metrics(p, set(s_pref)) for p in teacher_probs]
    freq_avg = {k: sum(r[k] for r in freq_rows) / n for k in freq_rows[0]}
    pref_avg = {k: sum(r[k] for r in pref_rows) / n for k in pref_rows[0]}
    return {
        "vocab_size": vocab_size, "limit": len(s_freq), "n_positions": len(teacher_probs),
        "s_freq": freq_avg, "s_prefix": pref_avg,
        "accept_ceiling_gain": freq_avg["max_accept_prob"] - pref_avg["max_accept_prob"],
        "tail_mass_reduction": pref_avg["excluded_tail_mass"] - freq_avg["excluded_tail_mass"],
    }


def compute_request_vocab_mass(
    request_teacher_probs: Sequence[Sequence[float]], vocab_subset_ids: Sequence[int], *, vocab_size: int | None = None
) -> list[float]:
    allowed = set(validate_vocab_ids(vocab_subset_ids, vocab_size=vocab_size))
    masses: list[float] = []
    for idx, probs in enumerate(request_teacher_probs):
        if not probs:
            raise ValueError(f"request_teacher_probs[{idx}] must be non-empty")
        masses.append(float(vocab_subset_metrics(probs, allowed)["subset_mass"]))
    return masses


def apply_vocab_tail_bound(
    confidences: Sequence[Sequence[float]], request_vocab_mass: Sequence[float], *, mode: str = "tvd_cap"
) -> list[list[float]]:
    if len(confidences) != len(request_vocab_mass):
        raise ValueError(f"batch length mismatch: {len(confidences)} confidences vs {len(request_vocab_mass)} masses")
    if mode not in ("tvd_cap", "scale"):
        raise ValueError(f"unknown vocab-tail bound mode {mode!r}; expected 'tvd_cap' or 'scale'")
    bounded: list[list[float]] = []
    for idx, (row, raw_m) in enumerate(zip(confidences, request_vocab_mass)):
        m = float(raw_m)
        if not math.isfinite(m) or m < -1e-9 or m > 1.0 + 1e-9:
            raise ValueError(f"request_vocab_mass[{idx}] out of [0, 1]: {raw_m!r}")
        m = clamp_confidence(m)
        bounded.append([clamp_confidence(min(clamp_confidence(c), m) if mode == "tvd_cap" else (clamp_confidence(c) * m)) for c in row])
    return bounded


@dataclass(frozen=True)
class SfreqVarlenSchedule:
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
    validated_ids = validate_vocab_ids(vocab_subset_ids, vocab_size=vocab_size)
    if request_vocab_mass is not None and request_teacher_probs is not None:
        raise ValueError("Specify at most one of request_vocab_mass or request_teacher_probs")
    if request_teacher_probs is not None:
        masses = compute_request_vocab_mass(request_teacher_probs, validated_ids, vocab_size=vocab_size)
    elif request_vocab_mass is not None:
        masses = [clamp_confidence(m) for m in request_vocab_mass]
    else:
        masses = [1.0] * len(request_confidences)
    eff_confs = apply_vocab_tail_bound(request_confidences, masses, mode=bound_mode)
    sched = schedule_mtp_varlen(eff_confs, total_draft_budget=total_draft_budget, max_depth=max_depth)
    exp_ub = sum(sched.cumulative_probs[r][d - 1] for r, d in sched.selected_slots)
    return SfreqVarlenSchedule(
        vocab_count=len(validated_ids), vocab_sha256=compute_payload_sha256_hex(validated_ids),
        bound_mode=bound_mode, per_request_vocab_mass=tuple(masses),
        per_request_tail_bound=tuple(1.0 - m for m in masses),
        effective_confidences=tuple(tuple(r) for r in eff_confs),
        schedule=sched, expected_accepted_upper_bound=exp_ub,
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
    return schedule_sfreq_varlen_batch(
        vocab_subset_ids=vocab_subset_ids,
        request_confidences=batch_state.get_confidences(active_request_ids, evict_missing=evict_missing),
        total_draft_budget=total_draft_budget,
        request_vocab_mass=request_vocab_mass,
        request_teacher_probs=request_teacher_probs,
        vocab_size=vocab_size,
        max_depth=batch_state.max_depth,
        bound_mode=bound_mode,
    )


def _load_counts_input(counts_path: Path | None, tokens_path: Path | None, vocab_size: int) -> Counter[int]:
    if (counts_path is None) == (tokens_path is None):
        raise VocabMapError("Specify exactly one of --counts or --tokens")
    counts: Counter[int] = Counter()
    if counts_path is not None:
        data = json.loads(counts_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                tok = _parse_strict_uint(str(k), "token key")
                if tok >= vocab_size:
                    raise VocabMapError(f"token {tok} out of bounds [0, {vocab_size})")
                cnt = _chk_int(v, f"count[{tok}]", min_v=0)
                if cnt > 0:
                    counts[tok] += cnt
        elif isinstance(data, list) and data and isinstance(data[0], list):
            for pair in data:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise VocabMapError(f"expected [token_id, count] pair, got {pair!r}")
                tok = _chk_int(pair[0], "token", min_v=0, max_v=vocab_size - 1)
                cnt = _chk_int(pair[1], "count", min_v=0)
                if cnt > 0:
                    counts[tok] += cnt
        elif isinstance(data, list):
            for tok, v in enumerate(data):
                if tok >= vocab_size:
                    raise VocabMapError(f"counts list length exceeds vocab_size {vocab_size}")
                cnt = _chk_int(v, f"count[{tok}]", min_v=0)
                if cnt > 0:
                    counts[tok] += cnt
        else:
            raise VocabMapError("--counts JSON must be object, list of counts, or list of [id, count]")
        return counts
    text = tokens_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
    if text.lstrip().startswith("["):
        arr = json.loads(text)
        if not isinstance(arr, list):
            raise VocabMapError("JSON token file must decode to list")
        for tok in arr:
            counts[_chk_int(tok, "token", min_v=0, max_v=vocab_size - 1)] += 1
        return counts
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("["):
            for tok in json.loads(s):
                counts[_chk_int(tok, "token", min_v=0, max_v=vocab_size - 1)] += 1
        else:
            for raw_tok in s.replace(",", " ").split():
                tok = _parse_strict_uint(raw_tok, "token id")
                if tok >= vocab_size:
                    raise VocabMapError(f"token {tok} out of bounds [0, {vocab_size})")
                counts[tok] += 1
    return counts


def run_self_check() -> dict[str, Any]:
    vocab_size, limit = 16, 4
    counts = {12: 500, 14: 250, 9: 250, 15: 100, 1: 10}
    s_freq = build_freq_sorted_ids(counts, limit, vocab_size)
    if s_freq != [12, 9, 14, 15]:
        raise VocabMapError(f"tie-break failure: got {s_freq}")
    ids_b, meta_b = parse_vocab_map_bytes(encode_vocab_map_binary(s_freq, vocab_size=vocab_size), expected_vocab_size=vocab_size)
    ids_t, meta_t = parse_vocab_map_bytes(encode_vocab_map_text(s_freq, vocab_size=vocab_size).encode("ascii"), expected_vocab_size=vocab_size, require_hash=True)
    if ids_b != s_freq or ids_t != s_freq or meta_b["payload_sha256"] != meta_t["payload_sha256"]:
        raise VocabMapError("binary vs text round-trip mismatch")
    p_code = [0.01] * 12 + [0.40, 0.02, 0.30, 0.21]
    p_rare = [0.20] * 4 + [0.01] * 12
    for p in (p_code, p_rare):
        s = sum(p)
        p[:] = [x / s for x in p]
    sched = schedule_sfreq_varlen_batch(s_freq, [[0.90] * 4, [0.90] * 4], 4, request_teacher_probs=[p_code, p_rare], vocab_size=vocab_size)
    if not sched.schedule.prefix_contiguous or sched.schedule.allocated_depths[0] <= sched.schedule.allocated_depths[1]:
        raise VocabMapError(f"unexpected S_freq DeepInfer allocation: {sched.schedule.allocated_depths}")
    return {
        "status": "PASS", "s_freq": s_freq, "payload_sha256": meta_b["payload_sha256"],
        "sfreq_vs_prefix": compare_sfreq_vs_prefix([p_code], counts, limit, vocab_size),
        "allocated_depths": list(sched.schedule.allocated_depths),
        "expected_accepted_upper_bound": round(sched.expected_accepted_upper_bound, 6),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify frequency-sorted QWEN4_MTP_VOCAB_IDS_PATH maps.")
    sub = ap.add_subparsers(dest="cmd")
    p_build = sub.add_parser("build")
    p_build.add_argument("--counts", type=Path, default=None)
    p_build.add_argument("--tokens", type=Path, default=None)
    p_build.add_argument("--vocab-size", type=int, required=True)
    p_build.add_argument("--limit", type=int, required=True)
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--format", choices=("auto", "binary", "text"), default="auto")
    p_build.add_argument("--no-pad", action="store_true")
    p_build.add_argument("--verify", action="store_true")
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--map", type=Path, required=True)
    p_verify.add_argument("--vocab-size", type=int, default=None)
    p_verify.add_argument("--strict-hash", action="store_true")
    sub.add_parser("self-check")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args(argv)
    if args.self_check or args.cmd == "self-check":
        print(_lc.serialize_json_strict(run_self_check(), trailing_nl=False))
        return 0
    if args.cmd == "build":
        ids = build_freq_sorted_ids(_load_counts_input(args.counts, args.tokens, args.vocab_size), args.limit, args.vocab_size, pad_low_ids=not args.no_pad)
        fmt = ("text" if args.out.suffix.lower() in (".txt", ".ids") else "binary") if args.format == "auto" else args.format
        receipt = write_vocab_map_binary(args.out, ids, vocab_size=args.vocab_size) if fmt == "binary" else write_vocab_map_text(args.out, ids, vocab_size=args.vocab_size)
        if args.verify:
            read_ids, meta = read_and_verify_vocab_map(args.out, expected_vocab_size=args.vocab_size, require_hash=(fmt == "text"))
            if read_ids != ids:
                raise VocabMapError("post-write verification mismatch")
            receipt["verified"] = meta["hash_verified"]
        print(_lc.serialize_json_strict(receipt, trailing_nl=False))
        return 0
    if args.cmd == "verify":
        ids, meta = read_and_verify_vocab_map(args.map, expected_vocab_size=args.vocab_size, require_hash=args.strict_hash)
        meta["first_5_ids"] = ids[:5]
        print(_lc.serialize_json_strict(meta, trailing_nl=False))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
