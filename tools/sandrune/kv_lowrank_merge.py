#!/usr/bin/env python3
"""
Low-rank KV projection and CaM/AdaKV cold token-merging planner (KV-14).

Implements two complementary non-MLA KV-cache compression strategies, both
fail-closed behind strict numerical and quality gates:

  1. Calibrated Low-Rank KV Projection:
     - ``plan_lowrank_kv_projection`` computes exact baseline vs low-rank KV
       cache bytes, down+up projection matrix overhead, break-even sequence
       length, and net compression ratio. Fails closed with ValueError if
       either rank >= head_dim or net_bytes >= baseline_bytes.
     - ``verify_lowrank_reconstruction`` computes Frobenius relative L2 error
       of ``keys @ proj_down @ proj_up`` against ``keys`` and returns
       ``PASS`` or ``FAIL_RECON_ERR`` (never emitting NaN/Inf).

  2. CaM / AdaKV Cold-Token Merging:
     - ``merge_cold_kv_tokens`` protects ``n_sink`` prefix tokens and
       ``n_recent`` suffix tokens unconditionally, merging cold middle pairs
       by highest key cosine similarity using attention-weighted averaging
       ``(w_a * x_a + w_b * x_b) / (w_a + w_b)`` with deterministic
       tie-breaking and exact attention-mass preservation.
     - Enforces strict quality gating: ``kld_measured <= kld_max`` AND
       ``niah_measured >= niah_min``. Missing metrics return
       ``HOLD_UNVERIFIED``; failing metrics return ``FAIL_QUALITY_GATE``.
       Default promotion without measured receipts is never claimed.

All routines use pure Python 3 standard library primitives with strict ASCII
output, strict JSON parsing (duplicate keys, BOM, non-standard constants,
control characters, overflow, and deep recursion rejected), and zero bare
assert statements.

CLI usage:
  python3 -m tools.sandrune.kv_lowrank_merge lowrank --n-layers 32 \\
      --n-kv-heads 8 --head-dim 128 --seq-len 4096 --rank-k 32 --rank-v 32 \\
      [--dtype-bytes 2] [--kld-measured 0.01] [--niah-measured 0.99] [--json]
  python3 -m tools.sandrune.kv_lowrank_merge merge --input <json> [--json]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA = "sandrune.kv_lowrank_merge_kv14.v1"

MAX_INT32 = 2**31 - 1
MAX_JSON_INT = 2**63 - 1
MAX_FLOAT = 1e12
MAX_VRAM_MIB = 1e6
MAX_DTYPE_BYTES = 16
MAX_MATRIX_ELEMENTS = 1_000_000
MAX_TOKENS = 65_536
MAX_JSON_DEPTH = 64
MAX_JSON_BYTES = 64 * 1024 * 1024
MIB_BYTES = 1024 * 1024

DEFAULT_DTYPE_BYTES = 2
DEFAULT_BATCH_SIZE = 1
DEFAULT_MAX_REL_L2 = 0.10
DEFAULT_KLD_MAX = 0.05
DEFAULT_NIAH_MIN = 0.95
DEFAULT_MERGE_STRATEGY = "cosine_adjacent"
VALID_MERGE_STRATEGIES = ("cosine_adjacent", "cosine_global")

STATUS_PASS = "PASS"
STATUS_HOLD_UNVERIFIED = "HOLD_UNVERIFIED"
STATUS_FAIL_QUALITY_GATE = "FAIL_QUALITY_GATE"
STATUS_FAIL_RECON_ERR = "FAIL_RECON_ERR"
STATUS_FAIL_VRAM_BUDGET = "FAIL_VRAM_BUDGET"


def _one_line(text: str) -> str:
    """Collapse newlines/control chars so stderr diagnostics stay single-line."""
    cleaned = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            cleaned.append(" ")
        else:
            cleaned.append(ch)
    return " ".join("".join(cleaned).split())


def _reject_control_chars(value: object, name: str) -> str:
    """Require a string with zero ASCII control characters (0x00..0x1F, 0x7F)."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string (got {type(value).__name__})")
    for idx, ch in enumerate(value):
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise ValueError(f"{name} contains disallowed control char at index {idx}")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int = 1,
    max_value: int = MAX_INT32,
) -> int:
    """Validate integer (not bool) strictly within [min_value, max_value]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an integer (got {type(value).__name__}: {value!r})"
        )
    if value < min_value or value > max_value:
        raise ValueError(
            f"{name} must be in [{min_value}, {max_value}] (got {value})"
        )
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: bool = False,
    max_value: float = MAX_FLOAT,
) -> float:
    """Validate finite real number (not bool), catching overflow and bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{name} must be a real number (got {type(value).__name__}: {value!r})"
        )
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} overflows float range (got {value!r})") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if abs(result) > max_value:
        raise ValueError(
            f"{name} magnitude must be <= {max_value:g} (got {result!r})"
        )
    if min_value is not None:
        if exclusive_min:
            if result <= min_value:
                raise ValueError(f"{name} must be > {min_value:g} (got {result!r})")
        elif result < min_value:
            raise ValueError(f"{name} must be >= {min_value:g} (got {result!r})")
    return result


def _parse_json_float(token: str) -> float:
    try:
        val = float(token)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid or overflowing float literal {token!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float literal rejected: {token!r}")
    if abs(val) > MAX_FLOAT:
        raise ValueError(f"float literal exceeds bound {MAX_FLOAT:g}: {token!r}")
    return val


def _parse_json_int(token: str) -> int:
    try:
        val = int(token)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid or overflowing integer literal {token!r}") from exc
    if abs(val) > MAX_JSON_INT:
        raise ValueError(f"integer literal exceeds safe bound: {token[:32]!r}")
    return val


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant rejected: {token!r}")


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        _reject_control_chars(key, "JSON key")
        if key in obj:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        obj[key] = val
    return obj


def _check_json_values(obj: Any, depth: int = 0) -> None:
    """Validate nesting depth and reject control characters in string values."""
    if depth > MAX_JSON_DEPTH:
        raise ValueError(f"JSON nesting depth exceeds {MAX_JSON_DEPTH}")
    if isinstance(obj, str):
        _reject_control_chars(obj, "JSON string value")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            _reject_control_chars(key, "JSON key")
            _check_json_values(val, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _check_json_values(item, depth + 1)


def loads_strict_json(raw: str | bytes) -> Any:
    """Parse JSON strictly, rejecting BOM, dup keys, NaN/Inf, overflow, and ctrl chars."""
    if isinstance(raw, bytes):
        if raw.startswith(b"\xef\xbb\xbf"):
            raise ValueError("UTF-8 BOM is not allowed in JSON input")
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError(f"JSON input exceeds {MAX_JSON_BYTES} bytes")
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"JSON input is not valid UTF-8: {exc}") from exc
    elif isinstance(raw, str):
        if raw.startswith("\ufeff"):
            raise ValueError("UTF-8 BOM is not allowed in JSON input")
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError(f"JSON input exceeds {MAX_JSON_BYTES} characters")
        text = raw
    else:
        raise ValueError(f"JSON input must be str or bytes (got {type(raw).__name__})")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys_hook,
            parse_float=_parse_json_float,
            parse_int=_parse_json_int,
            parse_constant=_reject_json_constant,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded recursion limit") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc

    try:
        _check_json_values(parsed, 0)
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded recursion limit") from exc
    return parsed


def load_json_file(path: str) -> Any:
    """Read and strictly parse a JSON file, rejecting UTF-8 BOM and invalid UTF-8."""
    _reject_control_chars(path, "input path")
    if not path:
        raise ValueError("input path must be non-empty")
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"input file exceeds {MAX_JSON_BYTES} bytes")
    return loads_strict_json(data)


def dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize payload as strict ASCII JSON with allow_nan=False."""
    try:
        return json.dumps(
            payload,
            indent=indent,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"cannot serialize strict JSON: {exc}") from exc


def _safe_ratio(numerator: int, denominator: int, name: str) -> float:
    if denominator <= 0:
        raise ValueError(f"{name} denominator must be positive (got {denominator})")
    try:
        ratio = numerator / denominator
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} overflows float range") from exc
    if not math.isfinite(ratio):
        raise ValueError(f"{name} must be finite (got {ratio!r})")
    return ratio


def _evaluate_quality_gate(
    *,
    kld_measured: float | None,
    kld_max: float,
    niah_measured: float | None,
    niah_min: float,
) -> dict[str, Any]:
    """Evaluate strict KLD + NIAH quality gate (never auto-promote unmeasured)."""
    kld_max_v = _require_finite_float(kld_max, "kld_max", min_value=0.0)
    niah_min_v = _require_finite_float(niah_min, "niah_min", min_value=0.0, max_value=1.0)
    kld_v = (
        None
        if kld_measured is None
        else _require_finite_float(kld_measured, "kld_measured", min_value=0.0)
    )
    niah_v = (
        None
        if niah_measured is None
        else _require_finite_float(niah_measured, "niah_measured", min_value=0.0, max_value=1.0)
    )

    if kld_v is None or niah_v is None:
        missing = []
        if kld_v is None:
            missing.append("kld_measured")
        if niah_v is None:
            missing.append("niah_measured")
        return {
            "status": STATUS_HOLD_UNVERIFIED,
            "passed": False,
            "promoted": False,
            "reason": "missing_" + "_and_".join(missing),
            "kld_measured": kld_v,
            "kld_max": kld_max_v,
            "niah_measured": niah_v,
            "niah_min": niah_min_v,
            "kld_ok": None if kld_v is None else (kld_v <= kld_max_v),
            "niah_ok": None if niah_v is None else (niah_v >= niah_min_v),
        }

    kld_ok = kld_v <= kld_max_v
    niah_ok = niah_v >= niah_min_v
    if kld_ok and niah_ok:
        return {
            "status": STATUS_PASS,
            "passed": True,
            "promoted": True,
            "reason": "all_quality_gates_passed",
            "kld_measured": kld_v,
            "kld_max": kld_max_v,
            "niah_measured": niah_v,
            "niah_min": niah_min_v,
            "kld_ok": True,
            "niah_ok": True,
        }

    reasons = []
    if not kld_ok:
        reasons.append("kld_exceeded")
    if not niah_ok:
        reasons.append("niah_below_min")
    return {
        "status": STATUS_FAIL_QUALITY_GATE,
        "passed": False,
        "promoted": False,
        "reason": "_and_".join(reasons),
        "kld_measured": kld_v,
        "kld_max": kld_max_v,
        "niah_measured": niah_v,
        "niah_min": niah_min_v,
        "kld_ok": kld_ok,
        "niah_ok": niah_ok,
    }


def _validate_matrix(matrix: object, name: str) -> tuple[list[list[float]], int, int]:
    """Validate a non-empty rectangular 2D list of finite bounded floats."""
    if isinstance(matrix, (str, bytes, bytearray)) or not isinstance(matrix, Sequence):
        raise ValueError(f"{name} must be a 2D sequence of numbers")
    rows = len(matrix)
    if rows <= 0:
        raise ValueError(f"{name} must have at least one row")
    if rows > MAX_MATRIX_ELEMENTS:
        raise ValueError(f"{name} exceeds maximum element count {MAX_MATRIX_ELEMENTS}")

    out: list[list[float]] = []
    cols: int | None = None
    for r_idx, row in enumerate(matrix):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"{name}[{r_idx}] must be a sequence of numbers")
        if len(row) <= 0:
            raise ValueError(f"{name}[{r_idx}] must be non-empty")
        if cols is None:
            cols = len(row)
            if rows * cols > MAX_MATRIX_ELEMENTS:
                raise ValueError(
                    f"{name} ({rows}x{cols}) exceeds max elements {MAX_MATRIX_ELEMENTS}"
                )
        elif len(row) != cols:
            raise ValueError(
                f"{name} must be rectangular (row {r_idx} has len {len(row)} != {cols})"
            )
        parsed_row = [
            _require_finite_float(val, f"{name}[{r_idx}][{c_idx}]")
            for c_idx, val in enumerate(row)
        ]
        out.append(parsed_row)
    return out, rows, cols if cols is not None else 0


def _validate_vector_list(
    vecs: object,
    name: str,
    *,
    expected_rows: int | None = None,
) -> tuple[list[list[float]], int, int]:
    """Validate token vector matrix with optional expected row count."""
    parsed, rows, cols = _validate_matrix(vecs, name)
    if rows > MAX_TOKENS:
        raise ValueError(f"{name} token count {rows} exceeds limit {MAX_TOKENS}")
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(
            f"{name} row count {rows} does not match expected {expected_rows}"
        )
    return parsed, rows, cols


def _validate_scores(scores: object, expected_len: int) -> list[float]:
    if isinstance(scores, (str, bytes, bytearray)) or not isinstance(scores, Sequence):
        raise ValueError("scores must be a sequence of non-negative finite numbers")
    if len(scores) != expected_len:
        raise ValueError(
            f"scores length {len(scores)} does not match token count {expected_len}"
        )
    out = [
        _require_finite_float(val, f"scores[{idx}]", min_value=0.0)
        for idx, val in enumerate(scores)
    ]
    return out


def plan_lowrank_kv_projection(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    rank_k: int,
    rank_v: int,
    dtype_bytes: int = DEFAULT_DTYPE_BYTES,
    proj_dtype_bytes: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    vram_budget_mib: float | None = None,
    kld_measured: float | None = None,
    kld_max: float = DEFAULT_KLD_MAX,
    niah_measured: float | None = None,
    niah_min: float = DEFAULT_NIAH_MIN,
) -> dict[str, Any]:
    """Compute exact bytes and compression ratio for low-rank KV projection.

    Fails closed with ValueError if ``rank_k >= head_dim``, ``rank_v >= head_dim``,
    or ``net_bytes >= baseline_bytes`` (no net memory benefit).
    """
    n_layers_v = _require_int(n_layers, "n_layers", min_value=1, max_value=MAX_INT32)
    n_kv_heads_v = _require_int(n_kv_heads, "n_kv_heads", min_value=1, max_value=MAX_INT32)
    head_dim_v = _require_int(head_dim, "head_dim", min_value=2, max_value=MAX_INT32)
    seq_len_v = _require_int(seq_len, "seq_len", min_value=1, max_value=MAX_INT32)
    rank_k_v = _require_int(rank_k, "rank_k", min_value=1, max_value=MAX_INT32)
    rank_v_v = _require_int(rank_v, "rank_v", min_value=1, max_value=MAX_INT32)
    dtype_bytes_v = _require_int(
        dtype_bytes, "dtype_bytes", min_value=1, max_value=MAX_DTYPE_BYTES
    )
    proj_dtype_bytes_v = (
        dtype_bytes_v
        if proj_dtype_bytes is None
        else _require_int(
            proj_dtype_bytes, "proj_dtype_bytes", min_value=1, max_value=MAX_DTYPE_BYTES
        )
    )
    batch_size_v = _require_int(batch_size, "batch_size", min_value=1, max_value=MAX_INT32)
    vram_mib_v = (
        None
        if vram_budget_mib is None
        else _require_finite_float(
            vram_budget_mib,
            "vram_budget_mib",
            min_value=0.0,
            exclusive_min=True,
            max_value=MAX_VRAM_MIB,
        )
    )

    if rank_k_v >= head_dim_v:
        raise ValueError(
            f"rank_k ({rank_k_v}) must be strictly less than head_dim ({head_dim_v})"
        )
    if rank_v_v >= head_dim_v:
        raise ValueError(
            f"rank_v ({rank_v_v}) must be strictly less than head_dim ({head_dim_v})"
        )

    kv_slots = n_layers_v * n_kv_heads_v
    seq_slots = kv_slots * batch_size_v * seq_len_v

    baseline_k_bytes = seq_slots * head_dim_v * dtype_bytes_v
    baseline_v_bytes = seq_slots * head_dim_v * dtype_bytes_v
    baseline_bytes = baseline_k_bytes + baseline_v_bytes

    lowrank_k_bytes = seq_slots * rank_k_v * dtype_bytes_v
    lowrank_v_bytes = seq_slots * rank_v_v * dtype_bytes_v
    lowrank_kv_bytes = lowrank_k_bytes + lowrank_v_bytes

    # Down + up projection matrices per layer and KV head: 2 * head_dim * rank each.
    proj_k_bytes = kv_slots * 2 * head_dim_v * rank_k_v * proj_dtype_bytes_v
    proj_v_bytes = kv_slots * 2 * head_dim_v * rank_v_v * proj_dtype_bytes_v
    projection_overhead_bytes = proj_k_bytes + proj_v_bytes

    net_bytes = lowrank_kv_bytes + projection_overhead_bytes
    if net_bytes >= baseline_bytes:
        raise ValueError(
            f"low-rank projection gives no net benefit: net_bytes ({net_bytes}) "
            f">= baseline_bytes ({baseline_bytes})"
        )

    saved_bytes = baseline_bytes - net_bytes
    kv_compression_ratio = _safe_ratio(baseline_bytes, net_bytes, "kv_compression_ratio")
    raw_kv_compression_ratio = _safe_ratio(
        baseline_bytes, lowrank_kv_bytes, "raw_kv_compression_ratio"
    )
    overhead_fraction = _safe_ratio(
        projection_overhead_bytes, net_bytes, "overhead_fraction"
    )

    # Break-even seq_len (for current batch_size):
    # projection_overhead_bytes < batch_size * kv_slots * (2*head_dim - rank_k - rank_v) * dtype_bytes * seq
    per_tok_savings = kv_slots * batch_size_v * (2 * head_dim_v - rank_k_v - rank_v_v) * dtype_bytes_v
    break_even_seq_len = (projection_overhead_bytes // per_tok_savings) + 1

    gate = _evaluate_quality_gate(
        kld_measured=kld_measured,
        kld_max=kld_max,
        niah_measured=niah_measured,
        niah_min=niah_min,
    )

    fits_vram_budget: bool | None = None
    vram_budget_bytes: int | None = None
    status = gate["status"]
    promoted = gate["promoted"]
    if vram_mib_v is not None:
        vram_budget_bytes = int(round(vram_mib_v * MIB_BYTES))
        fits_vram_budget = net_bytes <= vram_budget_bytes
        if not fits_vram_budget:
            status = STATUS_FAIL_VRAM_BUDGET
            promoted = False

    return {
        "schema": SCHEMA,
        "strategy": "lowrank_kv_projection",
        "n_layers": n_layers_v,
        "n_kv_heads": n_kv_heads_v,
        "head_dim": head_dim_v,
        "seq_len": seq_len_v,
        "batch_size": batch_size_v,
        "rank_k": rank_k_v,
        "rank_v": rank_v_v,
        "dtype_bytes": dtype_bytes_v,
        "proj_dtype_bytes": proj_dtype_bytes_v,
        "baseline_k_bytes": baseline_k_bytes,
        "baseline_v_bytes": baseline_v_bytes,
        "baseline_bytes": baseline_bytes,
        "lowrank_k_bytes": lowrank_k_bytes,
        "lowrank_v_bytes": lowrank_v_bytes,
        "lowrank_kv_bytes": lowrank_kv_bytes,
        "proj_k_bytes": proj_k_bytes,
        "proj_v_bytes": proj_v_bytes,
        "projection_overhead_bytes": projection_overhead_bytes,
        "net_bytes": net_bytes,
        "saved_bytes": saved_bytes,
        "kv_compression_ratio": kv_compression_ratio,
        "raw_kv_compression_ratio": raw_kv_compression_ratio,
        "overhead_fraction": overhead_fraction,
        "break_even_seq_len": break_even_seq_len,
        "vram_budget_mib": vram_mib_v,
        "vram_budget_bytes": vram_budget_bytes,
        "fits_vram_budget": fits_vram_budget,
        "quality_gate": gate,
        "status": status,
        "promoted": promoted,
    }


def verify_lowrank_reconstruction(
    keys: Sequence[Sequence[float]],
    proj_down: Sequence[Sequence[float]],
    proj_up: Sequence[Sequence[float]],
    *,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
) -> dict[str, Any]:
    """Verify reconstruction error of ``keys @ proj_down @ proj_up``.

    Expected shapes:
      - ``keys``: ``(n_tokens, d)``
      - ``proj_down``: ``(d, rank)``
      - ``proj_up``: ``(rank, d)``

    Returns ``PASS`` if Frobenius relative L2 error is finite and
    ``<= max_rel_l2``; otherwise fails closed with ``FAIL_RECON_ERR``.
    """
    max_rel = _require_finite_float(
        max_rel_l2, "max_rel_l2", min_value=0.0, exclusive_min=True
    )
    k_mat, n_tokens, head_dim = _validate_matrix(keys, "keys")
    down_mat, down_rows, rank = _validate_matrix(proj_down, "proj_down")
    up_mat, up_rows, up_cols = _validate_matrix(proj_up, "proj_up")

    if down_rows != head_dim:
        raise ValueError(
            f"proj_down row count ({down_rows}) must equal head_dim ({head_dim})"
        )
    if up_rows != rank:
        raise ValueError(
            f"proj_up row count ({up_rows}) must equal proj_down rank ({rank})"
        )
    if up_cols != head_dim:
        raise ValueError(
            f"proj_up col count ({up_cols}) must equal head_dim ({head_dim})"
        )
    if rank > head_dim:
        raise ValueError(
            f"proj_down rank ({rank}) must be <= head_dim ({head_dim})"
        )

    err_norm = 0.0
    ref_norm = 0.0
    max_abs_err = 0.0
    max_row_rel_l2 = 0.0
    non_finite = False

    for i in range(n_tokens):
        row = k_mat[i]
        latent = [0.0] * rank
        for r in range(rank):
            acc = 0.0
            for d in range(head_dim):
                acc += row[d] * down_mat[d][r]
                if not math.isfinite(acc):
                    non_finite = True
                    break
            if non_finite:
                break
            latent[r] = acc
        if non_finite:
            break

        row_err_norm = 0.0
        row_ref_norm = 0.0
        for d in range(head_dim):
            recon_val = 0.0
            for r in range(rank):
                recon_val += latent[r] * up_mat[r][d]
                if not math.isfinite(recon_val):
                    non_finite = True
                    break
            if non_finite:
                break
            diff = recon_val - row[d]
            abs_diff = abs(diff)
            if not math.isfinite(diff):
                non_finite = True
                break
            if abs_diff > max_abs_err:
                max_abs_err = abs_diff
            row_err_norm = math.hypot(row_err_norm, abs_diff)
            row_ref_norm = math.hypot(row_ref_norm, abs(row[d]))
            if not (math.isfinite(row_err_norm) and math.isfinite(row_ref_norm)):
                non_finite = True
                break
        if non_finite:
            break

        err_norm = math.hypot(err_norm, row_err_norm)
        ref_norm = math.hypot(ref_norm, row_ref_norm)
        if not (math.isfinite(err_norm) and math.isfinite(ref_norm)):
            non_finite = True
            break
        if row_ref_norm > 0.0:
            r_rel = row_err_norm / row_ref_norm
            if not math.isfinite(r_rel):
                non_finite = True
                break
            if r_rel > max_row_rel_l2:
                max_row_rel_l2 = r_rel
        elif row_err_norm > 0.0:
            non_finite = True
            break

    if non_finite:
        return {
            "schema": SCHEMA,
            "n_tokens": n_tokens,
            "head_dim": head_dim,
            "rank": rank,
            "max_rel_l2": max_rel,
            "rel_l2": None,
            "max_abs_err": None,
            "max_row_rel_l2": None,
            "finite": False,
            "passed": False,
            "status": STATUS_FAIL_RECON_ERR,
            "reason": "non_finite_reconstruction",
        }

    if ref_norm == 0.0:
        if err_norm == 0.0:
            return {
                "schema": SCHEMA,
                "n_tokens": n_tokens,
                "head_dim": head_dim,
                "rank": rank,
                "max_rel_l2": max_rel,
                "rel_l2": 0.0,
                "max_abs_err": 0.0,
                "max_row_rel_l2": 0.0,
                "finite": True,
                "passed": True,
                "status": STATUS_PASS,
                "reason": "zero_reference_exact_match",
            }
        return {
            "schema": SCHEMA,
            "n_tokens": n_tokens,
            "head_dim": head_dim,
            "rank": rank,
            "max_rel_l2": max_rel,
            "rel_l2": None,
            "max_abs_err": max_abs_err,
            "max_row_rel_l2": None,
            "finite": False,
            "passed": False,
            "status": STATUS_FAIL_RECON_ERR,
            "reason": "zero_reference_nonzero_error",
        }

    rel_l2 = err_norm / ref_norm
    if not math.isfinite(rel_l2):
        return {
            "schema": SCHEMA,
            "n_tokens": n_tokens,
            "head_dim": head_dim,
            "rank": rank,
            "max_rel_l2": max_rel,
            "rel_l2": None,
            "max_abs_err": max_abs_err,
            "max_row_rel_l2": None,
            "finite": False,
            "passed": False,
            "status": STATUS_FAIL_RECON_ERR,
            "reason": "non_finite_rel_l2",
        }

    passed = rel_l2 <= max_rel
    return {
        "schema": SCHEMA,
        "n_tokens": n_tokens,
        "head_dim": head_dim,
        "rank": rank,
        "max_rel_l2": max_rel,
        "rel_l2": rel_l2,
        "max_abs_err": max_abs_err,
        "max_row_rel_l2": max_row_rel_l2,
        "finite": True,
        "passed": passed,
        "status": STATUS_PASS if passed else STATUS_FAIL_RECON_ERR,
        "reason": "within_rel_l2_bound" if passed else "rel_l2_exceeded",
    }


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a_sq += a * a
        norm_b_sq += b * b
    if not (math.isfinite(dot) and math.isfinite(norm_a_sq) and math.isfinite(norm_b_sq)):
        raise ValueError("cosine similarity overflowed float range")
    if norm_a_sq == 0.0 and norm_b_sq == 0.0:
        return 1.0
    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    if not math.isfinite(sim):
        raise ValueError("cosine similarity produced non-finite value")
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


def _weighted_avg(
    vec_a: Sequence[float],
    weight_a: float,
    vec_b: Sequence[float],
    weight_b: float,
) -> list[float]:
    w_sum = weight_a + weight_b
    if not math.isfinite(w_sum):
        raise ValueError("merged attention weight overflowed float range")
    if w_sum == 0.0:
        out = [0.5 * (a + b) for a, b in zip(vec_a, vec_b)]
    else:
        out = [(weight_a * a + weight_b * b) / w_sum for a, b in zip(vec_a, vec_b)]
    for val in out:
        if not math.isfinite(val):
            raise ValueError("attention-weighted merge produced non-finite value")
    return out


def merge_cold_kv_tokens(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    scores: Sequence[float],
    *,
    n_sink: int,
    n_recent: int,
    target_tokens: int,
    kld_measured: float | None = None,
    kld_max: float = DEFAULT_KLD_MAX,
    niah_measured: float | None = None,
    niah_min: float = DEFAULT_NIAH_MIN,
    strategy: str = DEFAULT_MERGE_STRATEGY,
) -> dict[str, Any]:
    """Merge cold middle KV tokens via attention-weighted averaging (CaM/AdaKV).

    Protects the first ``n_sink`` tokens and last ``n_recent`` tokens
    unconditionally. Merges cold pairs down to ``target_tokens`` by highest
    key cosine similarity, breaking ties deterministically by lowest combined
    attention weight and then lowest indices.

    Quality gating is fail-closed: ``PASS`` (``promoted=True``) is returned
    only when both ``kld_measured <= kld_max`` and ``niah_measured >= niah_min``.
    """
    strategy_v = _reject_control_chars(strategy, "strategy")
    if strategy_v not in VALID_MERGE_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {VALID_MERGE_STRATEGIES} (got {strategy_v!r})"
        )

    k_mat, n_tokens, key_dim = _validate_vector_list(keys, "keys")
    v_mat, _, val_dim = _validate_vector_list(values, "values", expected_rows=n_tokens)
    score_list = _validate_scores(scores, n_tokens)

    n_sink_v = _require_int(n_sink, "n_sink", min_value=0, max_value=MAX_INT32)
    n_recent_v = _require_int(n_recent, "n_recent", min_value=0, max_value=MAX_INT32)
    target_v = _require_int(target_tokens, "target_tokens", min_value=1, max_value=MAX_INT32)

    protected = n_sink_v + n_recent_v
    if protected > n_tokens:
        raise ValueError(
            f"protected tokens n_sink ({n_sink_v}) + n_recent ({n_recent_v}) "
            f"> total tokens ({n_tokens})"
        )
    if target_v < protected:
        raise ValueError(
            f"target_tokens ({target_v}) must be >= n_sink + n_recent ({protected})"
        )
    if target_v > n_tokens:
        raise ValueError(
            f"target_tokens ({target_v}) must be <= total tokens ({n_tokens})"
        )

    sink_keys = [list(r) for r in k_mat[:n_sink_v]]
    sink_values = [list(r) for r in v_mat[:n_sink_v]]
    sink_scores = list(score_list[:n_sink_v])

    recent_start = n_tokens - n_recent_v
    recent_keys = [list(r) for r in k_mat[recent_start:]] if n_recent_v > 0 else []
    recent_values = [list(r) for r in v_mat[recent_start:]] if n_recent_v > 0 else []
    recent_scores = list(score_list[recent_start:]) if n_recent_v > 0 else []

    cold_slots: list[dict[str, Any]] = [
        {
            "k": list(k_mat[idx]),
            "v": list(v_mat[idx]),
            "w": score_list[idx],
            "orig_indices": [idx],
        }
        for idx in range(n_sink_v, recent_start)
    ]

    merges_needed = n_tokens - target_v
    merge_events: list[dict[str, Any]] = []
    for step in range(merges_needed):
        m = len(cold_slots)
        if m < 2:
            raise ValueError("insufficient cold tokens remaining to reach target_tokens")

        best_key: tuple[float, float, int, int] | None = None
        best_pair: tuple[int, int] = (0, 1)
        best_sim = 0.0

        if strategy_v == "cosine_adjacent":
            pair_iter = ((i, i + 1) for i in range(m - 1))
        else:
            pair_iter = ((i, j) for i in range(m) for j in range(i + 1, m))

        for i, j in pair_iter:
            sim = _cosine_similarity(cold_slots[i]["k"], cold_slots[j]["k"])
            w_pair = cold_slots[i]["w"] + cold_slots[j]["w"]
            cand_key = (sim, -w_pair, -i, -j)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_pair = (i, j)
                best_sim = sim

        ia, ib = best_pair
        slot_a = cold_slots[ia]
        slot_b = cold_slots[ib]
        w_new = slot_a["w"] + slot_b["w"]
        if not math.isfinite(w_new):
            raise ValueError("merged attention mass overflowed float range")
        k_new = _weighted_avg(slot_a["k"], slot_a["w"], slot_b["k"], slot_b["w"])
        v_new = _weighted_avg(slot_a["v"], slot_a["w"], slot_b["v"], slot_b["w"])
        merged_indices = sorted(slot_a["orig_indices"] + slot_b["orig_indices"])

        cold_slots[ia] = {
            "k": k_new,
            "v": v_new,
            "w": w_new,
            "orig_indices": merged_indices,
        }
        cold_slots.pop(ib)
        merge_events.append(
            {
                "step": step,
                "cosine_similarity": best_sim,
                "merged_weight": w_new,
                "orig_indices": merged_indices,
            }
        )

    out_keys = sink_keys + [s["k"] for s in cold_slots] + recent_keys
    out_values = sink_values + [s["v"] for s in cold_slots] + recent_values
    out_scores = sink_scores + [s["w"] for s in cold_slots] + recent_scores

    total_mass_before = math.fsum(score_list)
    total_mass_after = math.fsum(out_scores)
    if not (math.isfinite(total_mass_before) and math.isfinite(total_mass_after)):
        raise ValueError("total attention mass overflowed float range")
    mass_abs_diff = abs(total_mass_after - total_mass_before)

    sink_preserved = (
        out_keys[:n_sink_v] == sink_keys
        and out_values[:n_sink_v] == sink_values
        and out_scores[:n_sink_v] == sink_scores
    )
    if n_recent_v > 0:
        out_r_start = len(out_keys) - n_recent_v
        recent_preserved = (
            out_keys[out_r_start:] == recent_keys
            and out_values[out_r_start:] == recent_values
            and out_scores[out_r_start:] == recent_scores
        )
    else:
        recent_preserved = True

    gate = _evaluate_quality_gate(
        kld_measured=kld_measured,
        kld_max=kld_max,
        niah_measured=niah_measured,
        niah_min=niah_min,
    )

    return {
        "schema": SCHEMA,
        "strategy": strategy_v,
        "key_dim": key_dim,
        "value_dim": val_dim,
        "original_tokens": n_tokens,
        "merged_tokens": len(out_keys),
        "target_tokens": target_v,
        "n_sink": n_sink_v,
        "n_recent": n_recent_v,
        "n_merges": merges_needed,
        "compression_ratio": _safe_ratio(n_tokens, len(out_keys), "compression_ratio"),
        "total_mass_before": total_mass_before,
        "total_mass_after": total_mass_after,
        "mass_abs_diff": mass_abs_diff,
        "sink_preserved": sink_preserved,
        "recent_preserved": recent_preserved,
        "merged_keys": out_keys,
        "merged_values": out_values,
        "merged_scores": out_scores,
        "merge_groups": [s["orig_indices"] for s in cold_slots],
        "merge_events": merge_events,
        "quality_gate": gate,
        "status": gate["status"],
        "promoted": gate["promoted"],
    }


def _parse_cli_int(raw: str, name: str) -> int:
    _reject_control_chars(raw, name)
    token = raw.strip()
    if not token:
        raise ValueError(f"{name} must not be empty")
    try:
        val = int(token, 10)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a base-10 integer (got {raw!r})") from exc
    if abs(val) > MAX_INT32:
        raise ValueError(f"{name} exceeds safe int32 range (got {raw[:32]!r})")
    return val


def _parse_cli_float(raw: str, name: str) -> float:
    _reject_control_chars(raw, name)
    token = raw.strip()
    if not token:
        raise ValueError(f"{name} must not be empty")
    try:
        val = float(token)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float (got {raw!r})") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (got {raw!r})")
    if abs(val) > MAX_FLOAT:
        raise ValueError(f"{name} magnitude must be <= {MAX_FLOAT:g} (got {raw!r})")
    return val


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that reports errors as single-line 'ERROR: ...' and exits 2."""

    def error(self, message: str) -> None:
        raise ValueError(_one_line(message))


def _require_mapping(obj: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{name} must be a JSON object (got {type(obj).__name__})")
    return obj


def _require_key(data: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in data:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return data[key]


def _run_lowrank_cli(args: argparse.Namespace) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if args.input is not None:
        loaded = _require_mapping(load_json_file(args.input), "lowrank input")
        data.update(loaded)

    def _pick_int(flag_val: str | None, key: str, *, default: int | None = None) -> int:
        if flag_val is not None:
            return _parse_cli_int(flag_val, f"--{key.replace('_', '-')}")
        if key in data:
            return _require_int(data[key], key, min_value=1, max_value=MAX_INT32)
        if default is not None:
            return default
        raise ValueError(f"missing required argument --{key.replace('_', '-')}")

    def _pick_opt_float(
        flag_val: str | None,
        key: str,
        *,
        default: float | None = None,
    ) -> float | None:
        if flag_val is not None:
            return _parse_cli_float(flag_val, f"--{key.replace('_', '-')}")
        if key in data and data[key] is not None:
            return _require_finite_float(data[key], key)
        return default

    n_layers = _pick_int(args.n_layers, "n_layers")
    n_kv_heads = _pick_int(args.n_kv_heads, "n_kv_heads")
    head_dim = _pick_int(args.head_dim, "head_dim")
    seq_len = _pick_int(args.seq_len, "seq_len")
    rank_k = _pick_int(args.rank_k, "rank_k")
    rank_v = _pick_int(args.rank_v, "rank_v")
    dtype_bytes = _pick_int(args.dtype_bytes, "dtype_bytes", default=DEFAULT_DTYPE_BYTES)
    batch_size = _pick_int(args.batch_size, "batch_size", default=DEFAULT_BATCH_SIZE)

    proj_dtype_bytes: int | None = None
    if args.proj_dtype_bytes is not None:
        proj_dtype_bytes = _parse_cli_int(args.proj_dtype_bytes, "--proj-dtype-bytes")
    elif "proj_dtype_bytes" in data and data["proj_dtype_bytes"] is not None:
        proj_dtype_bytes = _require_int(
            data["proj_dtype_bytes"], "proj_dtype_bytes", min_value=1, max_value=MAX_DTYPE_BYTES
        )

    vram_budget_mib = _pick_opt_float(args.vram_budget_mib, "vram_budget_mib")
    kld_measured = _pick_opt_float(args.kld_measured, "kld_measured")
    kld_max = _pick_opt_float(args.kld_max, "kld_max", default=DEFAULT_KLD_MAX)
    niah_measured = _pick_opt_float(args.niah_measured, "niah_measured")
    niah_min = _pick_opt_float(args.niah_min, "niah_min", default=DEFAULT_NIAH_MIN)
    max_rel_l2 = _pick_opt_float(args.max_rel_l2, "max_rel_l2", default=DEFAULT_MAX_REL_L2)

    plan = plan_lowrank_kv_projection(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        rank_k=rank_k,
        rank_v=rank_v,
        dtype_bytes=dtype_bytes,
        proj_dtype_bytes=proj_dtype_bytes,
        batch_size=batch_size,
        vram_budget_mib=vram_budget_mib,
        kld_measured=kld_measured,
        kld_max=DEFAULT_KLD_MAX if kld_max is None else kld_max,
        niah_measured=niah_measured,
        niah_min=DEFAULT_NIAH_MIN if niah_min is None else niah_min,
    )

    recon_fields = ("keys", "proj_down", "proj_up")
    present_recon = [k for k in recon_fields if k in data]
    if present_recon:
        if len(present_recon) != len(recon_fields):
            missing = [k for k in recon_fields if k not in data]
            raise ValueError(
                f"partial reconstruction inputs missing: {', '.join(missing)}"
            )
        recon = verify_lowrank_reconstruction(
            data["keys"],
            data["proj_down"],
            data["proj_up"],
            max_rel_l2=DEFAULT_MAX_REL_L2 if max_rel_l2 is None else max_rel_l2,
        )
        plan["reconstruction"] = recon
        if not recon["passed"]:
            plan["status"] = STATUS_FAIL_RECON_ERR
            plan["promoted"] = False

    return plan


def _run_merge_cli(args: argparse.Namespace) -> dict[str, Any]:
    loaded = _require_mapping(load_json_file(args.input), "merge input")
    keys = _require_key(loaded, "keys", "merge input")
    values = _require_key(loaded, "values", "merge input")
    scores = _require_key(loaded, "scores", "merge input")

    def _pick_nonneg_int(flag_val: str | None, key: str) -> int:
        if flag_val is not None:
            return _parse_cli_int(flag_val, f"--{key.replace('_', '-')}")
        return _require_int(
            _require_key(loaded, key, "merge input"), key, min_value=0, max_value=MAX_INT32
        )

    def _pick_opt_float(
        flag_val: str | None,
        key: str,
        *,
        default: float | None = None,
    ) -> float | None:
        if flag_val is not None:
            return _parse_cli_float(flag_val, f"--{key.replace('_', '-')}")
        if key in loaded and loaded[key] is not None:
            return _require_finite_float(loaded[key], key)
        return default

    n_sink = _pick_nonneg_int(args.n_sink, "n_sink")
    n_recent = _pick_nonneg_int(args.n_recent, "n_recent")
    if args.target_tokens is not None:
        target_tokens = _parse_cli_int(args.target_tokens, "--target-tokens")
    else:
        target_tokens = _require_int(
            _require_key(loaded, "target_tokens", "merge input"),
            "target_tokens",
            min_value=1,
            max_value=MAX_INT32,
        )

    strategy = args.strategy
    if strategy is None:
        strategy = loaded.get("strategy", DEFAULT_MERGE_STRATEGY)

    kld_measured = _pick_opt_float(args.kld_measured, "kld_measured")
    kld_max = _pick_opt_float(args.kld_max, "kld_max", default=DEFAULT_KLD_MAX)
    niah_measured = _pick_opt_float(args.niah_measured, "niah_measured")
    niah_min = _pick_opt_float(args.niah_min, "niah_min", default=DEFAULT_NIAH_MIN)

    return merge_cold_kv_tokens(
        keys,
        values,
        scores,
        n_sink=n_sink,
        n_recent=n_recent,
        target_tokens=target_tokens,
        kld_measured=kld_measured,
        kld_max=DEFAULT_KLD_MAX if kld_max is None else kld_max,
        niah_measured=niah_measured,
        niah_min=DEFAULT_NIAH_MIN if niah_min is None else niah_min,
        strategy=strategy,
    )


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="kv_lowrank_merge",
        description="KV-14 low-rank KV projection and CaM/AdaKV cold token-merging planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lr = sub.add_parser("lowrank", help="Plan low-rank KV projection and optional recon check")
    p_lr.add_argument("--input", default=None, help="Optional JSON file with geometry/matrices")
    p_lr.add_argument("--n-layers", default=None)
    p_lr.add_argument("--n-kv-heads", default=None)
    p_lr.add_argument("--head-dim", default=None)
    p_lr.add_argument("--seq-len", default=None)
    p_lr.add_argument("--rank-k", default=None)
    p_lr.add_argument("--rank-v", default=None)
    p_lr.add_argument("--dtype-bytes", default=None)
    p_lr.add_argument("--proj-dtype-bytes", default=None)
    p_lr.add_argument("--batch-size", default=None)
    p_lr.add_argument("--vram-budget-mib", default=None)
    p_lr.add_argument("--max-rel-l2", default=None)
    p_lr.add_argument("--kld-measured", default=None)
    p_lr.add_argument("--kld-max", default=None)
    p_lr.add_argument("--niah-measured", default=None)
    p_lr.add_argument("--niah-min", default=None)
    p_lr.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_mg = sub.add_parser("merge", help="Merge cold middle KV tokens via CaM/AdaKV")
    p_mg.add_argument("--input", required=True, help="JSON file with keys, values, scores")
    p_mg.add_argument("--n-sink", default=None)
    p_mg.add_argument("--n-recent", default=None)
    p_mg.add_argument("--target-tokens", default=None)
    p_mg.add_argument("--strategy", default=None)
    p_mg.add_argument("--kld-measured", default=None)
    p_mg.add_argument("--kld-max", default=None)
    p_mg.add_argument("--niah-measured", default=None)
    p_mg.add_argument("--niah-min", default=None)
    p_mg.add_argument("--json", action="store_true", help="Emit strict JSON output")

    return parser


def _format_text_summary(result: Mapping[str, Any]) -> str:
    buf = io.StringIO()
    buf.write(f"schema: {result['schema']}\n")
    buf.write(f"status: {result['status']}  promoted: {result['promoted']}\n")
    if result.get("strategy") == "lowrank_kv_projection":
        buf.write(
            f"baseline_bytes: {result['baseline_bytes']}  "
            f"lowrank_kv_bytes: {result['lowrank_kv_bytes']}  "
            f"proj_overhead_bytes: {result['projection_overhead_bytes']}  "
            f"net_bytes: {result['net_bytes']}\n"
        )
        buf.write(
            f"kv_compression_ratio: {result['kv_compression_ratio']:.4f}x  "
            f"break_even_seq_len: {result['break_even_seq_len']}\n"
        )
        if "reconstruction" in result:
            rec = result["reconstruction"]
            buf.write(
                f"reconstruction: {rec['status']}  rel_l2={rec['rel_l2']}  "
                f"max_rel_l2={rec['max_rel_l2']}\n"
            )
    else:
        buf.write(
            f"tokens: {result['original_tokens']} -> {result['merged_tokens']}  "
            f"merges: {result['n_merges']}  "
            f"ratio: {result['compression_ratio']:.4f}x\n"
        )
        buf.write(
            f"sink_preserved: {result['sink_preserved']}  "
            f"recent_preserved: {result['recent_preserved']}  "
            f"mass_diff: {result['mass_abs_diff']:.3e}\n"
        )
    return buf.getvalue().rstrip("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "lowrank":
            result = _run_lowrank_cli(args)
        elif args.command == "merge":
            result = _run_merge_cli(args)
        else:
            raise ValueError(f"unknown command: {args.command!r}")
        if args.json:
            print(dumps_strict_json(result, indent=2))
        else:
            print(_format_text_summary(result))
    except (ValueError, OverflowError, RecursionError, OSError) as exc:
        print(f"ERROR: {_one_line(str(exc))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
