#!/usr/bin/env python3
"""Low-rank KV projection and CaM/AdaKV cold token-merging planner (KV-14).

Implements calibrated low-rank KV projection planning/reconstruction checks
and attention-weighted CaM/AdaKV cold token merging, fail-closed behind strict
numerical and quality gates. Pure stdlib, ASCII output, strict JSON parsing.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import io
import json
import math
import sys
from typing import Any

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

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
    return _pb.sanitize_text(text, max_len=0)


def _reject_control_chars(value: object, name: str) -> str:
    return _pb.reject_control_chars(value, name, error_cls=ValueError)  # type: ignore[arg-type]


def _require_int(value: object, name: str, *, min_value: int = 1, max_value: int = MAX_INT32) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=ValueError)


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: bool = False,
    max_value: float = MAX_FLOAT,
) -> float:
    try:
        out = _pb.require_finite_float(value, name, error_cls=ValueError)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range (got {value!r})") from exc
    if abs(out) > max_value:
        raise ValueError(f"{name} magnitude must be <= {max_value:g} (got {out!r})")
    if min_value is not None:
        if exclusive_min and out <= min_value:
            raise ValueError(f"{name} must be > {min_value:g} (got {out!r})")
        if not exclusive_min and out < min_value:
            raise ValueError(f"{name} must be >= {min_value:g} (got {out!r})")
    return out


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


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        _reject_control_chars(key, "JSON key")
        if key in obj:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        obj[key] = val
    return obj


def _check_json_values(obj: Any, depth: int = 0) -> None:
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
            parse_constant=_pb.reject_json_constant,
        )
        _check_json_values(parsed, 0)
        return parsed
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded recursion limit") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc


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
        return _pb.dumps_strict_json(payload, indent=indent, sort_keys=True, ensure_ascii=True)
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
    kld_max_v = _require_finite_float(kld_max, "kld_max", min_value=0.0)
    niah_min_v = _require_finite_float(niah_min, "niah_min", min_value=0.0, max_value=1.0)
    kld_v = None if kld_measured is None else _require_finite_float(kld_measured, "kld_measured", min_value=0.0)
    niah_v = (
        None if niah_measured is None
        else _require_finite_float(niah_measured, "niah_measured", min_value=0.0, max_value=1.0)
    )
    kld_ok = None if kld_v is None else (kld_v <= kld_max_v)
    niah_ok = None if niah_v is None else (niah_v >= niah_min_v)
    if kld_v is None or niah_v is None:
        missing = [n for n, v in (("kld_measured", kld_v), ("niah_measured", niah_v)) if v is None]
        status, passed, reason = STATUS_HOLD_UNVERIFIED, False, "missing_" + "_and_".join(missing)
    elif kld_ok and niah_ok:
        status, passed, reason = STATUS_PASS, True, "all_quality_gates_passed"
    else:
        reasons = [r for r, ok in (("kld_exceeded", kld_ok), ("niah_below_min", niah_ok)) if not ok]
        status, passed, reason = STATUS_FAIL_QUALITY_GATE, False, "_and_".join(reasons)
    return {
        "status": status, "passed": passed, "promoted": passed, "reason": reason,
        "kld_measured": kld_v, "kld_max": kld_max_v,
        "niah_measured": niah_v, "niah_min": niah_min_v,
        "kld_ok": kld_ok, "niah_ok": niah_ok,
    }


def _validate_matrix(matrix: object, name: str) -> tuple[list[list[float]], int, int]:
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
        if not row:
            raise ValueError(f"{name}[{r_idx}] must be non-empty")
        if cols is None:
            cols = len(row)
            if rows * cols > MAX_MATRIX_ELEMENTS:
                raise ValueError(f"{name} ({rows}x{cols}) exceeds max elements {MAX_MATRIX_ELEMENTS}")
        elif len(row) != cols:
            raise ValueError(f"{name} must be rectangular (row {r_idx} has len {len(row)} != {cols})")
        out.append([_require_finite_float(v, f"{name}[{r_idx}][{c}]") for c, v in enumerate(row)])
    return out, rows, cols or 0


def _validate_vector_list(
    vecs: object, name: str, *, expected_rows: int | None = None
) -> tuple[list[list[float]], int, int]:
    parsed, rows, cols = _validate_matrix(vecs, name)
    if rows > MAX_TOKENS:
        raise ValueError(f"{name} token count {rows} exceeds limit {MAX_TOKENS}")
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(f"{name} row count {rows} does not match expected {expected_rows}")
    return parsed, rows, cols


def _validate_scores(scores: object, expected_len: int) -> list[float]:
    if isinstance(scores, (str, bytes, bytearray)) or not isinstance(scores, Sequence):
        raise ValueError("scores must be a sequence of non-negative finite numbers")
    if len(scores) != expected_len:
        raise ValueError(f"scores length {len(scores)} does not match token count {expected_len}")
    return [_require_finite_float(v, f"scores[{i}]", min_value=0.0) for i, v in enumerate(scores)]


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
    """Compute exact bytes and compression ratio for low-rank KV projection."""
    nl = _require_int(n_layers, "n_layers")
    nh = _require_int(n_kv_heads, "n_kv_heads")
    hd = _require_int(head_dim, "head_dim", min_value=2)
    sl = _require_int(seq_len, "seq_len")
    rk = _require_int(rank_k, "rank_k")
    rv = _require_int(rank_v, "rank_v")
    db = _require_int(dtype_bytes, "dtype_bytes", max_value=MAX_DTYPE_BYTES)
    pdb = db if proj_dtype_bytes is None else _require_int(proj_dtype_bytes, "proj_dtype_bytes", max_value=MAX_DTYPE_BYTES)
    bs = _require_int(batch_size, "batch_size")
    vram_mib = (
        None if vram_budget_mib is None
        else _require_finite_float(vram_budget_mib, "vram_budget_mib", min_value=0.0, exclusive_min=True, max_value=MAX_VRAM_MIB)
    )
    if rk >= hd:
        raise ValueError(f"rank_k ({rk}) must be strictly less than head_dim ({hd})")
    if rv >= hd:
        raise ValueError(f"rank_v ({rv}) must be strictly less than head_dim ({hd})")

    kv_slots = nl * nh
    seq_slots = kv_slots * bs * sl
    base_k = base_v = seq_slots * hd * db
    baseline_bytes = base_k + base_v
    lr_k, lr_v = seq_slots * rk * db, seq_slots * rv * db
    lowrank_kv_bytes = lr_k + lr_v
    proj_k, proj_v = kv_slots * 2 * hd * rk * pdb, kv_slots * 2 * hd * rv * pdb
    proj_overhead = proj_k + proj_v
    net_bytes = lowrank_kv_bytes + proj_overhead
    if net_bytes >= baseline_bytes:
        raise ValueError(f"low-rank projection gives no net benefit: net_bytes ({net_bytes}) >= baseline_bytes ({baseline_bytes})")

    per_tok_savings = kv_slots * bs * (2 * hd - rk - rv) * db
    gate = _evaluate_quality_gate(
        kld_measured=kld_measured, kld_max=kld_max, niah_measured=niah_measured, niah_min=niah_min,
    )
    fits_vram: bool | None = None
    vram_bytes: int | None = None
    status, promoted = gate["status"], gate["promoted"]
    if vram_mib is not None:
        vram_bytes = int(round(vram_mib * MIB_BYTES))
        fits_vram = net_bytes <= vram_bytes
        if not fits_vram:
            status, promoted = STATUS_FAIL_VRAM_BUDGET, False

    return {
        "schema": SCHEMA, "strategy": "lowrank_kv_projection",
        "n_layers": nl, "n_kv_heads": nh, "head_dim": hd, "seq_len": sl, "batch_size": bs,
        "rank_k": rk, "rank_v": rv, "dtype_bytes": db, "proj_dtype_bytes": pdb,
        "baseline_k_bytes": base_k, "baseline_v_bytes": base_v, "baseline_bytes": baseline_bytes,
        "lowrank_k_bytes": lr_k, "lowrank_v_bytes": lr_v, "lowrank_kv_bytes": lowrank_kv_bytes,
        "proj_k_bytes": proj_k, "proj_v_bytes": proj_v, "projection_overhead_bytes": proj_overhead,
        "net_bytes": net_bytes, "saved_bytes": baseline_bytes - net_bytes,
        "kv_compression_ratio": _safe_ratio(baseline_bytes, net_bytes, "kv_compression_ratio"),
        "raw_kv_compression_ratio": _safe_ratio(baseline_bytes, lowrank_kv_bytes, "raw_kv_compression_ratio"),
        "overhead_fraction": _safe_ratio(proj_overhead, net_bytes, "overhead_fraction"),
        "break_even_seq_len": (proj_overhead // per_tok_savings) + 1,
        "vram_budget_mib": vram_mib, "vram_budget_bytes": vram_bytes, "fits_vram_budget": fits_vram,
        "quality_gate": gate, "status": status, "promoted": promoted,
    }


def _recon_result(
    n_tokens: int, head_dim: int, rank: int, max_rel: float, *,
    rel_l2: float | None, max_abs_err: float | None, max_row_rel_l2: float | None,
    finite: bool, passed: bool, reason: str,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA, "n_tokens": n_tokens, "head_dim": head_dim, "rank": rank,
        "max_rel_l2": max_rel, "rel_l2": rel_l2, "max_abs_err": max_abs_err,
        "max_row_rel_l2": max_row_rel_l2, "finite": finite, "passed": passed,
        "status": STATUS_PASS if passed else STATUS_FAIL_RECON_ERR, "reason": reason,
    }


def verify_lowrank_reconstruction(
    keys: Sequence[Sequence[float]],
    proj_down: Sequence[Sequence[float]],
    proj_up: Sequence[Sequence[float]],
    *,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
) -> dict[str, Any]:
    """Verify reconstruction error of ``keys @ proj_down @ proj_up``."""
    max_rel = _require_finite_float(max_rel_l2, "max_rel_l2", min_value=0.0, exclusive_min=True)
    k_mat, n_tokens, head_dim = _validate_matrix(keys, "keys")
    down_mat, down_rows, rank = _validate_matrix(proj_down, "proj_down")
    up_mat, up_rows, up_cols = _validate_matrix(proj_up, "proj_up")
    if down_rows != head_dim:
        raise ValueError(f"proj_down row count ({down_rows}) must equal head_dim ({head_dim})")
    if up_rows != rank:
        raise ValueError(f"proj_up row count ({up_rows}) must equal proj_down rank ({rank})")
    if up_cols != head_dim:
        raise ValueError(f"proj_up col count ({up_cols}) must equal head_dim ({head_dim})")
    if rank > head_dim:
        raise ValueError(f"proj_down rank ({rank}) must be <= head_dim ({head_dim})")

    err_norm = ref_norm = max_abs_err = max_row_rel_l2 = 0.0
    non_finite = False
    for row in k_mat:
        latent = [math.fsum(row[d] * down_mat[d][r] for d in range(head_dim)) for r in range(rank)]
        if not all(math.isfinite(x) for x in latent):
            non_finite = True
            break
        row_err = row_ref = 0.0
        for d in range(head_dim):
            recon = math.fsum(latent[r] * up_mat[r][d] for r in range(rank))
            diff = recon - row[d]
            if not (math.isfinite(recon) and math.isfinite(diff)):
                non_finite = True
                break
            max_abs_err = max(max_abs_err, abs(diff))
            row_err = math.hypot(row_err, abs(diff))
            row_ref = math.hypot(row_ref, abs(row[d]))
        if non_finite or not (math.isfinite(row_err) and math.isfinite(row_ref)):
            non_finite = True
            break
        err_norm = math.hypot(err_norm, row_err)
        ref_norm = math.hypot(ref_norm, row_ref)
        if not (math.isfinite(err_norm) and math.isfinite(ref_norm)):
            non_finite = True
            break
        if row_ref > 0.0:
            r_rel = row_err / row_ref
            if not math.isfinite(r_rel):
                non_finite = True
                break
            max_row_rel_l2 = max(max_row_rel_l2, r_rel)
        elif row_err > 0.0:
            non_finite = True
            break

    if non_finite:
        return _recon_result(
            n_tokens, head_dim, rank, max_rel, rel_l2=None, max_abs_err=None,
            max_row_rel_l2=None, finite=False, passed=False, reason="non_finite_reconstruction",
        )
    if ref_norm == 0.0:
        if err_norm == 0.0:
            return _recon_result(
                n_tokens, head_dim, rank, max_rel, rel_l2=0.0, max_abs_err=0.0,
                max_row_rel_l2=0.0, finite=True, passed=True, reason="zero_reference_exact_match",
            )
        return _recon_result(
            n_tokens, head_dim, rank, max_rel, rel_l2=None, max_abs_err=max_abs_err,
            max_row_rel_l2=None, finite=False, passed=False, reason="zero_reference_nonzero_error",
        )
    rel_l2 = err_norm / ref_norm
    if not math.isfinite(rel_l2):
        return _recon_result(
            n_tokens, head_dim, rank, max_rel, rel_l2=None, max_abs_err=max_abs_err,
            max_row_rel_l2=None, finite=False, passed=False, reason="non_finite_rel_l2",
        )
    passed = rel_l2 <= max_rel
    return _recon_result(
        n_tokens, head_dim, rank, max_rel, rel_l2=rel_l2, max_abs_err=max_abs_err,
        max_row_rel_l2=max_row_rel_l2, finite=True, passed=passed,
        reason="within_rel_l2_bound" if passed else "rel_l2_exceeded",
    )


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = norm_a_sq = norm_b_sq = 0.0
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
    return max(-1.0, min(1.0, sim))


def _weighted_avg(
    vec_a: Sequence[float], weight_a: float, vec_b: Sequence[float], weight_b: float
) -> list[float]:
    w_sum = weight_a + weight_b
    if not math.isfinite(w_sum):
        raise ValueError("merged attention weight overflowed float range")
    out = (
        [0.5 * (a + b) for a, b in zip(vec_a, vec_b)]
        if w_sum == 0.0
        else [(weight_a * a + weight_b * b) / w_sum for a, b in zip(vec_a, vec_b)]
    )
    if not all(math.isfinite(v) for v in out):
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
    """Merge cold middle KV tokens via attention-weighted averaging (CaM/AdaKV)."""
    strategy_v = _reject_control_chars(strategy, "strategy")
    if strategy_v not in VALID_MERGE_STRATEGIES:
        raise ValueError(f"strategy must be one of {VALID_MERGE_STRATEGIES} (got {strategy_v!r})")
    k_mat, n_tokens, key_dim = _validate_vector_list(keys, "keys")
    v_mat, _, val_dim = _validate_vector_list(values, "values", expected_rows=n_tokens)
    score_list = _validate_scores(scores, n_tokens)
    n_sink_v = _require_int(n_sink, "n_sink", min_value=0)
    n_recent_v = _require_int(n_recent, "n_recent", min_value=0)
    target_v = _require_int(target_tokens, "target_tokens", min_value=1)

    protected = n_sink_v + n_recent_v
    if protected > n_tokens:
        raise ValueError(f"protected tokens n_sink ({n_sink_v}) + n_recent ({n_recent_v}) > total tokens ({n_tokens})")
    if target_v < protected:
        raise ValueError(f"target_tokens ({target_v}) must be >= n_sink + n_recent ({protected})")
    if target_v > n_tokens:
        raise ValueError(f"target_tokens ({target_v}) must be <= total tokens ({n_tokens})")

    sink_k, sink_v, sink_s = [list(r) for r in k_mat[:n_sink_v]], [list(r) for r in v_mat[:n_sink_v]], list(score_list[:n_sink_v])
    r_start = n_tokens - n_recent_v
    rec_k = [list(r) for r in k_mat[r_start:]] if n_recent_v > 0 else []
    rec_v = [list(r) for r in v_mat[r_start:]] if n_recent_v > 0 else []
    rec_s = list(score_list[r_start:]) if n_recent_v > 0 else []
    cold = [{"k": list(k_mat[i]), "v": list(v_mat[i]), "w": score_list[i], "orig_indices": [i]} for i in range(n_sink_v, r_start)]

    merges_needed = n_tokens - target_v
    merge_events: list[dict[str, Any]] = []
    for step in range(merges_needed):
        m = len(cold)
        if m < 2:
            raise ValueError("insufficient cold tokens remaining to reach target_tokens")
        pairs = ((i, i + 1) for i in range(m - 1)) if strategy_v == "cosine_adjacent" else ((i, j) for i in range(m) for j in range(i + 1, m))
        best_key: tuple[float, float, int, int] | None = None
        best_pair, best_sim = (0, 1), 0.0
        for i, j in pairs:
            sim = _cosine_similarity(cold[i]["k"], cold[j]["k"])
            cand = (sim, -(cold[i]["w"] + cold[j]["w"]), -i, -j)
            if best_key is None or cand > best_key:
                best_key, best_pair, best_sim = cand, (i, j), sim
        ia, ib = best_pair
        sa, sb = cold[ia], cold[ib]
        w_new = sa["w"] + sb["w"]
        if not math.isfinite(w_new):
            raise ValueError("merged attention mass overflowed float range")
        merged_indices = sorted(sa["orig_indices"] + sb["orig_indices"])
        cold[ia] = {
            "k": _weighted_avg(sa["k"], sa["w"], sb["k"], sb["w"]),
            "v": _weighted_avg(sa["v"], sa["w"], sb["v"], sb["w"]),
            "w": w_new,
            "orig_indices": merged_indices,
        }
        cold.pop(ib)
        merge_events.append({"step": step, "cosine_similarity": best_sim, "merged_weight": w_new, "orig_indices": merged_indices})

    out_k = sink_k + [s["k"] for s in cold] + rec_k
    out_v = sink_v + [s["v"] for s in cold] + rec_v
    out_s = sink_s + [s["w"] for s in cold] + rec_s
    mass_before, mass_after = math.fsum(score_list), math.fsum(out_s)
    if not (math.isfinite(mass_before) and math.isfinite(mass_after)):
        raise ValueError("total attention mass overflowed float range")
    out_r = len(out_k) - n_recent_v
    gate = _evaluate_quality_gate(
        kld_measured=kld_measured, kld_max=kld_max, niah_measured=niah_measured, niah_min=niah_min,
    )
    return {
        "schema": SCHEMA, "strategy": strategy_v, "key_dim": key_dim, "value_dim": val_dim,
        "original_tokens": n_tokens, "merged_tokens": len(out_k), "target_tokens": target_v,
        "n_sink": n_sink_v, "n_recent": n_recent_v, "n_merges": merges_needed,
        "compression_ratio": _safe_ratio(n_tokens, len(out_k), "compression_ratio"),
        "total_mass_before": mass_before, "total_mass_after": mass_after,
        "mass_abs_diff": abs(mass_after - mass_before),
        "sink_preserved": out_k[:n_sink_v] == sink_k and out_v[:n_sink_v] == sink_v and out_s[:n_sink_v] == sink_s,
        "recent_preserved": True if n_recent_v == 0 else (out_k[out_r:] == rec_k and out_v[out_r:] == rec_v and out_s[out_r:] == rec_s),
        "merged_keys": out_k, "merged_values": out_v, "merged_scores": out_s,
        "merge_groups": [s["orig_indices"] for s in cold], "merge_events": merge_events,
        "quality_gate": gate, "status": gate["status"], "promoted": gate["promoted"],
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


def _pick_int(
    args: argparse.Namespace, data: Mapping[str, Any], key: str,
    *, min_value: int = 1, max_value: int = MAX_INT32, default: int | None = None,
    required: bool = True, ctx: str = "input",
) -> int | None:
    flag_val = getattr(args, key)
    if flag_val is not None:
        return _parse_cli_int(flag_val, f"--{key.replace('_', '-')}")
    if key in data and data[key] is not None:
        return _require_int(data[key], key, min_value=min_value, max_value=max_value)
    if default is not None:
        return default
    if not required:
        return None
    raise ValueError(f"missing required argument --{key.replace('_', '-')}" if ctx == "lowrank" else f"{ctx} missing required field {key!r}")


def _pick_opt_float(
    args: argparse.Namespace, data: Mapping[str, Any], key: str, default: float | None = None
) -> float | None:
    flag_val = getattr(args, key)
    if flag_val is not None:
        return _parse_cli_float(flag_val, f"--{key.replace('_', '-')}")
    if key in data and data[key] is not None:
        return _require_finite_float(data[key], key)
    return default


def _run_lowrank_cli(args: argparse.Namespace) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if args.input is not None:
        loaded = _pb.require_mapping(load_json_file(args.input), "lowrank input", error_cls=ValueError)
        data.update(loaded)
    kld_max = _pick_opt_float(args, data, "kld_max", DEFAULT_KLD_MAX)
    niah_min = _pick_opt_float(args, data, "niah_min", DEFAULT_NIAH_MIN)
    max_rel_l2 = _pick_opt_float(args, data, "max_rel_l2", DEFAULT_MAX_REL_L2)
    plan = plan_lowrank_kv_projection(
        n_layers=_pick_int(args, data, "n_layers", ctx="lowrank"),  # type: ignore[arg-type]
        n_kv_heads=_pick_int(args, data, "n_kv_heads", ctx="lowrank"),  # type: ignore[arg-type]
        head_dim=_pick_int(args, data, "head_dim", ctx="lowrank"),  # type: ignore[arg-type]
        seq_len=_pick_int(args, data, "seq_len", ctx="lowrank"),  # type: ignore[arg-type]
        rank_k=_pick_int(args, data, "rank_k", ctx="lowrank"),  # type: ignore[arg-type]
        rank_v=_pick_int(args, data, "rank_v", ctx="lowrank"),  # type: ignore[arg-type]
        dtype_bytes=_pick_int(args, data, "dtype_bytes", default=DEFAULT_DTYPE_BYTES, ctx="lowrank"),  # type: ignore[arg-type]
        proj_dtype_bytes=_pick_int(args, data, "proj_dtype_bytes", max_value=MAX_DTYPE_BYTES, required=False, ctx="lowrank"),
        batch_size=_pick_int(args, data, "batch_size", default=DEFAULT_BATCH_SIZE, ctx="lowrank"),  # type: ignore[arg-type]
        vram_budget_mib=_pick_opt_float(args, data, "vram_budget_mib"),
        kld_measured=_pick_opt_float(args, data, "kld_measured"),
        kld_max=DEFAULT_KLD_MAX if kld_max is None else kld_max,
        niah_measured=_pick_opt_float(args, data, "niah_measured"),
        niah_min=DEFAULT_NIAH_MIN if niah_min is None else niah_min,
    )
    recon_fields = ("keys", "proj_down", "proj_up")
    present = [k for k in recon_fields if k in data]
    if present:
        if len(present) != len(recon_fields):
            raise ValueError(f"partial reconstruction inputs missing: {', '.join(k for k in recon_fields if k not in data)}")
        recon = verify_lowrank_reconstruction(
            data["keys"], data["proj_down"], data["proj_up"],
            max_rel_l2=DEFAULT_MAX_REL_L2 if max_rel_l2 is None else max_rel_l2,
        )
        plan["reconstruction"] = recon
        if not recon["passed"]:
            plan["status"], plan["promoted"] = STATUS_FAIL_RECON_ERR, False
    return plan


def _run_merge_cli(args: argparse.Namespace) -> dict[str, Any]:
    loaded = _pb.require_mapping(load_json_file(args.input), "merge input", error_cls=ValueError)
    for req in ("keys", "values", "scores"):
        if req not in loaded:
            raise ValueError(f"merge input missing required field {req!r}")
    kld_max = _pick_opt_float(args, loaded, "kld_max", DEFAULT_KLD_MAX)
    niah_min = _pick_opt_float(args, loaded, "niah_min", DEFAULT_NIAH_MIN)
    return merge_cold_kv_tokens(
        loaded["keys"], loaded["values"], loaded["scores"],
        n_sink=_pick_int(args, loaded, "n_sink", min_value=0, ctx="merge input"),  # type: ignore[arg-type]
        n_recent=_pick_int(args, loaded, "n_recent", min_value=0, ctx="merge input"),  # type: ignore[arg-type]
        target_tokens=_pick_int(args, loaded, "target_tokens", min_value=1, ctx="merge input"),  # type: ignore[arg-type]
        kld_measured=_pick_opt_float(args, loaded, "kld_measured"),
        kld_max=DEFAULT_KLD_MAX if kld_max is None else kld_max,
        niah_measured=_pick_opt_float(args, loaded, "niah_measured"),
        niah_min=DEFAULT_NIAH_MIN if niah_min is None else niah_min,
        strategy=args.strategy if args.strategy is not None else loaded.get("strategy", DEFAULT_MERGE_STRATEGY),
    )


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="kv_lowrank_merge",
        description="KV-14 low-rank KV projection and CaM/AdaKV cold token-merging planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_lr = sub.add_parser("lowrank", help="Plan low-rank KV projection and optional recon check")
    p_lr.add_argument("--input", default=None, help="Optional JSON file with geometry/matrices")
    for opt in (
        "--n-layers", "--n-kv-heads", "--head-dim", "--seq-len", "--rank-k", "--rank-v",
        "--dtype-bytes", "--proj-dtype-bytes", "--batch-size", "--vram-budget-mib",
        "--max-rel-l2", "--kld-measured", "--kld-max", "--niah-measured", "--niah-min",
    ):
        p_lr.add_argument(opt, default=None)
    p_lr.add_argument("--json", action="store_true", help="Emit strict JSON output")

    p_mg = sub.add_parser("merge", help="Merge cold middle KV tokens via CaM/AdaKV")
    p_mg.add_argument("--input", required=True, help="JSON file with keys, values, scores")
    for opt in (
        "--n-sink", "--n-recent", "--target-tokens", "--strategy",
        "--kld-measured", "--kld-max", "--niah-measured", "--niah-min",
    ):
        p_mg.add_argument(opt, default=None)
    p_mg.add_argument("--json", action="store_true", help="Emit strict JSON output")
    return parser


def _format_text_summary(result: Mapping[str, Any]) -> str:
    buf = io.StringIO()
    buf.write(f"schema: {result['schema']}\nstatus: {result['status']}  promoted: {result['promoted']}\n")
    if result.get("strategy") == "lowrank_kv_projection":
        buf.write(
            f"baseline_bytes: {result['baseline_bytes']}  lowrank_kv_bytes: {result['lowrank_kv_bytes']}  "
            f"proj_overhead_bytes: {result['projection_overhead_bytes']}  net_bytes: {result['net_bytes']}\n"
            f"kv_compression_ratio: {result['kv_compression_ratio']:.4f}x  "
            f"break_even_seq_len: {result['break_even_seq_len']}\n"
        )
        if "reconstruction" in result:
            rec = result["reconstruction"]
            buf.write(f"reconstruction: {rec['status']}  rel_l2={rec['rel_l2']}  max_rel_l2={rec['max_rel_l2']}\n")
    else:
        buf.write(
            f"tokens: {result['original_tokens']} -> {result['merged_tokens']}  "
            f"merges: {result['n_merges']}  ratio: {result['compression_ratio']:.4f}x\n"
            f"sink_preserved: {result['sink_preserved']}  recent_preserved: {result['recent_preserved']}  "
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
        print(dumps_strict_json(result, indent=2) if args.json else _format_text_summary(result))
    except (ValueError, OverflowError, RecursionError, OSError) as exc:
        print(f"ERROR: {_one_line(str(exc))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
