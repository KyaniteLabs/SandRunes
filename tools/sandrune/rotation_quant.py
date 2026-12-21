#!/usr/bin/env python3
"""
QT-03: Activation-aware (AWQ) scaling and orthonormal FWHT H64 rotation
weight quantization preprocessing for SandRunes.

Implements:
  - Exact orthonormal Sylvester block-64 Walsh-Hadamard transform (H64),
    matching SandRunes' shipped FWHT H64 runtime kernels (fwht.comp /
    tools/sandrune/verify_fwht_kq.py).
  - Exact AWQ per-channel salience scaling with alpha grid search minimizing
    activation-weighted quantization reconstruction error:
      ||(W - dequant(quant(W * diag(s))) * diag(s^-1)) X^T||_F
  - Block-wise symmetric uniform quant/dequant simulator (2/3/4-bit,
    group size 32 or 64).
  - Structured evaluation receipt (schema sandrune.rotation_quant_qt03.v1)
    with a fail-closed mse_ratio <= 1.0 gate.

Pure Python stdlib; strictly ASCII. Paired-pipage dependent rounding and
discrepancy-minimization heuristics were falsified in wave1 receipts and are
intentionally excluded.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from typing import Any, Sequence

SCHEMA_VERSION = "sandrune.rotation_quant_qt03.v1"
FWHT_BLOCK_SIZE = 64
FWHT_BLOCK_SCALE = 1.0 / math.sqrt(float(FWHT_BLOCK_SIZE))  # Exact 0.125
AWQ_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
SUPPORTED_BITS: tuple[int, ...] = (2, 3, 4)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64)
DEFAULT_CLIP_MIN = 1e-3
DEFAULT_CLIP_MAX = 1e3
DEFAULT_MAX_MSE_RATIO = 1.0


def _as_finite_float(value: Any, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (not NaN/Inf), got {value!r}")
    return fval


def _json_finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _validate_int_choice(value: Any, allowed: tuple[int, ...], name: str) -> int:
    if isinstance(value, bool) or type(value).__name__ == "bool_" or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in {allowed}, got {value!r}")
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value}")
    return value


def _validate_vector(vec: Sequence[Any], name: str = "vec") -> list[float]:
    if isinstance(vec, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 1D sequence of real numbers")
    out = [_as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(vec)]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def _validate_matrix(rows: Sequence[Sequence[Any]], name: str = "matrix") -> list[list[float]]:
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 2D sequence of real numbers")
    out: list[list[float]] = []
    width: int | None = None
    for r, row in enumerate(rows):
        vals = _validate_vector(row, f"{name}[{r}]")
        if width is None:
            width = len(vals)
        elif len(vals) != width:
            raise ValueError(
                f"{name} must be rectangular: row {r} has length {len(vals)}, expected {width}"
            )
        out.append(vals)
    if not out:
        raise ValueError(f"{name} must have at least one row")
    return out


def _validate_signs(signs: Sequence[Any], expected_len: int) -> list[float]:
    vals = _validate_vector(signs, "signs")
    if len(vals) != expected_len:
        raise ValueError(
            f"signs length ({len(vals)}) must match vector length ({expected_len})"
        )
    for i, s in enumerate(vals):
        if s != 1.0 and s != -1.0:
            raise ValueError(f"signs[{i}] must be +1.0 or -1.0, got {s!r}")
    return vals


def _fwht64_inplace(buf: list[float], start: int) -> None:
    """Apply exact orthonormal Sylvester FWHT to buf[start:start+64]."""
    end = start + FWHT_BLOCK_SIZE
    h = 1
    while h < FWHT_BLOCK_SIZE:
        step = h << 1
        for i in range(start, end, step):
            mid = i + h
            for j in range(h):
                a = buf[i + j]
                b = buf[mid + j]
                buf[i + j] = a + b
                buf[mid + j] = a - b
        h = step
    for i in range(start, end):
        buf[i] *= FWHT_BLOCK_SCALE


def fwht_block64(
    vec: Sequence[Any],
    signs: Sequence[Any] | None = None,
) -> list[float]:
    """
    Apply orthonormal block-64 Walsh-Hadamard transform to a 1D vector.

    Requires len(vec) > 0 and len(vec) % 64 == 0, finite non-bool entries.
    When signs is None, the transform is an involution up to floating-point
    rounding tolerance (~1e-12): H(H(x)) ~= x.
    When Rademacher signs (+1/-1) are supplied (matching fwht.comp FWHT_MUL),
    this computes H * diag(signs) * x, which is orthogonal with inverse
    diag(signs) * H (up to floating-point rounding tolerance).
    """
    out = _validate_vector(vec, "vec")
    n = len(out)
    if n % FWHT_BLOCK_SIZE != 0:
        raise ValueError(
            f"vec length ({n}) must be a positive multiple of {FWHT_BLOCK_SIZE}"
        )
    if signs is not None:
        svals = _validate_signs(signs, n)
        for i in range(n):
            out[i] *= svals[i]
    for start in range(0, n, FWHT_BLOCK_SIZE):
        _fwht64_inplace(out, start)
    return out


def fwht_matrix(
    rows: Sequence[Sequence[Any]],
    signs: Sequence[Any] | None = None,
) -> list[list[float]]:
    """Apply orthonormal block-64 FWHT row-wise to a 2D matrix."""
    mat = _validate_matrix(rows, "rows")
    width = len(mat[0])
    if width % FWHT_BLOCK_SIZE != 0:
        raise ValueError(
            f"matrix column count ({width}) must be a positive multiple of {FWHT_BLOCK_SIZE}"
        )
    svals = _validate_signs(signs, width) if signs is not None else None
    result: list[list[float]] = []
    for row in mat:
        buf = [row[i] * svals[i] for i in range(width)] if svals is not None else row[:]
        for start in range(0, width, FWHT_BLOCK_SIZE):
            _fwht64_inplace(buf, start)
        result.append(buf)
    return result


def build_hadamard_h64() -> list[list[float]]:
    """Construct the explicit 64x64 orthonormal Sylvester Hadamard matrix."""
    rows: list[list[float]] = []
    for i in range(FWHT_BLOCK_SIZE):
        basis = [0.0] * FWHT_BLOCK_SIZE
        basis[i] = 1.0
        rows.append(fwht_block64(basis))
    return rows


def l2_norm(vec: Sequence[Any]) -> float:
    """Compute Euclidean L2 norm of a validated finite vector."""
    vals = _validate_vector(vec, "vec")
    return math.sqrt(sum(v * v for v in vals))


def crest_factor(vec: Sequence[Any]) -> float:
    """
    Compute peak-to-RMS ratio (crest factor): max(|x|) / sqrt(mean(x^2)).
    Returns 0.0 for an all-zero vector.
    """
    vals = _validate_vector(vec, "vec")
    peak = max(abs(v) for v in vals)
    if peak == 0.0:
        return 0.0
    rms = math.sqrt(sum(v * v for v in vals) / len(vals))
    return peak / rms


def _block64_crest_stats(mat: list[list[float]]) -> tuple[float, float]:
    """Return (mean, max) crest factor across all non-zero 64-element blocks."""
    factors: list[float] = []
    for row in mat:
        for start in range(0, len(row), FWHT_BLOCK_SIZE):
            block = row[start : start + FWHT_BLOCK_SIZE]
            peak = max(abs(v) for v in block)
            if peak == 0.0:
                continue
            rms = math.sqrt(sum(v * v for v in block) / FWHT_BLOCK_SIZE)
            factors.append(peak / rms)
    if not factors:
        return (0.0, 0.0)
    return (sum(factors) / len(factors), max(factors))


def compute_channel_rms(activations: Sequence[Sequence[Any]]) -> list[float]:
    """Compute per-channel RMS across activation rows (shape: n_samples x in_features)."""
    act = _validate_matrix(activations, "activations")
    n_samples = len(act)
    in_features = len(act[0])
    rms: list[float] = []
    for j in range(in_features):
        sq_sum = 0.0
        for i in range(n_samples):
            v = act[i][j]
            sq_sum += v * v
        if not math.isfinite(sq_sum):
            raise ValueError(
                f"activations channel {j} sum of squares overflowed; "
                "rescale inputs before computing channel RMS"
            )
        val = math.sqrt(sq_sum / n_samples)
        if not math.isfinite(val):
            raise ValueError(
                f"activations channel {j} RMS overflowed to non-finite value ({val!r}); "
                "rescale inputs before computing channel RMS"
            )
        rms.append(val)
    return rms


def compute_awq_scales(
    act_rms: Sequence[Any],
    alpha: float = 0.5,
    clip_min: float = DEFAULT_CLIP_MIN,
    clip_max: float = DEFAULT_CLIP_MAX,
) -> list[float]:
    """
    Compute per-channel AWQ salience scales: clamp(act_rms[j] ** alpha, clip_min, clip_max).
    """
    rms_vals = _validate_vector(act_rms, "act_rms")
    alpha_f = _as_finite_float(alpha, "alpha")
    cmin = _as_finite_float(clip_min, "clip_min")
    cmax = _as_finite_float(clip_max, "clip_max")
    if alpha_f < 0.0:
        raise ValueError(f"alpha must be >= 0.0, got {alpha_f}")
    if cmin <= 0.0:
        raise ValueError(f"clip_min must be > 0.0, got {cmin}")
    if cmax < cmin:
        raise ValueError(f"clip_max ({cmax}) must be >= clip_min ({cmin})")

    scales: list[float] = []
    for j, r in enumerate(rms_vals):
        if r < 0.0:
            raise ValueError(f"act_rms[{j}] must be >= 0.0, got {r}")
        if alpha_f == 0.0:
            raw = 1.0
        else:
            try:
                raw = math.pow(r, alpha_f)
            except OverflowError:
                raw = cmax
        if not math.isfinite(raw):
            raw = cmax
        if raw < cmin:
            raw = cmin
        elif raw > cmax:
            raw = cmax
        scales.append(raw)
    return scales


def _validate_scales(scales: Sequence[Any], expected_len: int) -> list[float]:
    svals = _validate_vector(scales, "scales")
    if len(svals) != expected_len:
        raise ValueError(
            f"scales length ({len(svals)}) must match weight column count ({expected_len})"
        )
    for j, s in enumerate(svals):
        if s <= 0.0:
            raise ValueError(f"scales[{j}] must be > 0.0, got {s}")
    return svals


def apply_awq_transform(
    weights: Sequence[Sequence[Any]],
    scales: Sequence[Any],
) -> list[list[float]]:
    """Scale weight columns by diag(scales): W_scaled = W * diag(scales)."""
    mat = _validate_matrix(weights, "weights")
    svals = _validate_scales(scales, len(mat[0]))
    return [[row[j] * svals[j] for j in range(len(svals))] for row in mat]


def invert_awq_transform(
    weights: Sequence[Sequence[Any]],
    scales: Sequence[Any],
) -> list[list[float]]:
    """Invert column scaling by diag(scales^-1): W = W_scaled * diag(scales^-1)."""
    mat = _validate_matrix(weights, "weights")
    svals = _validate_scales(scales, len(mat[0]))
    return [[row[j] / svals[j] for j in range(len(svals))] for row in mat]


def _round_half_away(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def quantize_symmetric_blockwise(
    values: Sequence[Any],
    bits: int = 4,
    group_size: int = 32,
) -> tuple[list[int], list[float]]:
    """
    Symmetric uniform block-wise quantizer.

    Uses signed integer range [-q_max, q_max] where q_max = 2^(bits-1) - 1:
      - 4-bit: [-7, 7]
      - 3-bit: [-3, 3]
      - 2-bit: [-1, 1]
    """
    b = _validate_int_choice(bits, SUPPORTED_BITS, "bits")
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    vals = _validate_vector(values, "values")
    n = len(vals)
    if n % g != 0:
        raise ValueError(f"values length ({n}) must be a multiple of group_size ({g})")

    q_max = (1 << (b - 1)) - 1
    codes: list[int] = [0] * n
    scales: list[float] = []
    for start in range(0, n, g):
        end = start + g
        absmax = max(abs(vals[i]) for i in range(start, end))
        if absmax == 0.0:
            scales.append(0.0)
            continue
        scale = absmax / float(q_max)
        scales.append(scale)
        for i in range(start, end):
            # Divide before scaling by q_max so subnormal absmax never overflows to inf.
            q = _round_half_away((vals[i] / absmax) * float(q_max))
            if q > q_max:
                q = q_max
            elif q < -q_max:
                q = -q_max
            codes[i] = q
    return codes, scales


def dequantize_symmetric_blockwise(
    codes: Sequence[Any],
    scales: Sequence[Any],
    group_size: int = 32,
) -> list[float]:
    """Dequantize block-wise symmetric integer codes using per-group scales."""
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    if isinstance(codes, (str, bytes, dict)):
        raise ValueError("codes must be a 1D sequence of integers")
    q_list: list[int] = []
    for i, c in enumerate(codes):
        if isinstance(c, bool) or type(c).__name__ == "bool_" or not isinstance(c, int):
            raise ValueError(f"codes[{i}] must be an integer, got {c!r}")
        q_list.append(c)
    if not q_list or len(q_list) % g != 0:
        raise ValueError(f"codes length ({len(q_list)}) must be a positive multiple of {g}")

    s_list = _validate_vector(scales, "scales")
    n_groups = len(q_list) // g
    if len(s_list) != n_groups:
        raise ValueError(
            f"scales length ({len(s_list)}) must equal codes/group_size ({n_groups})"
        )

    out = [0.0] * len(q_list)
    for grp, scale in enumerate(s_list):
        if scale < 0.0:
            raise ValueError(f"scales[{grp}] must be >= 0.0, got {scale}")
        start = grp * g
        for offset in range(g):
            out[start + offset] = q_list[start + offset] * scale
    return out


def quant_dequant_blockwise(
    values: Sequence[Any],
    bits: int = 4,
    group_size: int = 32,
) -> list[float]:
    """Round-trip symmetric uniform block-wise quantize + dequantize."""
    codes, scales = quantize_symmetric_blockwise(values, bits=bits, group_size=group_size)
    return dequantize_symmetric_blockwise(codes, scales, group_size=group_size)


def _quant_dequant_matrix(
    mat: list[list[float]],
    bits: int,
    group_size: int,
) -> list[list[float]]:
    return [quant_dequant_blockwise(row, bits=bits, group_size=group_size) for row in mat]


def _output_reconstruction_mse(
    w_ref: list[list[float]],
    w_hat: list[list[float]],
    activations: list[list[float]],
) -> float:
    """
    Compute mean squared output reconstruction error:
      ||(W_ref - W_hat) X^T||_F^2 / (out_features * n_samples)
    """
    out_features = len(w_ref)
    in_features = len(w_ref[0])
    n_samples = len(activations)
    sq_err = 0.0
    for r in range(out_features):
        wr = w_ref[r]
        wh = w_hat[r]
        diff = [wr[j] - wh[j] for j in range(in_features)]
        for i in range(n_samples):
            xi = activations[i]
            acc = 0.0
            for j in range(in_features):
                acc += diff[j] * xi[j]
            sq_err += acc * acc
    return sq_err / float(out_features * n_samples)


def _mse_ratio(candidate_mse: float, baseline_mse: float) -> float:
    if baseline_mse == 0.0:
        return 1.0 if candidate_mse == 0.0 else math.inf
    return candidate_mse / baseline_mse


def _gate_passes(ratio: float, max_mse_ratio: float = DEFAULT_MAX_MSE_RATIO) -> bool:
    return math.isfinite(ratio) and ratio <= max_mse_ratio


def _max_abs_matrix_diff(a: list[list[float]], b: list[list[float]]) -> float:
    max_err = 0.0
    for ra, rb in zip(a, b):
        for va, vb in zip(ra, rb):
            err = abs(va - vb)
            if err > max_err:
                max_err = err
    return max_err


def _search_awq_mode(
    w_mat: list[list[float]],
    x_mat: list[list[float]],
    act_rms: list[float],
    bits: int,
    group_size: int,
    use_fwht: bool,
    alphas: Sequence[float],
    clip_min: float,
    clip_max: float,
) -> tuple[float, float, float, list[dict[str, float | None]]]:
    """
    Grid-search alpha minimizing activation-weighted output MSE.

    Returns (best_mse, best_alpha, best_inverse_max_err, alpha_sweep).
    """
    best_mse = math.inf
    best_alpha = alphas[0]
    best_inv_err = 0.0
    sweep: list[dict[str, float | None]] = []

    for alpha in alphas:
        scales = compute_awq_scales(act_rms, alpha=alpha, clip_min=clip_min, clip_max=clip_max)
        w_scaled = apply_awq_transform(w_mat, scales)
        inv_err = _max_abs_matrix_diff(invert_awq_transform(w_scaled, scales), w_mat)
        if use_fwht:
            w_rot = fwht_matrix(w_scaled)
            w_rot_q = _quant_dequant_matrix(w_rot, bits=bits, group_size=group_size)
            w_scaled_q = fwht_matrix(w_rot_q)
        else:
            w_scaled_q = _quant_dequant_matrix(w_scaled, bits=bits, group_size=group_size)
        w_hat = invert_awq_transform(w_scaled_q, scales)
        mse = _output_reconstruction_mse(w_mat, w_hat, x_mat)
        sweep.append(
            {
                "alpha": float(alpha),
                "mse": _json_finite(mse),
                "rmse": _json_finite(math.sqrt(mse)),
            }
        )
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_inv_err = inv_err
    return best_mse, best_alpha, best_inv_err, sweep


def evaluate_rotation_awq(
    weights: Sequence[Sequence[Any]],
    activations: Sequence[Sequence[Any]],
    bits: int = 4,
    group_size: int = 32,
    alphas: Sequence[float] = AWQ_ALPHAS,
    clip_min: float = DEFAULT_CLIP_MIN,
    clip_max: float = DEFAULT_CLIP_MAX,
    max_mse_ratio: float = DEFAULT_MAX_MSE_RATIO,
) -> dict[str, Any]:
    """
    Evaluate baseline vs FWHT H64 vs AWQ vs combined AWQ+FWHT block quantization.

    weights: 2D matrix (out_features, in_features), in_features % 64 == 0.
    activations: 2D matrix (n_samples, in_features).
    Returns a structured receipt conforming to schema sandrune.rotation_quant_qt03.v1
    with a fail-closed mse_ratio <= max_mse_ratio gate.
    """
    b = _validate_int_choice(bits, SUPPORTED_BITS, "bits")
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    max_ratio = _as_finite_float(max_mse_ratio, "max_mse_ratio")
    if max_ratio <= 0.0:
        raise ValueError(f"max_mse_ratio must be > 0.0, got {max_ratio}")

    alpha_list = [_as_finite_float(a, f"alphas[{i}]") for i, a in enumerate(alphas)]
    if not alpha_list:
        raise ValueError("alphas must be non-empty")

    w_mat = _validate_matrix(weights, "weights")
    x_mat = _validate_matrix(activations, "activations")
    out_features = len(w_mat)
    in_features = len(w_mat[0])
    n_samples = len(x_mat)

    if len(x_mat[0]) != in_features:
        raise ValueError(
            f"activations width ({len(x_mat[0])}) must match weights width ({in_features})"
        )
    if in_features % FWHT_BLOCK_SIZE != 0:
        raise ValueError(
            f"in_features ({in_features}) must be a multiple of {FWHT_BLOCK_SIZE}"
        )
    if in_features % g != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of group_size ({g})")

    # FWHT orthogonality / involution diagnostics on the input weights.
    w_rot = fwht_matrix(w_mat)
    w_roundtrip = fwht_matrix(w_rot)
    fwht_inv_err = _max_abs_matrix_diff(w_roundtrip, w_mat)
    fwht_norm_err = 0.0
    for r in range(out_features):
        n_orig = l2_norm(w_mat[r])
        n_rot = l2_norm(w_rot[r])
        if n_orig > 0.0:
            rel = abs(n_rot - n_orig) / n_orig
            if rel > fwht_norm_err:
                fwht_norm_err = rel

    base_cf_mean, base_cf_max = _block64_crest_stats(w_mat)
    rot_cf_mean, rot_cf_max = _block64_crest_stats(w_rot)
    cf_red_mean = (base_cf_mean / rot_cf_mean) if rot_cf_mean > 0.0 else 1.0
    cf_red_max = (base_cf_max / rot_cf_max) if rot_cf_max > 0.0 else 1.0

    # Baseline: plain block-wise symmetric quantization.
    w_base_q = _quant_dequant_matrix(w_mat, bits=b, group_size=g)
    base_mse = _output_reconstruction_mse(w_mat, w_base_q, x_mat)

    # FWHT H64 only: quantize W * H, invert back to original basis via H.
    w_rot_q = _quant_dequant_matrix(w_rot, bits=b, group_size=g)
    w_fwht_hat = fwht_matrix(w_rot_q)
    fwht_mse = _output_reconstruction_mse(w_mat, w_fwht_hat, x_mat)

    # AWQ only: grid-search alpha on activation-weighted MSE.
    act_rms = compute_channel_rms(x_mat)
    awq_mse, awq_alpha, awq_inv_err, awq_sweep = _search_awq_mode(
        w_mat=w_mat,
        x_mat=x_mat,
        act_rms=act_rms,
        bits=b,
        group_size=g,
        use_fwht=False,
        alphas=alpha_list,
        clip_min=clip_min,
        clip_max=clip_max,
    )

    # Combined AWQ + FWHT H64: grid-search alpha on rotated activation-weighted MSE.
    comb_mse, comb_alpha, comb_inv_err, comb_sweep = _search_awq_mode(
        w_mat=w_mat,
        x_mat=x_mat,
        act_rms=act_rms,
        bits=b,
        group_size=g,
        use_fwht=True,
        alphas=alpha_list,
        clip_min=clip_min,
        clip_max=clip_max,
    )

    fwht_ratio = _mse_ratio(fwht_mse, base_mse)
    awq_ratio = _mse_ratio(awq_mse, base_mse)
    comb_ratio = _mse_ratio(comb_mse, base_mse)

    candidates = [
        ("fwht", fwht_mse, fwht_ratio),
        ("awq", awq_mse, awq_ratio),
        ("awq_fwht", comb_mse, comb_ratio),
    ]
    best_mode, _best_mse, best_ratio = min(candidates, key=lambda item: item[1])

    fwht_passed = _gate_passes(fwht_ratio, max_ratio)
    awq_passed = _gate_passes(awq_ratio, max_ratio)
    comb_passed = _gate_passes(comb_ratio, max_ratio)
    gate_passed = _gate_passes(best_ratio, max_ratio)

    return {
        "schema": SCHEMA_VERSION,
        "config": {
            "bits": b,
            "group_size": g,
            "block_size": FWHT_BLOCK_SIZE,
            "out_features": out_features,
            "in_features": in_features,
            "n_samples": n_samples,
            "alphas": alpha_list,
            "clip_min": float(clip_min),
            "clip_max": float(clip_max),
            "max_mse_ratio": max_ratio,
        },
        "weight_stats": {
            "baseline_crest_factor_mean": base_cf_mean,
            "baseline_crest_factor_max": base_cf_max,
            "fwht_crest_factor_mean": rot_cf_mean,
            "fwht_crest_factor_max": rot_cf_max,
            "crest_factor_reduction_mean": cf_red_mean,
            "crest_factor_reduction_max": cf_red_max,
        },
        "modes": {
            "baseline": {
                "mse": _json_finite(base_mse),
                "rmse": _json_finite(math.sqrt(base_mse)),
                "mse_ratio": 1.0,
                "improved": False,
                "passed": True,
            },
            "fwht": {
                "mse": _json_finite(fwht_mse),
                "rmse": _json_finite(math.sqrt(fwht_mse)),
                "mse_ratio": _json_finite(fwht_ratio),
                "improved": fwht_mse < base_mse,
                "passed": fwht_passed,
            },
            "awq": {
                "mse": _json_finite(awq_mse),
                "rmse": _json_finite(math.sqrt(awq_mse)),
                "mse_ratio": _json_finite(awq_ratio),
                "best_alpha": awq_alpha,
                "alpha_sweep": awq_sweep,
                "inverse_max_err": _json_finite(awq_inv_err),
                "improved": awq_mse < base_mse,
                "passed": awq_passed,
            },
            "awq_fwht": {
                "mse": _json_finite(comb_mse),
                "rmse": _json_finite(math.sqrt(comb_mse)),
                "mse_ratio": _json_finite(comb_ratio),
                "best_alpha": comb_alpha,
                "alpha_sweep": comb_sweep,
                "inverse_max_err": _json_finite(comb_inv_err),
                "improved": comb_mse < base_mse,
                "passed": comb_passed,
            },
        },
        "fwht_diagnostics": {
            "involution_max_err": _json_finite(fwht_inv_err),
            "norm_max_rel_err": _json_finite(fwht_norm_err),
        },
        "gate": {
            "metric": "activation_weighted_output_mse_ratio",
            "max_mse_ratio": max_ratio,
            "selected_mode": best_mode,
            "mse_ratio": _json_finite(best_ratio),
            "passed": gate_passed,
            "modes_passed": {
                "fwht": fwht_passed,
                "awq": awq_passed,
                "awq_fwht": comb_passed,
            },
        },
    }


def make_demo_fixture(
    out_features: int = 16,
    in_features: int = 128,
    n_samples: int = 24,
    seed: int = 20261220,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build a deterministic heavy-tailed outlier demo fixture."""
    rng = random.Random(seed)
    outlier_channels = {3, 19, 67, 99}
    weights: list[list[float]] = []
    for r in range(out_features):
        row = [rng.gauss(0.0, 0.12) for _ in range(in_features)]
        for blk_start in range(0, in_features, FWHT_BLOCK_SIZE):
            idx = blk_start + ((r * 7 + 5) % FWHT_BLOCK_SIZE)
            row[idx] += rng.choice((-1.0, 1.0)) * rng.uniform(1.8, 2.8)
        weights.append(row)

    activations: list[list[float]] = []
    for _ in range(n_samples):
        sample = []
        for j in range(in_features):
            std = 8.0 if j in outlier_channels else 0.5
            sample.append(rng.gauss(0.0, std))
        activations.append(sample)
    return weights, activations


def _format_summary(receipt: dict[str, Any]) -> str:
    cfg = receipt["config"]
    stats = receipt["weight_stats"]
    gate = receipt["gate"]
    lines = [
        f"QT-03 Rotation + AWQ Quantization ({receipt['schema']})",
        (
            f"Config: bits={cfg['bits']} group_size={cfg['group_size']} "
            f"shape={cfg['out_features']}x{cfg['in_features']} samples={cfg['n_samples']}"
        ),
        (
            f"Crest factor (block-64 mean): {stats['baseline_crest_factor_mean']:.3f} -> "
            f"{stats['fwht_crest_factor_mean']:.3f} "
            f"({stats['crest_factor_reduction_mean']:.2f}x reduction)"
        ),
    ]
    for mode in ("baseline", "fwht", "awq", "awq_fwht"):
        m = receipt["modes"][mode]
        mse_str = "inf" if m["mse"] is None else f"{m['mse']:.6e}"
        ratio = "inf" if m["mse_ratio"] is None else f"{m['mse_ratio']:.4f}"
        extra = f" alpha={m['best_alpha']:.2f}" if "best_alpha" in m else ""
        status = "PASS" if m["passed"] else "FAIL"
        lines.append(f"  {mode:9s} mse={mse_str} ratio={ratio} [{status}]{extra}")
    sel = gate["selected_mode"]
    g_ratio = "inf" if gate["mse_ratio"] is None else f"{gate['mse_ratio']:.4f}"
    lines.append(
        f"Gate: {'PASS' if gate['passed'] else 'FAIL'} "
        f"(selected={sel}, mse_ratio={g_ratio} <= {gate['max_mse_ratio']:.2f})"
    )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QT-03 AWQ per-channel scaling and FWHT H64 rotation quantization."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run evaluation on the deterministic heavy-tailed outlier fixture.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=SUPPORTED_BITS,
        help="Symmetric quantization bit-width (default: 4).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=32,
        choices=SUPPORTED_GROUP_SIZES,
        help="Quantization block group size (default: 32).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON receipt to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.demo:
        print("Error: specify --demo to run the QT-03 evaluation fixture.", file=sys.stderr)
        return 2
    weights, activations = make_demo_fixture()
    try:
        receipt = evaluate_rotation_awq(
            weights,
            activations,
            bits=args.bits,
            group_size=args.group_size,
        )
        if args.json:
            output = json.dumps(receipt, indent=2, allow_nan=False)
        else:
            output = _format_summary(receipt)
    except (ValueError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0 if receipt["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
