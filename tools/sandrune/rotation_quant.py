#!/usr/bin/env python3
"""QT-03: AWQ per-channel scaling and orthonormal FWHT H64 rotation quantization."""

from __future__ import annotations

import argparse
import math
import random
import sys
from typing import Any, Sequence

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA_VERSION = "sandrune.rotation_quant_qt03.v1"
FWHT_BLOCK_SIZE = 64
FWHT_BLOCK_SCALE = 1.0 / math.sqrt(float(FWHT_BLOCK_SIZE))
AWQ_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
SUPPORTED_BITS: tuple[int, ...] = (2, 3, 4)
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64)
DEFAULT_CLIP_MIN, DEFAULT_CLIP_MAX, DEFAULT_MAX_MSE_RATIO = 1e-3, 1e3, 1.0


def _as_finite_float(value: Any, name: str = "value") -> float:
    try:
        return _pb.require_finite_float(value, name)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc


def _json_finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _validate_int_choice(value: Any, allowed: tuple[int, ...], name: str) -> int:
    if isinstance(value, bool) or type(value).__name__ == "bool_" or not isinstance(value, int) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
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
            raise ValueError(f"{name} must be rectangular: row {r} has length {len(vals)}, expected {width}")
        out.append(vals)
    if not out:
        raise ValueError(f"{name} must have at least one row")
    return out


def _validate_signs(signs: Sequence[Any], expected_len: int) -> list[float]:
    vals = _validate_vector(signs, "signs")
    if len(vals) != expected_len:
        raise ValueError(f"signs length ({len(vals)}) must match vector length ({expected_len})")
    for i, s in enumerate(vals):
        if s not in (1.0, -1.0):
            raise ValueError(f"signs[{i}] must be +1.0 or -1.0, got {s!r}")
    return vals


def _fwht64_inplace(buf: list[float], start: int) -> None:
    end, h = start + FWHT_BLOCK_SIZE, 1
    while h < FWHT_BLOCK_SIZE:
        step = h << 1
        for i in range(start, end, step):
            mid = i + h
            for j in range(h):
                a, b = buf[i + j], buf[mid + j]
                buf[i + j], buf[mid + j] = a + b, a - b
        h = step
    for i in range(start, end):
        buf[i] *= FWHT_BLOCK_SCALE


def fwht_block64(vec: Sequence[Any], signs: Sequence[Any] | None = None) -> list[float]:
    out = _validate_vector(vec, "vec")
    n = len(out)
    if n % FWHT_BLOCK_SIZE != 0:
        raise ValueError(f"vec length ({n}) must be a positive multiple of {FWHT_BLOCK_SIZE}")
    if signs is not None:
        svals = _validate_signs(signs, n)
        out = [out[i] * svals[i] for i in range(n)]
    for start in range(0, n, FWHT_BLOCK_SIZE):
        _fwht64_inplace(out, start)
    return out


def fwht_matrix(rows: Sequence[Sequence[Any]], signs: Sequence[Any] | None = None) -> list[list[float]]:
    mat = _validate_matrix(rows, "rows")
    width = len(mat[0])
    if width % FWHT_BLOCK_SIZE != 0:
        raise ValueError(f"matrix column count ({width}) must be a positive multiple of {FWHT_BLOCK_SIZE}")
    svals = _validate_signs(signs, width) if signs is not None else None
    result: list[list[float]] = []
    for row in mat:
        buf = [row[i] * svals[i] for i in range(width)] if svals is not None else row[:]
        for start in range(0, width, FWHT_BLOCK_SIZE):
            _fwht64_inplace(buf, start)
        result.append(buf)
    return result


def build_hadamard_h64() -> list[list[float]]:
    return [fwht_block64([1.0 if j == i else 0.0 for j in range(FWHT_BLOCK_SIZE)]) for i in range(FWHT_BLOCK_SIZE)]


def l2_norm(vec: Sequence[Any]) -> float:
    return math.sqrt(sum(v * v for v in _validate_vector(vec, "vec")))


def crest_factor(vec: Sequence[Any]) -> float:
    vals = _validate_vector(vec, "vec")
    peak = max(abs(v) for v in vals)
    return 0.0 if peak == 0.0 else peak / math.sqrt(sum(v * v for v in vals) / len(vals))


def _block64_crest_stats(mat: list[list[float]]) -> tuple[float, float]:
    factors = []
    for row in mat:
        for start in range(0, len(row), FWHT_BLOCK_SIZE):
            blk = row[start : start + FWHT_BLOCK_SIZE]
            peak = max(abs(v) for v in blk)
            if peak != 0.0:
                factors.append(peak / math.sqrt(sum(v * v for v in blk) / FWHT_BLOCK_SIZE))
    return (sum(factors) / len(factors), max(factors)) if factors else (0.0, 0.0)


def compute_channel_rms(activations: Sequence[Sequence[Any]]) -> list[float]:
    act = _validate_matrix(activations, "activations")
    n_samples, in_features = len(act), len(act[0])
    rms: list[float] = []
    for j in range(in_features):
        sq_sum = sum(act[i][j] * act[i][j] for i in range(n_samples))
        if not math.isfinite(sq_sum) or not math.isfinite(val := math.sqrt(sq_sum / n_samples)):
            raise ValueError(f"activations channel {j} RMS overflowed; rescale inputs before computing channel RMS")
        rms.append(val)
    return rms


def compute_awq_scales(act_rms: Sequence[Any], alpha: float = 0.5, clip_min: float = DEFAULT_CLIP_MIN, clip_max: float = DEFAULT_CLIP_MAX) -> list[float]:
    rms_vals = _validate_vector(act_rms, "act_rms")
    alpha_f = _as_finite_float(alpha, "alpha")
    cmin, cmax = _as_finite_float(clip_min, "clip_min"), _as_finite_float(clip_max, "clip_max")
    if alpha_f < 0.0 or cmin <= 0.0 or cmax < cmin:
        raise ValueError("invalid AWQ scale parameters: require alpha>=0, 0<clip_min<=clip_max")
    scales: list[float] = []
    for j, r in enumerate(rms_vals):
        if r < 0.0:
            raise ValueError(f"act_rms[{j}] must be >= 0.0, got {r}")
        try:
            raw = 1.0 if alpha_f == 0.0 else math.pow(r, alpha_f)
        except OverflowError:
            raw = cmax
        scales.append(cmax if not math.isfinite(raw) else min(cmax, max(cmin, raw)))
    return scales


def _validate_scales(scales: Sequence[Any], expected_len: int) -> list[float]:
    svals = _validate_vector(scales, "scales")
    if len(svals) != expected_len:
        raise ValueError(f"scales length ({len(svals)}) must match weight column count ({expected_len})")
    for j, s in enumerate(svals):
        if s <= 0.0:
            raise ValueError(f"scales[{j}] must be > 0.0, got {s}")
    return svals


def apply_awq_transform(weights: Sequence[Sequence[Any]], scales: Sequence[Any]) -> list[list[float]]:
    mat = _validate_matrix(weights, "weights")
    sv = _validate_scales(scales, len(mat[0]))
    return [[row[j] * sv[j] for j in range(len(sv))] for row in mat]


def invert_awq_transform(weights: Sequence[Sequence[Any]], scales: Sequence[Any]) -> list[list[float]]:
    mat = _validate_matrix(weights, "weights")
    sv = _validate_scales(scales, len(mat[0]))
    return [[row[j] / sv[j] for j in range(len(sv))] for row in mat]


def _round_half_away(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def quantize_symmetric_blockwise(values: Sequence[Any], bits: int = 4, group_size: int = 32) -> tuple[list[int], list[float]]:
    b = _validate_int_choice(bits, SUPPORTED_BITS, "bits")
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    vals = _validate_vector(values, "values")
    if len(vals) % g != 0:
        raise ValueError(f"values length ({len(vals)}) must be a multiple of group_size ({g})")
    q_max = (1 << (b - 1)) - 1
    codes, scales = [0] * len(vals), []
    for start in range(0, len(vals), g):
        end = start + g
        absmax = max(abs(vals[i]) for i in range(start, end))
        if absmax == 0.0:
            scales.append(0.0)
            continue
        scales.append(absmax / float(q_max))
        for i in range(start, end):
            # Divide before scaling by q_max so subnormal absmax never overflows to inf.
            codes[i] = max(-q_max, min(q_max, _round_half_away((vals[i] / absmax) * float(q_max))))
    return codes, scales


def dequantize_symmetric_blockwise(codes: Sequence[Any], scales: Sequence[Any], group_size: int = 32) -> list[float]:
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    if isinstance(codes, (str, bytes, dict)):
        raise ValueError("codes must be a 1D sequence of integers")
    q_list = []
    for i, c in enumerate(codes):
        if isinstance(c, bool) or type(c).__name__ == "bool_" or not isinstance(c, int):
            raise ValueError(f"codes[{i}] must be an integer, got {c!r}")
        q_list.append(c)
    if not q_list or len(q_list) % g != 0:
        raise ValueError(f"codes length ({len(q_list)}) must be a positive multiple of {g}")
    s_list = _validate_vector(scales, "scales")
    if len(s_list) != len(q_list) // g:
        raise ValueError(f"scales length ({len(s_list)}) must equal codes/group_size ({len(q_list) // g})")
    out = [0.0] * len(q_list)
    for grp, scale in enumerate(s_list):
        if scale < 0.0:
            raise ValueError(f"scales[{grp}] must be >= 0.0, got {scale}")
        start = grp * g
        for off in range(g):
            out[start + off] = q_list[start + off] * scale
    return out


def quant_dequant_blockwise(values: Sequence[Any], bits: int = 4, group_size: int = 32) -> list[float]:
    codes, scales = quantize_symmetric_blockwise(values, bits=bits, group_size=group_size)
    return dequantize_symmetric_blockwise(codes, scales, group_size=group_size)


def _quant_dequant_matrix(mat: list[list[float]], bits: int, group_size: int) -> list[list[float]]:
    return [quant_dequant_blockwise(row, bits=bits, group_size=group_size) for row in mat]


def _output_reconstruction_mse(w_ref: list[list[float]], w_hat: list[list[float]], activations: list[list[float]]) -> float:
    out_f, in_f, n_s = len(w_ref), len(w_ref[0]), len(activations)
    sq_err = 0.0
    for wr, wh in zip(w_ref, w_hat):
        diff = [wr[j] - wh[j] for j in range(in_f)]
        for xi in activations:
            acc = sum(diff[j] * xi[j] for j in range(in_f))
            sq_err += acc * acc
    return sq_err / float(out_f * n_s)


def _mse_ratio(cand: float, base: float) -> float:
    return (1.0 if cand == 0.0 else math.inf) if base == 0.0 else (cand / base)


def _max_abs_matrix_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max((abs(va - vb) for ra, rb in zip(a, b) for va, vb in zip(ra, rb)), default=0.0)


def _search_awq_mode(
    w_mat: list[list[float]], x_mat: list[list[float]], act_rms: list[float],
    bits: int, group_size: int, use_fwht: bool, alphas: Sequence[float], clip_min: float, clip_max: float,
) -> tuple[float, float, float, list[dict[str, float | None]]]:
    best_mse, best_alpha, best_inv_err, sweep = math.inf, alphas[0], 0.0, []
    for alpha in alphas:
        scales = compute_awq_scales(act_rms, alpha=alpha, clip_min=clip_min, clip_max=clip_max)
        w_scaled = apply_awq_transform(w_mat, scales)
        inv_err = _max_abs_matrix_diff(invert_awq_transform(w_scaled, scales), w_mat)
        w_sq = fwht_matrix(_quant_dequant_matrix(fwht_matrix(w_scaled), bits, group_size)) if use_fwht else _quant_dequant_matrix(w_scaled, bits, group_size)
        mse = _output_reconstruction_mse(w_mat, invert_awq_transform(w_sq, scales), x_mat)
        sweep.append({"alpha": float(alpha), "mse": _json_finite(mse), "rmse": _json_finite(math.sqrt(mse))})
        if mse < best_mse:
            best_mse, best_alpha, best_inv_err = mse, float(alpha), inv_err
    return best_mse, best_alpha, best_inv_err, sweep


def evaluate_rotation_awq(
    weights: Sequence[Sequence[Any]], activations: Sequence[Sequence[Any]],
    bits: int = 4, group_size: int = 32, alphas: Sequence[float] = AWQ_ALPHAS,
    clip_min: float = DEFAULT_CLIP_MIN, clip_max: float = DEFAULT_CLIP_MAX,
    max_mse_ratio: float = DEFAULT_MAX_MSE_RATIO,
) -> dict[str, Any]:
    """Evaluate baseline vs FWHT H64 vs AWQ vs combined AWQ+FWHT block quantization."""
    b = _validate_int_choice(bits, SUPPORTED_BITS, "bits")
    g = _validate_int_choice(group_size, SUPPORTED_GROUP_SIZES, "group_size")
    max_ratio = _as_finite_float(max_mse_ratio, "max_mse_ratio")
    if max_ratio <= 0.0:
        raise ValueError(f"max_mse_ratio must be > 0.0, got {max_ratio}")
    alpha_list = [_as_finite_float(a, f"alphas[{i}]") for i, a in enumerate(alphas)]
    if not alpha_list:
        raise ValueError("alphas must be non-empty")
    w_mat, x_mat = _validate_matrix(weights, "weights"), _validate_matrix(activations, "activations")
    out_f, in_f, n_s = len(w_mat), len(w_mat[0]), len(x_mat)
    if len(x_mat[0]) != in_f or in_f % FWHT_BLOCK_SIZE != 0 or in_f % g != 0:
        raise ValueError("incompatible matrix shapes for FWHT block-64 / group_size")

    w_rot = fwht_matrix(w_mat)
    fwht_inv_err = _max_abs_matrix_diff(fwht_matrix(w_rot), w_mat)
    fwht_norm_err = max((abs(l2_norm(wr) - no) / no for wm, wr in zip(w_mat, w_rot) if (no := l2_norm(wm)) > 0.0), default=0.0)
    b_mean, b_max = _block64_crest_stats(w_mat)
    r_mean, r_max = _block64_crest_stats(w_rot)
    base_mse = _output_reconstruction_mse(w_mat, _quant_dequant_matrix(w_mat, b, g), x_mat)
    fwht_mse = _output_reconstruction_mse(w_mat, fwht_matrix(_quant_dequant_matrix(w_rot, b, g)), x_mat)
    act_rms = compute_channel_rms(x_mat)
    awq_mse, awq_a, awq_ie, awq_sw = _search_awq_mode(w_mat, x_mat, act_rms, b, g, False, alpha_list, clip_min, clip_max)
    cmb_mse, cmb_a, cmb_ie, cmb_sw = _search_awq_mode(w_mat, x_mat, act_rms, b, g, True, alpha_list, clip_min, clip_max)

    fwht_r, awq_r, cmb_r = _mse_ratio(fwht_mse, base_mse), _mse_ratio(awq_mse, base_mse), _mse_ratio(cmb_mse, base_mse)
    best_mode, _, best_ratio = min((("fwht", fwht_mse, fwht_r), ("awq", awq_mse, awq_r), ("awq_fwht", cmb_mse, cmb_r)), key=lambda it: it[1])
    passes = lambda r: math.isfinite(r) and r <= max_ratio
    fp, ap, cp = passes(fwht_r), passes(awq_r), passes(cmb_r)
    return {
        "schema": SCHEMA_VERSION,
        "config": {"bits": b, "group_size": g, "block_size": FWHT_BLOCK_SIZE, "out_features": out_f, "in_features": in_f, "n_samples": n_s, "alphas": alpha_list, "clip_min": float(clip_min), "clip_max": float(clip_max), "max_mse_ratio": max_ratio},
        "weight_stats": {"baseline_crest_factor_mean": b_mean, "baseline_crest_factor_max": b_max, "fwht_crest_factor_mean": r_mean, "fwht_crest_factor_max": r_max, "crest_factor_reduction_mean": (b_mean / r_mean) if r_mean > 0.0 else 1.0, "crest_factor_reduction_max": (b_max / r_max) if r_max > 0.0 else 1.0},
        "modes": {
            "baseline": {"mse": _json_finite(base_mse), "rmse": _json_finite(math.sqrt(base_mse)), "mse_ratio": 1.0, "improved": False, "passed": True},
            "fwht": {"mse": _json_finite(fwht_mse), "rmse": _json_finite(math.sqrt(fwht_mse)), "mse_ratio": _json_finite(fwht_r), "improved": fwht_mse < base_mse, "passed": fp},
            "awq": {"mse": _json_finite(awq_mse), "rmse": _json_finite(math.sqrt(awq_mse)), "mse_ratio": _json_finite(awq_r), "best_alpha": awq_a, "alpha_sweep": awq_sw, "inverse_max_err": _json_finite(awq_ie), "improved": awq_mse < base_mse, "passed": ap},
            "awq_fwht": {"mse": _json_finite(cmb_mse), "rmse": _json_finite(math.sqrt(cmb_mse)), "mse_ratio": _json_finite(cmb_r), "best_alpha": cmb_a, "alpha_sweep": cmb_sw, "inverse_max_err": _json_finite(cmb_ie), "improved": cmb_mse < base_mse, "passed": cp},
        },
        "fwht_diagnostics": {"involution_max_err": _json_finite(fwht_inv_err), "norm_max_rel_err": _json_finite(fwht_norm_err)},
        "gate": {"metric": "activation_weighted_output_mse_ratio", "max_mse_ratio": max_ratio, "selected_mode": best_mode, "mse_ratio": _json_finite(best_ratio), "passed": passes(best_ratio), "modes_passed": {"fwht": fp, "awq": ap, "awq_fwht": cp}},
    }


def make_demo_fixture(out_features: int = 16, in_features: int = 128, n_samples: int = 24, seed: int = 20261220) -> tuple[list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    outliers = {3, 19, 67, 99}
    weights = []
    for r in range(out_features):
        row = [rng.gauss(0.0, 0.12) for _ in range(in_features)]
        for bs in range(0, in_features, FWHT_BLOCK_SIZE):
            row[bs + ((r * 7 + 5) % FWHT_BLOCK_SIZE)] += rng.choice((-1.0, 1.0)) * rng.uniform(1.8, 2.8)
        weights.append(row)
    activations = [[rng.gauss(0.0, 8.0 if j in outliers else 0.5) for j in range(in_features)] for _ in range(n_samples)]
    return weights, activations


def _format_summary(receipt: dict[str, Any]) -> str:
    cfg, stats, gate = receipt["config"], receipt["weight_stats"], receipt["gate"]
    lines = [
        f"QT-03 Rotation + AWQ Quantization ({receipt['schema']})",
        f"Config: bits={cfg['bits']} group_size={cfg['group_size']} shape={cfg['out_features']}x{cfg['in_features']} samples={cfg['n_samples']}",
        f"Crest factor (block-64 mean): {stats['baseline_crest_factor_mean']:.3f} -> {stats['fwht_crest_factor_mean']:.3f} ({stats['crest_factor_reduction_mean']:.2f}x reduction)",
    ]
    for mode in ("baseline", "fwht", "awq", "awq_fwht"):
        m = receipt["modes"][mode]
        mse_s = "inf" if m["mse"] is None else f"{m['mse']:.6e}"
        rat_s = "inf" if m["mse_ratio"] is None else f"{m['mse_ratio']:.4f}"
        extra = f" alpha={m['best_alpha']:.2f}" if "best_alpha" in m else ""
        lines.append(f"  {mode:9s} mse={mse_s} ratio={rat_s} [{'PASS' if m['passed'] else 'FAIL'}]{extra}")
    gr = "inf" if gate["mse_ratio"] is None else f"{gate['mse_ratio']:.4f}"
    lines.append(f"Gate: {'PASS' if gate['passed'] else 'FAIL'} (selected={gate['selected_mode']}, mse_ratio={gr} <= {gate['max_mse_ratio']:.2f})")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QT-03 AWQ per-channel scaling and FWHT H64 rotation quantization.")
    p.add_argument("--demo", action="store_true", help="Run evaluation on the deterministic heavy-tailed outlier fixture.")
    p.add_argument("--bits", type=int, default=4, choices=SUPPORTED_BITS)
    p.add_argument("--group-size", type=int, default=32, choices=SUPPORTED_GROUP_SIZES)
    p.add_argument("--json", action="store_true")
    return p


def _dispatch(args: argparse.Namespace) -> Any:
    if not args.demo:
        print("Error: specify --demo to run the QT-03 evaluation fixture.", file=sys.stderr)
        return 2
    w, x = make_demo_fixture()
    receipt = evaluate_rotation_awq(w, x, bits=args.bits, group_size=args.group_size)
    return receipt if args.json else _format_summary(receipt)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _pb.run_planner_cli(_build_parser, _dispatch, argv=argv)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
