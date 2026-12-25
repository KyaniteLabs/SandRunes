"""Deterministic discrepancy-minimization quantization heuristic (inspired by #097 / DiscQuant)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from ._common import (
    dot_product,
    fwht_normalized,
    l2_norm,
    validate_finite_vector,
    validate_int,
    validate_nonempty_sequence,
    validate_positive_int,
)
from .dependent_rounding import _clamp_int, _rel_gain, _snap_unit, _validate_bits, compute_affine_grid, round_rtn

DEFAULT_DIM = 32
DEFAULT_NUM_DIRS = 16
DEFAULT_BITS = (2, 3)
DEFAULT_SEED = 97001
PROJ_REDUCTION_BAR = 0.25
L2_OVERHEAD_CAP = 1.50


@dataclass(frozen=True)
class DiscrepancyResult:
    method: str
    bits: int
    scale: float
    zero_point: float
    codes: list[int]
    dequantized: list[float]
    worst_proj_err: float
    l2_err: float


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    n = len(b_vec)
    if n == 0:
        return []
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= 1e-15:
            raise ValueError(f"singular matrix in _solve_linear_system at col {col}")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for row in range(n):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _normalize_directions(directions: Sequence[Sequence[float]], dim: int) -> list[list[float]]:
    normed: list[list[float]] = []
    for idx, v in enumerate(validate_nonempty_sequence(directions, "directions")):
        vec = validate_finite_vector(v, f"directions[{idx}]", min_len=dim)
        if len(vec) != dim:
            raise ValueError(f"directions[{idx}] length {len(vec)} != weight dim {dim}")
        nrm = l2_norm(vec, f"directions[{idx}]")
        if nrm <= 1e-15:
            raise ValueError(f"directions[{idx}] must have non-zero norm")
        normed.append([x / nrm for x in vec])
    return normed


def evaluate_quant_errors(
    source: Sequence[float],
    dequantized: Sequence[float],
    unit_directions: Sequence[Sequence[float]],
) -> tuple[float, float]:
    ws = validate_finite_vector(source, "source", min_len=1)
    qs = validate_finite_vector(dequantized, "dequantized", min_len=1)
    if len(ws) != len(qs):
        raise ValueError(f"evaluate_quant_errors: source length {len(ws)} != dequantized length {len(qs)}")
    dirs: list[list[float]] = []
    for idx, v_hat in enumerate(validate_nonempty_sequence(unit_directions, "unit_directions")):
        vh = validate_finite_vector(v_hat, f"unit_directions[{idx}]", min_len=1)
        if len(vh) != len(ws):
            raise ValueError(f"evaluate_quant_errors: unit_directions[{idx}] length {len(vh)} != source length {len(ws)}")
        dirs.append(vh)
    diff = [q - w for q, w in zip(qs, ws)]
    return max(abs(dot_product(vh, diff)) for vh in dirs), l2_norm(diff, "quant_diff")


def _finish_result(
    method: str, bits: int, scale: float, zp: float, codes: list[int], ws: list[float], unit_dirs: list[list[float]]
) -> DiscrepancyResult:
    deq = [zp + float(c) * scale for c in codes]
    wp, l2e = evaluate_quant_errors(ws, deq, unit_dirs)
    return DiscrepancyResult(method, bits, scale, zp, codes, deq, wp, l2e)


def quantize_greedy_sequential(
    weights: Sequence[float],
    directions: Sequence[Sequence[float]],
    bits: int,
) -> DiscrepancyResult:
    ws = validate_finite_vector(weights, "weights", min_len=2)
    d = len(ws)
    unit_dirs = _normalize_directions(directions, d)
    scale, zp, qmax, u_coords = compute_affine_grid(ws, bits)
    if scale == 0.0:
        return _finish_result("GreedySequential", bits, scale, zp, [0] * d, ws, unit_dirs)
    m = len(unit_dirs)
    running = [0.0] * m
    codes: list[int] = []
    for j, u in enumerate(u_coords):
        if u >= float(qmax):
            codes.append(qmax)
            continue
        k = int(math.floor(u))
        f = u - float(k)
        if f <= 1e-12:
            codes.append(k)
            continue
        d0, d1 = -f * scale, (1.0 - f) * scale
        w0 = max(abs(running[i] + d0 * unit_dirs[i][j]) for i in range(m))
        w1 = max(abs(running[i] + d1 * unit_dirs[i][j]) for i in range(m))
        bit, delta = (0, d0) if (w0 < w1 - 1e-15 or (abs(w0 - w1) <= 1e-15 and abs(d0) <= abs(d1))) else (1, d1)
        codes.append(k + bit)
        for i in range(m):
            running[i] += delta * unit_dirs[i][j]
    return _finish_result("GreedySequential", bits, scale, zp, codes, ws, unit_dirs)


def _gsw_direction(unit_dirs: list[list[float]], pivot: int, others: list[int], reg: float = 1e-8) -> list[float]:
    m, k = len(unit_dirs), len(others)
    b_p = [unit_dirs[i][pivot] for i in range(m)]
    if k == 0:
        return [1.0]
    if k > m:
        gram_m = [[0.0] * m for _ in range(m)]
        for r in range(m):
            for c in range(r, m):
                val = math.fsum(unit_dirs[r][j] * unit_dirs[c][j] for j in others) + (reg if r == c else 0.0)
                gram_m[r][c] = gram_m[c][r] = val
        y = _solve_linear_system(gram_m, [-v for v in b_p])
        return [1.0] + [math.fsum(unit_dirs[i][j] * y[i] for i in range(m)) for j in others]
    gram_k = [[0.0] * k for _ in range(k)]
    rhs_k = [-math.fsum(unit_dirs[i][jr] * b_p[i] for i in range(m)) for jr in others]
    for ri, jr in enumerate(others):
        for ci in range(ri, k):
            jc = others[ci]
            val = math.fsum(unit_dirs[i][jr] * unit_dirs[i][jc] for i in range(m)) + (reg if ri == ci else 0.0)
            gram_k[ri][ci] = gram_k[ci][ri] = val
    return [1.0] + _solve_linear_system(gram_k, rhs_k)


def quantize_gram_schmidt_walk(
    weights: Sequence[float],
    directions: Sequence[Sequence[float]],
    bits: int,
) -> DiscrepancyResult:
    ws = validate_finite_vector(weights, "weights", min_len=2)
    d = len(ws)
    unit_dirs = _normalize_directions(directions, d)
    scale, zp, qmax, u_coords = compute_affine_grid(ws, bits)
    if scale == 0.0:
        return _finish_result("GramSchmidtWalk", bits, scale, zp, [0] * d, ws, unit_dirs)
    m, snap_tol = len(unit_dirs), 1e-10
    floors: list[int] = []
    f_init: list[float] = []
    for u in u_coords:
        if u >= float(qmax):
            floors.append(qmax)
            f_init.append(0.0)
        else:
            k = int(math.floor(u))
            f = u - float(k)
            if f <= snap_tol:
                f = 0.0
            elif f >= 1.0 - snap_tol:
                k += 1
                f = 0.0
            floors.append(k)
            f_init.append(f)
    x = list(f_init)
    alive = [j for j in range(d) if snap_tol < x[j] < 1.0 - snap_tol]
    while alive:
        pivot = max(alive, key=lambda idx: (x[idx] * (1.0 - x[idx]), -idx))
        others = [j for j in alive if j != pivot]
        delta_sub = _gsw_direction(unit_dirs, pivot, others)
        sub_indices = [pivot] + others
        eta_plus = eta_minus = math.inf
        for idx, step in zip(sub_indices, delta_sub):
            if step > 1e-12:
                eta_plus = min(eta_plus, (1.0 - x[idx]) / step)
                eta_minus = min(eta_minus, x[idx] / step)
            elif step < -1e-12:
                eta_plus = min(eta_plus, -x[idx] / step)
                eta_minus = min(eta_minus, (1.0 - x[idx]) / (-step))
        eta_plus = eta_plus if math.isfinite(eta_plus) else 0.0
        eta_minus = eta_minus if math.isfinite(eta_minus) else 0.0

        def _score(eta: float) -> tuple[float, float, list[float]]:
            cand = list(x)
            for idx, step in zip(sub_indices, delta_sub):
                cand[idx] = _snap_unit(cand[idx] + eta * step, snap_tol)
            err_u = [cand[j] - f_init[j] for j in range(d)]
            wp = max(abs(math.fsum(unit_dirs[i][j] * err_u[j] for j in range(d))) for i in range(m))
            return wp, math.sqrt(math.fsum(e * e for e in err_u)), cand

        wp_p, l2_p, cand_p = _score(eta_plus)
        wp_m, l2_m, cand_m = _score(-eta_minus)
        x = cand_p if (wp_p < wp_m - 1e-14 or (abs(wp_p - wp_m) <= 1e-14 and l2_p <= l2_m)) else cand_m
        next_alive = [j for j in alive if snap_tol < x[j] < 1.0 - snap_tol]
        if len(next_alive) == len(alive):
            x[pivot] = 1.0 if x[pivot] >= 0.5 else 0.0
            next_alive = [j for j in alive if snap_tol < x[j] < 1.0 - snap_tol]
        alive = next_alive
    codes = [_clamp_int(k + (1 if xv >= 0.5 else 0), 0, qmax) for k, xv in zip(floors, x)]
    return _finish_result("GramSchmidtWalk", bits, scale, zp, codes, ws, unit_dirs)


def _generate_correlated_block(dim: int, rng: random.Random, rho: float = 0.72) -> list[float]:
    state = rng.gauss(0.0, 1.0)
    innov_std = math.sqrt(max(1e-6, 1.0 - rho * rho))
    vec: list[float] = []
    for _ in range(dim):
        state = rho * state + innov_std * rng.gauss(0.0, 1.0)
        vec.append(state)
    return vec


def _generate_calibration_directions(dim: int, num_dirs: int, rng: random.Random) -> list[list[float]]:
    dirs: list[list[float]] = []
    for i in range(num_dirs):
        raw = [math.cos(math.pi * float(i + 1) * (float(j) + 0.5) / float(dim)) + 0.35 * rng.gauss(0.0, 1.0) for j in range(dim)]
        nrm = l2_norm(raw)
        dirs.append([x / nrm for x in raw])
    return dirs


def _evaluate_regime(
    regime_name: str,
    rotated: bool,
    bits: int,
    dim: int,
    num_dirs: int,
    n_blocks: int,
    seed: int,
) -> dict[str, Any]:
    names = ("RTN", "GreedySequential", "GramSchmidtWalk")
    wp_sums = {k: 0.0 for k in names}
    l2_sums = {k: 0.0 for k in names}
    max_wp = {k: 0.0 for k in names}
    for idx in range(n_blocks):
        rng_k = random.Random(seed + idx)
        w_raw = _generate_correlated_block(dim, rng_k)
        dirs_raw = _generate_calibration_directions(dim, num_dirs, rng_k)
        w = fwht_normalized(w_raw) if rotated else w_raw
        dirs = [fwht_normalized(v) for v in dirs_raw] if rotated else dirs_raw
        unit_dirs = _normalize_directions(dirs, dim)
        rtn_wp, rtn_l2 = evaluate_quant_errors(w, round_rtn(w, bits).dequantized, unit_dirs)
        gr = quantize_greedy_sequential(w, unit_dirs, bits)
        gsw = quantize_gram_schmidt_walk(w, unit_dirs, bits)
        for name, wp, l2e in (("RTN", rtn_wp, rtn_l2), ("GreedySequential", gr.worst_proj_err, gr.l2_err), ("GramSchmidtWalk", gsw.worst_proj_err, gsw.l2_err)):
            wp_sums[name] += wp
            l2_sums[name] += l2e
            if wp > max_wp[name]:
                max_wp[name] = wp

    mean_wp = {k: v / float(n_blocks) for k, v in wp_sums.items()}
    mean_l2 = {k: v / float(n_blocks) for k, v in l2_sums.items()}
    red_rtn = _rel_gain(mean_wp["RTN"], mean_wp["GramSchmidtWalk"])
    red_greedy = _rel_gain(mean_wp["GreedySequential"], mean_wp["GramSchmidtWalk"])
    l2_ratio = mean_l2["GramSchmidtWalk"] / mean_l2["RTN"] if mean_l2["RTN"] > 0.0 else 1.0
    l2_ok = l2_ratio <= L2_OVERHEAD_CAP
    verdict = "PASS" if (red_rtn >= PROJ_REDUCTION_BAR and red_greedy > 0.0 and l2_ok) else ("MIXED" if (red_rtn >= PROJ_REDUCTION_BAR and l2_ok) else "KILL")
    return {
        "regime": regime_name,
        "rotated_fwht": rotated,
        "bits": bits,
        "dim": dim,
        "num_calibration_dirs": num_dirs,
        "n_blocks": n_blocks,
        "paired_block_seed_base": seed,
        "paired_block_seed_count": n_blocks,
        "mean_worst_proj_err": {k: round(v, 8) for k, v in mean_wp.items()},
        "peak_worst_proj_err": {k: round(v, 8) for k, v in max_wp.items()},
        "mean_l2_err": {k: round(v, 8) for k, v in mean_l2.items()},
        "gsw_proj_reduction_vs_rtn_pct": round(red_rtn * 100.0, 3),
        "gsw_proj_reduction_vs_greedy_pct": round(red_greedy * 100.0, 3),
        "gsw_l2_ratio_vs_rtn": round(l2_ratio, 4),
        "verdict": verdict,
    }


def run_benchmark(
    dim: int = DEFAULT_DIM,
    num_dirs: int = DEFAULT_NUM_DIRS,
    bits_list: Sequence[int] = DEFAULT_BITS,
    n_blocks: int = 24,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    d = validate_positive_int(dim, "dim", minimum=4)
    if d & (d - 1) != 0:
        raise ValueError(f"dim must be a power of 2 for FWHT regime, got {d}")
    m = validate_positive_int(num_dirs, "num_dirs", minimum=1)
    nb = validate_positive_int(n_blocks, "n_blocks", minimum=4)
    seed_i = validate_int(seed, "seed")
    runs: list[dict[str, Any]] = []
    for b in validate_nonempty_sequence(bits_list, "bits_list"):
        bits_i = _validate_bits(b)
        paired_seed = seed_i + bits_i * 10000
        for rname, rot in (("correlated_block", False), ("fwht_rotated_block", True)):
            runs.append(_evaluate_regime(rname, rot, bits_i, d, m, nb, paired_seed))
    v_set = {r["verdict"] for r in runs}
    overall = "PASS" if v_set == {"PASS"} else ("KILL" if v_set == {"KILL"} else "MIXED")
    by_v = {v: [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == v] for v in ("PASS", "MIXED", "KILL")}
    rtn_reds = [r["gsw_proj_reduction_vs_rtn_pct"] for r in runs]
    greedy_reds = [r["gsw_proj_reduction_vs_greedy_pct"] for r in runs]
    l2_ratios = [r["gsw_l2_ratio_vs_rtn"] for r in runs]
    return {
        "prototype_id": "wave1_097_discrepancy_quant",
        "axis": "AXIS_1_SUB4BIT_QUANT_AND_DISCREPANCY",
        "pre_registered_bar": {
            "pass_bar": "GSW reduces mean worst-case directional projection error by >= 25.0% vs RTN, strictly beats GreedySequential, AND keeps mean L2 <= 1.50x RTN",
            "mixed_bar": "GSW beats RTN by >= 25.0% with L2 <= 1.50x RTN, without beating GreedySequential",
        },
        "runs": runs,
        "overall_verdict": overall,
        "summary": (
            f"Overall {overall} across {len(runs)} paired runs (dim={d}, num_dirs={m}, n_blocks={nb}, "
            f"PASS={by_v['PASS']}, MIXED={by_v['MIXED']}, KILL={by_v['KILL']}): "
            f"GSW proj reduction vs RTN [{min(rtn_reds):+.2f}%, {max(rtn_reds):+.2f}%], "
            f"vs GreedySequential [{min(greedy_reds):+.2f}%, {max(greedy_reds):+.2f}%], "
            f"L2 ratio vs RTN [{min(l2_ratios):.3f}x, {max(l2_ratios):.3f}x]."
        ),
    }
