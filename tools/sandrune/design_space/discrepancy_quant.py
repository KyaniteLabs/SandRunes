"""
Deterministic Discrepancy-Minimization Quantization Heuristic (inspired by #097 / DiscQuant).

Note on scope: this module implements a pure-Python deterministic discrepancy-minimization
heuristic (regularized least-squares pivot walk + minimax sign/step selection) inspired by
#097 (Gram-Schmidt Walk) and DiscQuant, NOT an empirical implementation of randomized #097
Theorem 1.1 or DiscQuant's GPU kernel.

Compares three affine coordinate rounding rules against calibration directions {v_i}:
  - RTN: Deterministic Round-to-Nearest
  - GreedySequential: coordinate-by-coordinate greedy minimax projection rounding
  - GramSchmidtWalk: deterministic regularized-LS + minimax pivot discrepancy walk
    solving min ||b_p + M z||_2^2 + reg ||z||_2^2 at each pivot step until {0, 1}.

Evaluates 2-bit and 3-bit quantization on correlated blocks and paired FWHT-rotated blocks,
measuring worst-case directional projection error max_i |<v_i, q - w>| / ||v_i||_2 and ||q - w||_2.
"""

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
from .dependent_rounding import _validate_bits, compute_affine_grid, round_rtn

DEFAULT_DIM = 32
DEFAULT_NUM_DIRS = 16
DEFAULT_BITS = (2, 3)
DEFAULT_SEED = 97001
PROJ_REDUCTION_BAR = 0.25  # >= 25% worst-case directional projection error reduction
L2_OVERHEAD_CAP = 1.50     # L2 error <= 1.50x RTN L2 error


@dataclass(frozen=True)
class DiscrepancyResult:
    """Quantization output and error metrics against calibration directions."""

    method: str
    bits: int
    scale: float
    zero_point: float
    codes: list[int]
    dequantized: list[float]
    worst_proj_err: float
    l2_err: float


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Solve dense square linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(b_vec)
    if n == 0:
        return []
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(n)]
    for col in range(n):
        pivot_row = col
        best_val = abs(aug[col][col])
        for row in range(col + 1, n):
            av = abs(aug[row][col])
            if av > best_val:
                best_val = av
                pivot_row = row
        if best_val <= 1e-15:
            raise ValueError(f"singular matrix in _solve_linear_system at col {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _normalize_directions(directions: Sequence[Sequence[float]], dim: int) -> list[list[float]]:
    """Validate and L2-normalize m calibration direction vectors of length dim."""
    dirs_seq = validate_nonempty_sequence(directions, "directions")
    normed: list[list[float]] = []
    for idx, v in enumerate(dirs_seq):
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
    """Return (worst_proj_err, l2_err) for quantized vector q vs source w."""
    ws = validate_finite_vector(source, "source", min_len=1)
    qs = validate_finite_vector(dequantized, "dequantized", min_len=1)
    if len(ws) != len(qs):
        raise ValueError(
            f"evaluate_quant_errors: source length {len(ws)} != dequantized length {len(qs)}"
        )
    dirs_seq = validate_nonempty_sequence(unit_directions, "unit_directions")
    validated_dirs: list[list[float]] = []
    for idx, v_hat in enumerate(dirs_seq):
        vh = validate_finite_vector(v_hat, f"unit_directions[{idx}]", min_len=1)
        if len(vh) != len(ws):
            raise ValueError(
                f"evaluate_quant_errors: unit_directions[{idx}] length {len(vh)} != source length {len(ws)}"
            )
        validated_dirs.append(vh)

    diff = [q - w for q, w in zip(qs, ws)]
    l2_err = l2_norm(diff, "quant_diff")
    worst_proj = 0.0
    for vh in validated_dirs:
        proj = abs(dot_product(vh, diff))
        if proj > worst_proj:
            worst_proj = proj
    return worst_proj, l2_err


def quantize_greedy_sequential(
    weights: Sequence[float],
    directions: Sequence[Sequence[float]],
    bits: int,
) -> DiscrepancyResult:
    """
    Greedy sequential coordinate rounding: visits j = 0..d-1 and picks code in {floor, ceil}
    that minimizes running worst-case projection discrepancy across calibration directions.
    """
    ws = validate_finite_vector(weights, "weights", min_len=2)
    d = len(ws)
    unit_dirs = _normalize_directions(directions, d)
    scale, zero_point, qmax, u_coords = compute_affine_grid(ws, bits)

    if scale == 0.0:
        codes = [0] * d
        deq = [zero_point] * d
        wp, l2e = evaluate_quant_errors(ws, deq, unit_dirs)
        return DiscrepancyResult("GreedySequential", bits, scale, zero_point, codes, deq, wp, l2e)

    m = len(unit_dirs)
    running_proj = [0.0] * m
    codes: list[int] = []
    for j in range(d):
        u = u_coords[j]
        if u >= float(qmax):
            codes.append(qmax)
            continue
        k = int(math.floor(u))
        f = u - float(k)
        if f <= 1e-12:
            codes.append(k)
            continue
        delta0 = (0.0 - f) * scale
        delta1 = (1.0 - f) * scale
        worst0 = max(abs(running_proj[i] + delta0 * unit_dirs[i][j]) for i in range(m))
        worst1 = max(abs(running_proj[i] + delta1 * unit_dirs[i][j]) for i in range(m))
        if worst0 < worst1 - 1e-15 or (abs(worst0 - worst1) <= 1e-15 and abs(delta0) <= abs(delta1)):
            chosen_bit = 0
            chosen_delta = delta0
        else:
            chosen_bit = 1
            chosen_delta = delta1
        codes.append(k + chosen_bit)
        for i in range(m):
            running_proj[i] += chosen_delta * unit_dirs[i][j]

    deq = [zero_point + float(c) * scale for c in codes]
    wp, l2e = evaluate_quant_errors(ws, deq, unit_dirs)
    return DiscrepancyResult("GreedySequential", bits, scale, zero_point, codes, deq, wp, l2e)


def _gsw_direction(
    unit_dirs: list[list[float]],
    pivot: int,
    others: list[int],
    reg: float = 1e-8,
) -> list[float]:
    """
    Compute minimum-L2-norm Gram-Schmidt Walk direction Delta on [pivot] + others
    with Delta[0] == 1.0, solving min ||b_p + M z||_2^2 + reg ||z||_2^2.
    """
    m = len(unit_dirs)
    k = len(others)
    b_p = [unit_dirs[i][pivot] for i in range(m)]
    if k == 0:
        return [1.0]

    if k > m:
        # Underdetermined: z = M^T y where (M M^T + reg I_m) y = -b_p
        gram_m = [[0.0] * m for _ in range(m)]
        for r in range(m):
            row_r = unit_dirs[r]
            for c in range(r, m):
                row_c = unit_dirs[c]
                val = math.fsum(row_r[j] * row_c[j] for j in others)
                if r == c:
                    val += reg
                gram_m[r][c] = val
                gram_m[c][r] = val
        y = _solve_linear_system(gram_m, [-v for v in b_p])
        z = [math.fsum(unit_dirs[i][j] * y[i] for i in range(m)) for j in others]
        return [1.0] + z

    # Overdetermined/square: (M^T M + reg I_k) z = -M^T b_p
    gram_k = [[0.0] * k for _ in range(k)]
    rhs_k = [0.0] * k
    for r_idx, jr in enumerate(others):
        rhs_k[r_idx] = -math.fsum(unit_dirs[i][jr] * b_p[i] for i in range(m))
        for c_idx in range(r_idx, k):
            jc = others[c_idx]
            val = math.fsum(unit_dirs[i][jr] * unit_dirs[i][jc] for i in range(m))
            if r_idx == c_idx:
                val += reg
            gram_k[r_idx][c_idx] = val
            gram_k[c_idx][r_idx] = val
    z = _solve_linear_system(gram_k, rhs_k)
    return [1.0] + z


def quantize_gram_schmidt_walk(
    weights: Sequence[float],
    directions: Sequence[Sequence[float]],
    bits: int,
) -> DiscrepancyResult:
    """
    Deterministic discrepancy-minimization quantization heuristic inspired by #097 / DiscQuant.

    Note: uses a deterministic regularized least-squares walk direction and minimax sign/step
    selection (not randomized #097 Theorem 1.1 or DiscQuant's GPU kernel).
    Maintains fractional coordinates x in [0, 1]^d initialized to f = u - floor(u).
    At each step, computes the minimum-L2-norm projection/nullspace walk direction
    over active fractional indices and takes the maximal feasible boundary step
    (+eta_plus or -eta_minus) minimizing worst-case directional projection error.
    """
    ws = validate_finite_vector(weights, "weights", min_len=2)
    d = len(ws)
    unit_dirs = _normalize_directions(directions, d)
    scale, zero_point, qmax, u_coords = compute_affine_grid(ws, bits)

    if scale == 0.0:
        codes = [0] * d
        deq = [zero_point] * d
        wp, l2e = evaluate_quant_errors(ws, deq, unit_dirs)
        return DiscrepancyResult("GramSchmidtWalk", bits, scale, zero_point, codes, deq, wp, l2e)

    m = len(unit_dirs)
    floors: list[int] = []
    f_init: list[float] = []
    snap_tol = 1e-10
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
        # Deterministic pivot maximizing x_j * (1 - x_j)
        pivot = max(alive, key=lambda idx: (x[idx] * (1.0 - x[idx]), -idx))
        others = [j for j in alive if j != pivot]
        delta_sub = _gsw_direction(unit_dirs, pivot, others)
        sub_indices = [pivot] + others

        # Max feasible steps keeping all x_j in [0, 1]
        eta_plus = math.inf
        eta_minus = math.inf
        for idx, step in zip(sub_indices, delta_sub):
            if step > 1e-12:
                eta_plus = min(eta_plus, (1.0 - x[idx]) / step)
                eta_minus = min(eta_minus, x[idx] / step)
            elif step < -1e-12:
                eta_plus = min(eta_plus, -x[idx] / step)
                eta_minus = min(eta_minus, (1.0 - x[idx]) / (-step))

        if not math.isfinite(eta_plus):
            eta_plus = 0.0
        if not math.isfinite(eta_minus):
            eta_minus = 0.0

        def _candidate_score(eta: float) -> tuple[float, float, list[float]]:
            cand = list(x)
            for idx, step in zip(sub_indices, delta_sub):
                val = cand[idx] + eta * step
                if val <= snap_tol:
                    val = 0.0
                elif val >= 1.0 - snap_tol:
                    val = 1.0
                cand[idx] = val
            err_u = [cand[j] - f_init[j] for j in range(d)]
            worst_p = max(abs(math.fsum(unit_dirs[i][j] * err_u[j] for j in range(d))) for i in range(m))
            l2_u = math.sqrt(math.fsum(e * e for e in err_u))
            return worst_p, l2_u, cand

        wp_plus, l2_plus, cand_plus = _candidate_score(eta_plus)
        wp_minus, l2_minus, cand_minus = _candidate_score(-eta_minus)

        if wp_plus < wp_minus - 1e-14 or (abs(wp_plus - wp_minus) <= 1e-14 and l2_plus <= l2_minus):
            x = cand_plus
        else:
            x = cand_minus

        next_alive = [j for j in alive if snap_tol < x[j] < 1.0 - snap_tol]
        # Force deterministic snap on pivot if numerical underflow prevented hitting boundary
        if len(next_alive) == len(alive):
            x[pivot] = 1.0 if x[pivot] >= 0.5 else 0.0
            next_alive = [j for j in alive if snap_tol < x[j] < 1.0 - snap_tol]
        alive = next_alive

    codes: list[int] = []
    for k, x_val in zip(floors, x):
        bit = 1 if x_val >= 0.5 else 0
        c = k + bit
        if c < 0:
            c = 0
        elif c > qmax:
            c = qmax
        codes.append(c)

    deq = [zero_point + float(c) * scale for c in codes]
    wp, l2e = evaluate_quant_errors(ws, deq, unit_dirs)
    return DiscrepancyResult("GramSchmidtWalk", bits, scale, zero_point, codes, deq, wp, l2e)


def _generate_correlated_block(dim: int, rng: random.Random, rho: float = 0.72) -> list[float]:
    """Generate AR(1) correlated synthetic weight block."""
    vec: list[float] = []
    state = rng.gauss(0.0, 1.0)
    innov_std = math.sqrt(max(1e-6, 1.0 - rho * rho))
    for _ in range(dim):
        state = rho * state + innov_std * rng.gauss(0.0, 1.0)
        vec.append(state)
    return vec


def _generate_calibration_directions(dim: int, num_dirs: int, rng: random.Random) -> list[list[float]]:
    """Generate m correlated calibration activation / Hessian eigenvector-like directions."""
    dirs: list[list[float]] = []
    for i in range(num_dirs):
        raw = [
            math.cos(math.pi * float(i + 1) * (float(j) + 0.5) / float(dim)) + 0.35 * rng.gauss(0.0, 1.0)
            for j in range(dim)
        ]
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
    """
    Run RTN vs GreedySequential vs GramSchmidtWalk on a paired multi-seed source suite.
    Both correlated_block and fwht_rotated_block use identical per-block seeds (seed + idx)
    for (w_raw, dirs_raw), isolating the orthonormal FWHT rotation cleanly.
    """
    block_seed_base = seed
    worst_proj_sums = {"RTN": 0.0, "GreedySequential": 0.0, "GramSchmidtWalk": 0.0}
    l2_sums = {"RTN": 0.0, "GreedySequential": 0.0, "GramSchmidtWalk": 0.0}
    max_worst_proj = {"RTN": 0.0, "GreedySequential": 0.0, "GramSchmidtWalk": 0.0}

    for idx in range(n_blocks):
        rng_k = random.Random(block_seed_base + idx)
        w_raw = _generate_correlated_block(dim, rng_k)
        dirs_raw = _generate_calibration_directions(dim, num_dirs, rng_k)
        if rotated:
            w = fwht_normalized(w_raw)
            dirs = [fwht_normalized(v) for v in dirs_raw]
        else:
            w = w_raw
            dirs = dirs_raw

        unit_dirs = _normalize_directions(dirs, dim)
        rtn_res = round_rtn(w, bits)
        rtn_wp, rtn_l2 = evaluate_quant_errors(w, rtn_res.dequantized, unit_dirs)
        greedy_res = quantize_greedy_sequential(w, unit_dirs, bits)
        gsw_res = quantize_gram_schmidt_walk(w, unit_dirs, bits)

        for name, wp, l2e in (
            ("RTN", rtn_wp, rtn_l2),
            ("GreedySequential", greedy_res.worst_proj_err, greedy_res.l2_err),
            ("GramSchmidtWalk", gsw_res.worst_proj_err, gsw_res.l2_err),
        ):
            worst_proj_sums[name] += wp
            l2_sums[name] += l2e
            if wp > max_worst_proj[name]:
                max_worst_proj[name] = wp

    mean_wp = {k: v / float(n_blocks) for k, v in worst_proj_sums.items()}
    mean_l2 = {k: v / float(n_blocks) for k, v in l2_sums.items()}

    red_vs_rtn = (mean_wp["RTN"] - mean_wp["GramSchmidtWalk"]) / mean_wp["RTN"] if mean_wp["RTN"] > 0.0 else 0.0
    red_vs_greedy = (
        (mean_wp["GreedySequential"] - mean_wp["GramSchmidtWalk"]) / mean_wp["GreedySequential"]
        if mean_wp["GreedySequential"] > 0.0
        else 0.0
    )
    l2_ratio_vs_rtn = mean_l2["GramSchmidtWalk"] / mean_l2["RTN"] if mean_l2["RTN"] > 0.0 else 1.0

    proj_win_rtn = red_vs_rtn >= PROJ_REDUCTION_BAR
    proj_win_greedy = red_vs_greedy > 0.0
    l2_ok = l2_ratio_vs_rtn <= L2_OVERHEAD_CAP
    if proj_win_rtn and proj_win_greedy and l2_ok:
        verdict = "PASS"
    elif proj_win_rtn and l2_ok:
        verdict = "MIXED"
    else:
        verdict = "KILL"

    return {
        "regime": regime_name,
        "rotated_fwht": rotated,
        "bits": bits,
        "dim": dim,
        "num_calibration_dirs": num_dirs,
        "n_blocks": n_blocks,
        "paired_block_seed_base": block_seed_base,
        "paired_block_seed_count": n_blocks,
        "mean_worst_proj_err": {k: round(v, 8) for k, v in mean_wp.items()},
        "peak_worst_proj_err": {k: round(v, 8) for k, v in max_worst_proj.items()},
        "mean_l2_err": {k: round(v, 8) for k, v in mean_l2.items()},
        "gsw_proj_reduction_vs_rtn_pct": round(red_vs_rtn * 100.0, 3),
        "gsw_proj_reduction_vs_greedy_pct": round(red_vs_greedy * 100.0, 3),
        "gsw_l2_ratio_vs_rtn": round(l2_ratio_vs_rtn, 4),
        "verdict": verdict,
    }


def run_benchmark(
    dim: int = DEFAULT_DIM,
    num_dirs: int = DEFAULT_NUM_DIRS,
    bits_list: Sequence[int] = DEFAULT_BITS,
    n_blocks: int = 24,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run deterministic discrepancy-minimization heuristic benchmark (inspired by #097 / DiscQuant)."""
    d = validate_positive_int(dim, "dim", minimum=4)
    if d & (d - 1) != 0:
        raise ValueError(f"dim must be a power of 2 for FWHT regime, got {d}")
    m = validate_positive_int(num_dirs, "num_dirs", minimum=1)
    nb = validate_positive_int(n_blocks, "n_blocks", minimum=4)
    seed_i = validate_int(seed, "seed")
    bits_seq = validate_nonempty_sequence(bits_list, "bits_list")

    runs: list[dict[str, Any]] = []
    for b in bits_seq:
        bits_i = _validate_bits(b)
        paired_seed = seed_i + bits_i * 10000
        runs.append(
            _evaluate_regime(
                regime_name="correlated_block",
                rotated=False,
                bits=bits_i,
                dim=d,
                num_dirs=m,
                n_blocks=nb,
                seed=paired_seed,
            )
        )
        runs.append(
            _evaluate_regime(
                regime_name="fwht_rotated_block",
                rotated=True,
                bits=bits_i,
                dim=d,
                num_dirs=m,
                n_blocks=nb,
                seed=paired_seed,
            )
        )

    v_set = {r["verdict"] for r in runs}
    if v_set == {"PASS"}:
        overall = "PASS"
    elif v_set == {"KILL"}:
        overall = "KILL"
    else:
        overall = "MIXED"

    pass_r = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "PASS"]
    mixed_r = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "MIXED"]
    kill_r = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "KILL"]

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
            f"PASS={pass_r}, MIXED={mixed_r}, KILL={kill_r}): "
            f"GSW proj reduction vs RTN [{min(rtn_reds):+.2f}%, {max(rtn_reds):+.2f}%], "
            f"vs GreedySequential [{min(greedy_reds):+.2f}%, {max(greedy_reds):+.2f}%], "
            f"L2 ratio vs RTN [{min(l2_ratios):.3f}x, {max(l2_ratios):.3f}x]."
        ),
    }
