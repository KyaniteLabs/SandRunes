"""
Theorem #125: Paired Pipage Dependent Rounding (PDR) for Sub-4-Bit KV & Weight Blocks.

Compares three rounding rules over uniform b-bit affine block grids (b in {2, 3}):
  1. RTN (Deterministic Round-to-Nearest)
  2. ISR (Independent Stochastic Rounding)
  3. PDR (Paired Pipage Dependent Rounding): pairs adjacent coordinates (2j, 2j+1)
     and chains surviving fractional mass across the group so that:
       - Marginal expectations are exact: E[q_i] == x_i
       - Adjacent pair error covariance is strictly negative on non-integral pairs
       - Every adjacent pair and the full group sum are conserved within <= 1 ulp (scale)

Empirically tests two finite regimes (d=64, bits in {2, 3}, fixed deterministic seeds):
  - Regime A (raw_heavy_tailed_outlier): unrotated heavy-tailed outlier block
  - Regime B (fwht_rotated): orthonormal Walsh-Hadamard (FWHT) rotated block

Measures both isotropic unit-Gaussian probe MSE and smooth/low-frequency
pair-correlated probe MSE (where negative pair covariance and sum conservation apply).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from ._common import (
    cosine_similarity,
    dot_product,
    fwht_normalized,
    l2_norm,
    mean_std,
    validate_finite_float,
    validate_finite_vector,
    validate_int,
    validate_nonempty_sequence,
    validate_positive_int,
)

DEFAULT_BLOCK_DIM = 64
DEFAULT_BITS = (2, 3)
DEFAULT_SEED = 125001
PROBE_MSE_GAIN_BAR = 0.05  # Pre-registered bar: >= 5% probe MSE reduction vs both RTN and ISR


@dataclass(frozen=True)
class QuantResult:
    """Quantization output with integer codes, dequantized floats, and grid metadata."""

    method: str
    bits: int
    scale: float
    zero_point: float
    codes: list[int]
    dequantized: list[float]
    u_coords: list[float]


def _validate_bits(bits: int) -> int:
    b = validate_positive_int(bits, "bits", minimum=1)
    if b > 8:
        raise ValueError(f"bits must be in [1, 8], got {b}")
    return b


def compute_affine_grid(
    values: Sequence[float],
    bits: int,
) -> tuple[float, float, int, list[float]]:
    """Compute affine uniform grid (scale, zero_point, qmax, u_coords) in [0, qmax]."""
    xs = validate_finite_vector(values, "values", min_len=2)
    if len(xs) % 2 != 0:
        raise ValueError(f"values length must be even for paired rounding, got {len(xs)}")
    b = _validate_bits(bits)
    qmax = (1 << b) - 1
    x_min = min(xs)
    x_max = max(xs)
    span = x_max - x_min
    if not math.isfinite(span):
        raise ValueError(f"affine grid span overflowed float range: [{x_min!r}, {x_max!r}]")
    if span <= 0.0:
        return 0.0, x_min, qmax, [0.0] * len(xs)
    scale = span / float(qmax)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"affine grid scale underflowed or non-finite: span={span!r}, qmax={qmax}")
    inv_scale = 1.0 / scale
    if not math.isfinite(inv_scale):
        raise ValueError(f"affine grid scale is not invertible (subnormal): scale={scale!r}")
    u_coords: list[float] = []
    for x in xs:
        u = (x - x_min) * inv_scale
        if not math.isfinite(u):
            raise ValueError(f"affine grid coordinate non-finite for x={x!r}, scale={scale!r}")
        if u < 0.0:
            u = 0.0
        elif u > float(qmax):
            u = float(qmax)
        u_coords.append(u)
    return scale, x_min, qmax, u_coords


def _dequantize(codes: Sequence[int], scale: float, zero_point: float) -> list[float]:
    return [zero_point + float(c) * scale for c in codes]


def round_rtn(values: Sequence[float], bits: int) -> QuantResult:
    """Deterministic Round-to-Nearest (RTN) affine quantization."""
    scale, zero_point, qmax, u_coords = compute_affine_grid(values, bits)
    if scale == 0.0:
        codes = [0] * len(u_coords)
        return QuantResult("RTN", bits, scale, zero_point, codes, [zero_point] * len(u_coords), u_coords)
    codes = []
    for u in u_coords:
        c = int(math.floor(u + 0.5))
        if c < 0:
            c = 0
        elif c > qmax:
            c = qmax
        codes.append(c)
    return QuantResult("RTN", bits, scale, zero_point, codes, _dequantize(codes, scale, zero_point), u_coords)


def round_isr(values: Sequence[float], bits: int, rng: random.Random) -> QuantResult:
    """Independent Stochastic Rounding (ISR) affine quantization."""
    scale, zero_point, qmax, u_coords = compute_affine_grid(values, bits)
    if scale == 0.0:
        codes = [0] * len(u_coords)
        return QuantResult("ISR", bits, scale, zero_point, codes, [zero_point] * len(u_coords), u_coords)
    codes = []
    for u in u_coords:
        if u >= float(qmax):
            codes.append(qmax)
            continue
        k = int(math.floor(u))
        frac = u - float(k)
        c = k + (1 if rng.random() < frac else 0)
        if c > qmax:
            c = qmax
        codes.append(c)
    return QuantResult("ISR", bits, scale, zero_point, codes, _dequantize(codes, scale, zero_point), u_coords)


def _pipage_pair_step(
    fracs: list[float],
    idx_a: int,
    idx_b: int,
    rng: random.Random,
    tol: float = 1e-12,
) -> None:
    """
    Execute one unbiased Pipage rounding step on (fracs[idx_a], fracs[idx_b]) in (0, 1)^2.

    Preserves fracs[idx_a] + fracs[idx_b] while snapping at least one coordinate to {0.0, 1.0}.
    """
    fa = fracs[idx_a]
    fb = fracs[idx_b]
    if fa <= tol or fa >= 1.0 - tol or fb <= tol or fb >= 1.0 - tol:
        return
    eps1 = min(1.0 - fa, fb)
    eps2 = min(fa, 1.0 - fb)
    denom = eps1 + eps2
    if denom <= 0.0:
        return
    p_plus = eps2 / denom
    if rng.random() < p_plus:
        new_a = fa + eps1
        new_b = fb - eps1
    else:
        new_a = fa - eps2
        new_b = fb + eps2
    if new_a <= tol:
        new_a = 0.0
    elif new_a >= 1.0 - tol:
        new_a = 1.0
    if new_b <= tol:
        new_b = 0.0
    elif new_b >= 1.0 - tol:
        new_b = 1.0
    fracs[idx_a] = new_a
    fracs[idx_b] = new_b


def round_pdr(values: Sequence[float], bits: int, rng: random.Random) -> QuantResult:
    """
    Paired Pipage Dependent Rounding (PDR, Theorem #125).

    Stage 1 pairs adjacent coordinates (2j, 2j+1) so each adjacent pair incurs
    strictly negative error covariance and <= 1 ulp pair-sum error.
    Stage 2 pairs surviving fractional indices in a binary tree so at most one
    fractional coordinate remains across the entire block, giving <= 1 ulp total
    group-sum conservation.
    """
    scale, zero_point, qmax, u_coords = compute_affine_grid(values, bits)
    n = len(u_coords)
    if scale == 0.0:
        codes = [0] * n
        return QuantResult("PDR", bits, scale, zero_point, codes, [zero_point] * n, u_coords)

    floors: list[int] = []
    fracs: list[float] = []
    tol = 1e-12
    for u in u_coords:
        if u >= float(qmax):
            floors.append(qmax)
            fracs.append(0.0)
        else:
            k = int(math.floor(u))
            f = u - float(k)
            if f <= tol:
                f = 0.0
            elif f >= 1.0 - tol:
                k += 1
                f = 0.0
            floors.append(k)
            fracs.append(f)

    # Stage 1: adjacent pairs (2j, 2j+1)
    for j in range(0, n, 2):
        _pipage_pair_step(fracs, j, j + 1, rng, tol=tol)

    # Stage 2: binary-tree Pipage over remaining fractional coordinates
    active = [idx for idx, f in enumerate(fracs) if tol < f < 1.0 - tol]
    while len(active) >= 2:
        next_active: list[int] = []
        for pos in range(0, len(active) - 1, 2):
            ia = active[pos]
            ib = active[pos + 1]
            _pipage_pair_step(fracs, ia, ib, rng, tol=tol)
            if tol < fracs[ia] < 1.0 - tol:
                next_active.append(ia)
            if tol < fracs[ib] < 1.0 - tol:
                next_active.append(ib)
        if len(active) % 2 == 1:
            next_active.append(active[-1])
        active = next_active

    # Stage 3: at most one fractional entry remains
    if len(active) == 1:
        last = active[0]
        fracs[last] = 1.0 if rng.random() < fracs[last] else 0.0

    codes: list[int] = []
    for k, f in zip(floors, fracs):
        bit = 1 if f >= 0.5 else 0
        c = k + bit
        if c < 0:
            c = 0
        elif c > qmax:
            c = qmax
        codes.append(c)

    return QuantResult("PDR", bits, scale, zero_point, codes, _dequantize(codes, scale, zero_point), u_coords)


def check_conservation_invariant(
    source: Sequence[float],
    result: QuantResult,
    tol_extra: float = 1e-9,
) -> dict[str, Any]:
    """Verify exact group sum conservation |sum(q) - sum(x)| <= scale + tol_extra and pair bounds."""
    xs = validate_finite_vector(source, "source", min_len=2)
    if len(xs) % 2 != 0:
        raise ValueError(f"source length must be even, got {len(xs)}")
    if (
        len(xs) != len(result.dequantized)
        or len(xs) != len(result.codes)
        or len(xs) != len(result.u_coords)
    ):
        raise ValueError("source and result lengths differ")
    qmax = (1 << result.bits) - 1
    codes_valid = all(0 <= c <= qmax for c in result.codes)
    target_sum = math.fsum(xs)
    quant_sum = math.fsum(result.dequantized)
    sum_err = abs(quant_sum - target_sum)
    sum_bound = result.scale + tol_extra

    max_pair_ulp_err = 0.0
    for j in range(0, len(xs), 2):
        pair_u_err = abs(
            (float(result.codes[j] + result.codes[j + 1]))
            - (result.u_coords[j] + result.u_coords[j + 1])
        )
        if pair_u_err > max_pair_ulp_err:
            max_pair_ulp_err = pair_u_err

    return {
        "codes_in_range": codes_valid,
        "target_group_sum": target_sum,
        "quant_group_sum": quant_sum,
        "abs_group_sum_err": sum_err,
        "group_sum_tol": sum_bound,
        "group_sum_conserved": sum_err <= sum_bound,
        "max_pair_ulp_err": max_pair_ulp_err,
        "pair_ulp_bounded": max_pair_ulp_err <= 1.0 + tol_extra,
    }


def estimate_pairwise_error_covariance(
    values: Sequence[float],
    bits: int,
    trials: int = 256,
    seed: int = 777,
) -> dict[str, float]:
    """Estimate adjacent-pair rounding error covariance Cov(e_0, e_1) for ISR vs PDR."""
    xs = validate_finite_vector(values, "values", min_len=2)
    if len(xs) % 2 != 0:
        raise ValueError(f"values length must be even, got {len(xs)}")
    b = _validate_bits(bits)
    n_trials = validate_positive_int(trials, "trials", minimum=8)
    seed_i = validate_int(seed, "seed")
    rng_isr = random.Random(seed_i)
    rng_pdr = random.Random(seed_i)

    def _cov_for(method: str) -> float:
        pair_prods: list[float] = []
        e0_all: list[float] = []
        e1_all: list[float] = []
        rng = rng_isr if method == "ISR" else rng_pdr
        for _ in range(n_trials):
            res = round_isr(xs, b, rng) if method == "ISR" else round_pdr(xs, b, rng)
            for j in range(0, len(xs), 2):
                e0 = res.dequantized[j] - xs[j]
                e1 = res.dequantized[j + 1] - xs[j + 1]
                e0_all.append(e0)
                e1_all.append(e1)
                pair_prods.append(e0 * e1)
        m0, _ = mean_std(e0_all)
        m1, _ = mean_std(e1_all)
        return math.fsum(pair_prods) / float(len(pair_prods)) - (m0 * m1)

    return {
        "isr_pair_cov": _cov_for("ISR"),
        "pdr_pair_cov": _cov_for("PDR"),
    }


def _generate_heavy_tailed_block(dim: int, rng: random.Random) -> list[float]:
    """Generate a heavy-tailed asymmetric outlier block (1 large spike + small Gaussian background)."""
    vec = [rng.gauss(0.0, 0.15) for _ in range(dim)]
    spike_idx = rng.randrange(dim)
    vec[spike_idx] = 16.0
    return vec


def _generate_probe_suites(
    dim: int,
    count: int,
    rng: random.Random,
) -> tuple[list[list[float]], list[list[float]]]:
    """
    Generate two distinct unit-norm probe suites:
      1. isotropic_probes: i.i.d. unit Gaussian probes
      2. smooth_probes: low-frequency / pair-constant probes (DC + Walsh-low + pair-constant)
    """
    iso_probes: list[list[float]] = []
    for _ in range(count):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = l2_norm(raw)
        iso_probes.append([v / norm for v in raw])

    smooth_probes: list[list[float]] = []
    inv_sqrt_d = 1.0 / math.sqrt(float(dim))
    smooth_probes.append([inv_sqrt_d] * dim)
    for freq in range(1, min(count, 4)):
        raw = [math.cos(math.pi * float(freq) * float(i // 2) / float(dim // 2)) for i in range(dim)]
        norm = l2_norm(raw)
        smooth_probes.append([v / norm for v in raw])
    while len(smooth_probes) < count:
        pair_vals = [rng.gauss(0.0, 1.0) for _ in range(dim // 2)]
        raw = []
        for pv in pair_vals:
            raw.append(pv)
            raw.append(pv)
        norm = l2_norm(raw)
        smooth_probes.append([v / norm for v in raw])

    return iso_probes, smooth_probes


def classify_pdr_regime_verdict(
    conserved_ok: bool,
    iso_gain_vs_rtn: float,
    iso_gain_vs_isr: float,
    smooth_gain_vs_rtn: float,
    smooth_gain_vs_isr: float,
    cos_gain_vs_rtn: float,
    cos_gain_vs_isr: float,
) -> str:
    """
    Classify PDR regime verdict against the pre-registered bar:
      - PASS: 100% conservation AND >= 5.0% gain vs BOTH RTN and ISR on
        isotropic MSE, smooth MSE, AND cosine error.
      - MIXED: 100% conservation AND >= 5.0% gain vs BOTH RTN and ISR on smooth MSE.
      - KILL: otherwise.
    """
    beats_iso = (
        iso_gain_vs_rtn >= PROBE_MSE_GAIN_BAR
        and iso_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    )
    beats_smooth = (
        smooth_gain_vs_rtn >= PROBE_MSE_GAIN_BAR
        and smooth_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    )
    beats_cos = (
        cos_gain_vs_rtn >= PROBE_MSE_GAIN_BAR
        and cos_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    )
    if conserved_ok and beats_iso and beats_smooth and beats_cos:
        return "PASS"
    if conserved_ok and beats_smooth:
        return "MIXED"
    return "KILL"


def prepare_paired_regime_inputs(
    dim: int,
    n_vectors: int,
    n_probes: int,
    seed: int,
    apply_fwht: bool = False,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """
    Generate paired source blocks, isotropic probes, and smooth probes.
    When apply_fwht=True, applies fwht_normalized to source blocks, isotropic probes,
    AND smooth probes from the exact same unrotated inputs to isolate basis rotation.
    """
    iso_probes_raw, smooth_probes_raw = _generate_probe_suites(
        dim, n_probes, random.Random(seed + 30303)
    )
    raw_blocks = [
        _generate_heavy_tailed_block(dim, random.Random(seed + idx))
        for idx in range(n_vectors)
    ]
    if apply_fwht:
        source_blocks = [fwht_normalized(blk) for blk in raw_blocks]
        iso_probes = [fwht_normalized(w) for w in iso_probes_raw]
        smooth_probes = [fwht_normalized(w) for w in smooth_probes_raw]
    else:
        source_blocks = raw_blocks
        iso_probes = iso_probes_raw
        smooth_probes = smooth_probes_raw
    return source_blocks, iso_probes, smooth_probes


def _evaluate_regime(
    regime_name: str,
    rotated: bool,
    bits: int,
    dim: int,
    n_vectors: int,
    n_probes: int,
    seed: int,
) -> dict[str, Any]:
    """
    Run deterministic RTN vs ISR vs PDR evaluation on a paired multi-seed source suite.
    Both Raw and FWHT regimes share identical per-block source seeds (seed + idx),
    paired probe seeds, and paired ISR/PDR rounding seeds to isolate the FWHT rotation.
    """
    block_seed_base = seed
    rng_isr = random.Random(seed + 10101)
    rng_pdr = random.Random(seed + 20202)
    source_blocks, iso_probes, smooth_probes = prepare_paired_regime_inputs(
        dim, n_vectors, n_probes, block_seed_base, apply_fwht=rotated
    )

    iso_err_sq: dict[str, list[float]] = {"RTN": [], "ISR": [], "PDR": []}
    smooth_err_sq: dict[str, list[float]] = {"RTN": [], "ISR": [], "PDR": []}
    cos_err: dict[str, list[float]] = {"RTN": [], "ISR": [], "PDR": []}
    sum_err: dict[str, list[float]] = {"RTN": [], "ISR": [], "PDR": []}
    pdr_conserved_count = 0
    pdr_pair_bounded_count = 0
    scales: list[float] = []

    for x in source_blocks:
        res_rtn = round_rtn(x, bits)
        res_isr = round_isr(x, bits, rng_isr)
        res_pdr = round_pdr(x, bits, rng_pdr)
        scales.append(res_pdr.scale)

        inv_pdr = check_conservation_invariant(x, res_pdr)
        if inv_pdr["group_sum_conserved"]:
            pdr_conserved_count += 1
        if inv_pdr["pair_ulp_bounded"]:
            pdr_pair_bounded_count += 1

        for name, res in (("RTN", res_rtn), ("ISR", res_isr), ("PDR", res_pdr)):
            sum_err[name].append(abs(math.fsum(res.dequantized) - math.fsum(x)))
            try:
                c_sim = cosine_similarity(x, res.dequantized)
                cos_err[name].append(1.0 - c_sim)
            except ValueError:
                cos_err[name].append(1.0)
            for w in iso_probes:
                diff = dot_product(w, res.dequantized) - dot_product(w, x)
                iso_err_sq[name].append(diff * diff)
            for w in smooth_probes:
                diff = dot_product(w, res.dequantized) - dot_product(w, x)
                smooth_err_sq[name].append(diff * diff)

    iso_mse = {k: math.fsum(v) / float(len(v)) for k, v in iso_err_sq.items()}
    smooth_mse = {k: math.fsum(v) / float(len(v)) for k, v in smooth_err_sq.items()}
    mean_cos_err = {k: math.fsum(v) / float(len(v)) for k, v in cos_err.items()}
    mean_sum_err = {k: math.fsum(v) / float(len(v)) for k, v in sum_err.items()}
    cov_raw = _generate_heavy_tailed_block(dim, random.Random(seed + 40404))
    cov_stats = estimate_pairwise_error_covariance(
        fwht_normalized(cov_raw) if rotated else cov_raw,
        bits=bits,
        trials=128,
        seed=seed + 50505,
    )

    iso_gain_vs_rtn = (iso_mse["RTN"] - iso_mse["PDR"]) / iso_mse["RTN"] if iso_mse["RTN"] > 0.0 else 0.0
    iso_gain_vs_isr = (iso_mse["ISR"] - iso_mse["PDR"]) / iso_mse["ISR"] if iso_mse["ISR"] > 0.0 else 0.0
    smooth_gain_vs_rtn = (
        (smooth_mse["RTN"] - smooth_mse["PDR"]) / smooth_mse["RTN"] if smooth_mse["RTN"] > 0.0 else 0.0
    )
    smooth_gain_vs_isr = (
        (smooth_mse["ISR"] - smooth_mse["PDR"]) / smooth_mse["ISR"] if smooth_mse["ISR"] > 0.0 else 0.0
    )
    cos_gain_vs_rtn = (
        (mean_cos_err["RTN"] - mean_cos_err["PDR"]) / mean_cos_err["RTN"]
        if mean_cos_err["RTN"] > 0.0
        else 0.0
    )
    cos_gain_vs_isr = (
        (mean_cos_err["ISR"] - mean_cos_err["PDR"]) / mean_cos_err["ISR"]
        if mean_cos_err["ISR"] > 0.0
        else 0.0
    )

    conserved_ok = (pdr_conserved_count == n_vectors) and (pdr_pair_bounded_count == n_vectors)
    verdict = classify_pdr_regime_verdict(
        conserved_ok=conserved_ok,
        iso_gain_vs_rtn=iso_gain_vs_rtn,
        iso_gain_vs_isr=iso_gain_vs_isr,
        smooth_gain_vs_rtn=smooth_gain_vs_rtn,
        smooth_gain_vs_isr=smooth_gain_vs_isr,
        cos_gain_vs_rtn=cos_gain_vs_rtn,
        cos_gain_vs_isr=cos_gain_vs_isr,
    )

    return {
        "regime": regime_name,
        "rotated_fwht": rotated,
        "bits": bits,
        "dim": dim,
        "n_vectors": n_vectors,
        "n_probes_per_suite": n_probes,
        "paired_block_seed_base": block_seed_base,
        "paired_block_seed_count": n_vectors,
        "mean_scale": round(math.fsum(scales) / float(len(scales)), 8),
        "isotropic_probe_dot_mse": {k: round(v, 8) for k, v in iso_mse.items()},
        "smooth_probe_dot_mse": {k: round(v, 8) for k, v in smooth_mse.items()},
        "mean_cosine_error": {k: round(v, 8) for k, v in mean_cos_err.items()},
        "mean_abs_group_sum_error": {k: round(v, 8) for k, v in mean_sum_err.items()},
        "pairwise_error_covariance": {k: round(v, 8) for k, v in cov_stats.items()},
        "pdr_conserved_count": pdr_conserved_count,
        "pdr_conservation_rate": f"{pdr_conserved_count}/{n_vectors}",
        "pdr_pair_ulp_bounded_rate": f"{pdr_pair_bounded_count}/{n_vectors}",
        "pdr_iso_mse_gain_vs_rtn_pct": round(iso_gain_vs_rtn * 100.0, 3),
        "pdr_iso_mse_gain_vs_isr_pct": round(iso_gain_vs_isr * 100.0, 3),
        "pdr_smooth_mse_gain_vs_rtn_pct": round(smooth_gain_vs_rtn * 100.0, 3),
        "pdr_smooth_mse_gain_vs_isr_pct": round(smooth_gain_vs_isr * 100.0, 3),
        "pdr_cos_err_gain_vs_rtn_pct": round(cos_gain_vs_rtn * 100.0, 3),
        "pdr_cos_err_gain_vs_isr_pct": round(cos_gain_vs_isr * 100.0, 3),
        "verdict": verdict,
    }


def run_benchmark(
    dim: int = DEFAULT_BLOCK_DIM,
    bits_list: Sequence[int] = DEFAULT_BITS,
    n_vectors: int = 48,
    n_probes: int = 24,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full #125 Dependent Rounding Wave 1 benchmark across paired raw and FWHT regimes."""
    d = validate_positive_int(dim, "dim", minimum=2)
    if d & (d - 1) != 0:
        raise ValueError(f"dim must be a power of 2 for FWHT comparison, got {d}")
    nv = validate_positive_int(n_vectors, "n_vectors", minimum=4)
    np_ = validate_positive_int(n_probes, "n_probes", minimum=4)
    seed_i = validate_int(seed, "seed")
    bits_seq = validate_nonempty_sequence(bits_list, "bits_list")
    _ = validate_finite_float(PROBE_MSE_GAIN_BAR, "PROBE_MSE_GAIN_BAR")

    runs: list[dict[str, Any]] = []
    for bits in bits_seq:
        b = _validate_bits(bits)
        paired_seed = seed_i + b * 100000
        runs.append(
            _evaluate_regime(
                regime_name="Regime_A_raw_heavy_tailed_outlier",
                rotated=False,
                bits=b,
                dim=d,
                n_vectors=nv,
                n_probes=np_,
                seed=paired_seed,
            )
        )
        runs.append(
            _evaluate_regime(
                regime_name="Regime_B_fwht_rotated",
                rotated=True,
                bits=b,
                dim=d,
                n_vectors=nv,
                n_probes=np_,
                seed=paired_seed,
            )
        )

    verdicts = {r["verdict"] for r in runs}
    if verdicts == {"PASS"}:
        overall = "PASS"
    elif verdicts == {"KILL"}:
        overall = "KILL"
    else:
        overall = "MIXED"

    pass_regimes = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "PASS"]
    mixed_regimes = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "MIXED"]
    kill_regimes = [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == "KILL"]

    total_blocks = sum(r["n_vectors"] for r in runs)
    conserved_blocks = sum(r["pdr_conserved_count"] for r in runs)
    neg_cov_runs = sum(1 for r in runs if r["pairwise_error_covariance"]["pdr_pair_cov"] < 0.0)
    best_smooth = max(runs, key=lambda r: r["pdr_smooth_mse_gain_vs_rtn_pct"])
    worst_iso = min(runs, key=lambda r: r["pdr_iso_mse_gain_vs_rtn_pct"])
    best_cos = max(runs, key=lambda r: r["pdr_cos_err_gain_vs_rtn_pct"])

    return {
        "prototype_id": "wave1_125_dependent_rounding",
        "axis": "AXIS_1_SUB4BIT_QUANT_AND_DISCREPANCY",
        "pre_registered_bar": {
            "conservation_invariant": "100% blocks satisfy |sum(q) - sum(x)| <= scale and pair |du| <= 1 ulp",
            "pass_bar": "Beat BOTH RTN and ISR by >= 5.0% on isotropic probe MSE, smooth probe MSE, AND mean cosine error",
            "mixed_bar": "100% conservation + beat BOTH RTN and ISR by >= 5.0% on smooth/low-freq probe MSE",
        },
        "runs": runs,
        "overall_verdict": overall,
        "summary": (
            f"Overall {overall} across {len(runs)} paired runs (dim={d}, n_vectors={nv}, "
            f"PASS={pass_regimes}, MIXED={mixed_regimes}, KILL={kill_regimes}): "
            f"sum conserved {conserved_blocks}/{total_blocks} blocks, negative pair covariance in "
            f"{neg_cov_runs}/{len(runs)} runs; best smooth gain={best_smooth['regime']}@{best_smooth['bits']}b "
            f"({best_smooth['pdr_smooth_mse_gain_vs_rtn_pct']:+.2f}% vs RTN, "
            f"{best_smooth['pdr_smooth_mse_gain_vs_isr_pct']:+.2f}% vs ISR), "
            f"worst iso gain={worst_iso['regime']}@{worst_iso['bits']}b "
            f"({worst_iso['pdr_iso_mse_gain_vs_rtn_pct']:+.2f}% vs RTN), "
            f"best cosine gain={best_cos['regime']}@{best_cos['bits']}b "
            f"({best_cos['pdr_cos_err_gain_vs_rtn_pct']:+.2f}% vs RTN)."
        ),
    }
