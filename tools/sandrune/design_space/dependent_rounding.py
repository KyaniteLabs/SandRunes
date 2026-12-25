"""Theorem #125: Paired Pipage Dependent Rounding (PDR) for sub-4-bit KV & weight blocks."""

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
PROBE_MSE_GAIN_BAR = 0.05


@dataclass(frozen=True)
class QuantResult:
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


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _rel_gain(base: float, cand: float) -> float:
    return (base - cand) / base if base > 0.0 else 0.0


def _snap_unit(val: float, tol: float) -> float:
    return 0.0 if val <= tol else (1.0 if val >= 1.0 - tol else val)


def compute_affine_grid(values: Sequence[float], bits: int) -> tuple[float, float, int, list[float]]:
    """Compute affine uniform grid (scale, zero_point, qmax, u_coords) in [0, qmax]."""
    xs = validate_finite_vector(values, "values", min_len=2)
    if len(xs) % 2 != 0:
        raise ValueError(f"values length must be even for paired rounding, got {len(xs)}")
    qmax = (1 << _validate_bits(bits)) - 1
    x_min, x_max = min(xs), max(xs)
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
        u_coords.append(_clamp(u, 0.0, float(qmax)))
    return scale, x_min, qmax, u_coords


def _dequantize(codes: Sequence[int], scale: float, zero_point: float) -> list[float]:
    return [zero_point + float(c) * scale for c in codes]


def _zero_result(method: str, bits: int, zero_point: float, u_coords: list[float]) -> QuantResult:
    n = len(u_coords)
    return QuantResult(method, bits, 0.0, zero_point, [0] * n, [zero_point] * n, u_coords)


def round_rtn(values: Sequence[float], bits: int) -> QuantResult:
    """Deterministic Round-to-Nearest (RTN) affine quantization."""
    scale, zp, qmax, u_coords = compute_affine_grid(values, bits)
    if scale == 0.0:
        return _zero_result("RTN", bits, zp, u_coords)
    codes = [_clamp_int(int(math.floor(u + 0.5)), 0, qmax) for u in u_coords]
    return QuantResult("RTN", bits, scale, zp, codes, _dequantize(codes, scale, zp), u_coords)


def round_isr(values: Sequence[float], bits: int, rng: random.Random) -> QuantResult:
    """Independent Stochastic Rounding (ISR) affine quantization."""
    scale, zp, qmax, u_coords = compute_affine_grid(values, bits)
    if scale == 0.0:
        return _zero_result("ISR", bits, zp, u_coords)
    codes: list[int] = []
    for u in u_coords:
        if u >= float(qmax):
            codes.append(qmax)
        else:
            k = int(math.floor(u))
            codes.append(min(qmax, k + (1 if rng.random() < (u - float(k)) else 0)))
    return QuantResult("ISR", bits, scale, zp, codes, _dequantize(codes, scale, zp), u_coords)


def _pipage_pair_step(fracs: list[float], idx_a: int, idx_b: int, rng: random.Random, tol: float = 1e-12) -> None:
    """Unbiased Pipage step preserving fracs[idx_a] + fracs[idx_b] while snapping >=1 entry to {0, 1}."""
    fa, fb = fracs[idx_a], fracs[idx_b]
    if fa <= tol or fa >= 1.0 - tol or fb <= tol or fb >= 1.0 - tol:
        return
    eps1, eps2 = min(1.0 - fa, fb), min(fa, 1.0 - fb)
    denom = eps1 + eps2
    if denom <= 0.0:
        return
    delta = eps1 if rng.random() < (eps2 / denom) else -eps2
    fracs[idx_a] = _snap_unit(fa + delta, tol)
    fracs[idx_b] = _snap_unit(fb - delta, tol)


def round_pdr(values: Sequence[float], bits: int, rng: random.Random) -> QuantResult:
    """Paired Pipage Dependent Rounding (PDR, Theorem #125)."""
    scale, zp, qmax, u_coords = compute_affine_grid(values, bits)
    n = len(u_coords)
    if scale == 0.0:
        return _zero_result("PDR", bits, zp, u_coords)
    tol = 1e-12
    floors: list[int] = []
    fracs: list[float] = []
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
    for j in range(0, n, 2):
        _pipage_pair_step(fracs, j, j + 1, rng, tol=tol)
    active = [idx for idx, f in enumerate(fracs) if tol < f < 1.0 - tol]
    while len(active) >= 2:
        nxt: list[int] = []
        for pos in range(0, len(active) - 1, 2):
            ia, ib = active[pos], active[pos + 1]
            _pipage_pair_step(fracs, ia, ib, rng, tol=tol)
            if tol < fracs[ia] < 1.0 - tol:
                nxt.append(ia)
            if tol < fracs[ib] < 1.0 - tol:
                nxt.append(ib)
        if len(active) % 2 == 1:
            nxt.append(active[-1])
        active = nxt
    if len(active) == 1:
        last = active[0]
        fracs[last] = 1.0 if rng.random() < fracs[last] else 0.0
    codes = [_clamp_int(k + (1 if f >= 0.5 else 0), 0, qmax) for k, f in zip(floors, fracs)]
    return QuantResult("PDR", bits, scale, zp, codes, _dequantize(codes, scale, zp), u_coords)


def check_conservation_invariant(source: Sequence[float], result: QuantResult, tol_extra: float = 1e-9) -> dict[str, Any]:
    """Verify |sum(q) - sum(x)| <= scale + tol_extra and pair ULP bounds."""
    xs = validate_finite_vector(source, "source", min_len=2)
    if len(xs) % 2 != 0:
        raise ValueError(f"source length must be even, got {len(xs)}")
    if len(xs) != len(result.dequantized) or len(xs) != len(result.codes) or len(xs) != len(result.u_coords):
        raise ValueError("source and result lengths differ")
    qmax = (1 << result.bits) - 1
    target_sum, quant_sum = math.fsum(xs), math.fsum(result.dequantized)
    sum_err = abs(quant_sum - target_sum)
    sum_bound = result.scale + tol_extra
    max_pair = max(
        abs(float(result.codes[j] + result.codes[j + 1]) - (result.u_coords[j] + result.u_coords[j + 1]))
        for j in range(0, len(xs), 2)
    )
    return {
        "codes_in_range": all(0 <= c <= qmax for c in result.codes),
        "target_group_sum": target_sum,
        "quant_group_sum": quant_sum,
        "abs_group_sum_err": sum_err,
        "group_sum_tol": sum_bound,
        "group_sum_conserved": sum_err <= sum_bound,
        "max_pair_ulp_err": max_pair,
        "pair_ulp_bounded": max_pair <= 1.0 + tol_extra,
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
    out: dict[str, float] = {}
    for key, fn in (("isr_pair_cov", round_isr), ("pdr_pair_cov", round_pdr)):
        rng = random.Random(seed_i)
        prods: list[float] = []
        e0_all: list[float] = []
        e1_all: list[float] = []
        for _ in range(n_trials):
            res = fn(xs, b, rng)
            for j in range(0, len(xs), 2):
                e0, e1 = res.dequantized[j] - xs[j], res.dequantized[j + 1] - xs[j + 1]
                e0_all.append(e0)
                e1_all.append(e1)
                prods.append(e0 * e1)
        m0, _ = mean_std(e0_all)
        m1, _ = mean_std(e1_all)
        out[key] = math.fsum(prods) / float(len(prods)) - m0 * m1
    return out


def _generate_heavy_tailed_block(dim: int, rng: random.Random) -> list[float]:
    vec = [rng.gauss(0.0, 0.15) for _ in range(dim)]
    vec[rng.randrange(dim)] = 16.0
    return vec


def _normalize_vec(raw: list[float]) -> list[float]:
    n = l2_norm(raw)
    return [v / n for v in raw]


def _generate_probe_suites(dim: int, count: int, rng: random.Random) -> tuple[list[list[float]], list[list[float]]]:
    iso = [_normalize_vec([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(count)]
    smooth: list[list[float]] = [[1.0 / math.sqrt(float(dim))] * dim]
    for freq in range(1, min(count, 4)):
        smooth.append(_normalize_vec([math.cos(math.pi * float(freq) * float(i // 2) / float(dim // 2)) for i in range(dim)]))
    while len(smooth) < count:
        raw: list[float] = []
        for _ in range(dim // 2):
            pv = rng.gauss(0.0, 1.0)
            raw.extend((pv, pv))
        smooth.append(_normalize_vec(raw))
    return iso, smooth


def classify_pdr_regime_verdict(
    conserved_ok: bool,
    iso_gain_vs_rtn: float,
    iso_gain_vs_isr: float,
    smooth_gain_vs_rtn: float,
    smooth_gain_vs_isr: float,
    cos_gain_vs_rtn: float,
    cos_gain_vs_isr: float,
) -> str:
    beats_iso = iso_gain_vs_rtn >= PROBE_MSE_GAIN_BAR and iso_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    beats_smooth = smooth_gain_vs_rtn >= PROBE_MSE_GAIN_BAR and smooth_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    beats_cos = cos_gain_vs_rtn >= PROBE_MSE_GAIN_BAR and cos_gain_vs_isr >= PROBE_MSE_GAIN_BAR
    if conserved_ok and beats_iso and beats_smooth and beats_cos:
        return "PASS"
    return "MIXED" if (conserved_ok and beats_smooth) else "KILL"


def prepare_paired_regime_inputs(
    dim: int,
    n_vectors: int,
    n_probes: int,
    seed: int,
    apply_fwht: bool = False,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    iso_raw, smooth_raw = _generate_probe_suites(dim, n_probes, random.Random(seed + 30303))
    blocks_raw = [_generate_heavy_tailed_block(dim, random.Random(seed + idx)) for idx in range(n_vectors)]
    if not apply_fwht:
        return blocks_raw, iso_raw, smooth_raw
    return (
        [fwht_normalized(b) for b in blocks_raw],
        [fwht_normalized(w) for w in iso_raw],
        [fwht_normalized(w) for w in smooth_raw],
    )


def _evaluate_regime(
    regime_name: str,
    rotated: bool,
    bits: int,
    dim: int,
    n_vectors: int,
    n_probes: int,
    seed: int,
) -> dict[str, Any]:
    rng_isr, rng_pdr = random.Random(seed + 10101), random.Random(seed + 20202)
    source_blocks, iso_probes, smooth_probes = prepare_paired_regime_inputs(dim, n_vectors, n_probes, seed, apply_fwht=rotated)
    methods = ("RTN", "ISR", "PDR")
    iso_sq = {m: [] for m in methods}
    smooth_sq = {m: [] for m in methods}
    cos_err = {m: [] for m in methods}
    sum_err = {m: [] for m in methods}
    pdr_conserved = pdr_pair_ok = 0
    scales: list[float] = []

    for x in source_blocks:
        results = {"RTN": round_rtn(x, bits), "ISR": round_isr(x, bits, rng_isr), "PDR": round_pdr(x, bits, rng_pdr)}
        scales.append(results["PDR"].scale)
        inv = check_conservation_invariant(x, results["PDR"])
        pdr_conserved += int(inv["group_sum_conserved"])
        pdr_pair_ok += int(inv["pair_ulp_bounded"])
        for name, res in results.items():
            sum_err[name].append(abs(math.fsum(res.dequantized) - math.fsum(x)))
            try:
                cos_err[name].append(1.0 - cosine_similarity(x, res.dequantized))
            except ValueError:
                cos_err[name].append(1.0)
            iso_sq[name].extend((dot_product(w, res.dequantized) - dot_product(w, x)) ** 2 for w in iso_probes)
            smooth_sq[name].extend((dot_product(w, res.dequantized) - dot_product(w, x)) ** 2 for w in smooth_probes)

    iso_mse = {k: math.fsum(v) / float(len(v)) for k, v in iso_sq.items()}
    smooth_mse = {k: math.fsum(v) / float(len(v)) for k, v in smooth_sq.items()}
    mean_cos = {k: math.fsum(v) / float(len(v)) for k, v in cos_err.items()}
    mean_sum = {k: math.fsum(v) / float(len(v)) for k, v in sum_err.items()}
    cov_raw = _generate_heavy_tailed_block(dim, random.Random(seed + 40404))
    cov_stats = estimate_pairwise_error_covariance(fwht_normalized(cov_raw) if rotated else cov_raw, bits=bits, trials=128, seed=seed + 50505)

    g_iso_rtn, g_iso_isr = _rel_gain(iso_mse["RTN"], iso_mse["PDR"]), _rel_gain(iso_mse["ISR"], iso_mse["PDR"])
    g_sm_rtn, g_sm_isr = _rel_gain(smooth_mse["RTN"], smooth_mse["PDR"]), _rel_gain(smooth_mse["ISR"], smooth_mse["PDR"])
    g_cos_rtn, g_cos_isr = _rel_gain(mean_cos["RTN"], mean_cos["PDR"]), _rel_gain(mean_cos["ISR"], mean_cos["PDR"])
    conserved_ok = (pdr_conserved == n_vectors) and (pdr_pair_ok == n_vectors)
    verdict = classify_pdr_regime_verdict(conserved_ok, g_iso_rtn, g_iso_isr, g_sm_rtn, g_sm_isr, g_cos_rtn, g_cos_isr)

    return {
        "regime": regime_name,
        "rotated_fwht": rotated,
        "bits": bits,
        "dim": dim,
        "n_vectors": n_vectors,
        "n_probes_per_suite": n_probes,
        "paired_block_seed_base": seed,
        "paired_block_seed_count": n_vectors,
        "mean_scale": round(math.fsum(scales) / float(len(scales)), 8),
        "isotropic_probe_dot_mse": {k: round(v, 8) for k, v in iso_mse.items()},
        "smooth_probe_dot_mse": {k: round(v, 8) for k, v in smooth_mse.items()},
        "mean_cosine_error": {k: round(v, 8) for k, v in mean_cos.items()},
        "mean_abs_group_sum_error": {k: round(v, 8) for k, v in mean_sum.items()},
        "pairwise_error_covariance": {k: round(v, 8) for k, v in cov_stats.items()},
        "pdr_conserved_count": pdr_conserved,
        "pdr_conservation_rate": f"{pdr_conserved}/{n_vectors}",
        "pdr_pair_ulp_bounded_rate": f"{pdr_pair_ok}/{n_vectors}",
        "pdr_iso_mse_gain_vs_rtn_pct": round(g_iso_rtn * 100.0, 3),
        "pdr_iso_mse_gain_vs_isr_pct": round(g_iso_isr * 100.0, 3),
        "pdr_smooth_mse_gain_vs_rtn_pct": round(g_sm_rtn * 100.0, 3),
        "pdr_smooth_mse_gain_vs_isr_pct": round(g_sm_isr * 100.0, 3),
        "pdr_cos_err_gain_vs_rtn_pct": round(g_cos_rtn * 100.0, 3),
        "pdr_cos_err_gain_vs_isr_pct": round(g_cos_isr * 100.0, 3),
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
        for rname, rot in (("Regime_A_raw_heavy_tailed_outlier", False), ("Regime_B_fwht_rotated", True)):
            runs.append(_evaluate_regime(rname, rot, b, d, nv, np_, paired_seed))

    verdicts = {r["verdict"] for r in runs}
    overall = "PASS" if verdicts == {"PASS"} else ("KILL" if verdicts == {"KILL"} else "MIXED")
    by_v = {v: [f"{r['regime']}@{r['bits']}b" for r in runs if r["verdict"] == v] for v in ("PASS", "MIXED", "KILL")}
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
            f"PASS={by_v['PASS']}, MIXED={by_v['MIXED']}, KILL={by_v['KILL']}): "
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
