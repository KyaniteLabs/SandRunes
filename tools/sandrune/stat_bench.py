#!/usr/bin/env python3
"""Pure-stdlib paired interleaved ABBA benchmark runner and exact statistics.

Provides deterministic, dependency-free statistical inference for controlled
single-variable performance comparisons:
  - Interleaved ABBA blocks (A1, B1, B2, A2) canceling linear drift
  - Sample mean, SD (ddof=1), median, IQR, paired block geomean ratio
  - 10,000-resample deterministic paired bootstrap 95% CI
  - Exact two-sided Wilcoxon signed-rank p-value via integer DP
  - Exact two-sided paired Student t-test p-value via incomplete beta CF
  - Holm-Bonferroni step-down multiple-testing correction
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_SEED = 20261226
DEFAULT_BOOT_RESAMPLES = 10_000


def _require_finite_floats(vals: Sequence[float], name: str, *, positive: bool = False) -> list[float]:
    """Validate that every element is a non-bool finite float (and > 0 when positive=True)."""
    out: list[float] = []
    for idx, v in enumerate(vals):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name}[{idx}] must be numeric (non-bool), got {type(v).__name__}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] must be finite, got {v!r}")
        if positive and fv <= 0.0:
            raise ValueError(f"{name}[{idx}] must be > 0, got {v!r}")
        out.append(fv)
    return out


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    """Compute I_x(a, b) for x in [0, 1], a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_ttest_pvalue(a_vals: Sequence[float], b_vals: Sequence[float]) -> tuple[float, float]:
    """Return (t_stat, two_sided_p) for paired samples b - a."""
    n = len(a_vals)
    if n != len(b_vals) or n < 2:
        return 0.0, 1.0
    diffs = [float(b) - float(a) for a, b in zip(a_vals, b_vals)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    if var_d == 0.0:
        if mean_d == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean_d), 0.0
    se = math.sqrt(var_d / n)
    t_stat = mean_d / se
    df = float(n - 1)
    x = df / (df + t_stat * t_stat)
    p = regularized_beta(x, 0.5 * df, 0.5)
    return t_stat, max(0.0, min(1.0, p))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return 1-based average ranks for ties."""
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def wilcoxon_signed_rank_exact(a_vals: Sequence[float], b_vals: Sequence[float]) -> tuple[float, float]:
    """Return (W_plus, exact_two_sided_p) for paired samples b - a.

    Uses exact integer DP over doubled ranks (2 * r_i are exact positive ints,
    handling average tie ranks without floating-point rounding). For m > 60
    non-zero differences, falls back to continuity-corrected normal approx.
    """
    if len(a_vals) != len(b_vals):
        raise ValueError("sample lengths must match")
    fa = _require_finite_floats(a_vals, "a_vals")
    fb = _require_finite_floats(b_vals, "b_vals")
    diffs = [b - a for a, b in zip(fa, fb)]
    return wilcoxon_signed_rank_diffs_exact(diffs)


def wilcoxon_signed_rank_diffs_exact(diffs: Sequence[float]) -> tuple[float, float]:
    """Return (W_plus, exact_two_sided_p) for paired difference array."""
    fdiffs = _require_finite_floats(diffs, "diffs")
    nz = [d for d in fdiffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    abs_nz = [abs(d) for d in nz]
    ranks = _average_ranks(abs_nz)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    total_rank = sum(ranks)
    w_stat = min(w_plus, total_rank - w_plus)

    if m <= 60:
        # Doubled ranks are exact integers because average ranks end in .0 or .5.
        int_ranks = [int(round(2.0 * r)) for r in ranks]
        total_int = sum(int_ranks)
        target_int = int(round(2.0 * w_stat))
        dp = [0] * (total_int + 1)
        dp[0] = 1
        cur_max = 0
        for r in int_ranks:
            for s in range(cur_max, -1, -1):
                dp[s + r] += dp[s]
            cur_max += r
        tail = sum(dp[: target_int + 1])
        denom = 1 << m
        p_two = min(1.0, 2.0 * tail / denom)
        return w_plus, p_two

    # Continuity-corrected normal approximation for large m.
    mu = 0.25 * m * (m + 1)
    # Tie correction sum(t^3 - t) / 48.
    tie_corr = 0.0
    sorted_abs = sorted(abs_nz)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        t = j - i + 1
        if t > 1:
            tie_corr += (t * t * t - t) / 48.0
        i = j + 1
    sigma_sq = m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr
    if sigma_sq <= 0.0:
        return w_plus, 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(sigma_sq)
    if z <= 0.0:
        return w_plus, 1.0
    p = math.erfc(z / math.sqrt(2.0))
    return w_plus, max(0.0, min(1.0, p))


def sign_test_one_sided_gt(diffs: Sequence[float]) -> tuple[int, float]:
    """Exact one-sided sign test for H0: median(diffs) <= 0 vs H1: median(diffs) > 0."""
    fdiffs = _require_finite_floats(diffs, "diffs")
    nz = [d for d in fdiffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return 0, 1.0
    k_pos = sum(1 for d in nz if d > 0.0)
    tail_num = sum(math.comb(m, k) for k in range(k_pos, m + 1))
    return k_pos, min(1.0, max(0.0, tail_num / float(1 << m)))


def wilcoxon_signed_rank_one_sided_gt(diffs: Sequence[float]) -> tuple[float, float]:
    """Return (W_plus, exact_one_sided_p) for H0: median(diffs) <= 0 vs H1: median(diffs) > 0."""
    fdiffs = _require_finite_floats(diffs, "diffs")
    nz = [d for d in fdiffs if d != 0.0]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    abs_nz = [abs(d) for d in nz]
    # All-equal-magnitude ties reduce exactly to the binomial sign test for any m.
    if min(abs_nz) == max(abs_nz):
        ranks = _average_ranks(abs_nz)
        w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
        _, p_sign = sign_test_one_sided_gt(nz)
        return w_plus, p_sign
    ranks = _average_ranks(abs_nz)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    if m <= 60:
        int_ranks = [int(round(2.0 * r)) for r in ranks]
        total_int = sum(int_ranks)
        obs_int = int(round(2.0 * w_plus))
        dp = [0] * (total_int + 1)
        dp[0] = 1
        cur_max = 0
        for r in int_ranks:
            for s in range(cur_max, -1, -1):
                dp[s + r] += dp[s]
            cur_max += r
        tail = sum(dp[obs_int:])
        return w_plus, min(1.0, max(0.0, tail / float(1 << m)))
    mu = 0.25 * m * (m + 1)
    tie_corr = 0.0
    sorted_abs = sorted(abs_nz)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        t = j - i + 1
        if t > 1:
            tie_corr += (t * t * t - t) / 48.0
        i = j + 1
    sigma_sq = m * (m + 1) * (2 * m + 1) / 24.0 - tie_corr
    if sigma_sq <= 0.0:
        return w_plus, 1.0
    z = (w_plus - mu - 0.5) / math.sqrt(sigma_sq)
    return w_plus, min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0))))


def evaluate_non_inferiority_log_ratio(
    a_blocks: Sequence[float],
    b_blocks: Sequence[float],
    *,
    higher_is_better: bool = True,
    floor_ratio: float = 0.990,
    promotion_ratio: float = 1.015,
    alpha: float = 0.05,
    n_resamples: int = DEFAULT_BOOT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate paired observations on direction-normalized log ratios d_i.

    Combines exact one-sided signed-rank and exact one-sided sign tests with
    measured median, geometric mean, and bootstrap CI guards so asymmetric
    outliers cannot certify a regressing candidate as NON_INFERIOR or PROMOTION_ELIGIBLE.
    """
    if len(a_blocks) != len(b_blocks) or len(a_blocks) < 1:
        raise ValueError("a_blocks and b_blocks must be non-empty and equal length")
    if isinstance(floor_ratio, bool) or not isinstance(floor_ratio, (int, float)) or not (math.isfinite(float(floor_ratio)) and float(floor_ratio) > 0.0):
        raise ValueError(f"floor_ratio must be finite and > 0, got {floor_ratio!r}")
    if isinstance(promotion_ratio, bool) or not isinstance(promotion_ratio, (int, float)) or not (math.isfinite(float(promotion_ratio)) and float(promotion_ratio) >= float(floor_ratio)):
        raise ValueError(f"promotion_ratio must be finite and >= floor_ratio, got {promotion_ratio!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (math.isfinite(float(alpha)) and 0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")

    fa = _require_finite_floats(a_blocks, "a_blocks", positive=True)
    fb = _require_finite_floats(b_blocks, "b_blocks", positive=True)
    log_ratios = [
        math.log(b / a) if higher_is_better else math.log(a / b)
        for a, b in zip(fa, fb)
    ]
    floor_log = math.log(floor_ratio)
    promo_log = math.log(promotion_ratio)
    mean_log = sum(log_ratios) / len(log_ratios)
    geomean_speedup = math.exp(mean_log)
    median_log = quantile(sorted(log_ratios), 0.5)
    median_speedup = math.exp(median_log)

    ni_diffs = [d - floor_log for d in log_ratios]
    reg_diffs = [floor_log - d for d in log_ratios]
    promo_diffs = [d - promo_log for d in log_ratios]

    _, p_ni_w = wilcoxon_signed_rank_one_sided_gt(ni_diffs)
    _, p_ni_s = sign_test_one_sided_gt(ni_diffs)
    p_non_inferior = max(p_ni_w, p_ni_s)

    _, p_reg_w = wilcoxon_signed_rank_one_sided_gt(reg_diffs)
    _, p_reg_s = sign_test_one_sided_gt(reg_diffs)
    p_regression = min(p_reg_w, p_reg_s) if (median_speedup < floor_ratio or geomean_speedup < floor_ratio) else max(p_reg_w, p_reg_s)

    _, p_promo_w = wilcoxon_signed_rank_one_sided_gt(promo_diffs)
    _, p_promo_s = sign_test_one_sided_gt(promo_diffs)
    p_promotion = max(p_promo_w, p_promo_s)

    _, p_two_sided = wilcoxon_signed_rank_diffs_exact(log_ratios)

    rng = random.Random(seed)
    n = len(log_ratios)
    boot = sorted(math.exp(sum(log_ratios[rng.randrange(n)] for _ in range(n)) / n) for _ in range(n_resamples))
    ci_lo = quantile(boot, 0.5 * alpha)
    ci_hi = quantile(boot, 1.0 - 0.5 * alpha)

    ni_effects_ok = median_speedup >= floor_ratio and geomean_speedup >= floor_ratio and ci_lo >= floor_ratio
    promo_effects_ok = median_speedup >= promotion_ratio and geomean_speedup >= promotion_ratio and ci_lo >= floor_ratio

    if p_regression < alpha and (median_speedup < floor_ratio or geomean_speedup < floor_ratio):
        verdict = "REGRESSION"
    elif p_promotion < alpha and p_non_inferior < alpha and promo_effects_ok:
        verdict = "PROMOTION_ELIGIBLE"
    elif p_non_inferior < alpha and ni_effects_ok:
        verdict = "NON_INFERIOR"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n_pairs": n,
        "higher_is_better": bool(higher_is_better),
        "floor_ratio": floor_ratio,
        "promotion_ratio": promotion_ratio,
        "alpha": alpha,
        "geomean_speedup": geomean_speedup,
        "median_speedup": median_speedup,
        "mean_log_ratio": mean_log,
        "speedup_ci_low": ci_lo,
        "speedup_ci_high": ci_hi,
        "p_non_inferior": p_non_inferior,
        "p_non_inferior_wilcoxon": p_ni_w,
        "p_non_inferior_sign": p_ni_s,
        "p_regression": p_regression,
        "p_promotion": p_promotion,
        "p_two_sided": p_two_sided,
        "non_inferior": verdict in ("NON_INFERIOR", "PROMOTION_ELIGIBLE"),
        "verdict": verdict,
    }


def mann_whitney_u_exact(a_vals: Sequence[float], b_vals: Sequence[float]) -> tuple[float, float]:
    """Return (U_b, two_sided_p) for independent samples b vs a.

    Uses exact subset-sum integer DP over doubled pooled ranks when n_a + n_b <= 30,
    handling ties without floating-point rounding. Falls back to tie-corrected
    continuity-corrected normal approximation for larger total sample sizes.
    """
    n_a = len(a_vals)
    n_b = len(b_vals)
    if n_a < 1 or n_b < 1:
        return 0.0, 1.0
    combined = [float(x) for x in a_vals] + [float(x) for x in b_vals]
    total_n = n_a + n_b
    ranks = _average_ranks(combined)
    r_b = sum(ranks[n_a:])
    u_b = r_b - 0.5 * n_b * (n_b + 1)

    if total_n <= 30:
        int_ranks = [int(round(2.0 * r)) for r in ranks]
        obs_2rb = int(round(2.0 * r_b))
        mu_2rb = n_b * (total_n + 1)
        obs_dist = abs(obs_2rb - mu_2rb)
        max_sum = sum(sorted(int_ranks, reverse=True)[:n_b])
        dp = [dict() for _ in range(n_b + 1)]
        dp[0][0] = 1
        for r in int_ranks:
            for k in range(n_b - 1, -1, -1):
                cur = dp[k]
                if not cur:
                    continue
                nxt = dp[k + 1]
                for s, cnt in cur.items():
                    ns = s + r
                    nxt[ns] = nxt.get(ns, 0) + cnt
        _ = max_sum
        extreme = sum(cnt for s, cnt in dp[n_b].items() if abs(s - mu_2rb) >= obs_dist)
        total_ways = math.comb(total_n, n_b)
        p_two = min(1.0, extreme / total_ways)
        return u_b, max(0.0, min(1.0, p_two))

    mu_u = 0.5 * n_a * n_b
    tie_sum = 0.0
    sorted_vals = sorted(combined)
    i = 0
    while i < total_n:
        j = i
        while j + 1 < total_n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        t = j - i + 1
        if t > 1:
            tie_sum += t * t * t - t
        i = j + 1
    tie_factor = 1.0 - tie_sum / (total_n * (total_n * total_n - 1)) if total_n > 1 else 1.0
    sigma_sq = (n_a * n_b * (total_n + 1) / 12.0) * tie_factor
    if sigma_sq <= 0.0:
        return u_b, 1.0
    z = (abs(u_b - mu_u) - 0.5) / math.sqrt(sigma_sq)
    if z <= 0.0:
        return u_b, 1.0
    p = math.erfc(z / math.sqrt(2.0))
    return u_b, max(0.0, min(1.0, p))


def welch_ttest_pvalue(a_vals: Sequence[float], b_vals: Sequence[float]) -> tuple[float, float]:
    """Return (t_stat, two_sided_p) for independent samples b - a (Welch-Satterthwaite)."""
    n_a = len(a_vals)
    n_b = len(b_vals)
    if n_a < 2 or n_b < 2:
        return 0.0, 1.0
    fa = [float(x) for x in a_vals]
    fb = [float(x) for x in b_vals]
    ma = statistics.fmean(fa)
    mb = statistics.fmean(fb)
    va = statistics.variance(fa)
    vb = statistics.variance(fb)
    sa = va / n_a
    sb = vb / n_b
    se_sq = sa + sb
    if se_sq == 0.0:
        if mb == ma:
            return 0.0, 1.0
        return math.copysign(math.inf, mb - ma), 0.0
    t_stat = (mb - ma) / math.sqrt(se_sq)
    denom = (sa * sa) / (n_a - 1) + (sb * sb) / (n_b - 1)
    df = (se_sq * se_sq) / denom if denom > 0.0 else float(n_a + n_b - 2)
    x = df / (df + t_stat * t_stat)
    p = regularized_beta(x, 0.5 * df, 0.5)
    return t_stat, max(0.0, min(1.0, p))


def analyze_unpaired_samples(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_resamples: int = DEFAULT_BOOT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Analyze two independent (unpaired) sample arrays (arm B vs baseline arm A)."""
    if len(a_vals) < 2 or len(b_vals) < 2:
        raise ValueError("need at least 2 samples per arm")
    fa = _require_finite_floats(a_vals, "a_vals")
    fb = _require_finite_floats(b_vals, "b_vals")
    stats_a = summary_stats(fa)
    stats_b = summary_stats(fb)
    ratios_ok = stats_a["mean"] > 0.0 and stats_b["mean"] > 0.0 and all(x > 0.0 for x in fa) and all(x > 0.0 for x in fb)
    ratio_of_means = (stats_b["mean"] / stats_a["mean"]) if ratios_ok else float("nan")
    speedup = (ratio_of_means if higher_is_better else (1.0 / ratio_of_means)) if ratios_ok else float("nan")
    rng = random.Random(seed)
    n_a = len(fa)
    n_b = len(fb)
    boot_ratios: list[float] = []
    if ratios_ok:
        for _ in range(n_resamples):
            ma = sum(fa[rng.randrange(n_a)] for _ in range(n_a)) / n_a
            mb = sum(fb[rng.randrange(n_b)] for _ in range(n_b)) / n_b
            boot_ratios.append(mb / ma)
        boot_ratios.sort()
        ci_lo = quantile(boot_ratios, 0.5 * alpha)
        ci_hi = quantile(boot_ratios, 1.0 - 0.5 * alpha)
    else:
        ci_lo = float("nan")
        ci_hi = float("nan")
    u_stat, p_mw = mann_whitney_u_exact(fa, fb)
    t_welch, p_welch = welch_ttest_pvalue(fa, fb)
    verdict_unadj = classify_verdict(
        higher_is_better=higher_is_better,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        p_holm=p_mw,
        alpha=alpha,
    )
    return {
        "n_a": n_a,
        "n_b": n_b,
        "higher_is_better": higher_is_better,
        "a": stats_a,
        "b": stats_b,
        "ratio_of_means": ratio_of_means,
        "speedup_factor": speedup,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "u_stat": u_stat,
        "p_mannwhitney": p_mw,
        "t_stat_welch": t_welch,
        "p_welch_ttest": p_welch,
        "verdict_unadjusted": verdict_unadj,
    }


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile matching NumPy default method='linear'."""
    if not sorted_vals:
        raise ValueError("empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summary_stats(vals: Sequence[float]) -> dict[str, float]:
    """Compute descriptive statistics for a sample list."""
    if not vals:
        raise ValueError("empty sample list")
    fvals = _require_finite_floats(vals, "vals")
    svals = sorted(fvals)
    mean_v = statistics.fmean(fvals)
    sd_v = statistics.stdev(fvals) if len(fvals) >= 2 else 0.0
    med_v = quantile(svals, 0.5)
    q25 = quantile(svals, 0.25)
    q75 = quantile(svals, 0.75)
    return {
        "n": len(fvals),
        "mean": mean_v,
        "sd": sd_v,
        "median": med_v,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "min": svals[0],
        "max": svals[-1],
    }


def paired_bootstrap_ci(
    a_blocks: Sequence[float],
    b_blocks: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Deterministic paired bootstrap CI for geomean(b/a) and mean(b-a)."""
    n = len(a_blocks)
    if n != len(b_blocks) or n < 1:
        raise ValueError("paired blocks must be non-empty and equal length")
    fa = _require_finite_floats(a_blocks, "a_blocks")
    fb = _require_finite_floats(b_blocks, "b_blocks")
    ratios_ok = all(a > 0.0 and b > 0.0 for a, b in zip(fa, fb))
    log_ratios = [math.log(b / a) for a, b in zip(fa, fb)] if ratios_ok else []
    diffs = [b - a for a, b in zip(fa, fb)]
    rng = random.Random(seed)
    boot_diffs: list[float] = []
    boot_geo: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_diffs.append(sum(diffs[i] for i in idxs) / n)
        if ratios_ok:
            boot_geo.append(math.exp(sum(log_ratios[i] for i in idxs) / n))
    boot_diffs.sort()
    lo_q = 0.5 * alpha
    hi_q = 1.0 - 0.5 * alpha
    out = {
        "diff_ci95_low": quantile(boot_diffs, lo_q),
        "diff_ci95_high": quantile(boot_diffs, hi_q),
    }
    if ratios_ok:
        boot_geo.sort()
        out["ratio_ci95_low"] = quantile(boot_geo, lo_q)
        out["ratio_ci95_high"] = quantile(boot_geo, hi_q)
    else:
        out["ratio_ci95_low"] = float("nan")
        out["ratio_ci95_high"] = float("nan")
    return out


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    fp = _require_finite_floats(p_values, "p_values")
    for idx, p_val in enumerate(fp):
        if p_val < 0.0 or p_val > 1.0:
            raise ValueError(f"p_values[{idx}] out of [0, 1]: {p_val!r}")
    indexed = sorted(enumerate(fp), key=lambda pair: pair[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        p_adj = min(1.0, max(0.0, p_val) * factor)
        if p_adj < running_max:
            p_adj = running_max
        running_max = p_adj
        adj[orig_idx] = p_adj
    return adj


def classify_verdict(
    *,
    higher_is_better: bool,
    ci95_low: float,
    ci95_high: float,
    p_holm: float,
    alpha: float = 0.05,
) -> str:
    """Classify paired comparison verdict using Holm-adjusted p and 95% CI."""
    if (
        isinstance(ci95_low, bool)
        or isinstance(ci95_high, bool)
        or isinstance(p_holm, bool)
        or not (math.isfinite(ci95_low) and math.isfinite(ci95_high) and math.isfinite(p_holm))
        or p_holm < 0.0
        or p_holm > 1.0
    ):
        return "INVALID_INPUT"
    if p_holm >= alpha:
        return "NO_SIGNIFICANT_DIFF"
    if higher_is_better:
        if ci95_low > 1.0:
            return "SIGNIFICANT_WIN"
        if ci95_high < 1.0:
            return "SIGNIFICANT_REGRESSION"
        return "NO_SIGNIFICANT_DIFF"
    # Lower is better (latency, RSS, error).
    if ci95_high < 1.0:
        return "SIGNIFICANT_WIN"
    if ci95_low > 1.0:
        return "SIGNIFICANT_REGRESSION"
    return "NO_SIGNIFICANT_DIFF"


def analyze_paired_blocks(
    a_blocks: Sequence[float],
    b_blocks: Sequence[float],
    *,
    higher_is_better: bool = True,
    raw_a: Sequence[float] | None = None,
    raw_b: Sequence[float] | None = None,
    n_resamples: int = DEFAULT_BOOT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Analyze paired ABBA block means (arm B vs baseline arm A)."""
    if len(a_blocks) != len(b_blocks) or len(a_blocks) < 2:
        raise ValueError("need at least 2 equal-length paired blocks")
    fa = _require_finite_floats(a_blocks, "a_blocks")
    fb = _require_finite_floats(b_blocks, "b_blocks")
    if raw_a is not None:
        raw_a = _require_finite_floats(raw_a, "raw_a")
    if raw_b is not None:
        raw_b = _require_finite_floats(raw_b, "raw_b")
    stats_a = summary_stats(raw_a if raw_a is not None else fa)
    stats_b = summary_stats(raw_b if raw_b is not None else fb)
    block_stats_a = summary_stats(fa)
    block_stats_b = summary_stats(fb)
    ratios_ok = all(a > 0.0 and b > 0.0 for a, b in zip(fa, fb))
    if ratios_ok:
        geomean_ratio = math.exp(sum(math.log(b / a) for a, b in zip(fa, fb)) / len(fa))
        speedup = geomean_ratio if higher_is_better else (1.0 / geomean_ratio)
    else:
        geomean_ratio = float("nan")
        speedup = float("nan")
    ci = paired_bootstrap_ci(fa, fb, n_resamples=n_resamples, seed=seed, alpha=alpha)
    w_plus, p_wilcoxon = wilcoxon_signed_rank_exact(fa, fb)
    t_stat, p_ttest = paired_ttest_pvalue(fa, fb)
    verdict_unadj = classify_verdict(
        higher_is_better=higher_is_better,
        ci95_low=ci["ratio_ci95_low"],
        ci95_high=ci["ratio_ci95_high"],
        p_holm=p_wilcoxon,
        alpha=alpha,
    )
    return {
        "n_blocks": len(fa),
        "higher_is_better": higher_is_better,
        "a_blocks": fa,
        "b_blocks": fb,
        "raw_a": [float(x) for x in raw_a] if raw_a is not None else fa,
        "raw_b": [float(x) for x in raw_b] if raw_b is not None else fb,
        "a": stats_a,
        "b": stats_b,
        "a_block_summary": block_stats_a,
        "b_block_summary": block_stats_b,
        "mean_diff_b_minus_a": block_stats_b["mean"] - block_stats_a["mean"],
        "diff_ci95_low": ci["diff_ci95_low"],
        "diff_ci95_high": ci["diff_ci95_high"],
        "geomean_ratio_b_over_a": geomean_ratio,
        "speedup_factor": speedup,
        "ci95_low": ci["ratio_ci95_low"],
        "ci95_high": ci["ratio_ci95_high"],
        "wilcoxon_w_plus": w_plus,
        "p_wilcoxon": p_wilcoxon,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "verdict_unadjusted": verdict_unadj,
    }


def apply_family_holm(records: list[dict[str, Any]], *, p_key: str = "p_wilcoxon", alpha: float = 0.05) -> None:
    """Apply Holm-Bonferroni correction in-place to a family of result dicts."""
    p_vals = [float(r[p_key]) for r in records]
    p_adj = holm_bonferroni(p_vals)
    for rec, ph in zip(records, p_adj):
        rec["p_holm"] = ph
        rec["verdict"] = classify_verdict(
            higher_is_better=bool(rec["higher_is_better"]),
            ci95_low=float(rec["ci95_low"]),
            ci95_high=float(rec["ci95_high"]),
            p_holm=ph,
            alpha=alpha,
        )


def run_abba(
    run_a: Callable[[], float],
    run_b: Callable[[], float],
    *,
    n_blocks: int = 8,
    warmup: int = 2,
    higher_is_better: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute W warmup passes per arm and N paired ABBA blocks (A, B, B, A)."""
    for _ in range(warmup):
        run_a()
        run_b()
    raw_a: list[float] = []
    raw_b: list[float] = []
    a_blocks: list[float] = []
    b_blocks: list[float] = []
    for _ in range(n_blocks):
        a1 = float(run_a())
        b1 = float(run_b())
        b2 = float(run_b())
        a2 = float(run_a())
        raw_a.extend((a1, a2))
        raw_b.extend((b1, b2))
        a_blocks.append(0.5 * (a1 + a2))
        b_blocks.append(0.5 * (b1 + b2))
    return analyze_paired_blocks(
        a_blocks,
        b_blocks,
        higher_is_better=higher_is_better,
        raw_a=raw_a,
        raw_b=raw_b,
        seed=seed,
    )


def abba_blocks_from_samples(samples_a: Sequence[float], samples_b: Sequence[float]) -> tuple[list[float], list[float]]:
    """Collapse interleaved ABBA raw samples [a1, a2, ...] into paired block means."""
    if len(samples_a) != len(samples_b):
        raise ValueError("raw sample counts must match")
    if len(samples_a) % 2 != 0:
        raise ValueError("ABBA samples must have even length (2 per block per arm)")
    a_blocks = [0.5 * (float(samples_a[i]) + float(samples_a[i + 1])) for i in range(0, len(samples_a), 2)]
    b_blocks = [0.5 * (float(samples_b[i]) + float(samples_b[i + 1])) for i in range(0, len(samples_b), 2)]
    return a_blocks, b_blocks


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Analyze paired ABBA benchmark JSON records.")
    parser.add_argument("input_json", type=Path, help="JSON file with list of records containing raw_a/raw_b or a_blocks/b_blocks")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (stdout if omitted)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) else payload
    results: list[dict[str, Any]] = []
    for rec in records:
        if "a_blocks" in rec and "b_blocks" in rec:
            ab, bb = rec["a_blocks"], rec["b_blocks"]
            ra, rb = rec.get("raw_a"), rec.get("raw_b")
        else:
            ra, rb = rec["raw_a"], rec["raw_b"]
            ab, bb = abba_blocks_from_samples(ra, rb)
        out = analyze_paired_blocks(
            ab,
            bb,
            higher_is_better=bool(rec.get("higher_is_better", True)),
            raw_a=ra,
            raw_b=rb,
            seed=args.seed,
        )
        for k, v in rec.items():
            if k not in out:
                out[k] = v
        results.append(out)
    families: dict[str, list[dict[str, Any]]] = {}
    for rec in results:
        fam = str(rec.get("family", "default"))
        families.setdefault(fam, []).append(rec)
    for fam_recs in families.values():
        apply_family_holm(fam_recs)
    text = json.dumps({"results": results}, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
