"""
MoE Routing & Multi-Pass .kloop Repulsion Lab:
  1. topk_baseline: naive top-k routing (hot-spot skew + cross-pass collapse)
  2. cumulative_repulsion: MiniCPM5 cross-pass beta penalty baseline
  3. sinkhorn_2switch: #113 log-domain Sinkhorn scaling + 2-edge swap capacity repair
  4. expander_deepselect: #131 bounded-overlap expander mask + DeepSelect soft-threshold sparsity

Evaluates across N_experts in {16, 32}, top_k=4, T in {4, 8} under skewed Zipfian logits,
reporting retained unpenalized utility, max-to-mean load imbalance, cross-pass expert
diversity, active sparsity, and exact budget/capacity satisfaction.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from ._common import (
    validate_finite_float,
    validate_finite_matrix,
    validate_finite_vector,
    validate_int,
    validate_nonempty_sequence,
    validate_positive_int,
)

DEFAULT_EXPERTS = (16, 32)
DEFAULT_TOP_K = 4
DEFAULT_PASSES = (4, 8)
DEFAULT_BATCH_TOKENS = 64
DEFAULT_SEED = 131113


def _validate_logits_2d(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
    label: str = "logits_t",
) -> tuple[list[list[float]], int]:
    """
    Validate [batch_size][n_experts] finite logits and 1 <= top_k <= n_experts.
    Rejects empty batches, ragged rows, empty expert vectors, bool/NaN/Inf logits,
    and invalid top_k with ValueError.
    """
    rows = validate_finite_matrix(logits_t, label, square=False)
    n_experts = len(rows[0])
    k = validate_positive_int(top_k, "top_k", minimum=1)
    if k > n_experts:
        raise ValueError(f"top_k ({k}) must be <= n_experts ({n_experts})")
    return rows, k


def _validate_logits_3d(
    logits_all: Sequence[Sequence[Sequence[float]]],
    top_k: int,
    label: str = "logits_all",
) -> tuple[list[list[list[float]]], int]:
    """Validate [n_passes][batch_size][n_experts] finite non-ragged logits and top_k."""
    passes_raw = validate_nonempty_sequence(logits_all, label)
    k = validate_positive_int(top_k, "top_k", minimum=1)
    passes: list[list[list[float]]] = []
    expected_shape: tuple[int, int] | None = None
    for t_idx, logits_t in enumerate(passes_raw):
        rows, _ = _validate_logits_2d(logits_t, k, f"{label}[{t_idx}]")
        shape = (len(rows), len(rows[0]))
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError(
                f"{label}[{t_idx}] shape {shape} != expected {expected_shape}"
            )
        passes.append(rows)
    return passes, k


def _logsumexp(vals: Sequence[float]) -> float:
    v_list = validate_nonempty_sequence(vals, "vals")
    m = max(v_list)
    if not math.isfinite(m):
        raise ValueError(f"non-finite max in _logsumexp: {m!r}")
    terms: list[float] = []
    for v in v_list:
        if not math.isfinite(v):
            raise ValueError(f"non-finite element in _logsumexp: {v!r}")
        diff = v - m
        terms.append(0.0 if diff == -math.inf else math.exp(diff))
    s = math.fsum(terms)
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"non-finite logsumexp accumulator: {s!r}")
    out = m + math.log(s)
    if not math.isfinite(out):
        raise ValueError(f"non-finite logsumexp output: {out!r}")
    return out


def _softmax_subset(logits: Sequence[float], indices: Sequence[int]) -> list[float]:
    row = validate_finite_vector(logits, "logits", min_len=1)
    idx_list = validate_nonempty_sequence(indices, "indices")
    n_exp = len(row)
    vals: list[float] = []
    for idx in idx_list:
        i = validate_positive_int(idx, "index", minimum=0)
        if i >= n_exp:
            raise ValueError(f"index {i} out of bounds for n_experts={n_exp}")
        vals.append(row[i])
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        raise ValueError("non-finite softmax denominator")
    return [e / denom for e in exps]


def _generate_zipf_batch_logits(
    n_experts: int,
    n_passes: int,
    batch_tokens: int,
    seed: int,
    zipf_scale: float = 2.6,
    zipf_power: float = 0.75,
) -> list[list[list[float]]]:
    """Generate deterministic [T][B][N] Zipf-skewed router logits."""
    rng = random.Random(seed)
    zipf_bias = [
        zipf_scale * (1.0 / ((float(e) + 1.0) ** zipf_power)) - 0.8
        for e in range(n_experts)
    ]
    token_affinity = [
        [rng.gauss(0.0, 0.45) for _ in range(n_experts)]
        for _ in range(batch_tokens)
    ]
    logits: list[list[list[float]]] = []
    for _ in range(n_passes):
        pass_rows: list[list[float]] = []
        for b in range(batch_tokens):
            row = [
                zipf_bias[e] + token_affinity[b][e] + rng.gauss(0.0, 0.12)
                for e in range(n_experts)
            ]
            pass_rows.append(row)
        logits.append(pass_rows)
    return logits


def _build_expander_mask(
    n_experts: int,
    token_idx: int,
    pass_idx: int,
    degree: int,
) -> list[int]:
    """
    Deterministic d-regular circulant expander candidate set E(t, b) subset of [0..N-1].

    Each pass shifts the circulant anchor by an odd coprime stride across tokens and
    passes so every expert receives exact uniform candidate frequency B * degree / N
    while limiting cross-pass overlap.
    """
    # Distinct coprime-spaced offsets on Z_N (first `degree` distinct residues)
    offsets_pool = [0, 1, 3, 7, 12, 5, 10, 15, 2, 9, 14, 21]
    offsets: list[int] = []
    for off in offsets_pool:
        r = off % n_experts
        if r not in offsets:
            offsets.append(r)
        if len(offsets) == degree:
            break
    cur = 0
    while len(offsets) < degree:
        if cur not in offsets:
            offsets.append(cur)
        cur = (cur + 1) % n_experts

    pass_shift = (pass_idx * (degree - 1 + (n_experts // 4))) % n_experts
    anchor = (token_idx + pass_shift) % n_experts
    return [(anchor + off) % n_experts for off in offsets]


def _route_topk_baseline(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    sel: list[list[int]] = []
    wts: list[list[float]] = []
    for row in rows:
        ranked = sorted(range(len(row)), key=lambda e: (-row[e], e))[:k]
        sel.append(ranked)
        wts.append(_softmax_subset(row, ranked))
    return sel, wts


def _route_cumulative_repulsion(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
    cum_counts: list[list[int]],
    beta: float = 0.85,
) -> tuple[list[list[int]], list[list[float]]]:
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    bf = validate_finite_float(beta, "beta")
    batch_size = len(rows)
    n_experts = len(rows[0])
    if len(cum_counts) != batch_size or any(len(c) != n_experts for c in cum_counts):
        raise ValueError(
            f"cum_counts shape must match ({batch_size}, {n_experts})"
        )
    sel: list[list[int]] = []
    wts: list[list[float]] = []
    for b, row in enumerate(rows):
        penalized = [row[e] - bf * float(cum_counts[b][e]) for e in range(n_experts)]
        ranked = sorted(range(n_experts), key=lambda e: (-penalized[e], e))[:k]
        for e in ranked:
            cum_counts[b][e] += 1
        sel.append(ranked)
        wts.append(_softmax_subset(row, ranked))
    return sel, wts


def _route_sinkhorn_2switch(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
    n_iters: int = 20,
    tau: float = 1.0,
) -> tuple[list[list[int]], list[list[float]], int]:
    """
    #113 Log-domain Sinkhorn doubly-stochastic logit scaling + bounded 2-edge swap capacity repair.
    """
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    iters = validate_positive_int(n_iters, "n_iters", minimum=1)
    tau_f = validate_finite_float(tau, "tau")
    if tau_f <= 0.0:
        raise ValueError(f"tau must be > 0.0, got {tau_f!r}")

    batch_size = len(rows)
    n_experts = len(rows[0])
    log_row_target = math.log(float(k))
    log_col_target = math.log(float(batch_size * k) / float(n_experts))

    max_abs = max(abs(x) for row in rows for x in row)
    # Rescale extreme finite logits into a safe Sinkhorn dynamic range while preserving rank geometry
    if max_abs > 0.0 and (max_abs / tau_f > 1e100 or not math.isfinite(max_abs / tau_f)):
        norm_scale = max_abs / 1e6
        scaled = [[(rows[b][e] / norm_scale) for e in range(n_experts)] for b in range(batch_size)]
    else:
        scaled = [[rows[b][e] / tau_f for e in range(n_experts)] for b in range(batch_size)]
    for _ in range(iters):
        for b in range(batch_size):
            lse = _logsumexp(scaled[b])
            shift = lse - log_row_target
            for e in range(n_experts):
                updated = scaled[b][e] - shift
                if not math.isfinite(updated):
                    updated = -1e100 if updated < 0.0 else 1e100
                scaled[b][e] = max(-1e100, min(1e100, updated))
        for e in range(n_experts):
            col = [scaled[b][e] for b in range(batch_size)]
            lse = _logsumexp(col)
            shift = lse - log_col_target
            for b in range(batch_size):
                updated = scaled[b][e] - shift
                if not math.isfinite(updated):
                    updated = -1e100 if updated < 0.0 else 1e100
                scaled[b][e] = max(-1e100, min(1e100, updated))

    for b in range(batch_size):
        for e in range(n_experts):
            if not math.isfinite(scaled[b][e]):
                raise ValueError(f"Non-finite Sinkhorn intermediate at ({b}, {e}): {scaled[b][e]!r}")

    sel: list[list[int]] = []
    loads = [0] * n_experts
    for b in range(batch_size):
        ranked = sorted(range(n_experts), key=lambda e: (-scaled[b][e], e))[:k]
        sel.append(ranked)
        for e in ranked:
            loads[e] += 1

    cap = math.ceil(float(batch_size * k) / float(n_experts))
    swaps_done = 0
    max_swaps = batch_size * k

    while swaps_done < max_swaps:
        over = [e for e in range(n_experts) if loads[e] > cap]
        under = [e for e in range(n_experts) if loads[e] < cap]
        if not over or not under:
            break
        best_cost = math.inf
        best_move: tuple[int, int, int] | None = None
        over_set = set(over)
        for b in range(batch_size):
            sel_b = sel[b]
            sel_set = set(sel_b)
            cand_over = [e for e in sel_b if e in over_set]
            if not cand_over:
                continue
            cand_under = [e for e in under if e not in sel_set]
            if not cand_under:
                continue
            for eo in cand_over:
                for eu in cand_under:
                    cost = 0.5 * rows[b][eo] - 0.5 * rows[b][eu]
                    if cost < best_cost:
                        best_cost = cost
                        best_move = (b, eo, eu)
        if best_move is None:
            break
        b_mv, eo_mv, eu_mv = best_move
        idx = sel[b_mv].index(eo_mv)
        sel[b_mv][idx] = eu_mv
        loads[eo_mv] -= 1
        loads[eu_mv] += 1
        swaps_done += 1

    wts = [_softmax_subset(rows[b], sel[b]) for b in range(batch_size)]
    return sel, wts, swaps_done


def _route_expander_deepselect(
    logits_t: Sequence[Sequence[float]],
    pass_idx: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    """
    #131 Bounded-overlap expander mask + DeepSelect adaptive soft-threshold sparsity.
    """
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    p_idx = validate_positive_int(pass_idx, "pass_idx", minimum=0)
    n_experts = len(rows[0])
    degree = min(n_experts, k + 2 if n_experts <= 16 else k + 4)
    sel: list[list[int]] = []
    wts: list[list[float]] = []

    for b, row in enumerate(rows):
        cand = _build_expander_mask(n_experts, b, p_idx, degree)
        ranked = sorted(cand, key=lambda e: (-row[e], e))
        top_cands = ranked[:k]
        # Scale large logits into [-1, 1] before fsum averaging to prevent intermediate overflow
        max_abs_top = max(abs(row[e]) for e in top_cands)
        inv_scale = (1.0 / max_abs_top) if max_abs_top > 1e150 else 1.0
        scaled_top = {e: row[e] * inv_scale for e in top_cands}
        kth_val = scaled_top[top_cands[-1]]
        mean_top = math.fsum(scaled_top[e] for e in top_cands) / float(len(top_cands))
        # Adaptive DeepSelect soft threshold prunes low-margin experts inside budget <= top_k
        half_diff = 0.5 * mean_top - 0.5 * kth_val
        tau = kth_val + 0.70 * max(0.0, half_diff)
        kept = [e for e in top_cands if scaled_top[e] > tau]
        if not kept:
            kept = [top_cands[0]]
        raw_act = [max(0.0, scaled_top[e] - tau) for e in kept]
        act_sum = math.fsum(raw_act)
        if not math.isfinite(act_sum):
            raise ValueError(f"Non-finite DeepSelect activation sum: {act_sum!r}")
        if act_sum <= 1e-12:
            w = _softmax_subset(row, kept)
        else:
            w = [v / act_sum for v in raw_act]
        sel.append(kept)
        wts.append(w)
    return sel, wts


def _compute_retained_utility_ratio(
    row: Sequence[float],
    min_r: float,
    span: float,
    oracle_idx: Sequence[int],
    oracle_w: Sequence[float],
    chosen: Sequence[int],
    chosen_w: Sequence[float],
) -> float:
    """Compute actual_u / oracle_u safely without float64 span or sum overflow."""
    if math.isfinite(span):
        oracle_u = math.fsum(w * (row[e] - min_r) for e, w in zip(oracle_idx, oracle_w))
        actual_u = math.fsum(w * (row[e] - min_r) for e, w in zip(chosen, chosen_w))
        if math.isfinite(oracle_u) and math.isfinite(actual_u):
            ratio = actual_u / oracle_u if oracle_u > 1e-12 else 1.0
            if not math.isfinite(ratio):
                raise ValueError(f"Non-finite utility ratio: {ratio!r}")
            return ratio

    scale = max(abs(x) for x in row)
    if scale <= 0.0 or not math.isfinite(scale):
        return 1.0
    oracle_u_scaled = math.fsum(
        w * (0.5 * (row[e] / scale) - 0.5 * (min_r / scale))
        for e, w in zip(oracle_idx, oracle_w)
    )
    actual_u_scaled = math.fsum(
        w * (0.5 * (row[e] / scale) - 0.5 * (min_r / scale))
        for e, w in zip(chosen, chosen_w)
    )
    if not (math.isfinite(oracle_u_scaled) and math.isfinite(actual_u_scaled)):
        raise ValueError(
            f"Non-finite scaled utility: oracle={oracle_u_scaled!r}, actual={actual_u_scaled!r}"
        )
    ratio = actual_u_scaled / oracle_u_scaled if oracle_u_scaled > 0.0 else 1.0
    if not math.isfinite(ratio):
        raise ValueError(f"Non-finite scaled utility ratio: {ratio!r}")
    return ratio


def _score_router(
    router_name: str,
    logits_all: Sequence[Sequence[Sequence[float]]],
    top_k: int,
) -> dict[str, Any]:
    """Evaluate one router over all T passes and B tokens."""
    passes, k = _validate_logits_3d(logits_all, top_k, "logits_all")
    n_passes = len(passes)
    batch_size = len(passes[0])
    n_experts = len(passes[0][0])
    cap = math.ceil(float(batch_size * k) / float(n_experts))

    cum_counts = [[0] * n_experts for _ in range(batch_size)]
    global_loads = [0] * n_experts
    token_visited: list[set[int]] = [set() for _ in range(batch_size)]
    utility_ratios: list[float] = []
    active_ks: list[int] = []
    budget_ok = 0
    total_decisions = n_passes * batch_size
    cap_violations = 0
    swaps_total = 0

    for t in range(n_passes):
        logits_t = passes[t]
        if router_name == "topk_baseline":
            sel, wts = _route_topk_baseline(logits_t, k)
        elif router_name == "cumulative_repulsion":
            sel, wts = _route_cumulative_repulsion(logits_t, k, cum_counts, beta=0.85)
        elif router_name == "sinkhorn_2switch":
            sel, wts, swaps = _route_sinkhorn_2switch(logits_t, k)
            swaps_total += swaps
        elif router_name == "expander_deepselect":
            sel, wts = _route_expander_deepselect(logits_t, t, k)
        else:
            raise ValueError(f"Unknown router: {router_name}")

        pass_loads = [0] * n_experts
        for b in range(batch_size):
            row = logits_t[b]
            min_r = min(row)
            max_r = max(row)
            span = max_r - min_r
            oracle_idx = sorted(range(n_experts), key=lambda e: (-row[e], e))[:k]
            oracle_w = _softmax_subset(row, oracle_idx)

            chosen = sel[b]
            chosen_w = wts[b]
            if len(chosen) != len(chosen_w):
                raise ValueError(
                    f"router {router_name}: len(chosen)={len(chosen)} != len(chosen_w)={len(chosen_w)}"
                )
            if 1 <= len(chosen) <= k and len(set(chosen)) == len(chosen):
                budget_ok += 1
            active_ks.append(len(chosen))
            for e in chosen:
                pass_loads[e] += 1
                global_loads[e] += 1
                token_visited[b].add(e)

            ratio = _compute_retained_utility_ratio(
                row=row,
                min_r=min_r,
                span=span,
                oracle_idx=oracle_idx,
                oracle_w=oracle_w,
                chosen=chosen,
                chosen_w=chosen_w,
            )
            utility_ratios.append(ratio)

        for ld in pass_loads:
            if ld > cap:
                cap_violations += 1

    mean_load = math.fsum(global_loads) / float(n_experts)
    max_to_mean = float(max(global_loads)) / mean_load if mean_load > 0.0 else 1.0
    mean_unique = math.fsum(float(len(s)) for s in token_visited) / float(batch_size)
    max_possible_unique = float(min(n_experts, n_passes * k))
    retained_utility_ratio = validate_finite_float(
        math.fsum(utility_ratios) / float(len(utility_ratios)),
        "retained_utility_ratio",
    )
    max_to_mean = validate_finite_float(max_to_mean, "max_to_mean_load_imbalance")
    mean_unique = validate_finite_float(mean_unique, "mean_unique_experts_per_token")
    unique_cov = validate_finite_float(
        mean_unique / max_possible_unique,
        "unique_expert_coverage_ratio",
    )
    mean_active_k = validate_finite_float(
        math.fsum(active_ks) / float(len(active_ks)),
        "mean_active_k",
    )

    return {
        "router": router_name,
        "retained_utility_ratio": round(retained_utility_ratio, 6),
        "max_to_mean_load_imbalance": round(max_to_mean, 4),
        "mean_unique_experts_per_token": round(mean_unique, 4),
        "unique_expert_coverage_ratio": round(unique_cov, 4),
        "mean_active_k": round(mean_active_k, 4),
        "budget_satisfied_rate": f"{budget_ok}/{total_decisions}",
        "capacity_violated_expert_passes": cap_violations,
        "repair_swaps_total": swaps_total,
    }


def route_topk_baseline(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    """Public validated naive top-k router."""
    return _route_topk_baseline(logits_t, top_k)


def route_sinkhorn_2switch(
    logits_t: Sequence[Sequence[float]],
    top_k: int,
    n_iters: int = 20,
    tau: float = 1.0,
) -> tuple[list[list[int]], list[list[float]], int]:
    """Public validated #113 Sinkhorn + 2-edge swap capacity repair router."""
    return _route_sinkhorn_2switch(logits_t, top_k, n_iters=n_iters, tau=tau)


def route_expander_deepselect(
    logits_t: Sequence[Sequence[float]],
    pass_idx: int,
    top_k: int,
) -> tuple[list[list[int]], list[list[float]]]:
    """Public validated #131 Expander + DeepSelect adaptive sparsity router."""
    return _route_expander_deepselect(logits_t, pass_idx, top_k)


def score_router(
    router_name: str,
    logits_all: Sequence[Sequence[Sequence[float]]],
    top_k: int,
) -> dict[str, Any]:
    """Public validated router scorer across T passes and B tokens."""
    return _score_router(router_name, logits_all, top_k)


def _evaluate_config(
    n_experts: int,
    n_passes: int,
    top_k: int,
    batch_tokens: int,
    seed: int,
) -> dict[str, Any]:
    logits_all = _generate_zipf_batch_logits(n_experts, n_passes, batch_tokens, seed)
    routers = (
        "topk_baseline",
        "cumulative_repulsion",
        "sinkhorn_2switch",
        "expander_deepselect",
    )
    metrics = {r: _score_router(r, logits_all, top_k) for r in routers}

    base = metrics["topk_baseline"]
    rep = metrics["cumulative_repulsion"]
    sink = metrics["sinkhorn_2switch"]
    exp_ds = metrics["expander_deepselect"]

    sink_ok = (
        sink["capacity_violated_expert_passes"] == 0
        and sink["max_to_mean_load_imbalance"] <= 1.05
        and sink["retained_utility_ratio"] >= 0.80
    )
    exp_ok = (
        exp_ds["max_to_mean_load_imbalance"] < 0.75 * base["max_to_mean_load_imbalance"]
        and exp_ds["mean_unique_experts_per_token"] > base["mean_unique_experts_per_token"]
        and exp_ds["mean_active_k"] < float(top_k)
        and exp_ds["retained_utility_ratio"] >= 0.75
    )

    if sink_ok and exp_ok:
        verdict = "PASS"
    elif sink_ok or (
        exp_ds["max_to_mean_load_imbalance"] < 0.75 * base["max_to_mean_load_imbalance"]
        and exp_ds["mean_unique_experts_per_token"] > base["mean_unique_experts_per_token"]
    ):
        verdict = "MIXED"
    else:
        verdict = "KILL"

    return {
        "n_experts": n_experts,
        "top_k": top_k,
        "n_passes": n_passes,
        "batch_tokens": batch_tokens,
        "routers": [base, rep, sink, exp_ds],
        "sinkhorn_2switch_gate_pass": sink_ok,
        "expander_deepselect_gate_pass": exp_ok,
        "verdict": verdict,
    }


def run_benchmark(
    experts_list: Sequence[int] = DEFAULT_EXPERTS,
    passes_list: Sequence[int] = DEFAULT_PASSES,
    top_k: int = DEFAULT_TOP_K,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run MoE Routing & Multi-Pass .kloop Repulsion comparison across (N, T) grid."""
    k = validate_positive_int(top_k, "top_k", minimum=1)
    b = validate_positive_int(batch_tokens, "batch_tokens", minimum=8)
    seed_i = validate_int(seed, "seed")
    experts_seq = validate_nonempty_sequence(experts_list, "experts_list")
    passes_seq = validate_nonempty_sequence(passes_list, "passes_list")
    _ = validate_finite_float(0.85, "beta")

    runs: list[dict[str, Any]] = []
    for n_exp in experts_seq:
        ne = validate_positive_int(n_exp, "n_experts", minimum=k + 2)
        for t_pass in passes_seq:
            tp = validate_positive_int(t_pass, "n_passes", minimum=1)
            runs.append(
                _evaluate_config(
                    n_experts=ne,
                    n_passes=tp,
                    top_k=k,
                    batch_tokens=b,
                    seed=seed_i + ne * 100 + tp,
                )
            )

    v_set = {r["verdict"] for r in runs}
    if v_set == {"PASS"}:
        overall = "PASS"
    elif v_set == {"KILL"}:
        overall = "KILL"
    else:
        overall = "MIXED"

    by_cfg = [{r["router"]: r for r in cfg["routers"]} for cfg in runs]
    sink_viols = sum(m["sinkhorn_2switch"]["capacity_violated_expert_passes"] for m in by_cfg)
    sink_imbals = [m["sinkhorn_2switch"]["max_to_mean_load_imbalance"] for m in by_cfg]
    sink_utils = [m["sinkhorn_2switch"]["retained_utility_ratio"] for m in by_cfg]
    base_imbals = [m["topk_baseline"]["max_to_mean_load_imbalance"] for m in by_cfg]
    rep_uniqs = [m["cumulative_repulsion"]["mean_unique_experts_per_token"] for m in by_cfg]
    exp_ks = [m["expander_deepselect"]["mean_active_k"] for m in by_cfg]
    exp_utils = [m["expander_deepselect"]["retained_utility_ratio"] for m in by_cfg]
    sink_passes = sum(1 for cfg in runs if cfg["sinkhorn_2switch_gate_pass"])
    exp_passes = sum(1 for cfg in runs if cfg["expander_deepselect_gate_pass"])

    return {
        "prototype_id": "wave1_routing_topk_lab",
        "axis": "AXIS_3_MOE_ROUTING_AND_CAPACITY_BALANCE",
        "pre_registered_bar": {
            "sinkhorn_2switch": "0 capacity violations, max_to_mean <= 1.05, retained utility >= 0.80",
            "expander_deepselect": "imbalance < 0.75x baseline, diversity > baseline, mean_active_k < top_k, retained utility >= 0.75",
        },
        "runs": runs,
        "overall_verdict": overall,
        "summary": (
            f"Overall {overall} across {len(runs)} configs (k={k}, B={b}): "
            f"sinkhorn_2switch gate {sink_passes}/{len(runs)} pass, {sink_viols} capacity violations, "
            f"max/mean [{min(sink_imbals):.4f}x, {max(sink_imbals):.4f}x] vs baseline [{min(base_imbals):.4f}x, {max(base_imbals):.4f}x], "
            f"utility [{min(sink_utils):.4f}, {max(sink_utils):.4f}]; "
            f"cumulative_repulsion mean unique [{min(rep_uniqs):.2f}, {max(rep_uniqs):.2f}]; "
            f"expander_deepselect gate {exp_passes}/{len(runs)} pass, k_eff [{min(exp_ks):.2f}, {max(exp_ks):.2f}], "
            f"utility [{min(exp_utils):.4f}, {max(exp_utils):.4f}]."
        ),
    }
