"""MoE Routing & Multi-Pass .kloop Repulsion Lab."""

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
_EXPANDER_OFFSETS = (0, 1, 3, 7, 12, 5, 10, 15, 2, 9, 14, 21)


def _validate_logits_2d(logits_t: Sequence[Sequence[float]], top_k: int, label: str = "logits_t") -> tuple[list[list[float]], int]:
    rows = validate_finite_matrix(logits_t, label, square=False)
    n_experts = len(rows[0])
    k = validate_positive_int(top_k, "top_k", minimum=1)
    if k > n_experts:
        raise ValueError(f"top_k ({k}) must be <= n_experts ({n_experts})")
    return rows, k


def _validate_logits_3d(logits_all: Sequence[Sequence[Sequence[float]]], top_k: int, label: str = "logits_all") -> tuple[list[list[list[float]]], int]:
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
            raise ValueError(f"{label}[{t_idx}] shape {shape} != expected {expected_shape}")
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
    n_exp = len(row)
    vals: list[float] = []
    for idx in validate_nonempty_sequence(indices, "indices"):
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


def _clamp_sinkhorn(val: float) -> float:
    if not math.isfinite(val):
        return -1e100 if val < 0.0 else 1e100
    return max(-1e100, min(1e100, val))


def _generate_zipf_batch_logits(
    n_experts: int, n_passes: int, batch_tokens: int, seed: int, zipf_scale: float = 2.6, zipf_power: float = 0.75
) -> list[list[list[float]]]:
    rng = random.Random(seed)
    zipf_bias = [zipf_scale / ((float(e) + 1.0) ** zipf_power) - 0.8 for e in range(n_experts)]
    tok_aff = [[rng.gauss(0.0, 0.45) for _ in range(n_experts)] for _ in range(batch_tokens)]
    return [
        [[zipf_bias[e] + tok_aff[b][e] + rng.gauss(0.0, 0.12) for e in range(n_experts)] for b in range(batch_tokens)]
        for _ in range(n_passes)
    ]


def _build_expander_mask(n_experts: int, token_idx: int, pass_idx: int, degree: int) -> list[int]:
    offsets: list[int] = []
    for off in _EXPANDER_OFFSETS:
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
    anchor = (token_idx + (pass_idx * (degree - 1 + (n_experts // 4))) % n_experts) % n_experts
    return [(anchor + off) % n_experts for off in offsets]


def route_topk_baseline(logits_t: Sequence[Sequence[float]], top_k: int) -> tuple[list[list[int]], list[list[float]]]:
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    sel = [sorted(range(len(row)), key=lambda e: (-row[e], e))[:k] for row in rows]
    return sel, [_softmax_subset(row, idx) for row, idx in zip(rows, sel)]


def _route_cumulative_repulsion(
    logits_t: Sequence[Sequence[float]], top_k: int, cum_counts: list[list[int]], beta: float = 0.85
) -> tuple[list[list[int]], list[list[float]]]:
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    bf = validate_finite_float(beta, "beta")
    batch_size, n_experts = len(rows), len(rows[0])
    if len(cum_counts) != batch_size or any(len(c) != n_experts for c in cum_counts):
        raise ValueError(f"cum_counts shape must match ({batch_size}, {n_experts})")
    sel: list[list[int]] = []
    wts: list[list[float]] = []
    for b, row in enumerate(rows):
        pen = [row[e] - bf * float(cum_counts[b][e]) for e in range(n_experts)]
        ranked = sorted(range(n_experts), key=lambda e: (-pen[e], e))[:k]
        for e in ranked:
            cum_counts[b][e] += 1
        sel.append(ranked)
        wts.append(_softmax_subset(row, ranked))
    return sel, wts


def route_sinkhorn_2switch(
    logits_t: Sequence[Sequence[float]], top_k: int, n_iters: int = 20, tau: float = 1.0
) -> tuple[list[list[int]], list[list[float]], int]:
    """#113 Log-domain Sinkhorn doubly-stochastic logit scaling + bounded 2-edge swap capacity repair."""
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    iters = validate_positive_int(n_iters, "n_iters", minimum=1)
    tau_f = validate_finite_float(tau, "tau")
    if tau_f <= 0.0:
        raise ValueError(f"tau must be > 0.0, got {tau_f!r}")
    batch_size, n_experts = len(rows), len(rows[0])
    log_row_t = math.log(float(k))
    log_col_t = math.log(float(batch_size * k) / float(n_experts))
    max_abs = max(abs(x) for row in rows for x in row)
    denom = (max_abs / 1e6) if (max_abs > 0.0 and (max_abs / tau_f > 1e100 or not math.isfinite(max_abs / tau_f))) else tau_f
    scaled = [[rows[b][e] / denom for e in range(n_experts)] for b in range(batch_size)]
    for _ in range(iters):
        for b in range(batch_size):
            shift = _logsumexp(scaled[b]) - log_row_t
            scaled[b] = [_clamp_sinkhorn(scaled[b][e] - shift) for e in range(n_experts)]
        for e in range(n_experts):
            shift = _logsumexp([scaled[b][e] for b in range(batch_size)]) - log_col_t
            for b in range(batch_size):
                scaled[b][e] = _clamp_sinkhorn(scaled[b][e] - shift)
    sel: list[list[int]] = []
    loads = [0] * n_experts
    for b in range(batch_size):
        ranked = sorted(range(n_experts), key=lambda e: (-scaled[b][e], e))[:k]
        sel.append(ranked)
        for e in ranked:
            loads[e] += 1
    cap = math.ceil(float(batch_size * k) / float(n_experts))
    swaps_done = 0
    while swaps_done < batch_size * k:
        over_set = {e for e in range(n_experts) if loads[e] > cap}
        under = [e for e in range(n_experts) if loads[e] < cap]
        if not over_set or not under:
            break
        best_cost = math.inf
        best_move: tuple[int, int, int] | None = None
        for b in range(batch_size):
            sel_b = sel[b]
            sel_set = set(sel_b)
            cand_over = [e for e in sel_b if e in over_set]
            cand_under = [e for e in under if e not in sel_set]
            if not cand_over or not cand_under:
                continue
            for eo in cand_over:
                for eu in cand_under:
                    cost = 0.5 * rows[b][eo] - 0.5 * rows[b][eu]
                    if cost < best_cost:
                        best_cost, best_move = cost, (b, eo, eu)
        if best_move is None:
            break
        b_mv, eo_mv, eu_mv = best_move
        sel[b_mv][sel[b_mv].index(eo_mv)] = eu_mv
        loads[eo_mv] -= 1
        loads[eu_mv] += 1
        swaps_done += 1
    return sel, [_softmax_subset(rows[b], sel[b]) for b in range(batch_size)], swaps_done


def route_expander_deepselect(
    logits_t: Sequence[Sequence[float]], pass_idx: int, top_k: int
) -> tuple[list[list[int]], list[list[float]]]:
    """#131 Bounded-overlap expander mask + DeepSelect adaptive soft-threshold sparsity."""
    rows, k = _validate_logits_2d(logits_t, top_k, "logits_t")
    p_idx = validate_positive_int(pass_idx, "pass_idx", minimum=0)
    n_experts = len(rows[0])
    degree = min(n_experts, k + (2 if n_experts <= 16 else 4))
    sel: list[list[int]] = []
    wts: list[list[float]] = []
    for b, row in enumerate(rows):
        top_cands = sorted(_build_expander_mask(n_experts, b, p_idx, degree), key=lambda e: (-row[e], e))[:k]
        max_abs_top = max(abs(row[e]) for e in top_cands)
        inv_scale = (1.0 / max_abs_top) if max_abs_top > 1e150 else 1.0
        scaled_top = {e: row[e] * inv_scale for e in top_cands}
        kth_val = scaled_top[top_cands[-1]]
        mean_top = math.fsum(scaled_top.values()) / float(len(top_cands))
        tau = kth_val + 0.70 * max(0.0, 0.5 * mean_top - 0.5 * kth_val)
        kept = [e for e in top_cands if scaled_top[e] > tau] or [top_cands[0]]
        raw_act = [max(0.0, scaled_top[e] - tau) for e in kept]
        act_sum = math.fsum(raw_act)
        if not math.isfinite(act_sum):
            raise ValueError(f"Non-finite DeepSelect activation sum: {act_sum!r}")
        sel.append(kept)
        wts.append(_softmax_subset(row, kept) if act_sum <= 1e-12 else [v / act_sum for v in raw_act])
    return sel, wts


_route_topk_baseline = route_topk_baseline
_route_sinkhorn_2switch = route_sinkhorn_2switch
_route_expander_deepselect = route_expander_deepselect


def _compute_retained_utility_ratio(
    row: Sequence[float],
    min_r: float,
    span: float,
    oracle_idx: Sequence[int],
    oracle_w: Sequence[float],
    chosen: Sequence[int],
    chosen_w: Sequence[float],
) -> float:
    if math.isfinite(span):
        ou = math.fsum(w * (row[e] - min_r) for e, w in zip(oracle_idx, oracle_w))
        au = math.fsum(w * (row[e] - min_r) for e, w in zip(chosen, chosen_w))
        if math.isfinite(ou) and math.isfinite(au):
            ratio = au / ou if ou > 1e-12 else 1.0
            if not math.isfinite(ratio):
                raise ValueError(f"Non-finite utility ratio: {ratio!r}")
            return ratio
    scale = max(abs(x) for x in row)
    if scale <= 0.0 or not math.isfinite(scale):
        return 1.0
    ou_s = math.fsum(w * (0.5 * (row[e] / scale) - 0.5 * (min_r / scale)) for e, w in zip(oracle_idx, oracle_w))
    au_s = math.fsum(w * (0.5 * (row[e] / scale) - 0.5 * (min_r / scale)) for e, w in zip(chosen, chosen_w))
    if not (math.isfinite(ou_s) and math.isfinite(au_s)):
        raise ValueError(f"Non-finite scaled utility: oracle={ou_s!r}, actual={au_s!r}")
    ratio = au_s / ou_s if ou_s > 0.0 else 1.0
    if not math.isfinite(ratio):
        raise ValueError(f"Non-finite scaled utility ratio: {ratio!r}")
    return ratio


def score_router(router_name: str, logits_all: Sequence[Sequence[Sequence[float]]], top_k: int) -> dict[str, Any]:
    passes, k = _validate_logits_3d(logits_all, top_k, "logits_all")
    n_passes, batch_size, n_experts = len(passes), len(passes[0]), len(passes[0][0])
    cap = math.ceil(float(batch_size * k) / float(n_experts))
    cum_counts = [[0] * n_experts for _ in range(batch_size)]
    global_loads = [0] * n_experts
    token_visited: list[set[int]] = [set() for _ in range(batch_size)]
    utility_ratios: list[float] = []
    active_ks: list[int] = []
    budget_ok = cap_violations = swaps_total = 0

    for t, logits_t in enumerate(passes):
        if router_name == "topk_baseline":
            sel, wts = route_topk_baseline(logits_t, k)
        elif router_name == "cumulative_repulsion":
            sel, wts = _route_cumulative_repulsion(logits_t, k, cum_counts, beta=0.85)
        elif router_name == "sinkhorn_2switch":
            sel, wts, swaps = route_sinkhorn_2switch(logits_t, k)
            swaps_total += swaps
        elif router_name == "expander_deepselect":
            sel, wts = route_expander_deepselect(logits_t, t, k)
        else:
            raise ValueError(f"Unknown router: {router_name}")
        pass_loads = [0] * n_experts
        for b, row in enumerate(logits_t):
            min_r, max_r = min(row), max(row)
            oracle_idx = sorted(range(n_experts), key=lambda e: (-row[e], e))[:k]
            chosen, chosen_w = sel[b], wts[b]
            if len(chosen) != len(chosen_w):
                raise ValueError(f"router {router_name}: len(chosen)={len(chosen)} != len(chosen_w)={len(chosen_w)}")
            if 1 <= len(chosen) <= k and len(set(chosen)) == len(chosen):
                budget_ok += 1
            active_ks.append(len(chosen))
            for e in chosen:
                pass_loads[e] += 1
                global_loads[e] += 1
                token_visited[b].add(e)
            utility_ratios.append(_compute_retained_utility_ratio(row, min_r, max_r - min_r, oracle_idx, _softmax_subset(row, oracle_idx), chosen, chosen_w))
        cap_violations += sum(1 for ld in pass_loads if ld > cap)

    mean_load = math.fsum(global_loads) / float(n_experts)
    max_to_mean = validate_finite_float(float(max(global_loads)) / mean_load if mean_load > 0.0 else 1.0, "max_to_mean_load_imbalance")
    mean_unique = validate_finite_float(math.fsum(float(len(s)) for s in token_visited) / float(batch_size), "mean_unique_experts_per_token")
    unique_cov = validate_finite_float(mean_unique / float(min(n_experts, n_passes * k)), "unique_expert_coverage_ratio")
    mean_active_k = validate_finite_float(math.fsum(active_ks) / float(len(active_ks)), "mean_active_k")
    ret_u = validate_finite_float(math.fsum(utility_ratios) / float(len(utility_ratios)), "retained_utility_ratio")
    return {
        "router": router_name,
        "retained_utility_ratio": round(ret_u, 6),
        "max_to_mean_load_imbalance": round(max_to_mean, 4),
        "mean_unique_experts_per_token": round(mean_unique, 4),
        "unique_expert_coverage_ratio": round(unique_cov, 4),
        "mean_active_k": round(mean_active_k, 4),
        "budget_satisfied_rate": f"{budget_ok}/{n_passes * batch_size}",
        "capacity_violated_expert_passes": cap_violations,
        "repair_swaps_total": swaps_total,
    }


_score_router = score_router


def _evaluate_config(n_experts: int, n_passes: int, top_k: int, batch_tokens: int, seed: int) -> dict[str, Any]:
    logits_all = _generate_zipf_batch_logits(n_experts, n_passes, batch_tokens, seed)
    routers = ("topk_baseline", "cumulative_repulsion", "sinkhorn_2switch", "expander_deepselect")
    m = {r: score_router(r, logits_all, top_k) for r in routers}
    base, rep, sink, exp_ds = m["topk_baseline"], m["cumulative_repulsion"], m["sinkhorn_2switch"], m["expander_deepselect"]
    sink_ok = sink["capacity_violated_expert_passes"] == 0 and sink["max_to_mean_load_imbalance"] <= 1.05 and sink["retained_utility_ratio"] >= 0.80
    exp_imbal_div = exp_ds["max_to_mean_load_imbalance"] < 0.75 * base["max_to_mean_load_imbalance"] and exp_ds["mean_unique_experts_per_token"] > base["mean_unique_experts_per_token"]
    exp_ok = exp_imbal_div and exp_ds["mean_active_k"] < float(top_k) and exp_ds["retained_utility_ratio"] >= 0.75
    verdict = "PASS" if (sink_ok and exp_ok) else ("MIXED" if (sink_ok or exp_imbal_div) else "KILL")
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
    k = validate_positive_int(top_k, "top_k", minimum=1)
    b = validate_positive_int(batch_tokens, "batch_tokens", minimum=8)
    seed_i = validate_int(seed, "seed")
    runs = [
        _evaluate_config(validate_positive_int(ne, "n_experts", minimum=k + 2), validate_positive_int(tp, "n_passes", minimum=1), k, b, seed_i + ne * 100 + tp)
        for ne in validate_nonempty_sequence(experts_list, "experts_list")
        for tp in validate_nonempty_sequence(passes_list, "passes_list")
    ]
    v_set = {r["verdict"] for r in runs}
    overall = "PASS" if v_set == {"PASS"} else ("KILL" if v_set == {"KILL"} else "MIXED")
    by_cfg = [{r["router"]: r for r in cfg["routers"]} for cfg in runs]
    sink_viols = sum(m["sinkhorn_2switch"]["capacity_violated_expert_passes"] for m in by_cfg)
    sink_imbals = [m["sinkhorn_2switch"]["max_to_mean_load_imbalance"] for m in by_cfg]
    sink_utils = [m["sinkhorn_2switch"]["retained_utility_ratio"] for m in by_cfg]
    base_imbals = [m["topk_baseline"]["max_to_mean_load_imbalance"] for m in by_cfg]
    rep_uniqs = [m["cumulative_repulsion"]["mean_unique_experts_per_token"] for m in by_cfg]
    exp_ks = [m["expander_deepselect"]["mean_active_k"] for m in by_cfg]
    exp_utils = [m["expander_deepselect"]["retained_utility_ratio"] for m in by_cfg]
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
            f"sinkhorn_2switch gate {sum(1 for c in runs if c['sinkhorn_2switch_gate_pass'])}/{len(runs)} pass, {sink_viols} capacity violations, "
            f"max/mean [{min(sink_imbals):.4f}x, {max(sink_imbals):.4f}x] vs baseline [{min(base_imbals):.4f}x, {max(base_imbals):.4f}x], "
            f"utility [{min(sink_utils):.4f}, {max(sink_utils):.4f}]; "
            f"cumulative_repulsion mean unique [{min(rep_uniqs):.2f}, {max(rep_uniqs):.2f}]; "
            f"expander_deepselect gate {sum(1 for c in runs if c['expander_deepselect_gate_pass'])}/{len(runs)} pass, k_eff [{min(exp_ks):.2f}, {max(exp_ks):.2f}], "
            f"utility [{min(exp_utils):.4f}, {max(exp_utils):.4f}]."
        ),
    }
