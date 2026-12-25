#!/usr/bin/env python3
"""Exact integer MoE token-to-expert capacity feasibility and min-cost max-flow.

Pure Python stdlib with strict finite and integer validation, constructive Hall
cut witnesses, and dual-certified integer min-cost max-flow for SandRunes MoE layers.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
import heapq
import math
import random
import sys
import time
from typing import Sequence

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

DEFAULT_COST_SCALE = 1_000_000
_INF_COST = 1 << 62


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=ValueError)


def _require_finite_float(value: object, name: str) -> float:
    try:
        return _pb.require_finite_float(value, name, error_cls=ValueError)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite (got {value!r})") from exc


def _require_seq(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence (got {type(value).__name__})")
    return value


@dataclass(frozen=True)
class HallWitness:
    """Constructive generalized Hall cut witness for infeasible capacity demand."""

    violated_tokens: tuple[int, ...]
    saturated_experts: tuple[int, ...]
    neighbor_experts: tuple[int, ...]
    demand_sum: int
    effective_capacity: int
    raw_neighbor_capacity: int
    deficit: int


@dataclass(frozen=True)
class FlowCertificate:
    """Independent dual KKT + feasibility certificate for an MoE flow solution."""

    feasible: bool
    total_demand: int
    routed_slots: int
    dropped_slots: int
    total_int_cost: int
    potentials: tuple[int, ...]
    min_residual_reduced_cost: int
    checked_residual_edges: int
    hall_witness: HallWitness | None
    verified: bool


@dataclass(frozen=True)
class MoEFlowSolution:
    """Result of solving exact or heuristic MoE capacity-constrained routing."""

    num_tokens: int
    num_experts: int
    demands: tuple[int, ...]
    capacities: tuple[int, ...]
    assignments: tuple[tuple[tuple[int, float], ...], ...]
    expert_loads: tuple[int, ...]
    routed_slots: int
    dropped_slots: int
    total_score: float
    total_scaled_score: int
    cost_scale: int
    max_scaled_score: int
    feasible: bool
    certificate: FlowCertificate | None


@dataclass(frozen=True)
class HeuristicSummary:
    """Summary metrics for a routing baseline without dual flow certificate."""

    method: str
    assignments: tuple[tuple[tuple[int, float], ...], ...]
    expert_loads: tuple[int, ...]
    routed_slots: int
    dropped_slots: int
    total_score: float
    total_scaled_score: int
    elapsed_ms: float


@dataclass(frozen=True)
class GreedyComparisonRow:
    """Quantitative comparison between greedy dropping and exact min-cost flow."""

    label: str
    num_tokens: int
    num_experts: int
    top_k: int
    candidate_pool_size: int
    capacity_per_expert: int
    zipf_alpha: float
    feasible: bool
    flow_routed_slots: int
    flow_dropped_slots: int
    flow_total_score: float
    flow_elapsed_ms: float
    greedy_topk_dropped_slots: int
    greedy_topk_total_score: float
    greedy_fallback_dropped_slots: int
    greedy_fallback_total_score: float
    greedy_score_dropped_slots: int
    greedy_score_total_score: float
    dropped_reduction_vs_topk: int
    dropped_reduction_vs_fallback: int
    score_gain_vs_topk: float
    score_gain_vs_fallback: float
    score_gain_vs_score_order: float
    certificate_verified: bool


def _normalize_demands(num_tokens: int, top_k: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(top_k, bool):
        raise ValueError("top_k must be an integer or sequence of integers (got bool)")
    if isinstance(top_k, int):
        k_val = _require_int(top_k, "top_k", min_value=0)
        return (k_val,) * num_tokens
    seq = _require_seq(top_k, "top_k")
    if len(seq) != num_tokens:
        raise ValueError(f"top_k length ({len(seq)}) must equal num_tokens ({num_tokens})")
    return tuple(_require_int(v, f"top_k[{i}]", min_value=0) for i, v in enumerate(seq))


def _validate_problem(
    num_experts: int, capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]], top_k: int | Sequence[int], cost_scale: int,
) -> tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[tuple[tuple[int, float, int], ...], ...], int, int]:
    n_experts = _require_int(num_experts, "num_experts", min_value=0)
    scale = _require_int(cost_scale, "cost_scale", min_value=1)
    cap_seq = _require_seq(capacities, "capacities")
    if len(cap_seq) != n_experts:
        raise ValueError(f"capacities length ({len(cap_seq)}) must equal num_experts ({n_experts})")
    cap_tuple = tuple(_require_int(c, f"capacities[{i}]", min_value=0) for i, c in enumerate(cap_seq))
    cand_seq = _require_seq(candidates, "candidates")
    n_tokens = len(cand_seq)
    demands = _normalize_demands(n_tokens, top_k)

    validated: list[tuple[tuple[int, float, int], ...]] = []
    have_edges, max_scaled, scale_f = False, 0, float(scale)
    for ti, raw_list in enumerate(cand_seq):
        seen: set[int] = set()
        entries: list[tuple[int, float, int]] = []
        for ei, item in enumerate(_require_seq(raw_list, f"candidates[{ti}]")):
            pair = _require_seq(item, f"candidates[{ti}][{ei}]")
            if len(pair) != 2:
                raise ValueError(f"candidates[{ti}][{ei}] must have length 2 (got {len(pair)})")
            eid = _require_int(pair[0], f"candidates[{ti}][{ei}][0]", min_value=0, max_value=n_experts - 1)
            if eid in seen:
                raise ValueError(f"duplicate expert_id {eid} in candidates[{ti}]")
            seen.add(eid)
            score = _require_finite_float(pair[1], f"candidates[{ti}][{ei}][1]")
            prod = score * scale_f
            if not math.isfinite(prod):
                raise ValueError(f"candidates[{ti}][{ei}] score*cost_scale overflows float ({score} * {scale})")
            scaled_val = int(round(prod))
            if not have_edges or scaled_val > max_scaled:
                max_scaled, have_edges = scaled_val, True
            entries.append((eid, score, scaled_val))
        validated.append(tuple(entries))
    return n_tokens, n_experts, cap_tuple, demands, tuple(validated), scale, max_scaled


def _bellman_ford_potentials(
    num_nodes: int, adj: Sequence[Sequence[int]], e_to: Sequence[int],
    e_cap: Sequence[int], e_cost: Sequence[int], source: int,
) -> list[int]:
    """Compute exact shortest-path Johnson potentials via SPFA; fail closed on negative cycle."""
    n = _require_int(num_nodes, "num_nodes", min_value=1)
    src = _require_int(source, "source", min_value=0, max_value=n - 1)
    dist, in_q, relax = [_INF_COST] * n, [False] * n, [0] * n
    dist[src], in_q[src] = 0, True
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        in_q[u] = False
        if (du := dist[u]) >= _INF_COST:
            continue
        for eid in adj[u]:
            if e_cap[eid] <= 0:
                continue
            v, nd = e_to[eid], du + e_cost[eid]
            if nd < dist[v]:
                dist[v] = nd
                if not in_q[v]:
                    q.append(v)
                    in_q[v] = True
                    relax[v] += 1
                    if relax[v] > n:
                        raise ValueError("negative-cost cycle detected in residual network")
    return dist


def _hall_stats(
    violated_tokens: Sequence[int], num_experts: int, capacities: tuple[int, ...],
    demands: tuple[int, ...], cand_experts: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], int, int, int, int]:
    deg_a = [0] * num_experts
    nb_set: set[int] = set()
    for tid in violated_tokens:
        for eid in cand_experts[tid]:
            deg_a[eid] += 1
            nb_set.add(eid)
    neighbors = tuple(sorted(nb_set))
    demand_sum = sum(demands[tid] for tid in violated_tokens)
    eff_cap = sum(min(capacities[j], deg_a[j]) for j in range(num_experts))
    raw_cap = sum(capacities[j] for j in neighbors)
    return neighbors, demand_sum, eff_cap, raw_cap, demand_sum - eff_cap


def _build_hall_witness(
    num_tokens: int, num_experts: int, capacities: tuple[int, ...], demands: tuple[int, ...],
    validated_cands: tuple[tuple[tuple[int, float, int], ...], ...], reachable: list[bool],
) -> HallWitness:
    violated = tuple(i for i in range(num_tokens) if reachable[1 + i])
    saturated = tuple(j for j in range(num_experts) if reachable[1 + num_tokens + j])
    neighbors, demand_sum, eff_cap, raw_cap, deficit = _hall_stats(
        violated, num_experts, capacities, demands, [[e for e, _, _ in row] for row in validated_cands],
    )
    if deficit <= 0:
        raise RuntimeError(f"internal cut error: infeasible Hall witness has non-positive deficit ({deficit})")
    return HallWitness(violated, saturated, neighbors, demand_sum, eff_cap, raw_cap, deficit)


def _check_all_residual_edges(
    n_tokens: int, n_experts: int, demands: tuple[int, ...], cap_tuple: tuple[int, ...],
    token_used: Sequence[int], expert_loads: Sequence[int],
    token_edges: Sequence[Sequence[tuple[int, int, bool]]],
    pi: Sequence[int], max_scaled: int, *, stop_on_negative: bool = False,
) -> tuple[int, int, str | None]:
    src, snk = 0, 1 + n_tokens + n_experts
    min_rc: int | None = None
    checked = 0

    def _visit(u: int, v: int, cost: int, label: str) -> str | None:
        nonlocal min_rc, checked
        rc = cost + pi[u] - pi[v]
        checked += 1
        if min_rc is None or rc < min_rc:
            min_rc = rc
        return f"negative reduced cost {rc} on positive-residual edge {label}" if (stop_on_negative and rc < 0) else None

    for i in range(n_tokens):
        tn = 1 + i
        if token_used[i] < demands[i] and (err := _visit(src, tn, 0, f"SRC->t{i}")):
            return 0, checked, err
        if token_used[i] > 0 and (err := _visit(tn, src, 0, f"t{i}->SRC")):
            return 0, checked, err
        for eid, scaled, is_assigned in token_edges[i]:
            en, ec = 1 + n_tokens + eid, max_scaled - scaled
            err = _visit(en, tn, -ec, f"e{eid}->t{i}") if is_assigned else _visit(tn, en, ec, f"t{i}->e{eid}")
            if err:
                return 0, checked, err
    for j in range(n_experts):
        en = 1 + n_tokens + j
        if expert_loads[j] < cap_tuple[j] and (err := _visit(en, snk, 0, f"e{j}->SNK")):
            return 0, checked, err
        if expert_loads[j] > 0 and (err := _visit(snk, en, 0, f"SNK->e{j}")):
            return 0, checked, err
    return (0 if min_rc is None else min_rc), checked, None


def verify_flow_certificate(
    capacities: Sequence[int], candidates: Sequence[Sequence[tuple[int, float]]],
    solution: MoEFlowSolution, *, top_k: int | Sequence[int] | None = None, strict: bool = True,
) -> tuple[bool, str]:
    """Independently verify primal feasibility, KKT dual optimality, and Hall witness."""
    def _fail(msg: str) -> tuple[bool, str]:
        if strict:
            raise ValueError(msg)
        return False, msg

    if not isinstance(solution, MoEFlowSolution):
        return _fail("solution must be a MoEFlowSolution instance")
    if solution.certificate is None:
        return _fail("solution.certificate is missing")
    try:
        n_tokens, n_experts, cap_tuple, demands, v_cands, _scale, max_scaled = _validate_problem(
            len(capacities), capacities, candidates, solution.demands if top_k is None else top_k, solution.cost_scale,
        )
    except ValueError as exc:
        return _fail(f"invalid problem passed to verifier: {exc}")

    checks = (
        (solution.num_tokens != n_tokens or solution.num_experts != n_experts, "solution dimensions do not match problem"),
        (solution.capacities != cap_tuple, "solution.capacities mismatch"),
        (solution.demands != demands, "solution.demands mismatch"),
        (solution.max_scaled_score != max_scaled, f"solution.max_scaled_score mismatch ({solution.max_scaled_score} != {max_scaled})"),
        (len(solution.assignments) != n_tokens, "solution.assignments length mismatch"),
        (len(solution.expert_loads) != n_experts, "solution.expert_loads length mismatch"),
    )
    for bad, msg in checks:
        if bad:
            return _fail(msg)

    cand_maps = [{eid: (sc, scaled) for eid, sc, scaled in row} for row in v_cands]
    loads, token_used, assigned_sets = [0] * n_experts, [0] * n_tokens, []
    scaled_score = int_cost = routed = 0
    for i, row in enumerate(solution.assignments):
        if len(row) > demands[i]:
            return _fail(f"token {i} exceeds demand ({len(row)} > {demands[i]})")
        seen: set[int] = set()
        for pair in row:
            if len(pair) != 2:
                return _fail(f"invalid assignment entry for token {i}: {pair!r}")
            eid = _require_int(pair[0], f"assignment[{i}].expert_id", min_value=0, max_value=n_experts - 1)
            sc = _require_finite_float(pair[1], f"assignment[{i}].score")
            if eid in seen:
                return _fail(f"duplicate expert {eid} assigned to token {i}")
            if eid not in cand_maps[i]:
                return _fail(f"assigned expert {eid} not in candidates[{i}]")
            exp_sc, exp_scaled = cand_maps[i][eid]
            if sc != exp_sc:
                return _fail(f"score mismatch for token {i}, expert {eid}: {sc} != {exp_sc}")
            seen.add(eid)
            loads[eid] += 1
            token_used[i] += 1
            scaled_score += exp_scaled
            int_cost += max_scaled - exp_scaled
            routed += 1
        assigned_sets.append(seen)

    for j in range(n_experts):
        if loads[j] != solution.expert_loads[j]:
            return _fail(f"expert_loads[{j}] mismatch ({solution.expert_loads[j]} != {loads[j]})")
        if loads[j] > cap_tuple[j]:
            return _fail(f"expert {j} exceeds capacity ({loads[j]} > {cap_tuple[j]})")

    total_demand = sum(demands)
    dropped = total_demand - routed
    cert = solution.certificate
    for bad, msg in (
        (routed != solution.routed_slots, f"routed_slots mismatch ({solution.routed_slots} != {routed})"),
        (solution.dropped_slots != dropped, f"dropped_slots mismatch ({solution.dropped_slots} != {dropped})"),
        (scaled_score != solution.total_scaled_score, f"total_scaled_score mismatch ({solution.total_scaled_score} != {scaled_score})"),
        (cert.total_demand != total_demand or cert.routed_slots != routed, "certificate flow counts mismatch"),
        (cert.dropped_slots != dropped, "certificate dropped_slots mismatch"),
        (cert.total_int_cost != int_cost, f"certificate total_int_cost mismatch ({cert.total_int_cost} != {int_cost})"),
        (len(cert.potentials) != n_tokens + n_experts + 2, f"potentials length mismatch ({len(cert.potentials)} != {n_tokens + n_experts + 2})"),
    ):
        if bad:
            return _fail(msg)

    pi = [_require_int(p, f"potentials[{idx}]") for idx, p in enumerate(cert.potentials)]
    token_edges = [[(eid, sc, eid in assigned_sets[i]) for eid, _f, sc in v_cands[i]] for i in range(n_tokens)]
    min_rc, checked, rc_err = _check_all_residual_edges(
        n_tokens, n_experts, demands, cap_tuple, token_used, loads, token_edges, pi, max_scaled, stop_on_negative=True,
    )
    if rc_err is not None:
        return _fail(rc_err)

    feasible = routed == total_demand
    if solution.feasible != feasible or cert.feasible != feasible:
        return _fail("feasibility flag inconsistent with routed vs total demand")
    if feasible:
        if cert.hall_witness is not None:
            return _fail("feasible solution must not carry a Hall witness")
    else:
        hw = cert.hall_witness
        if hw is None:
            return _fail("infeasible solution must carry a Hall witness")
        seen_t: set[int] = set()
        for tid in hw.violated_tokens:
            if tid < 0 or tid >= n_tokens or tid in seen_t:
                return _fail(f"invalid or duplicate token {tid} in Hall witness")
            seen_t.add(tid)
        exp_nb, exp_dem, exp_eff, exp_raw, exp_def = _hall_stats(
            hw.violated_tokens, n_experts, cap_tuple, demands, [list(m.keys()) for m in cand_maps],
        )
        for bad, msg in (
            (hw.demand_sum != exp_dem, "Hall witness demand_sum mismatch"),
            (hw.effective_capacity != exp_eff, "Hall witness effective_capacity mismatch"),
            (hw.raw_neighbor_capacity != exp_raw, "Hall witness raw_neighbor_capacity mismatch"),
            (exp_nb != hw.neighbor_experts, "Hall witness neighbor_experts mismatch"),
            (exp_def <= 0 or hw.deficit != exp_def, "Hall witness deficit must be strictly positive"),
            (hw.deficit != solution.dropped_slots, f"Hall witness deficit ({hw.deficit}) != dropped_slots ({solution.dropped_slots})"),
        ):
            if bad:
                return _fail(msg)

    if cert.checked_residual_edges != checked:
        return _fail(f"checked_residual_edges mismatch ({cert.checked_residual_edges} != {checked})")
    if cert.min_residual_reduced_cost != min_rc:
        return _fail(f"min_residual_reduced_cost mismatch ({cert.min_residual_reduced_cost} != {min_rc})")
    return True, "ok"


def solve_moe_min_cost_flow(
    num_experts: int, capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]], top_k: int | Sequence[int],
    *, cost_scale: int = DEFAULT_COST_SCALE, verify: bool = True,
) -> MoEFlowSolution:
    """Solve exact integer MoE token-to-expert assignment under capacity caps."""
    n_tokens, n_experts, cap_tuple, demands, v_cands, scale, max_scaled = _validate_problem(
        num_experts, capacities, candidates, top_k, cost_scale,
    )
    all_scaled = [sc for row in v_cands for _, _, sc in row]
    delta = (max_scaled - min(all_scaled)) if all_scaled else 0
    p_drop = (n_experts + 1) * delta + 1

    num_nodes = n_tokens + n_experts + 1
    snk = n_tokens + n_experts
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    e_to: list[int] = []
    e_cap: list[int] = []
    e_cost: list[int] = []
    records: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_tokens)]

    def _add_edge(u: int, v: int, cap: int, cost: int) -> int:
        eid = len(e_to)
        e_to.extend((v, u))
        e_cap.extend((cap, 0))
        e_cost.extend((cost, -cost))
        adj[u].append(eid)
        adj[v].append(eid + 1)
        return eid

    for i, row in enumerate(v_cands):
        for expert_id, score, scaled in row:
            edge_cost = max_scaled - scaled
            if edge_cost < 0:
                raise RuntimeError("internal invariant violation: negative initial edge cost")
            records[i].append((_add_edge(i, n_tokens + expert_id, 1, edge_cost), expert_id, score, scaled))
    for j in range(n_experts):
        if cap_tuple[j] > 0:
            _add_edge(n_tokens + j, snk, cap_tuple[j], 0)
    real_limit = len(e_to)
    for i in range(n_tokens):
        if demands[i] > 0:
            _add_edge(i, snk, demands[i], p_drop)

    pi = [0] * num_nodes
    dist, seen, settled = [0] * num_nodes, [0] * num_nodes, [0] * num_nodes
    pnode, pedge = [-1] * num_nodes, [-1] * num_nodes
    stamp = 0

    for i in range(n_tokens):
        rem = demands[i]
        while rem > 0:
            stamp += 1
            seen[i], dist[i], pnode[i], pedge[i] = stamp, 0, -1, -1
            heap: list[tuple[int, int]] = [(0, i)]
            settled_list: list[int] = []
            snk_dist: int | None = None
            while heap:
                d_u, u = heapq.heappop(heap)
                if settled[u] == stamp:
                    continue
                settled[u] = stamp
                settled_list.append(u)
                if u == snk:
                    snk_dist = d_u
                    break
                pi_u = pi[u]
                for eid in adj[u]:
                    if e_cap[eid] <= 0 or settled[v := e_to[eid]] == stamp:
                        continue
                    rc = e_cost[eid] + pi_u - pi[v]
                    if rc < 0:
                        raise RuntimeError(f"internal Johnson potential invariant broken (rc={rc} on {u}->{v})")
                    nd = d_u + rc
                    if seen[v] != stamp or nd < dist[v]:
                        seen[v], dist[v], pnode[v], pedge[v] = stamp, nd, u, eid
                        heapq.heappush(heap, (nd, v))
            if snk_dist is None:
                raise RuntimeError("drop arc guarantees sink reachability")
            for v in settled_list:
                pi[v] += dist[v] - snk_dist
            push, curr = rem, snk
            while curr != i:
                push = min(push, e_cap[pedge[curr]])
                curr = pnode[curr]
            curr = snk
            while curr != i:
                peid = pedge[curr]
                e_cap[peid] -= push
                e_cap[peid ^ 1] += push
                curr = pnode[curr]
            rem -= push

    pi_orig = [pi[snk] - p_drop] + pi
    assignments: list[tuple[tuple[int, float], ...]] = []
    loads, token_used = [0] * n_experts, [0] * n_tokens
    total_score = 0.0
    total_scaled = total_int_cost = routed = 0
    for i in range(n_tokens):
        chosen: list[tuple[int, float]] = []
        for eid, expert_id, score, scaled in records[i]:
            if e_cap[eid] == 0:
                chosen.append((expert_id, score))
                loads[expert_id] += 1
                token_used[i] += 1
                total_score += score
                total_scaled += scaled
                total_int_cost += max_scaled - scaled
                routed += 1
        chosen.sort(key=lambda it: (-it[1], it[0]))
        assignments.append(tuple(chosen))

    total_demand = sum(demands)
    dropped = total_demand - routed
    feasible = dropped == 0
    hall_witness: HallWitness | None = None
    if not feasible:
        reach = [False] * num_nodes
        q: deque[int] = deque()
        for i in range(n_tokens):
            if token_used[i] < demands[i]:
                reach[i] = True
                q.append(i)
        while q:
            u = q.popleft()
            for eid in adj[u]:
                if eid < real_limit and e_cap[eid] > 0 and not reach[v := e_to[eid]]:
                    reach[v] = True
                    q.append(v)
        if reach[snk]:
            raise RuntimeError("internal cut error: real residual path to sink exists despite dropped slots")
        hall_witness = _build_hall_witness(n_tokens, n_experts, cap_tuple, demands, v_cands, [True] + reach)

    token_edges = [[(expert_id, scaled, e_cap[eid] == 0) for eid, expert_id, _, scaled in records[i]] for i in range(n_tokens)]
    min_rc, checked, _ = _check_all_residual_edges(
        n_tokens, n_experts, demands, cap_tuple, token_used, loads, token_edges, pi_orig, max_scaled,
    )
    cert = FlowCertificate(feasible, total_demand, routed, dropped, total_int_cost, tuple(pi_orig), min_rc, checked, hall_witness, False)
    prelim = MoEFlowSolution(
        n_tokens, n_experts, demands, cap_tuple, tuple(assignments), tuple(loads),
        routed, dropped, total_score, total_scaled, scale, max_scaled, feasible, cert,
    )
    if verify:
        verify_flow_certificate(cap_tuple, candidates, prelim, top_k=demands, strict=True)
        return replace(prelim, certificate=replace(cert, verified=True))
    return prelim


def check_capacity_feasibility(
    num_experts: int, capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]], top_k: int | Sequence[int],
    *, cost_scale: int = DEFAULT_COST_SCALE,
) -> tuple[bool, int, int, HallWitness | None]:
    sol = solve_moe_min_cost_flow(num_experts, capacities, candidates, top_k, cost_scale=cost_scale, verify=True)
    return sol.feasible, sol.routed_slots, sum(sol.demands), (None if sol.certificate is None else sol.certificate.hall_witness)


def _run_token_greedy(
    method: str, num_experts: int, capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]], top_k: int | Sequence[int],
    cost_scale: int, limit_to_demand: bool,
) -> HeuristicSummary:
    t0 = time.perf_counter()
    n_tokens, n_experts, cap_tuple, demands, v_cands, _, _ = _validate_problem(num_experts, capacities, candidates, top_k, cost_scale)
    loads = [0] * n_experts
    out: list[tuple[tuple[int, float], ...]] = []
    routed = total_scaled = 0
    total_score = 0.0
    for i in range(n_tokens):
        ordered = sorted(v_cands[i], key=lambda it: (-it[1], it[0]))
        pool = ordered[: demands[i]] if limit_to_demand else ordered
        chosen: list[tuple[int, float]] = []
        for eid, sc, scaled in pool:
            if not limit_to_demand and len(chosen) >= demands[i]:
                break
            if loads[eid] < cap_tuple[eid]:
                loads[eid] += 1
                chosen.append((eid, sc))
                routed += 1
                total_score += sc
                total_scaled += scaled
        out.append(tuple(chosen))
    return HeuristicSummary(method, tuple(out), tuple(loads), routed, sum(demands) - routed, total_score, total_scaled, (time.perf_counter() - t0) * 1000.0)


def greedy_top_k_drop(
    num_experts: int, capacities: Sequence[int], candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int], *, cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    return _run_token_greedy("greedy_top_k_drop", num_experts, capacities, candidates, top_k, cost_scale, True)


def greedy_fallback_token_order(
    num_experts: int, capacities: Sequence[int], candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int], *, cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    return _run_token_greedy("greedy_fallback_token_order", num_experts, capacities, candidates, top_k, cost_scale, False)


def greedy_score_order(
    num_experts: int, capacities: Sequence[int], candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int], *, cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    t0 = time.perf_counter()
    n_tokens, n_experts, cap_tuple, demands, v_cands, _, _ = _validate_problem(num_experts, capacities, candidates, top_k, cost_scale)
    edges = sorted(((scaled, sc, i, eid) for i, row in enumerate(v_cands) for eid, sc, scaled in row), key=lambda it: (-it[0], it[2], it[3]))
    loads, tok_lists = [0] * n_experts, [[] for _ in range(n_tokens)]
    routed = total_scaled = 0
    total_score = 0.0
    for scaled, sc, i, eid in edges:
        if len(tok_lists[i]) < demands[i] and loads[eid] < cap_tuple[eid]:
            loads[eid] += 1
            tok_lists[i].append((eid, sc))
            routed += 1
            total_score += sc
            total_scaled += scaled
    out = tuple(tuple(sorted(r, key=lambda x: (-x[1], x[0]))) for r in tok_lists)
    return HeuristicSummary("greedy_score_order", out, tuple(loads), routed, sum(demands) - routed, total_score, total_scaled, (time.perf_counter() - t0) * 1000.0)


def generate_zipfian_moe_workload(
    num_tokens: int, num_experts: int, top_k: int, *,
    candidate_pool_size: int | None = None, capacity_factor: float = 1.05, zipf_alpha: float = 1.15, seed: int = 42,
) -> tuple[list[int], list[list[tuple[int, float]]]]:
    n_tok = _require_int(num_tokens, "num_tokens", min_value=1)
    n_exp = _require_int(num_experts, "num_experts", min_value=1)
    k = _require_int(top_k, "top_k", min_value=1, max_value=n_exp)
    pool = n_exp if candidate_pool_size is None else _require_int(candidate_pool_size, "candidate_pool_size", min_value=k, max_value=n_exp)
    cf, alpha = _require_finite_float(capacity_factor, "capacity_factor"), _require_finite_float(zipf_alpha, "zipf_alpha")
    if cf <= 0.0:
        raise ValueError(f"capacity_factor must be > 0 (got {cf})")
    if alpha < 0.0:
        raise ValueError(f"zipf_alpha must be >= 0 (got {alpha})")
    rng = random.Random(_require_int(seed, "seed"))
    order = list(range(n_exp))
    rng.shuffle(order)
    base_bias = [0.0] * n_exp
    for rank, eid in enumerate(order):
        base_bias[eid] = 0.85 * math.log1p(12.0 / ((rank + 1.0) ** alpha))
    candidates: list[list[tuple[int, float]]] = []
    for _ in range(n_tok):
        logits = [base_bias[e] + rng.gauss(0.0, 0.55) for e in range(n_exp)]
        ml = max(logits)
        exps = [math.exp(v - ml) for v in logits]
        denom = sum(exps)
        probs = [x / denom for x in exps]
        candidates.append([(eid, round(probs[eid], 6)) for eid in sorted(range(n_exp), key=lambda e: (-probs[e], e))[:pool]])
    return [max(1, int(math.ceil(cf * (n_tok * k) / float(n_exp))))] * n_exp, candidates


def benchmark_greedy_vs_flow(
    configs: Sequence[tuple[str, int, int, int, int, float, float, int]] | None = None,
) -> list[GreedyComparisonRow]:
    suite = configs if configs is not None else (
        ("E32_k2_N64_top2", 64, 32, 2, 2, 1.05, 1.15, 101),
        ("E32_k2_N128_pool4", 128, 32, 2, 4, 1.05, 1.15, 102),
        ("E64_k4_N256_top4", 256, 64, 4, 4, 1.05, 1.20, 201),
        ("E64_k4_N256_pool8", 256, 64, 4, 8, 1.05, 1.20, 202),
        ("E128_k8_N512_top8", 512, 128, 8, 8, 1.05, 1.25, 301),
        ("E128_k8_N512_pool16", 512, 128, 8, 16, 1.05, 1.25, 302),
    )
    rows: list[GreedyComparisonRow] = []
    for label, n_tok, n_exp, k, pool, cf, alpha, seed in suite:
        caps, cands = generate_zipfian_moe_workload(n_tok, n_exp, k, candidate_pool_size=pool, capacity_factor=cf, zipf_alpha=alpha, seed=seed)
        t0 = time.perf_counter()
        sol = solve_moe_min_cost_flow(n_exp, caps, cands, k, verify=True)
        flow_ms = (time.perf_counter() - t0) * 1000.0
        gt, gf, gs = greedy_top_k_drop(n_exp, caps, cands, k), greedy_fallback_token_order(n_exp, caps, cands, k), greedy_score_order(n_exp, caps, cands, k)
        rows.append(GreedyComparisonRow(
            label, n_tok, n_exp, k, pool, caps[0], alpha, sol.feasible, sol.routed_slots, sol.dropped_slots,
            sol.total_score, flow_ms, gt.dropped_slots, gt.total_score, gf.dropped_slots, gf.total_score,
            gs.dropped_slots, gs.total_score, gt.dropped_slots - sol.dropped_slots, gf.dropped_slots - sol.dropped_slots,
            sol.total_score - gt.total_score, sol.total_score - gf.total_score, sol.total_score - gs.total_score,
            bool(sol.certificate and sol.certificate.verified),
        ))
    return rows


def run_self_test() -> dict[str, object]:
    sol1 = solve_moe_min_cost_flow(2, [1, 1], [[(0, 0.90), (1, 0.85)], [(0, 0.80)]], 1, verify=True)
    if not sol1.feasible or sol1.routed_slots != 2:
        raise RuntimeError("self-test Case 1 expected feasible full routing (2 slots)")
    g1 = greedy_fallback_token_order(2, [1, 1], [[(0, 0.90), (1, 0.85)], [(0, 0.80)]], 1)
    if g1.dropped_slots <= sol1.dropped_slots:
        raise RuntimeError("self-test Case 1 expected greedy to drop a slot while flow succeeds")
    feas2, routed2, dem2, hw2 = check_capacity_feasibility(
        3, [1, 1, 5], [[(0, 0.9), (1, 0.8)], [(0, 0.85), (1, 0.75)], [(0, 0.7), (1, 0.6)], [(2, 0.95)]], 1,
    )
    if feas2 or routed2 != 3 or dem2 != 4 or hw2 is None or hw2.deficit != 1 or set(hw2.violated_tokens) != {0, 1, 2}:
        raise RuntimeError(f"self-test Case 2 unexpected Hall witness: {hw2!r}")
    try:
        _bellman_ford_potentials(2, [[0], [1]], [1, 0], [1, 1], [-1, -1], 0)
        raise RuntimeError("self-test Case 3 expected negative cycle ValueError")
    except ValueError:
        pass
    return {
        "self_test": "PASS", "case1_flow_score": round(sol1.total_score, 6),
        "case1_greedy_dropped": g1.dropped_slots, "case2_hall_deficit": hw2.deficit,
        "case2_violated_tokens": list(hw2.violated_tokens),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exact integer MoE capacity feasibility and min-cost flow solver")
    ap.add_argument("--self-test", action="store_true", help="Run built-in exact self-tests")
    ap.add_argument("--benchmark", action="store_true", help="Run Zipfian greedy vs flow benchmark")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)
    payload: dict[str, object] = {}
    if args.self_test or not args.benchmark:
        st = run_self_test()
        payload["self_test"] = st
        if not args.json:
            print(f"[PASS] self-test: {st}")
    if args.benchmark:
        rows = benchmark_greedy_vs_flow()
        payload["benchmark"] = [r.__dict__ for r in rows]
        if not args.json:
            print(f"{'Case':<22} {'N/E/k/pool':<16} {'Feas':<5} {'FlowDrop':>8} {'GkDrop':>7} {'GfbDrop':>8} {'ScoreGain_Gfb':>14} {'ms':>7} {'KKT':>4}")
            for r in rows:
                print(
                    f"{r.label:<22} {f'{r.num_tokens}/{r.num_experts}/{r.top_k}/{r.candidate_pool_size}':<16} "
                    f"{str(r.feasible):<5} {r.flow_dropped_slots:>8d} {r.greedy_topk_dropped_slots:>7d} "
                    f"{r.greedy_fallback_dropped_slots:>8d} {r.score_gain_vs_fallback:>14.6f} {r.flow_elapsed_ms:>7.2f} "
                    f"{'OK' if r.certificate_verified else 'FAIL':>4}"
                )
    if args.json:
        print(_pb.dumps_strict_json(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
