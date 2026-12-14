#!/usr/bin/env python3
"""
Exact integer MoE token-to-expert capacity feasibility and min-cost max-flow.

Primary algorithmic source:
  - openai/math (Apache-2.0): exact combinatorial flow feasibility, Hall cut
    witnesses, and dual-certified integer min-cost max-flow.
  - Application target: Sandrune MMID_BATCH / MUL_MAT_ID expert routing and
    capacity-constrained MoE layers (e.g., MiniCPM5 / Qwen4 MoE regimes).

All routines use pure Python standard library primitives with strict finite and
integer validation (zero third-party runtime dependencies, zero bare assert).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
import json
import math
import random
import sys
import time
from typing import Sequence

DEFAULT_COST_SCALE = 1_000_000
_INF_COST = 1 << 62


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that value is an integer (not bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__}: {value!r})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def _require_finite_float(value: object, name: str) -> float:
    """Validate that value is a finite int/float (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__}: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return result


def _require_seq(value: object, name: str) -> Sequence[object]:
    """Validate that value is a non-string sequence."""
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
    """Normalize scalar or per-token top_k into validated integer demands."""
    if isinstance(top_k, bool):
        raise ValueError("top_k must be an integer or sequence of integers (got bool)")
    if isinstance(top_k, int):
        k_val = _require_int(top_k, "top_k", min_value=0)
        return tuple(k_val for _ in range(num_tokens))
    seq = _require_seq(top_k, "top_k")
    if len(seq) != num_tokens:
        raise ValueError(f"top_k length ({len(seq)}) must equal num_tokens ({num_tokens})")
    return tuple(_require_int(val, f"top_k[{idx}]", min_value=0) for idx, val in enumerate(seq))


def _validate_problem(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    cost_scale: int,
) -> tuple[
    int,
    int,
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[tuple[int, float, int], ...], ...],
    int,
    int,
]:
    """Validate problem inputs strictly and compute scaled integer costs."""
    n_experts = _require_int(num_experts, "num_experts", min_value=0)
    scale = _require_int(cost_scale, "cost_scale", min_value=1)
    cap_seq = _require_seq(capacities, "capacities")
    if len(cap_seq) != n_experts:
        raise ValueError(
            f"capacities length ({len(cap_seq)}) must equal num_experts ({n_experts})"
        )
    cap_tuple = tuple(
        _require_int(c, f"capacities[{idx}]", min_value=0) for idx, c in enumerate(cap_seq)
    )

    cand_seq = _require_seq(candidates, "candidates")
    n_tokens = len(cand_seq)
    demands = _normalize_demands(n_tokens, top_k)

    validated_cands: list[tuple[tuple[int, float, int], ...]] = []
    have_edges = False
    max_scaled = 0
    scale_float = float(scale)

    for tok_idx, raw_list in enumerate(cand_seq):
        tok_seq = _require_seq(raw_list, f"candidates[{tok_idx}]")
        seen_experts: set[int] = set()
        tok_entries: list[tuple[int, float, int]] = []
        for edge_idx, item in enumerate(tok_seq):
            pair = _require_seq(item, f"candidates[{tok_idx}][{edge_idx}]")
            if len(pair) != 2:
                raise ValueError(
                    f"candidates[{tok_idx}][{edge_idx}] must have length 2 (got {len(pair)})"
                )
            eid = _require_int(
                pair[0],
                f"candidates[{tok_idx}][{edge_idx}][0]",
                min_value=0,
                max_value=n_experts - 1,
            )
            if eid in seen_experts:
                raise ValueError(
                    f"duplicate expert_id {eid} in candidates[{tok_idx}]"
                )
            seen_experts.add(eid)
            score = _require_finite_float(pair[1], f"candidates[{tok_idx}][{edge_idx}][1]")
            prod = score * scale_float
            if not math.isfinite(prod):
                raise ValueError(
                    f"candidates[{tok_idx}][{edge_idx}] score*cost_scale overflows float ({score} * {scale})"
                )
            scaled_val = int(round(prod))
            if not have_edges or scaled_val > max_scaled:
                max_scaled = scaled_val
                have_edges = True
            tok_entries.append((eid, score, scaled_val))
        validated_cands.append(tuple(tok_entries))

    if not have_edges:
        max_scaled = 0

    return n_tokens, n_experts, cap_tuple, demands, tuple(validated_cands), scale, max_scaled


def _bellman_ford_potentials(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    e_to: Sequence[int],
    e_cap: Sequence[int],
    e_cost: Sequence[int],
    source: int,
) -> list[int]:
    """Compute exact shortest-path Johnson potentials via SPFA; fail closed on negative cycle."""
    n = _require_int(num_nodes, "num_nodes", min_value=1)
    src = _require_int(source, "source", min_value=0, max_value=n - 1)
    dist = [_INF_COST] * n
    dist[src] = 0
    in_queue = [False] * n
    in_queue[src] = True
    relax_count = [0] * n
    q: deque[int] = deque([src])

    while q:
        u = q.popleft()
        in_queue[u] = False
        du = dist[u]
        if du >= _INF_COST:
            continue
        for eid in adj[u]:
            if e_cap[eid] <= 0:
                continue
            v = e_to[eid]
            nd = du + e_cost[eid]
            if nd < dist[v]:
                dist[v] = nd
                if not in_queue[v]:
                    q.append(v)
                    in_queue[v] = True
                    relax_count[v] += 1
                    if relax_count[v] > n:
                        raise ValueError("negative-cost cycle detected in residual network")
    return dist


def _collect_residual_reachability(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    e_to: Sequence[int],
    e_cap: Sequence[int],
    source: int,
) -> list[bool]:
    """Return BFS reachability from source in positive-capacity residual graph."""
    visited = [False] * num_nodes
    visited[source] = True
    q: deque[int] = deque([source])
    while q:
        u = q.popleft()
        for eid in adj[u]:
            if e_cap[eid] > 0:
                v = e_to[eid]
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
    return visited


def _build_hall_witness(
    num_tokens: int,
    num_experts: int,
    capacities: tuple[int, ...],
    demands: tuple[int, ...],
    validated_cands: tuple[tuple[tuple[int, float, int], ...], ...],
    reachable: list[bool],
) -> HallWitness:
    """Build exact generalized Hall cut witness from final residual reachability."""
    violated_tokens = tuple(i for i in range(num_tokens) if reachable[1 + i])
    saturated_experts = tuple(j for j in range(num_experts) if reachable[1 + num_tokens + j])

    deg_a = [0] * num_experts
    neighbor_set: set[int] = set()
    for i in violated_tokens:
        for eid, _score, _scaled in validated_cands[i]:
            deg_a[eid] += 1
            neighbor_set.add(eid)

    neighbor_experts = tuple(sorted(neighbor_set))
    demand_sum = sum(demands[i] for i in violated_tokens)
    effective_capacity = sum(min(capacities[j], deg_a[j]) for j in range(num_experts))
    raw_neighbor_capacity = sum(capacities[j] for j in neighbor_experts)
    deficit = demand_sum - effective_capacity
    if deficit <= 0:
        raise RuntimeError(
            f"internal cut error: infeasible Hall witness has non-positive deficit ({deficit})"
        )

    return HallWitness(
        violated_tokens=violated_tokens,
        saturated_experts=saturated_experts,
        neighbor_experts=neighbor_experts,
        demand_sum=demand_sum,
        effective_capacity=effective_capacity,
        raw_neighbor_capacity=raw_neighbor_capacity,
        deficit=deficit,
    )


def verify_flow_certificate(
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    solution: MoEFlowSolution,
    *,
    top_k: int | Sequence[int] | None = None,
    strict: bool = True,
) -> tuple[bool, str]:
    """
    Independently verify primal feasibility, KKT dual optimality, and Hall witness.

    Reconstructs the residual network solely from problem inputs, assignments,
    and reported node potentials without trusting solver-internal state.
    """

    def _fail(msg: str) -> tuple[bool, str]:
        if strict:
            raise ValueError(msg)
        return False, msg

    if not isinstance(solution, MoEFlowSolution):
        return _fail("solution must be a MoEFlowSolution instance")
    if solution.certificate is None:
        return _fail("solution.certificate is missing")

    eff_top_k: int | Sequence[int] = solution.demands if top_k is None else top_k
    try:
        n_tokens, n_experts, cap_tuple, demands, v_cands, scale, max_scaled = _validate_problem(
            len(capacities),
            capacities,
            candidates,
            eff_top_k,
            solution.cost_scale,
        )
    except ValueError as exc:
        return _fail(f"invalid problem passed to verifier: {exc}")

    if solution.num_tokens != n_tokens or solution.num_experts != n_experts:
        return _fail("solution dimensions do not match problem")
    if solution.capacities != cap_tuple:
        return _fail("solution.capacities mismatch")
    if solution.demands != demands:
        return _fail("solution.demands mismatch")
    if solution.max_scaled_score != max_scaled:
        return _fail(
            f"solution.max_scaled_score mismatch ({solution.max_scaled_score} != {max_scaled})"
        )
    if len(solution.assignments) != n_tokens:
        return _fail("solution.assignments length mismatch")
    if len(solution.expert_loads) != n_experts:
        return _fail("solution.expert_loads length mismatch")

    cand_maps: list[dict[int, tuple[float, int]]] = []
    for i in range(n_tokens):
        cand_maps.append({eid: (sc, scaled) for eid, sc, scaled in v_cands[i]})

    recomputed_loads = [0] * n_experts
    token_used = [0] * n_tokens
    assigned_sets: list[set[int]] = []
    recomputed_scaled_score = 0
    recomputed_int_cost = 0
    total_routed = 0

    for i in range(n_tokens):
        row = solution.assignments[i]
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
            recomputed_loads[eid] += 1
            token_used[i] += 1
            recomputed_scaled_score += exp_scaled
            recomputed_int_cost += max_scaled - exp_scaled
            total_routed += 1
        assigned_sets.append(seen)

    for j in range(n_experts):
        if recomputed_loads[j] != solution.expert_loads[j]:
            return _fail(
                f"expert_loads[{j}] mismatch ({solution.expert_loads[j]} != {recomputed_loads[j]})"
            )
        if recomputed_loads[j] > cap_tuple[j]:
            return _fail(
                f"expert {j} exceeds capacity ({recomputed_loads[j]} > {cap_tuple[j]})"
            )

    total_demand = sum(demands)
    if total_routed != solution.routed_slots:
        return _fail(f"routed_slots mismatch ({solution.routed_slots} != {total_routed})")
    if solution.dropped_slots != total_demand - total_routed:
        return _fail(
            f"dropped_slots mismatch ({solution.dropped_slots} != {total_demand - total_routed})"
        )
    if recomputed_scaled_score != solution.total_scaled_score:
        return _fail(
            f"total_scaled_score mismatch ({solution.total_scaled_score} != {recomputed_scaled_score})"
        )

    cert = solution.certificate
    if cert.total_demand != total_demand or cert.routed_slots != total_routed:
        return _fail("certificate flow counts mismatch")
    if cert.dropped_slots != total_demand - total_routed:
        return _fail("certificate dropped_slots mismatch")
    if cert.total_int_cost != recomputed_int_cost:
        return _fail(
            f"certificate total_int_cost mismatch ({cert.total_int_cost} != {recomputed_int_cost})"
        )

    num_nodes = n_tokens + n_experts + 2
    if len(cert.potentials) != num_nodes:
        return _fail(
            f"potentials length mismatch ({len(cert.potentials)} != {num_nodes})"
        )
    pi = [
        _require_int(p, f"potentials[{idx}]") for idx, p in enumerate(cert.potentials)
    ]

    src = 0
    snk = 1 + n_tokens + n_experts
    min_rc: int | None = None
    checked_edges = 0

    def _check_residual_edge(u: int, v: int, edge_cost: int, label: str) -> str | None:
        nonlocal min_rc, checked_edges
        rc = edge_cost + pi[u] - pi[v]
        checked_edges += 1
        if min_rc is None or rc < min_rc:
            min_rc = rc
        if rc < 0:
            return f"negative reduced cost {rc} on positive-residual edge {label}"
        return None

    for i in range(n_tokens):
        tnode = 1 + i
        if token_used[i] < demands[i]:
            err = _check_residual_edge(src, tnode, 0, f"SRC->t{i}")
            if err is not None:
                return _fail(err)
        if token_used[i] > 0:
            err = _check_residual_edge(tnode, src, 0, f"t{i}->SRC")
            if err is not None:
                return _fail(err)

        assigned = assigned_sets[i]
        for eid, _sc, scaled in v_cands[i]:
            enode = 1 + n_tokens + eid
            edge_cost = max_scaled - scaled
            if eid in assigned:
                err = _check_residual_edge(enode, tnode, -edge_cost, f"e{eid}->t{i}")
            else:
                err = _check_residual_edge(tnode, enode, edge_cost, f"t{i}->e{eid}")
            if err is not None:
                return _fail(err)

    for j in range(n_experts):
        enode = 1 + n_tokens + j
        if recomputed_loads[j] < cap_tuple[j]:
            err = _check_residual_edge(enode, snk, 0, f"e{j}->SNK")
            if err is not None:
                return _fail(err)
        if recomputed_loads[j] > 0:
            err = _check_residual_edge(snk, enode, 0, f"SNK->e{j}")
            if err is not None:
                return _fail(err)

    expected_feasible = total_routed == total_demand
    if solution.feasible != expected_feasible or cert.feasible != expected_feasible:
        return _fail("feasibility flag inconsistent with routed vs total demand")

    if expected_feasible:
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
        deg_a = [0] * n_experts
        nb_set: set[int] = set()
        for tid in hw.violated_tokens:
            for eid in cand_maps[tid]:
                deg_a[eid] += 1
                nb_set.add(eid)
        expected_demand_sum = sum(demands[tid] for tid in hw.violated_tokens)
        expected_eff_cap = sum(min(cap_tuple[j], deg_a[j]) for j in range(n_experts))
        expected_raw_cap = sum(cap_tuple[j] for j in nb_set)
        expected_deficit = expected_demand_sum - expected_eff_cap
        if hw.demand_sum != expected_demand_sum:
            return _fail("Hall witness demand_sum mismatch")
        if hw.effective_capacity != expected_eff_cap:
            return _fail("Hall witness effective_capacity mismatch")
        if hw.raw_neighbor_capacity != expected_raw_cap:
            return _fail("Hall witness raw_neighbor_capacity mismatch")
        if tuple(sorted(nb_set)) != hw.neighbor_experts:
            return _fail("Hall witness neighbor_experts mismatch")
        if expected_deficit <= 0 or hw.deficit != expected_deficit:
            return _fail("Hall witness deficit must be strictly positive")
        if hw.deficit != solution.dropped_slots:
            return _fail(
                f"Hall witness deficit ({hw.deficit}) != dropped_slots ({solution.dropped_slots})"
            )

    if cert.checked_residual_edges != checked_edges:
        return _fail(
            f"checked_residual_edges mismatch ({cert.checked_residual_edges} != {checked_edges})"
        )
    expected_min_rc = 0 if min_rc is None else min_rc
    if cert.min_residual_reduced_cost != expected_min_rc:
        return _fail(
            f"min_residual_reduced_cost mismatch ({cert.min_residual_reduced_cost} != {expected_min_rc})"
        )

    return True, "ok"


def solve_moe_min_cost_flow(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    *,
    cost_scale: int = DEFAULT_COST_SCALE,
    verify: bool = True,
) -> MoEFlowSolution:
    """
    Solve exact integer MoE token-to-expert assignment under capacity caps.

    Uses Token-by-Token Drop-Arc Successive Shortest Path with Lazy-Stamp
    Dijkstra and O(1) settled-set Johnson potential updates over non-negative
    integer fixed-point costs `max_scaled - round(score * scale)`.
    """
    n_tokens, n_experts, cap_tuple, demands, v_cands, scale, max_scaled = _validate_problem(
        num_experts, capacities, candidates, top_k, cost_scale
    )

    min_scaled: int | None = None
    for row in v_cands:
        for _eid, _sc, scaled in row:
            if min_scaled is None or scaled < min_scaled:
                min_scaled = scaled
    delta = (max_scaled - min_scaled) if min_scaled is not None else 0
    # Any simple augmenting path traverses each expert at most once, so its cost
    # cannot exceed n_experts * delta; p_drop strictly exceeds that maximum.
    p_drop = (n_experts + 1) * delta + 1

    num_aug_nodes = n_tokens + n_experts + 1
    snk = n_tokens + n_experts
    adj: list[list[int]] = [[] for _ in range(num_aug_nodes)]
    e_to: list[int] = []
    e_cap: list[int] = []
    e_cost: list[int] = []
    token_edge_records: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_tokens)]

    def _add_edge(u: int, v: int, cap: int, cost: int) -> int:
        eid = len(e_to)
        e_to.append(v)
        e_cap.append(cap)
        e_cost.append(cost)
        adj[u].append(eid)
        e_to.append(u)
        e_cap.append(0)
        e_cost.append(-cost)
        adj[v].append(eid + 1)
        return eid

    for i in range(n_tokens):
        for expert_id, score, scaled in v_cands[i]:
            edge_cost = max_scaled - scaled
            if edge_cost < 0:
                raise RuntimeError("internal invariant violation: negative initial edge cost")
            eid = _add_edge(i, n_tokens + expert_id, 1, edge_cost)
            token_edge_records[i].append((eid, expert_id, score, scaled))

    for j in range(n_experts):
        if cap_tuple[j] > 0:
            _add_edge(n_tokens + j, snk, cap_tuple[j], 0)

    real_edge_limit = len(e_to)
    for i in range(n_tokens):
        if demands[i] > 0:
            _add_edge(i, snk, demands[i], p_drop)

    pi = [0] * num_aug_nodes
    dist = [0] * num_aug_nodes
    seen = [0] * num_aug_nodes
    settled_stamp = [0] * num_aug_nodes
    parent_node = [-1] * num_aug_nodes
    parent_edge = [-1] * num_aug_nodes
    cur_stamp = 0

    for i in range(n_tokens):
        rem = demands[i]
        while rem > 0:
            cur_stamp += 1
            seen[i] = cur_stamp
            dist[i] = 0
            parent_node[i] = -1
            parent_edge[i] = -1
            heap: list[tuple[int, int]] = [(0, i)]
            settled_list: list[int] = []
            snk_dist: int | None = None

            while heap:
                d_u, u = heapq.heappop(heap)
                if settled_stamp[u] == cur_stamp:
                    continue
                settled_stamp[u] = cur_stamp
                settled_list.append(u)
                if u == snk:
                    snk_dist = d_u
                    break
                pi_u = pi[u]
                for eid in adj[u]:
                    if e_cap[eid] <= 0:
                        continue
                    v = e_to[eid]
                    if settled_stamp[v] == cur_stamp:
                        continue
                    rc = e_cost[eid] + pi_u - pi[v]
                    if rc < 0:
                        raise RuntimeError(
                            f"internal Johnson potential invariant broken (rc={rc} on {u}->{v})"
                        )
                    nd = d_u + rc
                    if seen[v] != cur_stamp or nd < dist[v]:
                        seen[v] = cur_stamp
                        dist[v] = nd
                        parent_node[v] = u
                        parent_edge[v] = eid
                        heapq.heappush(heap, (nd, v))

            if snk_dist is None:
                raise RuntimeError("drop arc guarantees sink reachability")

            for v in settled_list:
                pi[v] += dist[v] - snk_dist

            push = rem
            curr = snk
            while curr != i:
                peid = parent_edge[curr]
                if e_cap[peid] < push:
                    push = e_cap[peid]
                curr = parent_node[curr]

            curr = snk
            while curr != i:
                peid = parent_edge[curr]
                e_cap[peid] -= push
                e_cap[peid ^ 1] += push
                curr = parent_node[curr]

            rem -= push

    pi_orig = [pi[snk] - p_drop] + pi
    assignments_list: list[tuple[tuple[int, float], ...]] = []
    expert_loads = [0] * n_experts
    token_used = [0] * n_tokens
    total_score = 0.0
    total_scaled_score = 0
    total_int_cost = 0
    routed_slots = 0

    for i in range(n_tokens):
        chosen: list[tuple[int, float]] = []
        for eid, expert_id, score, scaled in token_edge_records[i]:
            if e_cap[eid] == 0:
                chosen.append((expert_id, score))
                expert_loads[expert_id] += 1
                token_used[i] += 1
                total_score += score
                total_scaled_score += scaled
                total_int_cost += max_scaled - scaled
                routed_slots += 1
        chosen.sort(key=lambda item: (-item[1], item[0]))
        assignments_list.append(tuple(chosen))

    total_demand = sum(demands)
    dropped_slots = total_demand - routed_slots
    feasible = dropped_slots == 0

    hall_witness: HallWitness | None = None
    if not feasible:
        reachable_aug = [False] * num_aug_nodes
        q: deque[int] = deque()
        for i in range(n_tokens):
            if token_used[i] < demands[i]:
                reachable_aug[i] = True
                q.append(i)
        while q:
            u = q.popleft()
            for eid in adj[u]:
                if eid < real_edge_limit and e_cap[eid] > 0:
                    v = e_to[eid]
                    if not reachable_aug[v]:
                        reachable_aug[v] = True
                        q.append(v)
        if reachable_aug[snk]:
            raise RuntimeError(
                "internal cut error: real residual path to sink exists despite dropped slots"
            )
        reachable_orig = [True] + reachable_aug
        hall_witness = _build_hall_witness(
            n_tokens, n_experts, cap_tuple, demands, v_cands, reachable_orig
        )

    orig_src = 0
    orig_snk = 1 + n_tokens + n_experts
    min_rc: int | None = None
    checked_edges = 0

    def _accum_rc(u: int, v: int, edge_cost: int) -> None:
        nonlocal min_rc, checked_edges
        rc = edge_cost + pi_orig[u] - pi_orig[v]
        checked_edges += 1
        if min_rc is None or rc < min_rc:
            min_rc = rc

    for i in range(n_tokens):
        tnode = 1 + i
        if token_used[i] < demands[i]:
            _accum_rc(orig_src, tnode, 0)
        if token_used[i] > 0:
            _accum_rc(tnode, orig_src, 0)
        for eid, expert_id, _sc, scaled in token_edge_records[i]:
            enode = 1 + n_tokens + expert_id
            edge_cost = max_scaled - scaled
            if e_cap[eid] == 0:
                _accum_rc(enode, tnode, -edge_cost)
            else:
                _accum_rc(tnode, enode, edge_cost)

    for j in range(n_experts):
        enode = 1 + n_tokens + j
        if expert_loads[j] < cap_tuple[j]:
            _accum_rc(enode, orig_snk, 0)
        if expert_loads[j] > 0:
            _accum_rc(orig_snk, enode, 0)

    cert = FlowCertificate(
        feasible=feasible,
        total_demand=total_demand,
        routed_slots=routed_slots,
        dropped_slots=dropped_slots,
        total_int_cost=total_int_cost,
        potentials=tuple(pi_orig),
        min_residual_reduced_cost=0 if min_rc is None else min_rc,
        checked_residual_edges=checked_edges,
        hall_witness=hall_witness,
        verified=False,
    )

    prelim = MoEFlowSolution(
        num_tokens=n_tokens,
        num_experts=n_experts,
        demands=demands,
        capacities=cap_tuple,
        assignments=tuple(assignments_list),
        expert_loads=tuple(expert_loads),
        routed_slots=routed_slots,
        dropped_slots=dropped_slots,
        total_score=total_score,
        total_scaled_score=total_scaled_score,
        cost_scale=scale,
        max_scaled_score=max_scaled,
        feasible=feasible,
        certificate=cert,
    )

    if verify:
        verify_flow_certificate(cap_tuple, candidates, prelim, top_k=demands, strict=True)
        verified_cert = FlowCertificate(
            feasible=cert.feasible,
            total_demand=cert.total_demand,
            routed_slots=cert.routed_slots,
            dropped_slots=cert.dropped_slots,
            total_int_cost=cert.total_int_cost,
            potentials=cert.potentials,
            min_residual_reduced_cost=cert.min_residual_reduced_cost,
            checked_residual_edges=cert.checked_residual_edges,
            hall_witness=cert.hall_witness,
            verified=True,
        )
        return MoEFlowSolution(
            num_tokens=prelim.num_tokens,
            num_experts=prelim.num_experts,
            demands=prelim.demands,
            capacities=prelim.capacities,
            assignments=prelim.assignments,
            expert_loads=prelim.expert_loads,
            routed_slots=prelim.routed_slots,
            dropped_slots=prelim.dropped_slots,
            total_score=prelim.total_score,
            total_scaled_score=prelim.total_scaled_score,
            cost_scale=prelim.cost_scale,
            max_scaled_score=prelim.max_scaled_score,
            feasible=prelim.feasible,
            certificate=verified_cert,
        )
    return prelim


def check_capacity_feasibility(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    *,
    cost_scale: int = DEFAULT_COST_SCALE,
) -> tuple[bool, int, int, HallWitness | None]:
    """Check exact integer Hall feasibility and return optional violation witness."""
    sol = solve_moe_min_cost_flow(
        num_experts, capacities, candidates, top_k, cost_scale=cost_scale, verify=True
    )
    witness = None if sol.certificate is None else sol.certificate.hall_witness
    return sol.feasible, sol.routed_slots, sum(sol.demands), witness


def greedy_top_k_drop(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    *,
    cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    """
    Standard token-order top-k greedy MoE capacity dropping.

    Each token evaluates only its top-`demand_i` candidates and drops any slot
    whose target expert is already at capacity.
    """
    t0 = time.perf_counter()
    n_tokens, n_experts, cap_tuple, demands, v_cands, _scale, _max_s = _validate_problem(
        num_experts, capacities, candidates, top_k, cost_scale
    )
    loads = [0] * n_experts
    out: list[tuple[tuple[int, float], ...]] = []
    routed = 0
    total_score = 0.0
    total_scaled = 0

    for i in range(n_tokens):
        ordered = sorted(v_cands[i], key=lambda item: (-item[1], item[0]))
        chosen: list[tuple[int, float]] = []
        for eid, sc, scaled in ordered[: demands[i]]:
            if loads[eid] < cap_tuple[eid]:
                loads[eid] += 1
                chosen.append((eid, sc))
                routed += 1
                total_score += sc
                total_scaled += scaled
        out.append(tuple(chosen))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return HeuristicSummary(
        method="greedy_top_k_drop",
        assignments=tuple(out),
        expert_loads=tuple(loads),
        routed_slots=routed,
        dropped_slots=sum(demands) - routed,
        total_score=total_score,
        total_scaled_score=total_scaled,
        elapsed_ms=elapsed_ms,
    )


def greedy_fallback_token_order(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    *,
    cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    """Token-arrival greedy scan over full eligible candidate pool with fallback."""
    t0 = time.perf_counter()
    n_tokens, n_experts, cap_tuple, demands, v_cands, _scale, _max_s = _validate_problem(
        num_experts, capacities, candidates, top_k, cost_scale
    )
    loads = [0] * n_experts
    out: list[tuple[tuple[int, float], ...]] = []
    routed = 0
    total_score = 0.0
    total_scaled = 0

    for i in range(n_tokens):
        ordered = sorted(v_cands[i], key=lambda item: (-item[1], item[0]))
        chosen: list[tuple[int, float]] = []
        for eid, sc, scaled in ordered:
            if len(chosen) >= demands[i]:
                break
            if loads[eid] < cap_tuple[eid]:
                loads[eid] += 1
                chosen.append((eid, sc))
                routed += 1
                total_score += sc
                total_scaled += scaled
        out.append(tuple(chosen))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return HeuristicSummary(
        method="greedy_fallback_token_order",
        assignments=tuple(out),
        expert_loads=tuple(loads),
        routed_slots=routed,
        dropped_slots=sum(demands) - routed,
        total_score=total_score,
        total_scaled_score=total_scaled,
        elapsed_ms=elapsed_ms,
    )


def greedy_score_order(
    num_experts: int,
    capacities: Sequence[int],
    candidates: Sequence[Sequence[tuple[int, float]]],
    top_k: int | Sequence[int],
    *,
    cost_scale: int = DEFAULT_COST_SCALE,
) -> HeuristicSummary:
    """Global descending-score greedy baseline over all eligible candidates."""
    t0 = time.perf_counter()
    n_tokens, n_experts, cap_tuple, demands, v_cands, _scale, _max_s = _validate_problem(
        num_experts, capacities, candidates, top_k, cost_scale
    )
    all_edges: list[tuple[int, float, int, int]] = []
    for i in range(n_tokens):
        for eid, sc, scaled in v_cands[i]:
            all_edges.append((scaled, sc, i, eid))
    all_edges.sort(key=lambda item: (-item[0], item[2], item[3]))

    loads = [0] * n_experts
    tok_lists: list[list[tuple[int, float]]] = [[] for _ in range(n_tokens)]
    routed = 0
    total_score = 0.0
    total_scaled = 0

    for scaled, sc, i, eid in all_edges:
        if len(tok_lists[i]) < demands[i] and loads[eid] < cap_tuple[eid]:
            loads[eid] += 1
            tok_lists[i].append((eid, sc))
            routed += 1
            total_score += sc
            total_scaled += scaled

    out = tuple(tuple(sorted(row, key=lambda x: (-x[1], x[0]))) for row in tok_lists)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return HeuristicSummary(
        method="greedy_score_order",
        assignments=out,
        expert_loads=tuple(loads),
        routed_slots=routed,
        dropped_slots=sum(demands) - routed,
        total_score=total_score,
        total_scaled_score=total_scaled,
        elapsed_ms=elapsed_ms,
    )


def generate_zipfian_moe_workload(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    candidate_pool_size: int | None = None,
    capacity_factor: float = 1.05,
    zipf_alpha: float = 1.15,
    seed: int = 42,
) -> tuple[list[int], list[list[tuple[int, float]]]]:
    """
    Generate synthetic skewed Zipfian MoE routing logits + uniform capacity caps.

    Models hot-expert skew typical of MiniCPM5 / Qwen4 MoE layers.
    """
    n_tok = _require_int(num_tokens, "num_tokens", min_value=1)
    n_exp = _require_int(num_experts, "num_experts", min_value=1)
    k = _require_int(top_k, "top_k", min_value=1, max_value=n_exp)
    pool = n_exp if candidate_pool_size is None else _require_int(
        candidate_pool_size, "candidate_pool_size", min_value=k, max_value=n_exp
    )
    cf = _require_finite_float(capacity_factor, "capacity_factor")
    if cf <= 0.0:
        raise ValueError(f"capacity_factor must be > 0 (got {cf})")
    alpha = _require_finite_float(zipf_alpha, "zipf_alpha")
    if alpha < 0.0:
        raise ValueError(f"zipf_alpha must be >= 0 (got {alpha})")
    seed_i = _require_int(seed, "seed")

    rng = random.Random(seed_i)
    # Skewed base popularity prior over experts (Zipf rank weights).
    priors = [1.0 / ((rank + 1.0) ** alpha) for rank in range(n_exp)]
    expert_order = list(range(n_exp))
    rng.shuffle(expert_order)
    base_bias = [0.0] * n_exp
    for rank, eid in enumerate(expert_order):
        base_bias[eid] = 0.85 * math.log1p(12.0 * priors[rank])

    candidates: list[list[tuple[int, float]]] = []
    for _tok in range(n_tok):
        raw_logits = [base_bias[e] + rng.gauss(0.0, 0.55) for e in range(n_exp)]
        max_l = max(raw_logits)
        exps = [math.exp(v - max_l) for v in raw_logits]
        denom = sum(exps)
        probs = [x / denom for x in exps]
        top_eids = sorted(range(n_exp), key=lambda e: (-probs[e], e))[:pool]
        candidates.append([(eid, round(probs[eid], 6)) for eid in top_eids])

    avg_load = (n_tok * k) / float(n_exp)
    cap_per_expert = max(1, int(math.ceil(cf * avg_load)))
    capacities = [cap_per_expert] * n_exp
    return capacities, candidates


def benchmark_greedy_vs_flow(
    configs: Sequence[tuple[str, int, int, int, int, float, float, int]] | None = None,
) -> list[GreedyComparisonRow]:
    """Benchmark exact min-cost flow against greedy baselines on skewed MoE workloads."""
    default_configs: tuple[tuple[str, int, int, int, int, float, float, int], ...] = (
        ("E32_k2_N64_top2", 64, 32, 2, 2, 1.05, 1.15, 101),
        ("E32_k2_N128_pool4", 128, 32, 2, 4, 1.05, 1.15, 102),
        ("E64_k4_N256_top4", 256, 64, 4, 4, 1.05, 1.20, 201),
        ("E64_k4_N256_pool8", 256, 64, 4, 8, 1.05, 1.20, 202),
        ("E128_k8_N512_top8", 512, 128, 8, 8, 1.05, 1.25, 301),
        ("E128_k8_N512_pool16", 512, 128, 8, 16, 1.05, 1.25, 302),
    )
    suite = default_configs if configs is None else configs
    rows: list[GreedyComparisonRow] = []

    for label, n_tok, n_exp, k, pool, cf, alpha, seed in suite:
        capacities, candidates = generate_zipfian_moe_workload(
            n_tok,
            n_exp,
            k,
            candidate_pool_size=pool,
            capacity_factor=cf,
            zipf_alpha=alpha,
            seed=seed,
        )
        t0 = time.perf_counter()
        sol = solve_moe_min_cost_flow(n_exp, capacities, candidates, k, verify=True)
        flow_ms = (time.perf_counter() - t0) * 1000.0

        g_topk = greedy_top_k_drop(n_exp, capacities, candidates, k)
        g_fb = greedy_fallback_token_order(n_exp, capacities, candidates, k)
        g_sc = greedy_score_order(n_exp, capacities, candidates, k)

        verified_ok = sol.certificate is not None and sol.certificate.verified
        rows.append(
            GreedyComparisonRow(
                label=label,
                num_tokens=n_tok,
                num_experts=n_exp,
                top_k=k,
                candidate_pool_size=pool,
                capacity_per_expert=capacities[0],
                zipf_alpha=alpha,
                feasible=sol.feasible,
                flow_routed_slots=sol.routed_slots,
                flow_dropped_slots=sol.dropped_slots,
                flow_total_score=sol.total_score,
                flow_elapsed_ms=flow_ms,
                greedy_topk_dropped_slots=g_topk.dropped_slots,
                greedy_topk_total_score=g_topk.total_score,
                greedy_fallback_dropped_slots=g_fb.dropped_slots,
                greedy_fallback_total_score=g_fb.total_score,
                greedy_score_dropped_slots=g_sc.dropped_slots,
                greedy_score_total_score=g_sc.total_score,
                dropped_reduction_vs_topk=g_topk.dropped_slots - sol.dropped_slots,
                dropped_reduction_vs_fallback=g_fb.dropped_slots - sol.dropped_slots,
                score_gain_vs_topk=sol.total_score - g_topk.total_score,
                score_gain_vs_fallback=sol.total_score - g_fb.total_score,
                score_gain_vs_score_order=sol.total_score - g_sc.total_score,
                certificate_verified=verified_ok,
            )
        )
    return rows


def run_self_test() -> dict[str, object]:
    """Execute standalone self-tests verifying KKT certificates and Hall witnesses."""
    # Case 1: Augmenting-path counterexample where greedy fails capacity & score.
    caps1 = [1, 1]
    cands1 = [
        [(0, 0.90), (1, 0.85)],
        [(0, 0.80)],
    ]
    sol1 = solve_moe_min_cost_flow(2, caps1, cands1, 1, verify=True)
    if not sol1.feasible or sol1.routed_slots != 2:
        raise RuntimeError("self-test Case 1 expected feasible full routing (2 slots)")
    g1 = greedy_fallback_token_order(2, caps1, cands1, 1)
    if g1.dropped_slots <= sol1.dropped_slots:
        raise RuntimeError("self-test Case 1 expected greedy to drop a slot while flow succeeds")

    # Case 2: Infeasible demand yielding verified Hall witness with exact deficit.
    caps2 = [1, 1, 5]
    cands2 = [
        [(0, 0.9), (1, 0.8)],
        [(0, 0.85), (1, 0.75)],
        [(0, 0.7), (1, 0.6)],
        [(2, 0.95)],
    ]
    feasible2, routed2, demand2, hw2 = check_capacity_feasibility(3, caps2, cands2, 1)
    if feasible2 or routed2 != 3 or demand2 != 4 or hw2 is None:
        raise RuntimeError("self-test Case 2 expected infeasible with Hall witness")
    if hw2.deficit != 1 or set(hw2.violated_tokens) != {0, 1, 2}:
        raise RuntimeError(f"self-test Case 2 unexpected Hall witness: {hw2!r}")

    # Case 3: Negative-cycle fail-closed check on _bellman_ford_potentials helper.
    try:
        _bellman_ford_potentials(2, [[0], [1]], [1, 0], [1, 1], [-1, -1], 0)
        raise RuntimeError("self-test Case 3 expected negative cycle ValueError")
    except ValueError:
        pass

    return {
        "self_test": "PASS",
        "case1_flow_score": round(sol1.total_score, 6),
        "case1_greedy_dropped": g1.dropped_slots,
        "case2_hall_deficit": hw2.deficit,
        "case2_violated_tokens": list(hw2.violated_tokens),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Exact integer MoE capacity feasibility and min-cost flow solver"
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in exact self-tests")
    ap.add_argument("--benchmark", action="store_true", help="Run Zipfian greedy vs flow benchmark")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    run_st = args.self_test or not args.benchmark
    payload: dict[str, object] = {}

    if run_st:
        st = run_self_test()
        payload["self_test"] = st
        if not args.json:
            print(f"[PASS] self-test: {st}")

    if args.benchmark:
        rows = benchmark_greedy_vs_flow()
        payload["benchmark"] = [row.__dict__ for row in rows]
        if not args.json:
            print(
                f"{'Case':<22} {'N/E/k/pool':<16} {'Feas':<5} "
                f"{'FlowDrop':>8} {'GkDrop':>7} {'GfbDrop':>8} "
                f"{'ScoreGain_Gfb':>14} {'ms':>7} {'KKT':>4}"
            )
            for r in rows:
                shape = f"{r.num_tokens}/{r.num_experts}/{r.top_k}/{r.candidate_pool_size}"
                kkt = "OK" if r.certificate_verified else "FAIL"
                print(
                    f"{r.label:<22} {shape:<16} {str(r.feasible):<5} "
                    f"{r.flow_dropped_slots:>8d} {r.greedy_topk_dropped_slots:>7d} "
                    f"{r.greedy_fallback_dropped_slots:>8d} "
                    f"{r.score_gain_vs_fallback:>14.6f} {r.flow_elapsed_ms:>7.2f} {kkt:>4}"
                )

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
