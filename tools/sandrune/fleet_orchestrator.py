#!/usr/bin/env python3
"""
SandRunes Heterogeneous Fleet Orchestrator & Proven Unplug/Failover Engine (Bet #5).

Clearly distinguishes and orchestrates all 3 multi-device execution modes without
conflating routing with distributed inference:
  1. `route`           -- Prefix-affinity multi-node routing (separate workloads or
                          hot-KV sessions across heterogeneous devices; phone/tablet
                          controller + laptop + handheld/desktop).
  2. `split`           -- Heterogeneous `ggml-rpc` layer split + disaggregated
                          prefill/decode for models no single participating device
                          fits independently (or when split beats best single device).
  3. `tensor_parallel` -- Collective AllReduce tensor parallelism, strictly gated to
                          high-speed interconnects (>= 40 Gbps Thunderbolt/USB4/RDMA;
                          fails closed on Wi-Fi / 1GbE / Tailnet DERP).

Includes an explicit typed `FleetFailoverFSM` with zero implicit state transitions,
quarantine-before-replay (zero split-brain), fail-closed survivor capacity verification,
and a live multi-server HTTP failover driver emitting SHA-256-sealed receipts.

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import http.client
import json
import math
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh_parallel  # noqa: E402
import prove  # noqa: E402

PLAN_SCHEMA = "sandrune.fleet_plan.v1"
RECEIPT_SCHEMA = "sandrune.fleet_failover_receipt.v1"
GIB = 1024.0 ** 3

EXECUTION_MODES = ("auto", "route", "split", "tensor_parallel")
TENSOR_MIN_LINK_BW_GBPS = mesh_parallel.TENSOR_MIN_LINK_BW_GBPS  # 40.0 Gbps

FSM_STATES = (
    "IDLE",
    "EXECUTING",
    "NODE_FAULT_DETECTED",
    "REPLANNING",
    "REPLAYING",
    "RECOVERED",
    "UNRECOVERABLE_CAPACITY_LOSS",
    "ABORTED_BUDGET_EXCEEDED",
)

TERMINAL_FSM_STATES = frozenset({
    "RECOVERED",
    "UNRECOVERABLE_CAPACITY_LOSS",
    "ABORTED_BUDGET_EXCEEDED",
})

ALLOWED_FSM_TRANSITIONS: dict[str, frozenset[str]] = {
    "IDLE": frozenset({"EXECUTING"}),
    "EXECUTING": frozenset({"RECOVERED", "NODE_FAULT_DETECTED"}),
    "NODE_FAULT_DETECTED": frozenset({"REPLANNING", "ABORTED_BUDGET_EXCEEDED"}),
    "REPLANNING": frozenset({"REPLAYING", "UNRECOVERABLE_CAPACITY_LOSS", "ABORTED_BUDGET_EXCEEDED"}),
    "REPLAYING": frozenset({"RECOVERED", "NODE_FAULT_DETECTED", "ABORTED_BUDGET_EXCEEDED"}),
    "RECOVERED": frozenset(),
    "UNRECOVERABLE_CAPACITY_LOSS": frozenset(),
    "ABORTED_BUDGET_EXCEEDED": frozenset(),
}


def _safe_id(raw: Any, fallback: str = "node") -> str:
    s = re.sub(r"[^A-Za-z0-9._-]", "_", str(raw or "").strip())[:64]
    return s or fallback


def _to_mesh_peer(node: Mapping[str, Any]) -> mesh_parallel.MeshPeer:
    if isinstance(node, mesh_parallel.MeshPeer):
        return node
    pid = _safe_id(node.get("peer_id") or node.get("node_id") or node.get("id") or node.get("name"), "node")
    if "free_vram_bytes" in node:
        free_b = int(node["free_vram_bytes"])
    else:
        gib = float(
            node.get("safe_budget_gib")
            or node.get("mem_available_gib")
            or node.get("ram_gib")
            or 4.0
        )
        free_b = max(1, int(round(gib * GIB)))
    mem_bw = float(node.get("mem_bw_gbps") or node.get("peak_bw_gbs") or 40.0)
    link_bw = float(node.get("link_bw_gbps") or 1.0)
    link_rtt = float(node.get("link_rtt_ms") if node.get("link_rtt_ms") is not None else node.get("latency_ms", 1.5))
    healthy = bool(node.get("healthy", node.get("online", True)))
    return mesh_parallel.MeshPeer(
        peer_id=pid,
        free_vram_bytes=max(1, free_b),
        mem_bw_gbps=max(0.1, mem_bw),
        link_bw_gbps=max(0.01, link_bw),
        link_rtt_ms=max(0.0, link_rtt),
        healthy=healthy,
    )


def _to_model_spec(model: Mapping[str, Any]) -> mesh_parallel.ModelSpec:
    if isinstance(model, mesh_parallel.ModelSpec):
        return model
    if "layer_bytes" in model and "n_layers" in model:
        return mesh_parallel.ModelSpec.from_dict(model)
    weights_gib = float(model.get("weights_gib") or 8.0)
    if not math.isfinite(weights_gib) or weights_gib <= 0.0:
        raise ValueError("model.weights_gib must be finite and > 0")
    n_layers = int(model.get("n_layers") or (64 if weights_gib >= 16.0 else (40 if weights_gib >= 8.0 else 32)))
    n_ctx = int(model.get("n_ctx") or 8192)
    kv_mult = {"f16": 1.0, "q8_0": 0.55, "q4_0": 0.30}.get(str(model.get("kv_type") or "q8_0").lower(), 0.55)
    total_w_bytes = int(round(weights_gib * GIB))
    non_layer_bytes = int(round(total_w_bytes * 0.06))
    layer_bytes = max(1, (total_w_bytes - non_layer_bytes) // n_layers)
    kv_total_bytes = int(round(max(0.25, 0.35 + weights_gib * 0.045) * (n_ctx / 8192.0) * kv_mult * GIB))
    kv_per_layer = max(0, kv_total_bytes // n_layers)
    hidden_bytes = int(model.get("hidden_bytes_per_token") or (16384 if weights_gib >= 16.0 else 8192))
    is_moe = bool(model.get("is_moe", False))
    n_experts = int(model.get("n_experts", 0)) if is_moe else 0
    active_experts = int(model.get("active_experts", 0)) if is_moe else 0
    return mesh_parallel.ModelSpec(
        n_layers=n_layers,
        layer_bytes=layer_bytes,
        non_layer_bytes=non_layer_bytes,
        kv_bytes_per_layer=kv_per_layer,
        hidden_bytes_per_token=hidden_bytes,
        is_moe=is_moe,
        n_experts=n_experts,
        active_experts=active_experts,
    )


def plan_fleet_execution(
    nodes: Sequence[Mapping[str, Any] | mesh_parallel.MeshPeer],
    model: Mapping[str, Any] | mesh_parallel.ModelSpec,
    *,
    requested_mode: str = "auto",
    act_quant: str = "q8_0",
    reserve_frac: float = 0.10,
    stage_timeout_ms: float = 5000.0,
) -> dict[str, Any]:
    """
    Produce an explicit, honest heterogeneous fleet execution plan across:
      - `route`           (single-node fit / prefix-affinity multi-node routing)
      - `split`           (heterogeneous `ggml-rpc` layer split across >= 2 devices)
      - `tensor_parallel` (AllReduce TP gated strictly at min_link_bw >= 40 Gbps)
    """
    req = str(requested_mode or "auto").strip().lower()
    if req not in EXECUTION_MODES:
        raise ValueError(f"requested_mode must be one of {EXECUTION_MODES}, got {requested_mode!r}")

    peers = [_to_mesh_peer(n) for n in nodes]
    mspec = _to_model_spec(model)
    healthy = [p for p in peers if p.healthy]
    offline = [p.peer_id for p in peers if not p.healthy]

    model_total_gib = round(mspec.total_bytes / GIB, 3)
    usable_by_peer = {p.peer_id: p.usable_vram_bytes(reserve_frac) for p in healthy}
    total_usable_bytes = sum(usable_by_peer.values())
    best_single_bytes = max(usable_by_peer.values(), default=0)
    any_single_fits = best_single_bytes >= mspec.total_bytes
    min_link_bw = min((p.link_bw_gbps for p in healthy), default=0.0)

    # Explicit TP admission check (fail closed below 40 Gbps).
    tp_admitted = len(healthy) >= 2 and min_link_bw >= TENSOR_MIN_LINK_BW_GBPS
    tp_rejection_reason = (
        None if tp_admitted else (
            "requires >= 2 healthy nodes" if len(healthy) < 2
            else f"TENSOR_MODE_REQUIRES_{int(TENSOR_MIN_LINK_BW_GBPS)}GBPS (slowest link is {min_link_bw:.2f} Gbps)"
        )
    )

    if req == "tensor_parallel" and not tp_admitted:
        raise ValueError(tp_rejection_reason or "tensor_parallel rejected")

    # Map fleet mode onto mesh_parallel SV-04 planner.
    mp_mode_map = {
        "auto": "auto",
        "route": "local",
        "split": "pipeline",
        "tensor_parallel": "tensor",
    }
    parallel_plan = mesh_parallel.plan_mesh_parallel(
        peers,
        mspec,
        mode=mp_mode_map[req],
        act_quant=act_quant,
        reserve_frac=reserve_frac,
        stage_timeout_ms=stage_timeout_ms,
    )

    # Translate planner mode into explicit Bet #5 public execution_mode.
    if parallel_plan.mode == "local":
        exec_mode = "route"
    elif parallel_plan.mode == "tensor":
        exec_mode = "tensor_parallel"
    else:
        exec_mode = "split"

    # Build rich per-node telemetry + placement rows.
    placements: list[dict[str, Any]] = []
    rpc_workers: list[str] = []
    for st in parallel_plan.stages:
        usable_b = int(st["usable_vram_bytes"])
        assigned_b = int(st["assigned_vram_bytes"])
        pressure_pct = round((assigned_b / max(1, usable_b)) * 100.0, 2)
        placements.append({
            "stage_index": int(st["stage_index"]),
            "peer_id": str(st["peer_id"]),
            "role": str(st["role"]),
            "layers_start": int(st["layers_start"]),
            "layers_end": int(st["layers_end"]),
            "layer_count": int(st["layer_count"]),
            "assigned_gib": round(assigned_b / GIB, 3),
            "usable_gib": round(usable_b / GIB, 3),
            "free_after_gib": round(int(st["free_after_bytes"]) / GIB, 3),
            "memory_pressure_pct": pressure_pct,
            "mem_bw_gbps": float(st["mem_bw_gbps"]),
            "compute_ms": float(st["compute_ms"]),
        })
        if st["role"] != "coordinator":
            rpc_workers.append(str(st["peer_id"]))

    exceeds_single = (exec_mode in ("split", "tensor_parallel")) and (not any_single_fits)
    disagg_capable = len(healthy) >= 2 and any_single_fits

    return {
        "schema": PLAN_SCHEMA,
        "requested_mode": req,
        "execution_mode": exec_mode,
        "sv04_mode": parallel_plan.mode,
        "exceeds_best_single_device": exceeds_single,
        "any_single_device_fits": any_single_fits,
        "disagg_prefill_decode_eligible": disagg_capable,
        "tensor_parallel_gate": {
            "admitted": tp_admitted,
            "min_required_gbps": TENSOR_MIN_LINK_BW_GBPS,
            "observed_min_link_gbps": round(min_link_bw, 3),
            "rejection_reason": tp_rejection_reason,
        },
        "model": {
            "n_layers": mspec.n_layers,
            "total_gib": model_total_gib,
            "is_moe": mspec.is_moe,
        },
        "cluster": {
            "healthy_count": len(healthy),
            "offline_peers": offline,
            "total_usable_gib": round(total_usable_bytes / GIB, 3),
            "best_single_usable_gib": round(best_single_bytes / GIB, 3),
            "deficit_single_gib": round(max(0.0, (mspec.total_bytes - best_single_bytes) / GIB), 3),
        },
        "telemetry": {
            "compute_ms_per_tok": round(parallel_plan.compute_ms, 3),
            "activation_transfer_ms_per_tok": round(parallel_plan.network_ms, 3),
            "total_step_ms_per_tok": round(parallel_plan.step_ms, 3),
            "estimated_tokens_per_sec": round(parallel_plan.tokens_per_sec, 2),
            "wire_bytes_per_token": int(parallel_plan.total_wire_bytes_per_token),
            "act_quant": parallel_plan.act_quant,
            "stage_timeout_exceeded": parallel_plan.stage_timeout_exceeded,
        },
        "placements": placements,
        "hops": [dict(h) for h in parallel_plan.hops],
        "failover_readiness": dict(parallel_plan.failover_by_peer),
        "rpc_worker_peers": rpc_workers,
    }


@dataclass
class FleetFailoverFSM:
    """
    Explicit typed finite-state machine for heterogeneous fleet failover & replay.

    Invariants enforced on every transition:
      - Every transition must exist in ALLOWED_FSM_TRANSITIONS.
      - Active execution owner count is ALWAYS <= 1 (zero split-brain).
      - Dropped/quarantined nodes can NEVER be assigned as replay owner.
      - Bounded attempts (`max_attempts`) and deadline (`recovery_timeout_ms`).
    """

    max_attempts: int = 3
    recovery_timeout_ms: float = 10_000.0
    state: str = "IDLE"
    active_owner: str | None = None
    quarantined_nodes: set[str] = field(default_factory=set)
    attempts: int = 0
    duplicate_replies: int = 0
    partial_stream_interrupted: bool = False
    started_monotonic: float = field(default_factory=time.monotonic)
    history: list[dict[str, Any]] = field(default_factory=list)

    def _transition(self, target: str, reason: str) -> None:
        if target not in FSM_STATES:
            raise ValueError(f"unknown FSM state: {target!r}")
        allowed = ALLOWED_FSM_TRANSITIONS[self.state]
        if target not in allowed:
            raise RuntimeError(f"illegal FSM transition {self.state} -> {target} ({reason})")
        prev = self.state
        self.state = target
        self.history.append({
            "from": prev,
            "to": target,
            "reason": reason,
            "elapsed_ms": round((time.monotonic() - self.started_monotonic) * 1000.0, 2),
        })

    def start_execution(self, owner_peer_id: str) -> None:
        pid = _safe_id(owner_peer_id)
        if pid in self.quarantined_nodes:
            raise RuntimeError(f"cannot assign quarantined node {pid!r} as active owner")
        self._transition("EXECUTING", f"assigned_owner:{pid}")
        self.active_owner = pid

    def mark_complete(self) -> None:
        self._transition("RECOVERED", f"completed_on:{self.active_owner}")

    def report_node_fault(
        self,
        failed_peer_id: str,
        *,
        error: str,
        bytes_already_emitted: int = 0,
    ) -> None:
        pid = _safe_id(failed_peer_id)
        # Quarantine FIRST before transitioning to replan (eliminates split-brain).
        self.quarantined_nodes.add(pid)
        if self.active_owner == pid:
            self.active_owner = None
        if int(bytes_already_emitted) > 0:
            self.partial_stream_interrupted = True
        self._transition("NODE_FAULT_DETECTED", f"fault:{pid}:{error[:80]}")

    def begin_replan(self) -> None:
        elapsed_ms = (time.monotonic() - self.started_monotonic) * 1000.0
        if self.attempts >= self.max_attempts or elapsed_ms > self.recovery_timeout_ms:
            self._transition("ABORTED_BUDGET_EXCEEDED", "recovery_budget_exhausted")
            return
        self.attempts += 1
        self._transition("REPLANNING", f"attempt:{self.attempts}")

    def fail_unrecoverable_capacity(self, deficit_gib: float) -> None:
        self.active_owner = None
        self._transition("UNRECOVERABLE_CAPACITY_LOSS", f"deficit_gib:{deficit_gib:.3f}")

    def begin_replay(self, survivor_peer_id: str) -> None:
        pid = _safe_id(survivor_peer_id)
        if pid in self.quarantined_nodes:
            raise RuntimeError(f"split-brain guard: cannot replay on quarantined node {pid!r}")
        if self.active_owner is not None and self.active_owner != pid:
            raise RuntimeError(f"split-brain guard: existing active_owner {self.active_owner!r} still live")
        self.active_owner = pid
        self._transition("REPLAYING", f"replay_on:{pid}")

    def is_terminal(self) -> bool:
        return self.state in TERMINAL_FSM_STATES


def _post_loopback_chat(
    base_url: str,
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int = 128,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    clean = str(base_url).strip().rstrip("/")
    if not (
        clean.startswith("http://127.0.0.1:")
        or clean.startswith("http://localhost:")
        or clean.startswith("http://[::1]:")
    ):
        raise ValueError("live fleet failover node URL must target loopback http://")
    payload = json.dumps({
        "model": model,
        "messages": [dict(m) for m in messages],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{clean}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status = int(resp.status)
        raw = resp.read()
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    if status >= 500:
        raise RuntimeError(f"upstream HTTP {status}")
    obj = json.loads(raw.decode("utf-8"))
    choices = obj.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    return {"status": status, "content": content, "latency_ms": elapsed_ms, "raw": obj}


def build_failover_receipt(
    *,
    fsm: FleetFailoverFSM,
    dropped_nodes: Sequence[str],
    survivor_nodes: Sequence[str],
    mode_before: str,
    mode_after: str | None,
    replayed_turns: int,
    recovery_ms: float,
    deficit_gib: float = 0.0,
    plan_after: Mapping[str, Any] | None = None,
    build_commit: str | None = None,
) -> dict[str, Any]:
    """Assemble and SHA-256-seal a leak-scrubbed sandrune.fleet_failover_receipt.v1 document."""
    if not fsm.is_terminal():
        raise ValueError(f"cannot seal failover receipt from non-terminal FSM state {fsm.state!r}")

    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "build_commit": build_commit or prove._git_short_rev(),
        "outcome": fsm.state,
        "dropped_nodes": [_safe_id(n) for n in dropped_nodes],
        "survivor_nodes": [_safe_id(n) for n in survivor_nodes],
        "execution_mode_before": str(mode_before),
        "execution_mode_after": str(mode_after) if mode_after is not None else None,
        "recovery_ms": round(max(0.0, float(recovery_ms)), 2),
        "recovery_attempts": int(fsm.attempts),
        "replayed_turns": int(replayed_turns),
        "duplicate_replies": int(fsm.duplicate_replies),
        "partial_stream_interrupted": bool(fsm.partial_stream_interrupted),
        "capacity_deficit_gib": round(max(0.0, float(deficit_gib)), 3),
        "fsm_transitions": list(fsm.history),
        "plan_after": dict(plan_after) if plan_after is not None else None,
    }
    prove._assert_no_leaks(receipt)
    receipt["receipt_sha256"] = prove._canonical_receipt_digest(receipt)
    return receipt


def validate_failover_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validator for sandrune.fleet_failover_receipt.v1 receipts."""
    if not isinstance(payload, Mapping):
        raise ValueError("failover receipt must be a JSON object")
    data = dict(payload)
    if data.get("schema") != RECEIPT_SCHEMA:
        raise ValueError(f"unsupported failover receipt schema: {data.get('schema')!r}")
    if data.get("outcome") not in TERMINAL_FSM_STATES:
        raise ValueError(f"invalid terminal failover outcome: {data.get('outcome')!r}")
    if int(data.get("duplicate_replies", -1)) != 0:
        raise ValueError("split-brain violation: duplicate_replies must be 0")
    prove._assert_no_leaks(data)
    expected = prove._canonical_receipt_digest(data)
    if str(data.get("receipt_sha256") or "") != expected:
        raise ValueError("failover receipt SHA-256 integrity check failed")
    return data


def run_deterministic_failover_drill(
    nodes: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
    *,
    drop_peer_id: str,
    requested_mode: str = "auto",
    reserve_frac: float = 0.10,
) -> dict[str, Any]:
    """
    Execute a deterministic unplug/node-drop failover drill through `FleetFailoverFSM`
    and `plan_fleet_execution()`, verifying either clean survivor re-plan or honest
    `UNRECOVERABLE_CAPACITY_LOSS` with exact deficit bytes.
    """
    t0 = time.monotonic()
    plan_before = plan_fleet_execution(nodes, model, requested_mode=requested_mode, reserve_frac=reserve_frac)
    fsm = FleetFailoverFSM(max_attempts=2, recovery_timeout_ms=5000.0)

    initial_owner = str(plan_before["placements"][0]["peer_id"])
    fsm.start_execution(initial_owner)
    drop_clean = _safe_id(drop_peer_id)
    fsm.report_node_fault(drop_clean, error="simulated_unplug")
    fsm.begin_replan()

    # Rebuild cluster state with dropped node marked offline.
    updated_nodes: list[dict[str, Any]] = []
    for n in nodes:
        nd = dict(n)
        nid = _safe_id(nd.get("peer_id") or nd.get("node_id") or nd.get("id") or nd.get("name"), "node")
        if nid in fsm.quarantined_nodes:
            nd["healthy"] = False
            nd["online"] = False
        updated_nodes.append(nd)

    mspec = _to_model_spec(model)
    survivors = [_to_mesh_peer(n) for n in updated_nodes if _to_mesh_peer(n).healthy]
    surv_usable = sum(p.usable_vram_bytes(reserve_frac) for p in survivors)

    plan_after: dict[str, Any] | None = None
    mode_after: str | None = None
    replayed_turns = 0
    deficit_gib = 0.0

    if not survivors or surv_usable < mspec.total_bytes:
        deficit_gib = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
        fsm.fail_unrecoverable_capacity(deficit_gib)
    else:
        try:
            plan_after = plan_fleet_execution(
                updated_nodes, model, requested_mode="auto", reserve_frac=reserve_frac
            )
            new_owner = str(plan_after["placements"][0]["peer_id"])
            mode_after = str(plan_after["execution_mode"])
            fsm.begin_replay(new_owner)
            replayed_turns = 1
            fsm.mark_complete()
        except ValueError:
            deficit_gib = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit_gib)

    recovery_ms = (time.monotonic() - t0) * 1000.0
    return build_failover_receipt(
        fsm=fsm,
        dropped_nodes=sorted(fsm.quarantined_nodes),
        survivor_nodes=[p.peer_id for p in survivors],
        mode_before=str(plan_before["execution_mode"]),
        mode_after=mode_after,
        replayed_turns=replayed_turns,
        recovery_ms=recovery_ms,
        deficit_gib=deficit_gib,
        plan_after=plan_after,
    )


def execute_live_turn_with_failover(
    nodes: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
    *,
    model_id: str,
    messages: Sequence[Mapping[str, Any]],
    endpoint_by_peer: Mapping[str, str],
    timeout_s: float = 3.0,
    reserve_frac: float = 0.10,
) -> dict[str, Any]:
    """
    Execute a live chat turn across heterogeneous loopback HTTP nodes with automatic
    unplug detection, node quarantine, capacity-verified replanning, and deterministic
    turn replay through `FleetFailoverFSM`.
    """
    t0 = time.monotonic()
    plan_before = plan_fleet_execution(nodes, model, requested_mode="auto", reserve_frac=reserve_frac)
    fsm = FleetFailoverFSM(max_attempts=max(2, len(nodes)), recovery_timeout_ms=15_000.0)

    current_plan = plan_before
    current_owner = str(current_plan["placements"][0]["peer_id"])
    fsm.start_execution(current_owner)

    working_nodes = [dict(n) for n in nodes]
    reply_content = ""
    replayed_turns = 0
    deficit_gib = 0.0

    while not fsm.is_terminal():
        owner = str(fsm.active_owner or "")
        url = endpoint_by_peer.get(owner)
        if not url:
            fsm.report_node_fault(owner, error="missing_endpoint")
        else:
            try:
                res = _post_loopback_chat(url, model=model_id, messages=messages, timeout_s=timeout_s)
                reply_content = res["content"]
                fsm.mark_complete()
                break
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                socket.timeout,
                TimeoutError,
                OSError,
                RuntimeError,
                ValueError,
            ) as exc:
                fsm.report_node_fault(owner, error=type(exc).__name__)

        fsm.begin_replan()
        if fsm.is_terminal():
            break

        for nd in working_nodes:
            nid = _safe_id(nd.get("peer_id") or nd.get("node_id") or nd.get("id") or nd.get("name"), "node")
            if nid in fsm.quarantined_nodes:
                nd["healthy"] = False
                nd["online"] = False

        mspec = _to_model_spec(model)
        survivors = [_to_mesh_peer(n) for n in working_nodes if _to_mesh_peer(n).healthy]
        surv_usable = sum(p.usable_vram_bytes(reserve_frac) for p in survivors)
        if not survivors or surv_usable < mspec.total_bytes:
            deficit_gib = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit_gib)
            break

        try:
            current_plan = plan_fleet_execution(
                working_nodes, model, requested_mode="auto", reserve_frac=reserve_frac
            )
            next_owner = str(current_plan["placements"][0]["peer_id"])
            replayed_turns += 1
            fsm.begin_replay(next_owner)
        except ValueError:
            deficit_gib = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit_gib)
            break

    recovery_ms = (time.monotonic() - t0) * 1000.0
    survivors_final = [_to_mesh_peer(n).peer_id for n in working_nodes if _to_mesh_peer(n).healthy]
    receipt = build_failover_receipt(
        fsm=fsm,
        dropped_nodes=sorted(fsm.quarantined_nodes),
        survivor_nodes=survivors_final,
        mode_before=str(plan_before["execution_mode"]),
        mode_after=str(current_plan["execution_mode"]) if fsm.state == "RECOVERED" else None,
        replayed_turns=replayed_turns,
        recovery_ms=recovery_ms,
        deficit_gib=deficit_gib,
        plan_after=current_plan if fsm.state == "RECOVERED" else None,
    )
    return {
        "reply": reply_content,
        "served_by": fsm.active_owner if fsm.state == "RECOVERED" else None,
        "receipt": receipt,
    }


def _default_demo_cluster() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Representative heterogeneous phone + laptop + handheld cluster for dry-run planning."""
    nodes = [
        {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.6, "healthy": True},
        {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9, "healthy": True},
        {"peer_id": "ipad-m2-8g", "safe_budget_gib": 5.2, "mem_bw_gbps": 100.0, "link_bw_gbps": 1.2, "link_rtt_ms": 1.4, "healthy": True},
    ]
    model = {"weights_gib": 18.0, "n_layers": 64, "n_ctx": 8192, "kv_type": "q8_0"}
    return nodes, model


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Plan heterogeneous fleet execution across route / split / tensor_parallel")
    p_plan.add_argument("--spec", default=None, help="JSON file with {nodes, model} (uses representative 3-device cluster if omitted)")
    p_plan.add_argument("--mode", choices=EXECUTION_MODES, default="auto")
    p_plan.add_argument("--weights-gib", type=float, default=None)
    p_plan.add_argument("--json", action="store_true")

    p_drill = sub.add_parser("drill", help="Run a deterministic unplug/failover drill and emit a sealed receipt")
    p_drill.add_argument("--spec", default=None)
    p_drill.add_argument("--drop", required=True, help="peer_id to unplug during the drill")
    p_drill.add_argument("--mode", choices=EXECUTION_MODES, default="auto")
    p_drill.add_argument("--weights-gib", type=float, default=None)
    p_drill.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.spec:
        raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        nodes = raw["nodes"]
        model = raw["model"]
    else:
        nodes, model = _default_demo_cluster()
    if args.weights_gib is not None:
        model = dict(model)
        model["weights_gib"] = float(args.weights_gib)

    try:
        if args.cmd == "plan":
            out = plan_fleet_execution(nodes, model, requested_mode=args.mode)
        else:
            out = run_deterministic_failover_drill(nodes, model, drop_peer_id=args.drop, requested_mode=args.mode)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(out, sort_keys=True) if args.json else json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
