#!/usr/bin/env python3
"""Heterogeneous fleet orchestrator and proven unplug/failover FSM engine (Bet #5)."""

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

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh_parallel  # noqa: E402
import prove  # noqa: E402

PLAN_SCHEMA = "sandrune.fleet_plan.v1"
RECEIPT_SCHEMA = "sandrune.fleet_failover_receipt.v1"
GIB = 1024.0 ** 3
EXECUTION_MODES = ("auto", "route", "split", "tensor_parallel")
TENSOR_MIN_LINK_BW_GBPS = mesh_parallel.TENSOR_MIN_LINK_BW_GBPS

FSM_STATES: tuple[str, ...] = tuple(_pb.load_planner_catalog("fleet_orchestrator_fsm_states"))
TERMINAL_FSM_STATES: frozenset[str] = frozenset(_pb.load_planner_catalog("fleet_orchestrator_terminal_states"))
ALLOWED_FSM_TRANSITIONS: dict[str, frozenset[str]] = {
    k: frozenset(v) for k, v in _pb.load_planner_catalog("fleet_orchestrator_fsm_transitions").items()
}


def _safe_id(raw: Any, fallback: str = "node") -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(raw or "").strip())[:64] or fallback


def _node_id_of(n: Mapping[str, Any]) -> str:
    return _safe_id(n.get("peer_id") or n.get("node_id") or n.get("id") or n.get("name"), "node")


def _to_mesh_peer(node: Mapping[str, Any]) -> mesh_parallel.MeshPeer:
    if isinstance(node, mesh_parallel.MeshPeer):
        return node
    free_b = (
        int(node["free_vram_bytes"]) if "free_vram_bytes" in node
        else max(1, int(round(float(node.get("safe_budget_gib") or node.get("mem_available_gib") or node.get("ram_gib") or 4.0) * GIB)))
    )
    rtt = float(node.get("link_rtt_ms") if node.get("link_rtt_ms") is not None else node.get("latency_ms", 1.5))
    return mesh_parallel.MeshPeer(
        peer_id=_node_id_of(node), free_vram_bytes=max(1, free_b),
        mem_bw_gbps=max(0.1, float(node.get("mem_bw_gbps") or node.get("peak_bw_gbs") or 40.0)),
        link_bw_gbps=max(0.01, float(node.get("link_bw_gbps") or 1.0)),
        link_rtt_ms=max(0.0, rtt), healthy=bool(node.get("healthy", node.get("online", True))),
    )


def _to_model_spec(model: Mapping[str, Any]) -> mesh_parallel.ModelSpec:
    if isinstance(model, mesh_parallel.ModelSpec):
        return model
    if "layer_bytes" in model and "n_layers" in model:
        return mesh_parallel.ModelSpec.from_dict(model)
    w_gib = float(model.get("weights_gib") or 8.0)
    if not math.isfinite(w_gib) or w_gib <= 0.0:
        raise ValueError("model.weights_gib must be finite and > 0")
    n_layers = int(model.get("n_layers") or (64 if w_gib >= 16.0 else (40 if w_gib >= 8.0 else 32)))
    n_ctx = int(model.get("n_ctx") or 8192)
    kv_mult = {"f16": 1.0, "q8_0": 0.55, "q4_0": 0.30}.get(str(model.get("kv_type") or "q8_0").lower(), 0.55)
    tot_w = int(round(w_gib * GIB))
    non_layer = int(round(tot_w * 0.06))
    kv_total = int(round(max(0.25, 0.35 + w_gib * 0.045) * (n_ctx / 8192.0) * kv_mult * GIB))
    is_moe = bool(model.get("is_moe", False))
    return mesh_parallel.ModelSpec(
        n_layers=n_layers, layer_bytes=max(1, (tot_w - non_layer) // n_layers), non_layer_bytes=non_layer,
        kv_bytes_per_layer=max(0, kv_total // n_layers),
        hidden_bytes_per_token=int(model.get("hidden_bytes_per_token") or (16384 if w_gib >= 16.0 else 8192)),
        is_moe=is_moe, n_experts=int(model.get("n_experts", 0)) if is_moe else 0,
        active_experts=int(model.get("active_experts", 0)) if is_moe else 0,
    )


def plan_fleet_execution(
    nodes: Sequence[Mapping[str, Any] | mesh_parallel.MeshPeer],
    model: Mapping[str, Any] | mesh_parallel.ModelSpec,
    *, requested_mode: str = "auto", act_quant: str = "q8_0", reserve_frac: float = 0.10, stage_timeout_ms: float = 5000.0,
) -> dict[str, Any]:
    """Plan heterogeneous fleet execution across route, split, and tensor_parallel modes."""
    req = str(requested_mode or "auto").strip().lower()
    if req not in EXECUTION_MODES:
        raise ValueError(f"requested_mode must be one of {EXECUTION_MODES}, got {requested_mode!r}")
    peers, mspec = [_to_mesh_peer(n) for n in nodes], _to_model_spec(model)
    healthy = [p for p in peers if p.healthy]
    offline = [p.peer_id for p in peers if not p.healthy]
    usable_map = {p.peer_id: p.usable_vram_bytes(reserve_frac) for p in healthy}
    total_usable = sum(usable_map.values())
    best_single = max(usable_map.values(), default=0)
    any_single_fits = best_single >= mspec.total_bytes
    min_link_bw = min((p.link_bw_gbps for p in healthy), default=0.0)
    tp_admitted = len(healthy) >= 2 and min_link_bw >= TENSOR_MIN_LINK_BW_GBPS
    tp_reason = None if tp_admitted else ("requires >= 2 healthy nodes" if len(healthy) < 2 else f"TENSOR_MODE_REQUIRES_{int(TENSOR_MIN_LINK_BW_GBPS)}GBPS (slowest link is {min_link_bw:.2f} Gbps)")
    if req == "tensor_parallel" and not tp_admitted:
        raise ValueError(tp_reason or "tensor_parallel rejected")

    mp_map = {"auto": "auto", "route": "local", "split": "pipeline", "tensor_parallel": "tensor"}
    pp = mesh_parallel.plan_mesh_parallel(peers, mspec, mode=mp_map[req], act_quant=act_quant, reserve_frac=reserve_frac, stage_timeout_ms=stage_timeout_ms)
    exec_mode = "route" if pp.mode == "local" else ("tensor_parallel" if pp.mode == "tensor" else "split")
    placements, rpc_workers = [], []
    for st in pp.stages:
        ub, ab = int(st["usable_vram_bytes"]), int(st["assigned_vram_bytes"])
        placements.append({
            "stage_index": int(st["stage_index"]), "peer_id": str(st["peer_id"]), "role": str(st["role"]),
            "layers_start": int(st["layers_start"]), "layers_end": int(st["layers_end"]), "layer_count": int(st["layer_count"]),
            "assigned_gib": round(ab / GIB, 3), "usable_gib": round(ub / GIB, 3),
            "free_after_gib": round(int(st["free_after_bytes"]) / GIB, 3),
            "memory_pressure_pct": round((ab / max(1, ub)) * 100.0, 2),
            "mem_bw_gbps": float(st["mem_bw_gbps"]), "compute_ms": float(st["compute_ms"]),
        })
        if st["role"] != "coordinator":
            rpc_workers.append(str(st["peer_id"]))
    return {
        "schema": PLAN_SCHEMA, "requested_mode": req, "execution_mode": exec_mode, "sv04_mode": pp.mode,
        "exceeds_best_single_device": exec_mode in ("split", "tensor_parallel") and not any_single_fits,
        "any_single_device_fits": any_single_fits, "disagg_prefill_decode_eligible": len(healthy) >= 2 and any_single_fits,
        "tensor_parallel_gate": {"admitted": tp_admitted, "min_required_gbps": TENSOR_MIN_LINK_BW_GBPS, "observed_min_link_gbps": round(min_link_bw, 3), "rejection_reason": tp_reason},
        "model": {"n_layers": mspec.n_layers, "total_gib": round(mspec.total_bytes / GIB, 3), "is_moe": mspec.is_moe},
        "cluster": {
            "healthy_count": len(healthy), "offline_peers": offline,
            "total_usable_gib": round(total_usable / GIB, 3), "best_single_usable_gib": round(best_single / GIB, 3),
            "deficit_single_gib": round(max(0.0, (mspec.total_bytes - best_single) / GIB), 3),
        },
        "telemetry": {
            "compute_ms_per_tok": round(pp.compute_ms, 3), "activation_transfer_ms_per_tok": round(pp.network_ms, 3),
            "total_step_ms_per_tok": round(pp.step_ms, 3), "estimated_tokens_per_sec": round(pp.tokens_per_sec, 2),
            "wire_bytes_per_token": int(pp.total_wire_bytes_per_token), "act_quant": pp.act_quant,
            "stage_timeout_exceeded": pp.stage_timeout_exceeded,
        },
        "placements": placements, "hops": [dict(h) for h in pp.hops],
        "failover_readiness": dict(pp.failover_by_peer), "rpc_worker_peers": rpc_workers,
    }


@dataclass
class FleetFailoverFSM:
    """Explicit typed finite-state machine for heterogeneous fleet failover and replay."""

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
        if target not in ALLOWED_FSM_TRANSITIONS[self.state]:
            raise RuntimeError(f"illegal FSM transition {self.state} -> {target} ({reason})")
        prev, self.state = self.state, target
        self.history.append({"from": prev, "to": target, "reason": reason, "elapsed_ms": round((time.monotonic() - self.started_monotonic) * 1000.0, 2)})

    def start_execution(self, owner_peer_id: str) -> None:
        pid = _safe_id(owner_peer_id)
        if pid in self.quarantined_nodes:
            raise RuntimeError(f"cannot assign quarantined node {pid!r} as active owner")
        self._transition("EXECUTING", f"assigned_owner:{pid}")
        self.active_owner = pid

    def mark_complete(self) -> None:
        self._transition("RECOVERED", f"completed_on:{self.active_owner}")

    def report_node_fault(self, failed_peer_id: str, *, error: str, bytes_already_emitted: int = 0) -> None:
        pid = _safe_id(failed_peer_id)
        self.quarantined_nodes.add(pid)
        if self.active_owner == pid:
            self.active_owner = None
        if int(bytes_already_emitted) > 0:
            self.partial_stream_interrupted = True
        self._transition("NODE_FAULT_DETECTED", f"fault:{pid}:{error[:80]}")

    def begin_replan(self) -> None:
        if self.attempts >= self.max_attempts or (time.monotonic() - self.started_monotonic) * 1000.0 > self.recovery_timeout_ms:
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


def _post_loopback_chat(base_url: str, *, model: str, messages: Sequence[Mapping[str, Any]], max_tokens: int = 128, timeout_s: float = 5.0) -> dict[str, Any]:
    clean = str(base_url).strip().rstrip("/")
    if not any(clean.startswith(p) for p in ("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        raise ValueError("live fleet failover node URL must target loopback http://")
    payload = json.dumps({"model": model, "messages": [dict(m) for m in messages], "max_tokens": int(max_tokens), "temperature": 0.0, "stream": False}).encode("utf-8")
    req = urllib.request.Request(f"{clean}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status, raw = int(resp.status), resp.read()
    if status >= 500:
        raise RuntimeError(f"upstream HTTP {status}")
    obj = json.loads(raw.decode("utf-8"))
    choices = obj.get("choices") or []
    content = str(((choices[0].get("message") or {}).get("content")) or "") if choices and isinstance(choices[0], dict) else ""
    return {"status": status, "content": content, "latency_ms": round((time.monotonic() - t0) * 1000.0, 2), "raw": obj}


def build_failover_receipt(
    *, fsm: FleetFailoverFSM, dropped_nodes: Sequence[str], survivor_nodes: Sequence[str],
    mode_before: str, mode_after: str | None, replayed_turns: int, recovery_ms: float,
    deficit_gib: float = 0.0, plan_after: Mapping[str, Any] | None = None, build_commit: str | None = None,
) -> dict[str, Any]:
    if not fsm.is_terminal():
        raise ValueError(f"cannot seal failover receipt from non-terminal FSM state {fsm.state!r}")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA, "build_commit": build_commit or prove._git_short_rev(), "outcome": fsm.state,
        "dropped_nodes": [_safe_id(n) for n in dropped_nodes], "survivor_nodes": [_safe_id(n) for n in survivor_nodes],
        "execution_mode_before": str(mode_before), "execution_mode_after": str(mode_after) if mode_after is not None else None,
        "recovery_ms": round(max(0.0, float(recovery_ms)), 2), "recovery_attempts": int(fsm.attempts),
        "replayed_turns": int(replayed_turns), "duplicate_replies": int(fsm.duplicate_replies),
        "partial_stream_interrupted": bool(fsm.partial_stream_interrupted),
        "capacity_deficit_gib": round(max(0.0, float(deficit_gib)), 3),
        "fsm_transitions": list(fsm.history), "plan_after": dict(plan_after) if plan_after is not None else None,
    }
    prove._assert_no_leaks(receipt)
    receipt["receipt_sha256"] = prove._canonical_receipt_digest(receipt)
    return receipt


def validate_failover_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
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
    if str(data.get("receipt_sha256") or "") != prove._canonical_receipt_digest(data):
        raise ValueError("failover receipt SHA-256 integrity check failed")
    return data


def _mark_quarantined_offline(nodes: list[dict[str, Any]], quarantined: set[str]) -> list[mesh_parallel.MeshPeer]:
    for nd in nodes:
        if _node_id_of(nd) in quarantined:
            nd["healthy"] = nd["online"] = False
    return [_to_mesh_peer(n) for n in nodes if _to_mesh_peer(n).healthy]


def run_deterministic_failover_drill(
    nodes: Sequence[Mapping[str, Any]], model: Mapping[str, Any], *,
    drop_peer_id: str, requested_mode: str = "auto", reserve_frac: float = 0.10,
) -> dict[str, Any]:
    t0 = time.monotonic()
    plan_before = plan_fleet_execution(nodes, model, requested_mode=requested_mode, reserve_frac=reserve_frac)
    fsm = FleetFailoverFSM(max_attempts=2, recovery_timeout_ms=5000.0)
    fsm.start_execution(str(plan_before["placements"][0]["peer_id"]))
    fsm.report_node_fault(_safe_id(drop_peer_id), error="simulated_unplug")
    fsm.begin_replan()
    updated = [dict(n) for n in nodes]
    survivors = _mark_quarantined_offline(updated, fsm.quarantined_nodes)
    mspec = _to_model_spec(model)
    surv_usable = sum(p.usable_vram_bytes(reserve_frac) for p in survivors)
    plan_after, mode_after, replayed, deficit = None, None, 0, 0.0
    if not survivors or surv_usable < mspec.total_bytes:
        deficit = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
        fsm.fail_unrecoverable_capacity(deficit)
    else:
        try:
            plan_after = plan_fleet_execution(updated, model, requested_mode="auto", reserve_frac=reserve_frac)
            mode_after = str(plan_after["execution_mode"])
            fsm.begin_replay(str(plan_after["placements"][0]["peer_id"]))
            replayed = 1
            fsm.mark_complete()
        except ValueError:
            deficit = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit)
    return build_failover_receipt(
        fsm=fsm, dropped_nodes=sorted(fsm.quarantined_nodes), survivor_nodes=[p.peer_id for p in survivors],
        mode_before=str(plan_before["execution_mode"]), mode_after=mode_after,
        replayed_turns=replayed, recovery_ms=(time.monotonic() - t0) * 1000.0, deficit_gib=deficit, plan_after=plan_after,
    )


def execute_live_turn_with_failover(
    nodes: Sequence[Mapping[str, Any]], model: Mapping[str, Any], *, model_id: str,
    messages: Sequence[Mapping[str, Any]], endpoint_by_peer: Mapping[str, str],
    timeout_s: float = 3.0, reserve_frac: float = 0.10,
) -> dict[str, Any]:
    t0 = time.monotonic()
    plan_before = plan_fleet_execution(nodes, model, requested_mode="auto", reserve_frac=reserve_frac)
    fsm = FleetFailoverFSM(max_attempts=max(2, len(nodes)), recovery_timeout_ms=15_000.0)
    current_plan = plan_before
    fsm.start_execution(str(current_plan["placements"][0]["peer_id"]))
    working = [dict(n) for n in nodes]
    mspec = _to_model_spec(model)
    reply, replayed, deficit = "", 0, 0.0
    while not fsm.is_terminal():
        owner = str(fsm.active_owner or "")
        url = endpoint_by_peer.get(owner)
        if not url:
            fsm.report_node_fault(owner, error="missing_endpoint")
        else:
            try:
                reply = _post_loopback_chat(url, model=model_id, messages=messages, timeout_s=timeout_s)["content"]
                fsm.mark_complete()
                break
            except (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                fsm.report_node_fault(owner, error=type(exc).__name__)
        fsm.begin_replan()
        if fsm.is_terminal():
            break
        survivors = _mark_quarantined_offline(working, fsm.quarantined_nodes)
        surv_usable = sum(p.usable_vram_bytes(reserve_frac) for p in survivors)
        if not survivors or surv_usable < mspec.total_bytes:
            deficit = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit)
            break
        try:
            current_plan = plan_fleet_execution(working, model, requested_mode="auto", reserve_frac=reserve_frac)
            replayed += 1
            fsm.begin_replay(str(current_plan["placements"][0]["peer_id"]))
        except ValueError:
            deficit = max(0.0, (mspec.total_bytes - surv_usable) / GIB)
            fsm.fail_unrecoverable_capacity(deficit)
            break
    survivors_final = [_to_mesh_peer(n).peer_id for n in working if _to_mesh_peer(n).healthy]
    receipt = build_failover_receipt(
        fsm=fsm, dropped_nodes=sorted(fsm.quarantined_nodes), survivor_nodes=survivors_final,
        mode_before=str(plan_before["execution_mode"]),
        mode_after=str(current_plan["execution_mode"]) if fsm.state == "RECOVERED" else None,
        replayed_turns=replayed, recovery_ms=(time.monotonic() - t0) * 1000.0,
        deficit_gib=deficit, plan_after=current_plan if fsm.state == "RECOVERED" else None,
    )
    return {"reply": reply, "served_by": fsm.active_owner if fsm.state == "RECOVERED" else None, "receipt": receipt}


def _default_demo_cluster() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return (
        [
            {"peer_id": "laptop-16g", "safe_budget_gib": 12.0, "mem_bw_gbps": 150.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.6, "healthy": True},
            {"peer_id": "steam-deck-16g", "safe_budget_gib": 11.5, "mem_bw_gbps": 85.0, "link_bw_gbps": 2.5, "link_rtt_ms": 0.9, "healthy": True},
            {"peer_id": "ipad-m2-8g", "safe_budget_gib": 5.2, "mem_bw_gbps": 100.0, "link_bw_gbps": 1.2, "link_rtt_ms": 1.4, "healthy": True},
        ],
        {"weights_gib": 18.0, "n_layers": 64, "n_ctx": 8192, "kv_type": "q8_0"},
    )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, extra in (("plan", ()), ("drill", (("--drop", {"required": True}),))):
        p = sub.add_parser(name)
        for flag, kw in (("--spec", {"default": None}), *extra, ("--mode", {"choices": EXECUTION_MODES, "default": "auto"}), ("--weights-gib", {"type": float, "default": None}), ("--json", {"action": "store_true"})):
            p.add_argument(flag, **kw)
    return ap


def _dispatch(args: argparse.Namespace) -> Any:
    if args.spec:
        raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        nodes, model = raw["nodes"], raw["model"]
    else:
        nodes, model = _default_demo_cluster()
    if args.weights_gib is not None:
        model = {**model, "weights_gib": float(args.weights_gib)}
    out = plan_fleet_execution(nodes, model, requested_mode=args.mode) if args.cmd == "plan" else run_deterministic_failover_drill(nodes, model, drop_peer_id=args.drop, requested_mode=args.mode)
    return out if args.json else json.dumps(out, indent=2, sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(ValueError, RuntimeError), argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
