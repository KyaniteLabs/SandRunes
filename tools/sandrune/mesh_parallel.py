#!/usr/bin/env python3
"""SandRunes Multi-Node Model Parallelism & Failover Planner (SV-04).

Pure Python 3 stdlib. Plans decode-time execution across local, pipeline,
expert (MoE), tensor (>= 40 Gbps), and auto modes with deterministic failover.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.mesh_parallel_sv04.v1"
ACT_QUANT_RATIO: dict[str, float] = {"f16": 1.0, "q8_0": 0.53125, "q4_0": 0.28125}
VALID_MODES: tuple[str, ...] = ("auto", "local", "pipeline", "expert", "tensor")
TENSOR_MIN_LINK_BW_GBPS = 40.0
MOE_EXPERT_WEIGHT_FRAC = 0.80
BYTES_PER_GB_PER_MS = 1_000_000.0
BITS_PER_GBIT_PER_MS = 1_000_000.0
DEFAULT_RESERVE_FRAC = 0.10
DEFAULT_STAGE_TIMEOUT_MS = 5000.0

_SPEC_KEYS = frozenset({"peers", "model", "mode", "act_quant", "reserve_frac", "stage_timeout_ms"})
_PEER_KEYS = frozenset({"peer_id", "free_vram_bytes", "mem_bw_gbps", "link_bw_gbps", "link_rtt_ms", "healthy"})
_MODEL_KEYS = frozenset({
    "n_layers", "layer_bytes", "non_layer_bytes", "kv_bytes_per_layer",
    "hidden_bytes_per_token", "is_moe", "n_experts", "active_experts",
})


_reject_json_constant = _pb.reject_json_constant


def _strict_bool(value: Any, name: str) -> bool:
    return _pb.require_bool(value, name, error_cls=ValueError)


def _strict_int(value: Any, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    val = _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=ValueError)
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    return val


def _strict_float(
    value: Any, name: str, *,
    min_value: float | None = None, exclusive_min: bool = False,
    max_value: float | None = None, exclusive_max: bool = False,
) -> float:
    try:
        fv = _pb.require_finite_float(value, name, error_cls=ValueError)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if min_value is not None and ((exclusive_min and fv <= min_value) or (not exclusive_min and fv < min_value)):
        raise ValueError(f"{name} must be {'>' if exclusive_min else '>='} {min_value}, got {fv}")
    if max_value is not None and ((exclusive_max and fv >= max_value) or (not exclusive_max and fv > max_value)):
        raise ValueError(f"{name} must be {'<' if exclusive_max else '<='} {max_value}, got {fv}")
    return fv


def _strict_peer_id(value: Any, name: str = "peer_id") -> str:
    text = _pb.reject_control_chars(value, name, error_cls=ValueError)
    if not text.strip():
        raise ValueError(f"{name} must not be empty or whitespace")
    if text != text.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace")
    if not text.isascii():
        raise ValueError(f"{name} must be ASCII")
    return text


def _strict_enum(value: Any, name: str, allowed: Sequence[str]) -> str:
    cleaned = _pb.reject_control_chars(value, name, error_cls=ValueError).strip().lower()
    if cleaned not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return cleaned


def _check_mapping_keys(data: Mapping[str, Any], name: str, allowed: frozenset[str], required: frozenset[str]) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if unknown := sorted(str(k) for k in data if k not in allowed):
        raise ValueError(f"{name} has unknown keys: {unknown}")
    if missing := sorted(k for k in required if k not in data):
        raise ValueError(f"{name} missing required keys: {missing}")


@dataclass(frozen=True)
class MeshPeer:
    peer_id: str
    free_vram_bytes: int
    mem_bw_gbps: float
    link_bw_gbps: float
    link_rtt_ms: float
    healthy: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "peer_id", _strict_peer_id(self.peer_id, "peer.peer_id"))
        object.__setattr__(self, "free_vram_bytes", _strict_int(self.free_vram_bytes, "peer.free_vram_bytes", min_value=1))
        object.__setattr__(self, "mem_bw_gbps", _strict_float(self.mem_bw_gbps, "peer.mem_bw_gbps", min_value=0.0, exclusive_min=True))
        object.__setattr__(self, "link_bw_gbps", _strict_float(self.link_bw_gbps, "peer.link_bw_gbps", min_value=0.0, exclusive_min=True))
        object.__setattr__(self, "link_rtt_ms", _strict_float(self.link_rtt_ms, "peer.link_rtt_ms", min_value=0.0))
        object.__setattr__(self, "healthy", _strict_bool(self.healthy, "peer.healthy"))

    def usable_vram_bytes(self, reserve_frac: float) -> int:
        rf = _strict_float(reserve_frac, "reserve_frac", min_value=0.0, max_value=1.0, exclusive_max=True)
        return int(math.floor(self.free_vram_bytes * (1.0 - rf)))

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("peer_id", "free_vram_bytes", "mem_bw_gbps", "link_bw_gbps", "link_rtt_ms", "healthy")}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MeshPeer":
        _check_mapping_keys(data, "peer", _PEER_KEYS, _PEER_KEYS - {"healthy"})
        return cls(**{k: data[k] for k in _PEER_KEYS - {"healthy"}}, healthy=data.get("healthy", True))


@dataclass(frozen=True)
class ModelSpec:
    n_layers: int
    layer_bytes: int
    non_layer_bytes: int
    kv_bytes_per_layer: int
    hidden_bytes_per_token: int
    is_moe: bool = False
    n_experts: int = 0
    active_experts: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_layers", _strict_int(self.n_layers, "model.n_layers", min_value=1))
        object.__setattr__(self, "layer_bytes", _strict_int(self.layer_bytes, "model.layer_bytes", min_value=1))
        object.__setattr__(self, "non_layer_bytes", _strict_int(self.non_layer_bytes, "model.non_layer_bytes", min_value=0))
        object.__setattr__(self, "kv_bytes_per_layer", _strict_int(self.kv_bytes_per_layer, "model.kv_bytes_per_layer", min_value=0))
        object.__setattr__(self, "hidden_bytes_per_token", _strict_int(self.hidden_bytes_per_token, "model.hidden_bytes_per_token", min_value=1))
        object.__setattr__(self, "is_moe", _strict_bool(self.is_moe, "model.is_moe"))
        object.__setattr__(self, "n_experts", _strict_int(self.n_experts, "model.n_experts", min_value=0))
        object.__setattr__(self, "active_experts", _strict_int(self.active_experts, "model.active_experts", min_value=0))
        if self.is_moe:
            if self.n_experts < 1:
                raise ValueError("model.n_experts must be >= 1 when is_moe=True")
            if not (1 <= self.active_experts <= self.n_experts):
                raise ValueError(f"model.active_experts must be in [1, {self.n_experts}], got {self.active_experts}")
        elif self.n_experts != 0 or self.active_experts != 0:
            raise ValueError("model.n_experts and model.active_experts must be 0 when is_moe=False")

    @property
    def per_layer_total_bytes(self) -> int:
        return self.layer_bytes + self.kv_bytes_per_layer

    @property
    def total_bytes(self) -> int:
        return self.non_layer_bytes + self.n_layers * self.per_layer_total_bytes

    @property
    def expert_pool_bytes_per_layer(self) -> int:
        return int(round(self.layer_bytes * MOE_EXPERT_WEIGHT_FRAC)) if self.is_moe else 0

    @property
    def shared_bytes_per_layer(self) -> int:
        return self.layer_bytes - self.expert_pool_bytes_per_layer

    @property
    def bytes_per_expert_per_layer(self) -> int:
        return int(math.ceil(self.expert_pool_bytes_per_layer / self.n_experts)) if self.is_moe else 0

    @property
    def active_layer_bytes(self) -> float:
        if not self.is_moe:
            return float(self.layer_bytes)
        return float(self.shared_bytes_per_layer) + self.expert_pool_bytes_per_layer * (self.active_experts / self.n_experts)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in _MODEL_KEYS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSpec":
        req = _MODEL_KEYS - {"is_moe", "n_experts", "active_experts"}
        _check_mapping_keys(data, "model", _MODEL_KEYS, req)
        return cls(**{k: data[k] for k in req}, is_moe=data.get("is_moe", False),
                   n_experts=data.get("n_experts", 0), active_experts=data.get("active_experts", 0))


def _coerce_peers(peers: Sequence[MeshPeer | Mapping[str, Any]]) -> list[MeshPeer]:
    if isinstance(peers, (str, bytes, Mapping)) or not isinstance(peers, Sequence):
        raise ValueError("peers must be a sequence of MeshPeer or dict")
    result: list[MeshPeer] = []
    seen: set[str] = set()
    for idx, item in enumerate(peers):
        if isinstance(item, MeshPeer):
            peer = item
        elif isinstance(item, Mapping):
            peer = MeshPeer.from_dict(item)
        else:
            raise ValueError(f"peers[{idx}] must be MeshPeer or mapping, got {type(item).__name__}")
        if peer.peer_id in seen:
            raise ValueError(f"duplicate peer_id: {peer.peer_id!r}")
        seen.add(peer.peer_id)
        result.append(peer)
    return result


def quantized_activation_bytes(hidden_bytes_per_token: int, act_quant: str) -> int:
    return int(math.ceil(_strict_int(hidden_bytes_per_token, "hidden_bytes_per_token", min_value=1) * ACT_QUANT_RATIO[_strict_enum(act_quant, "act_quant", tuple(ACT_QUANT_RATIO))]))


def _hop_record(src: MeshPeer, dst: MeshPeer, payload_bytes: int, purpose: str, *, repeat: int = 1) -> dict[str, Any]:
    bw, rtt = min(src.link_bw_gbps, dst.link_bw_gbps), max(src.link_rtt_ms, dst.link_rtt_ms)
    xfer = (payload_bytes * 8.0) / (bw * BITS_PER_GBIT_PER_MS)
    single = xfer + rtt
    return {
        "src_peer": src.peer_id, "dst_peer": dst.peer_id, "purpose": purpose, "act_bytes": payload_bytes,
        "link_bw_gbps": bw, "link_rtt_ms": rtt, "transfer_ms": round(xfer, 6), "rtt_ms": round(rtt, 6),
        "per_hop_ms": round(single, 6), "repeat": repeat, "total_ms": round(single * repeat, 6),
    }


def _stage_rec(
    idx: int, p: MeshPeer, l_start: int, l_end: int, experts: int, shard_frac: float,
    usable: int, assigned: int, compute_ms: float,
) -> dict[str, Any]:
    return {
        "stage_index": idx, "peer_id": p.peer_id, "role": "coordinator" if idx == 0 else "worker",
        "layers_start": l_start, "layers_end": l_end, "layer_count": l_end - l_start + 1,
        "experts_assigned": experts, "shard_frac": round(shard_frac, 6),
        "usable_vram_bytes": usable, "assigned_vram_bytes": assigned,
        "free_after_bytes": usable - assigned, "mem_bw_gbps": p.mem_bw_gbps, "compute_ms": round(compute_ms, 6),
    }


def _proportional_int_alloc(total: int, caps: list[int], weights: list[float], min_each: int) -> list[int] | None:
    k = len(caps)
    if k == 0 or any(c < min_each for c in caps) or sum(caps) < total or min_each * k > total:
        return None
    alloc = [min_each] * k
    remaining = total - min_each * k
    while remaining > 0:
        active = [i for i in range(k) if alloc[i] < caps[i]]
        if not active or (w_sum := sum(weights[i] for i in active)) <= 0.0:
            return None
        progressed = 0
        remainders: list[tuple[float, float, int]] = []
        for i in active:
            room, exact = caps[i] - alloc[i], remaining * (weights[i] / w_sum)
            take = min(room, int(math.floor(exact)))
            alloc[i] += take
            progressed += take
            if alloc[i] < caps[i]:
                remainders.append((exact - math.floor(exact), weights[i], -i))
        remaining -= progressed
        if remaining > 0 and progressed == 0:
            for _, _, neg_i in sorted(remainders, reverse=True):
                if remaining <= 0:
                    break
                if alloc[(idx := -neg_i)] < caps[idx]:
                    alloc[idx] += 1
                    remaining -= 1
    return alloc if sum(alloc) == total else None


def _candidate_subsets(healthy: list[MeshPeer], min_size: int, max_size: int) -> list[list[MeshPeer]]:
    limit = min(len(healthy), max_size)
    if limit < min_size:
        return []
    seen: set[tuple[str, ...]] = set()
    subsets: list[list[MeshPeer]] = []
    for key_fn in (lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id), lambda p: (-p.free_vram_bytes, -p.mem_bw_gbps, p.peer_id)):
        ordered = sorted(healthy, key=key_fn)
        for k in range(min_size, limit + 1):
            sub = sorted(ordered[:k], key=lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id))
            if (sig := tuple(p.peer_id for p in sub)) not in seen:
                seen.add(sig)
                subsets.append(sub)
    return subsets


@dataclass(frozen=True)
class ParallelPlan:
    schema: str
    mode: str
    requested_mode: str
    act_quant: str
    act_quant_ratio: float
    act_bytes_per_hop: int
    reserve_frac: float
    stage_timeout_ms: float
    compute_ms: float
    network_ms: float
    step_ms: float
    tokens_per_sec: float
    total_model_bytes: int
    total_usable_vram_bytes: int
    used_vram_bytes: int
    total_wire_bytes_per_token: int
    stages: tuple[dict[str, Any], ...]
    hops: tuple[dict[str, Any], ...]
    excluded_unhealthy_peers: tuple[str, ...]
    stage_timeout_exceeded: bool
    warnings: tuple[str, ...]
    is_failover: bool
    failover_from_peer: str | None
    degraded: bool
    failover_by_peer: dict[str, dict[str, Any]]
    _source_peers: tuple[MeshPeer, ...]
    _model: ModelSpec

    def failover_plan(self, failed_peer_id: str) -> "ParallelPlan":
        bad_id = _strict_peer_id(failed_peer_id, "failed_peer_id")
        if not any(p.peer_id == bad_id for p in self._source_peers):
            raise ValueError(f"unknown failed_peer_id: {bad_id!r}")
        return _build_plan(
            [p for p in self._source_peers if p.peer_id != bad_id], self._model,
            mode="auto", act_quant=self.act_quant, reserve_frac=self.reserve_frac,
            stage_timeout_ms=self.stage_timeout_ms, is_failover=True, failover_from_peer=bad_id,
            original_mode=self.mode, original_stage_count=len(self.stages), include_failover_summary=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema, "mode": self.mode, "requested_mode": self.requested_mode,
            "act_quant": self.act_quant, "act_quant_ratio": self.act_quant_ratio,
            "act_bytes_per_hop": self.act_bytes_per_hop, "reserve_frac": self.reserve_frac,
            "stage_timeout_ms": self.stage_timeout_ms, "compute_ms": round(self.compute_ms, 6),
            "network_ms": round(self.network_ms, 6), "step_ms": round(self.step_ms, 6),
            "tokens_per_sec": round(self.tokens_per_sec, 6), "total_model_bytes": self.total_model_bytes,
            "total_usable_vram_bytes": self.total_usable_vram_bytes, "used_vram_bytes": self.used_vram_bytes,
            "total_wire_bytes_per_token": self.total_wire_bytes_per_token, "stage_count": len(self.stages),
            "hop_count": len(self.hops), "excluded_unhealthy_peers": list(self.excluded_unhealthy_peers),
            "stages": [dict(s) for s in self.stages], "hops": [dict(h) for h in self.hops],
            "stage_timeout_exceeded": self.stage_timeout_exceeded, "warnings": list(self.warnings),
            "is_failover": self.is_failover, "failover_from_peer": self.failover_from_peer,
            "degraded": self.degraded, "failover_by_peer": {k: dict(v) for k, v in self.failover_by_peer.items()},
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return _pb.dumps_strict_json(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=True)


def _pick_best(best: dict[str, Any] | None, cand: dict[str, Any]) -> dict[str, Any]:
    return cand if (best is None or (cand["compute_ms"] + cand["network_ms"]) < (best["compute_ms"] + best["network_ms"])) else best


def _plan_local(healthy: list[MeshPeer], model: ModelSpec, rf: float) -> dict[str, Any] | None:
    total = model.total_bytes
    cands = [p for p in healthy if p.usable_vram_bytes(rf) >= total]
    if not cands:
        return None
    best = min(cands, key=lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id))
    active = model.non_layer_bytes + model.n_layers * (model.active_layer_bytes + model.kv_bytes_per_layer)
    ms = active / (best.mem_bw_gbps * BYTES_PER_GB_PER_MS)
    return {
        "mode": "local", "compute_ms": ms, "network_ms": 0.0, "used_vram_bytes": total, "wire_bytes": 0,
        "stages": [_stage_rec(0, best, 0, model.n_layers - 1, model.n_experts if model.is_moe else 0, 1.0, best.usable_vram_bytes(rf), total, ms)],
        "hops": [],
    }


def _plan_pipeline(healthy: list[MeshPeer], model: ModelSpec, act_bytes: int, rf: float) -> dict[str, Any] | None:
    if len(healthy) < 2 or model.n_layers < 2:
        return None
    layer_mem = model.per_layer_total_bytes
    active_per_layer = model.active_layer_bytes + model.kv_bytes_per_layer
    best: dict[str, Any] | None = None
    for subset in _candidate_subsets(healthy, 2, model.n_layers):
        caps = [(p.usable_vram_bytes(rf) - (model.non_layer_bytes if i == 0 else 0)) // layer_mem for i, p in enumerate(subset)]
        if (counts := _proportional_int_alloc(model.n_layers, caps, [p.mem_bw_gbps for p in subset], 1)) is None:
            continue
        stages: list[dict[str, Any]] = []
        cursor = used_vram = 0
        compute_ms = 0.0
        for i, (p, count) in enumerate(zip(subset, counts)):
            extra = model.non_layer_bytes if i == 0 else 0
            assigned = extra + count * layer_mem
            stage_ms = (extra + count * active_per_layer) / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            compute_ms += stage_ms
            used_vram += assigned
            stages.append(_stage_rec(i, p, cursor, cursor + count - 1, model.n_experts if model.is_moe else 0, count / model.n_layers, p.usable_vram_bytes(rf), assigned, stage_ms))
            cursor += count
        hops = [_hop_record(subset[i], subset[i + 1], act_bytes, "pipeline_forward") for i in range(len(subset) - 1)]
        hops.append(_hop_record(subset[-1], subset[0], act_bytes, "pipeline_return"))
        best = _pick_best(best, {
            "mode": "pipeline", "compute_ms": compute_ms, "network_ms": sum(h["total_ms"] for h in hops),
            "used_vram_bytes": used_vram, "wire_bytes": len(hops) * act_bytes, "stages": stages, "hops": hops,
        })
    return best


def _plan_expert(healthy: list[MeshPeer], model: ModelSpec, act_bytes: int, rf: float) -> dict[str, Any] | None:
    if not model.is_moe or model.n_experts < 2 or len(healthy) < 2:
        return None
    shared, exp_b = model.shared_bytes_per_layer, model.bytes_per_expert_per_layer
    rep_bytes = model.n_layers * (shared + model.kv_bytes_per_layer)
    span_bytes = model.n_layers * exp_b
    best: dict[str, Any] | None = None
    for subset in _candidate_subsets(healthy, 2, model.n_experts):
        caps = [(p.usable_vram_bytes(rf) - (model.non_layer_bytes if i == 0 else 0) - rep_bytes) // span_bytes for i, p in enumerate(subset)]
        if (counts := _proportional_int_alloc(model.n_experts, caps, [p.mem_bw_gbps for p in subset], 1)) is None:
            continue
        stages: list[dict[str, Any]] = []
        max_layer_ms, used_vram = 0.0, 0
        for i, (p, ec) in enumerate(zip(subset, counts)):
            extra = model.non_layer_bytes if i == 0 else 0
            assigned = extra + rep_bytes + ec * span_bytes
            active_exp = min(float(ec), model.active_experts * (ec / model.n_experts))
            layer_ms = (float(shared + model.kv_bytes_per_layer) + active_exp * exp_b) / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            max_layer_ms = max(max_layer_ms, layer_ms)
            used_vram += assigned
            stages.append(_stage_rec(i, p, 0, model.n_layers - 1, ec, ec / model.n_experts, p.usable_vram_bytes(rf), assigned, model.n_layers * layer_ms))
        coord_ms = model.non_layer_bytes / (subset[0].mem_bw_gbps * BYTES_PER_GB_PER_MS)
        stages[0]["compute_ms"] = round(stages[0]["compute_ms"] + coord_ms, 6)
        hops: list[dict[str, Any]] = []
        slow_d = slow_c = 0.0
        for w in subset[1:]:
            dh, ch = _hop_record(subset[0], w, act_bytes, "expert_dispatch", repeat=model.n_layers), _hop_record(w, subset[0], act_bytes, "expert_combine", repeat=model.n_layers)
            hops.extend((dh, ch))
            slow_d, slow_c = max(slow_d, dh["total_ms"]), max(slow_c, ch["total_ms"])
        best = _pick_best(best, {
            "mode": "expert", "compute_ms": coord_ms + model.n_layers * max_layer_ms, "network_ms": slow_d + slow_c,
            "used_vram_bytes": used_vram, "wire_bytes": 2 * (len(subset) - 1) * model.n_layers * act_bytes,
            "stages": stages, "hops": hops,
        })
    return best


def _plan_tensor(healthy: list[MeshPeer], model: ModelSpec, act_bytes: int, rf: float) -> dict[str, Any] | None:
    if len(healthy) < 2 or min(p.link_bw_gbps for p in healthy) < TENSOR_MIN_LINK_BW_GBPS:
        return None
    total_shard = model.n_layers * model.per_layer_total_bytes
    active_total = model.n_layers * (model.active_layer_bytes + model.kv_bytes_per_layer)
    best: dict[str, Any] | None = None
    for subset in _candidate_subsets(healthy, 2, len(healthy)):
        k = len(subset)
        caps = [p.usable_vram_bytes(rf) - model.non_layer_bytes for p in subset]
        if (alloc := _proportional_int_alloc(total_shard, caps, [p.mem_bw_gbps for p in subset], 1)) is None:
            continue
        stages: list[dict[str, Any]] = []
        max_ms, used_vram = 0.0, 0
        for i, (p, sb) in enumerate(zip(subset, alloc)):
            frac, assigned = sb / total_shard, model.non_layer_bytes + sb
            sms = (frac * active_total) / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            max_ms, used_vram = max(max_ms, sms), used_vram + assigned
            stages.append(_stage_rec(i, p, 0, model.n_layers - 1, model.n_experts if model.is_moe else 0, frac, p.usable_vram_bytes(rf), assigned, sms))
        coord_ms = model.non_layer_bytes / (subset[0].mem_bw_gbps * BYTES_PER_GB_PER_MS)
        stages[0]["compute_ms"] = round(stages[0]["compute_ms"] + coord_ms, 6)
        step_b, reps = int(math.ceil(act_bytes / k)), model.n_layers * 4 * (k - 1)
        hops = [_hop_record(subset[i], subset[(i + 1) % k], step_b, "tensor_allreduce", repeat=reps) for i in range(k)]
        best = _pick_best(best, {
            "mode": "tensor", "compute_ms": coord_ms + max_ms, "network_ms": max(h["total_ms"] for h in hops),
            "used_vram_bytes": used_vram, "wire_bytes": k * reps * step_b, "stages": stages, "hops": hops,
        })
    return best


def _build_plan(
    peers: Sequence[MeshPeer | Mapping[str, Any]], model: ModelSpec | Mapping[str, Any], *,
    mode: str, act_quant: str, reserve_frac: float, stage_timeout_ms: float,
    is_failover: bool, failover_from_peer: str | None,
    original_mode: str | None, original_stage_count: int | None, include_failover_summary: bool,
) -> ParallelPlan:
    coerced_peers = _coerce_peers(peers)
    coerced_model = model if isinstance(model, ModelSpec) else (ModelSpec.from_dict(model) if isinstance(model, Mapping) else (_ for _ in ()).throw(ValueError(f"model must be ModelSpec or mapping, got {type(model).__name__}")))
    req_mode = _strict_enum(mode, "mode", VALID_MODES)
    quant = _strict_enum(act_quant, "act_quant", tuple(ACT_QUANT_RATIO))
    rf = _strict_float(reserve_frac, "reserve_frac", min_value=0.0, max_value=1.0, exclusive_max=True)
    timeout_ms = _strict_float(stage_timeout_ms, "stage_timeout_ms", min_value=0.0, exclusive_min=True)
    healthy = [p for p in coerced_peers if p.healthy]
    if not healthy:
        raise ValueError("INFEASIBLE_CLUSTER: no healthy peers available")
    act_bytes = quantized_activation_bytes(coerced_model.hidden_bytes_per_token, quant)

    if req_mode == "local":
        chosen = _plan_local(healthy, coerced_model, rf) or (_ for _ in ()).throw(ValueError("INFEASIBLE_CLUSTER: no single healthy peer fits the model"))
    elif req_mode == "pipeline":
        chosen = _plan_pipeline(healthy, coerced_model, act_bytes, rf) or (_ for _ in ()).throw(ValueError("INFEASIBLE_CLUSTER: pipeline split infeasible on healthy peers"))
    elif req_mode == "expert":
        if not coerced_model.is_moe:
            raise ValueError("EXPERT_MODE_REQUIRES_MOE: expert parallelism requires is_moe=True")
        chosen = _plan_expert(healthy, coerced_model, act_bytes, rf) or (_ for _ in ()).throw(ValueError("INFEASIBLE_CLUSTER: expert parallelism infeasible on healthy peers"))
    elif req_mode == "tensor":
        if len(healthy) < 2:
            raise ValueError("INFEASIBLE_CLUSTER: tensor parallelism requires >= 2 healthy peers")
        if min(p.link_bw_gbps for p in healthy) < TENSOR_MIN_LINK_BW_GBPS:
            raise ValueError(f"TENSOR_MODE_REQUIRES_{int(TENSOR_MIN_LINK_BW_GBPS)}GBPS: min(link_bw_gbps) < {TENSOR_MIN_LINK_BW_GBPS}")
        chosen = _plan_tensor(healthy, coerced_model, act_bytes, rf) or (_ for _ in ()).throw(ValueError("INFEASIBLE_CLUSTER: tensor parallelism infeasible on healthy peers"))
    else:
        chosen = _plan_local(healthy, coerced_model, rf)
        if chosen is None:
            cands = [c for fn in (_plan_pipeline, _plan_expert, _plan_tensor) if (c := fn(healthy, coerced_model, act_bytes, rf)) is not None]
            if not cands:
                raise ValueError("INFEASIBLE_CLUSTER: no feasible parallelism plan on healthy peers")
            chosen = min(cands, key=lambda c: (c["compute_ms"] + c["network_ms"], c["network_ms"], c["mode"]))

    compute_ms, network_ms = float(chosen["compute_ms"]), float(chosen["network_ms"])
    step_ms = compute_ms + network_ms
    if not math.isfinite(step_ms) or step_ms <= 0.0:
        raise ValueError("computed step_ms must be finite and > 0")
    exceeded = (
        step_ms > timeout_ms
        or max(float(s["compute_ms"]) for s in chosen["stages"]) > timeout_ms
        or max((float(h["total_ms"]) for h in chosen["hops"]), default=0.0) > timeout_ms
    )
    failover_by_peer: dict[str, dict[str, Any]] = {}
    if include_failover_summary:
        for st in chosen["stages"]:
            pid = str(st["peer_id"])
            try:
                fp = _build_plan(
                    [p for p in coerced_peers if p.peer_id != pid], coerced_model,
                    mode="auto", act_quant=quant, reserve_frac=rf, stage_timeout_ms=timeout_ms,
                    is_failover=True, failover_from_peer=pid, original_mode=chosen["mode"],
                    original_stage_count=len(chosen["stages"]), include_failover_summary=False,
                )
                failover_by_peer[pid] = {
                    "feasible": True, "mode": fp.mode, "stage_count": len(fp.stages),
                    "peers": [str(s["peer_id"]) for s in fp.stages],
                    "step_ms": round(fp.step_ms, 6), "tokens_per_sec": round(fp.tokens_per_sec, 6), "degraded": fp.degraded,
                }
            except ValueError as exc:
                failover_by_peer[pid] = {"feasible": False, "error": str(exc)}

    return ParallelPlan(
        schema=SCHEMA, mode=str(chosen["mode"]), requested_mode=req_mode, act_quant=quant,
        act_quant_ratio=ACT_QUANT_RATIO[quant], act_bytes_per_hop=act_bytes, reserve_frac=rf,
        stage_timeout_ms=timeout_ms, compute_ms=compute_ms, network_ms=network_ms, step_ms=step_ms,
        tokens_per_sec=1000.0 / step_ms, total_model_bytes=coerced_model.total_bytes,
        total_usable_vram_bytes=sum(p.usable_vram_bytes(rf) for p in healthy),
        used_vram_bytes=int(chosen["used_vram_bytes"]), total_wire_bytes_per_token=int(chosen["wire_bytes"]),
        stages=tuple(chosen["stages"]), hops=tuple(chosen["hops"]),
        excluded_unhealthy_peers=tuple(p.peer_id for p in coerced_peers if not p.healthy),
        stage_timeout_exceeded=exceeded,
        warnings=(f"stage_timeout_ms ({timeout_ms:.3f} ms) exceeded by decode step ({step_ms:.3f} ms)",) if exceeded else (),
        is_failover=is_failover, failover_from_peer=failover_from_peer,
        degraded=bool(is_failover and original_mode is not None and original_stage_count is not None and (chosen["mode"] != original_mode or len(chosen["stages"]) < original_stage_count)),
        failover_by_peer=failover_by_peer, _source_peers=tuple(coerced_peers), _model=coerced_model,
    )


def plan_mesh_parallel(
    peers: Sequence[MeshPeer | Mapping[str, Any]], model: ModelSpec | Mapping[str, Any], *,
    mode: str = "auto", act_quant: str = "q8_0", reserve_frac: float = DEFAULT_RESERVE_FRAC,
    stage_timeout_ms: float = DEFAULT_STAGE_TIMEOUT_MS,
) -> ParallelPlan:
    return _build_plan(
        peers, model, mode=mode, act_quant=act_quant, reserve_frac=reserve_frac, stage_timeout_ms=stage_timeout_ms,
        is_failover=False, failover_from_peer=None, original_mode=None, original_stage_count=None, include_failover_summary=True,
    )


def failover_plan(
    peers: Sequence[MeshPeer | Mapping[str, Any]], model: ModelSpec | Mapping[str, Any], failed_peer_id: str, *,
    mode: str = "auto", act_quant: str = "q8_0", reserve_frac: float = DEFAULT_RESERVE_FRAC,
    stage_timeout_ms: float = DEFAULT_STAGE_TIMEOUT_MS,
) -> ParallelPlan:
    return plan_mesh_parallel(peers, model, mode=mode, act_quant=act_quant, reserve_frac=reserve_frac, stage_timeout_ms=stage_timeout_ms).failover_plan(failed_peer_id)


def load_spec_json(path: str | Path) -> dict[str, Any]:
    raw_path = _pb.reject_control_chars(str(path), "spec path", error_cls=ValueError)
    if not raw_path.strip():
        raise ValueError("spec path must be non-empty without control characters")
    parsed = json.loads(Path(raw_path).read_text(encoding="utf-8"), parse_constant=_pb.reject_json_constant)
    _check_mapping_keys(parsed, "spec", _SPEC_KEYS, frozenset({"peers", "model"}))
    return dict(parsed)


def _format_summary(plan: ParallelPlan) -> str:
    lines = [
        f"schema: {plan.schema}", f"mode: {plan.mode} (requested: {plan.requested_mode})",
        f"act_quant: {plan.act_quant} ({plan.act_bytes_per_hop} B/hop, ratio={plan.act_quant_ratio})",
        f"step_ms: {plan.step_ms:.3f} (compute={plan.compute_ms:.3f}, network={plan.network_ms:.3f})",
        f"tokens_per_sec: {plan.tokens_per_sec:.2f}",
        f"stage_timeout_ms: {plan.stage_timeout_ms:.1f} (exceeded={plan.stage_timeout_exceeded})",
        f"stages: {len(plan.stages)}  hops: {len(plan.hops)}",
    ]
    if plan.is_failover:
        lines.append(f"failover_from: {plan.failover_from_peer} (degraded={plan.degraded})")
    lines.extend(
        f"  stage {st['stage_index']}: {st['peer_id']} [{st['role']}] layers={st['layers_start']}..{st['layers_end']} "
        f"vram={st['assigned_vram_bytes']}/{st['usable_vram_bytes']} B compute={st['compute_ms']:.3f} ms"
        for st in plan.stages
    )
    lines.extend(f"warning: {w}" for w in plan.warnings)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tools.sandrune.mesh_parallel", description="SandRunes SV-04 multi-node model parallelism planner")
    parser.add_argument("--spec", required=True, help="Path to JSON cluster + model spec")
    parser.add_argument("--fail-peer", default=None, help="Recompute failover plan excluding this peer_id")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit strict JSON receipt")
    args = parser.parse_args(argv)
    try:
        spec = load_spec_json(args.spec)
        plan = plan_mesh_parallel(
            spec["peers"], spec["model"], mode=spec.get("mode", "auto"), act_quant=spec.get("act_quant", "q8_0"),
            reserve_frac=spec.get("reserve_frac", DEFAULT_RESERVE_FRAC), stage_timeout_ms=spec.get("stage_timeout_ms", DEFAULT_STAGE_TIMEOUT_MS),
        )
        if args.fail_peer is not None:
            plan = plan.failover_plan(args.fail_peer)
        print(plan.to_json() if args.as_json else _format_summary(plan))
        return 0
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
