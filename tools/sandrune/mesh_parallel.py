#!/usr/bin/env python3
"""
SandRunes Multi-Node Model Parallelism & Failover Planner (SV-04).

Pure Python 3 standard library -- zero third-party dependencies.

Models heterogeneous mesh peers and plans decode-time execution across:
  - local:    single healthy peer fits the full model cleanly
  - pipeline: contiguous layer stages across >= 2 healthy peers
  - expert:   MoE expert-parallel sharding across >= 2 healthy peers
  - tensor:   tensor-parallel sharding (only when min(link_bw_gbps) >= 40.0)
  - auto:     local short-circuit if 1 healthy peer fits, else lowest-latency
              feasible mode

Units:
  - free_vram_bytes, layer_bytes, non_layer_bytes, kv_bytes_per_layer,
    hidden_bytes_per_token: integer bytes
  - mem_bw_gbps: decimal GB/s (1e9 bytes/s)
  - link_bw_gbps: decimal Gbps (1e9 bits/s)
  - link_rtt_ms, stage_timeout_ms, *_ms: milliseconds
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

SCHEMA = "sandrune.mesh_parallel_sv04.v1"

ACT_QUANT_RATIO: dict[str, float] = {
    "f16": 1.0,
    "q8_0": 0.53125,  # 34 B / 64 B (32 int8 + fp16 scale)
    "q4_0": 0.28125,  # 18 B / 64 B (16 B nibbles + fp16 scale)
}

VALID_MODES: tuple[str, ...] = ("auto", "local", "pipeline", "expert", "tensor")
TENSOR_MIN_LINK_BW_GBPS = 40.0
MOE_EXPERT_WEIGHT_FRAC = 0.80
BYTES_PER_GB_PER_MS = 1_000_000.0   # 1 GB/s = 1e6 bytes/ms
BITS_PER_GBIT_PER_MS = 1_000_000.0  # 1 Gbps = 1e6 bits/ms
DEFAULT_RESERVE_FRAC = 0.10
DEFAULT_STAGE_TIMEOUT_MS = 5000.0

_SPEC_KEYS = frozenset({"peers", "model", "mode", "act_quant", "reserve_frac", "stage_timeout_ms"})
_PEER_KEYS = frozenset({"peer_id", "free_vram_bytes", "mem_bw_gbps", "link_bw_gbps", "link_rtt_ms", "healthy"})
_MODEL_KEYS = frozenset({
    "n_layers",
    "layer_bytes",
    "non_layer_bytes",
    "kv_bytes_per_layer",
    "hidden_bytes_per_token",
    "is_moe",
    "n_experts",
    "active_experts",
})


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant rejected: {token}")


def _strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool/float), got {type(value).__name__}")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: bool = False,
    max_value: float | None = None,
    exclusive_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number (not bool), got {type(value).__name__}")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float range") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if exclusive_min and fv <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {fv}")
        if not exclusive_min and fv < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None:
        if exclusive_max and fv >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {fv}")
        if not exclusive_max and fv > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return fv


def _strict_peer_id(value: Any, name: str = "peer_id") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")
    if value != value.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace")
    if not value.isascii():
        raise ValueError(f"{name} must be ASCII")
    return value


def _strict_enum(value: Any, name: str, allowed: Sequence[str]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}")
    cleaned = value.strip().lower()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    if cleaned not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return cleaned


def _check_mapping_keys(
    data: Mapping[str, Any],
    name: str,
    allowed: frozenset[str],
    required: frozenset[str],
) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{name} must be a mapping")
    unknown = sorted(str(k) for k in data.keys() if k not in allowed)
    if unknown:
        raise ValueError(f"{name} has unknown keys: {unknown}")
    missing = sorted(k for k in required if k not in data)
    if missing:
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
        object.__setattr__(self, "link_rtt_ms", _strict_float(self.link_rtt_ms, "peer.link_rtt_ms", min_value=0.0, exclusive_min=False))
        object.__setattr__(self, "healthy", _strict_bool(self.healthy, "peer.healthy"))

    def usable_vram_bytes(self, reserve_frac: float) -> int:
        rf = _strict_float(reserve_frac, "reserve_frac", min_value=0.0, exclusive_min=False, max_value=1.0, exclusive_max=True)
        return int(math.floor(self.free_vram_bytes * (1.0 - rf)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "free_vram_bytes": self.free_vram_bytes,
            "mem_bw_gbps": self.mem_bw_gbps,
            "link_bw_gbps": self.link_bw_gbps,
            "link_rtt_ms": self.link_rtt_ms,
            "healthy": self.healthy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MeshPeer":
        _check_mapping_keys(
            data,
            "peer",
            _PEER_KEYS,
            frozenset({"peer_id", "free_vram_bytes", "mem_bw_gbps", "link_bw_gbps", "link_rtt_ms"}),
        )
        return cls(
            peer_id=data["peer_id"],
            free_vram_bytes=data["free_vram_bytes"],
            mem_bw_gbps=data["mem_bw_gbps"],
            link_bw_gbps=data["link_bw_gbps"],
            link_rtt_ms=data["link_rtt_ms"],
            healthy=data["healthy"] if "healthy" in data else True,
        )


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
            if self.active_experts < 1 or self.active_experts > self.n_experts:
                raise ValueError(f"model.active_experts must be in [1, {self.n_experts}], got {self.active_experts}")
        else:
            if self.n_experts != 0 or self.active_experts != 0:
                raise ValueError("model.n_experts and model.active_experts must be 0 when is_moe=False")

    @property
    def per_layer_total_bytes(self) -> int:
        return self.layer_bytes + self.kv_bytes_per_layer

    @property
    def total_bytes(self) -> int:
        return self.non_layer_bytes + self.n_layers * self.per_layer_total_bytes

    @property
    def expert_pool_bytes_per_layer(self) -> int:
        if not self.is_moe:
            return 0
        return int(round(self.layer_bytes * MOE_EXPERT_WEIGHT_FRAC))

    @property
    def shared_bytes_per_layer(self) -> int:
        return self.layer_bytes - self.expert_pool_bytes_per_layer

    @property
    def bytes_per_expert_per_layer(self) -> int:
        if not self.is_moe:
            return 0
        return int(math.ceil(self.expert_pool_bytes_per_layer / self.n_experts))

    @property
    def active_layer_bytes(self) -> float:
        if not self.is_moe:
            return float(self.layer_bytes)
        expert_active = self.expert_pool_bytes_per_layer * (self.active_experts / self.n_experts)
        return float(self.shared_bytes_per_layer) + expert_active

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "layer_bytes": self.layer_bytes,
            "non_layer_bytes": self.non_layer_bytes,
            "kv_bytes_per_layer": self.kv_bytes_per_layer,
            "hidden_bytes_per_token": self.hidden_bytes_per_token,
            "is_moe": self.is_moe,
            "n_experts": self.n_experts,
            "active_experts": self.active_experts,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSpec":
        _check_mapping_keys(
            data,
            "model",
            _MODEL_KEYS,
            frozenset({
                "n_layers",
                "layer_bytes",
                "non_layer_bytes",
                "kv_bytes_per_layer",
                "hidden_bytes_per_token",
            }),
        )
        return cls(
            n_layers=data["n_layers"],
            layer_bytes=data["layer_bytes"],
            non_layer_bytes=data["non_layer_bytes"],
            kv_bytes_per_layer=data["kv_bytes_per_layer"],
            hidden_bytes_per_token=data["hidden_bytes_per_token"],
            is_moe=data["is_moe"] if "is_moe" in data else False,
            n_experts=data["n_experts"] if "n_experts" in data else 0,
            active_experts=data["active_experts"] if "active_experts" in data else 0,
        )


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


def _coerce_model(model: ModelSpec | Mapping[str, Any]) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if isinstance(model, Mapping):
        return ModelSpec.from_dict(model)
    raise ValueError(f"model must be ModelSpec or mapping, got {type(model).__name__}")


def quantized_activation_bytes(hidden_bytes_per_token: int, act_quant: str) -> int:
    hb = _strict_int(hidden_bytes_per_token, "hidden_bytes_per_token", min_value=1)
    q = _strict_enum(act_quant, "act_quant", tuple(ACT_QUANT_RATIO.keys()))
    ratio = ACT_QUANT_RATIO[q]
    return int(math.ceil(hb * ratio))


def _hop_record(
    src: MeshPeer,
    dst: MeshPeer,
    payload_bytes: int,
    purpose: str,
    *,
    repeat: int = 1,
) -> dict[str, Any]:
    hop_bw_gbps = min(src.link_bw_gbps, dst.link_bw_gbps)
    hop_rtt_ms = max(src.link_rtt_ms, dst.link_rtt_ms)
    transfer_ms = (payload_bytes * 8.0) / (hop_bw_gbps * BITS_PER_GBIT_PER_MS)
    single_ms = transfer_ms + hop_rtt_ms
    return {
        "src_peer": src.peer_id,
        "dst_peer": dst.peer_id,
        "purpose": purpose,
        "act_bytes": payload_bytes,
        "link_bw_gbps": hop_bw_gbps,
        "link_rtt_ms": hop_rtt_ms,
        "transfer_ms": round(transfer_ms, 6),
        "rtt_ms": round(hop_rtt_ms, 6),
        "per_hop_ms": round(single_ms, 6),
        "repeat": repeat,
        "total_ms": round(single_ms * repeat, 6),
    }


def _proportional_int_alloc(
    total: int,
    caps: list[int],
    weights: list[float],
    min_each: int,
) -> list[int] | None:
    k = len(caps)
    if k == 0:
        return None
    if any(c < min_each for c in caps):
        return None
    if sum(caps) < total:
        return None
    if min_each * k > total:
        return None

    alloc = [min_each] * k
    remaining = total - (min_each * k)
    while remaining > 0:
        active = [i for i in range(k) if alloc[i] < caps[i]]
        if not active:
            return None
        w_sum = sum(weights[i] for i in active)
        if w_sum <= 0.0:
            return None
        progressed = 0
        remainders: list[tuple[float, float, int]] = []
        for i in active:
            room = caps[i] - alloc[i]
            exact = remaining * (weights[i] / w_sum)
            take = min(room, int(math.floor(exact)))
            if take > 0:
                alloc[i] += take
                progressed += take
            if alloc[i] < caps[i]:
                remainders.append((exact - math.floor(exact), weights[i], -i))
        remaining -= progressed
        if remaining > 0 and progressed == 0:
            remainders.sort(reverse=True)
            for _, _, neg_i in remainders:
                if remaining <= 0:
                    break
                idx = -neg_i
                room = caps[idx] - alloc[idx]
                if room > 0:
                    alloc[idx] += 1
                    remaining -= 1
    return alloc if sum(alloc) == total else None


def _candidate_subsets(healthy: list[MeshPeer], min_size: int, max_size: int) -> list[list[MeshPeer]]:
    limit = min(len(healthy), max_size)
    if limit < min_size:
        return []
    by_speed = sorted(healthy, key=lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id))
    by_vram = sorted(healthy, key=lambda p: (-p.free_vram_bytes, -p.mem_bw_gbps, p.peer_id))
    seen: set[tuple[str, ...]] = set()
    subsets: list[list[MeshPeer]] = []
    for ordered in (by_speed, by_vram):
        for k in range(min_size, limit + 1):
            sub = ordered[:k]
            # Put fastest peer in subset first as coordinator.
            sub_ordered = sorted(sub, key=lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id))
            key = tuple(p.peer_id for p in sub_ordered)
            if key not in seen:
                seen.add(key)
                subsets.append(sub_ordered)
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
        remaining = [p for p in self._source_peers if p.peer_id != bad_id]
        replanned = _build_plan(
            remaining,
            self._model,
            mode="auto",
            act_quant=self.act_quant,
            reserve_frac=self.reserve_frac,
            stage_timeout_ms=self.stage_timeout_ms,
            is_failover=True,
            failover_from_peer=bad_id,
            original_mode=self.mode,
            original_stage_count=len(self.stages),
            include_failover_summary=True,
        )
        return replanned

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "act_quant": self.act_quant,
            "act_quant_ratio": self.act_quant_ratio,
            "act_bytes_per_hop": self.act_bytes_per_hop,
            "reserve_frac": self.reserve_frac,
            "stage_timeout_ms": self.stage_timeout_ms,
            "compute_ms": round(self.compute_ms, 6),
            "network_ms": round(self.network_ms, 6),
            "step_ms": round(self.step_ms, 6),
            "tokens_per_sec": round(self.tokens_per_sec, 6),
            "total_model_bytes": self.total_model_bytes,
            "total_usable_vram_bytes": self.total_usable_vram_bytes,
            "used_vram_bytes": self.used_vram_bytes,
            "total_wire_bytes_per_token": self.total_wire_bytes_per_token,
            "stage_count": len(self.stages),
            "hop_count": len(self.hops),
            "excluded_unhealthy_peers": list(self.excluded_unhealthy_peers),
            "stages": [dict(s) for s in self.stages],
            "hops": [dict(h) for h in self.hops],
            "stage_timeout_exceeded": self.stage_timeout_exceeded,
            "warnings": list(self.warnings),
            "is_failover": self.is_failover,
            "failover_from_peer": self.failover_from_peer,
            "degraded": self.degraded,
            "failover_by_peer": {k: dict(v) for k, v in self.failover_by_peer.items()},
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )


def _plan_local(
    healthy: list[MeshPeer],
    model: ModelSpec,
    reserve_frac: float,
) -> dict[str, Any] | None:
    total_bytes = model.total_bytes
    candidates = [p for p in healthy if p.usable_vram_bytes(reserve_frac) >= total_bytes]
    if not candidates:
        return None
    best = min(candidates, key=lambda p: (-p.mem_bw_gbps, -p.free_vram_bytes, p.peer_id))
    usable = best.usable_vram_bytes(reserve_frac)
    active_bytes = model.non_layer_bytes + model.n_layers * (model.active_layer_bytes + model.kv_bytes_per_layer)
    compute_ms = active_bytes / (best.mem_bw_gbps * BYTES_PER_GB_PER_MS)
    stage = {
        "stage_index": 0,
        "peer_id": best.peer_id,
        "role": "coordinator",
        "layers_start": 0,
        "layers_end": model.n_layers - 1,
        "layer_count": model.n_layers,
        "experts_assigned": model.n_experts if model.is_moe else 0,
        "shard_frac": 1.0,
        "usable_vram_bytes": usable,
        "assigned_vram_bytes": total_bytes,
        "free_after_bytes": usable - total_bytes,
        "mem_bw_gbps": best.mem_bw_gbps,
        "compute_ms": round(compute_ms, 6),
    }
    return {
        "mode": "local",
        "compute_ms": compute_ms,
        "network_ms": 0.0,
        "used_vram_bytes": total_bytes,
        "wire_bytes": 0,
        "stages": [stage],
        "hops": [],
    }


def _plan_pipeline(
    healthy: list[MeshPeer],
    model: ModelSpec,
    act_bytes: int,
    reserve_frac: float,
) -> dict[str, Any] | None:
    if len(healthy) < 2 or model.n_layers < 2:
        return None
    layer_mem = model.per_layer_total_bytes
    active_per_layer = model.active_layer_bytes + model.kv_bytes_per_layer
    best: dict[str, Any] | None = None

    for subset in _candidate_subsets(healthy, 2, model.n_layers):
        k = len(subset)
        caps: list[int] = []
        ok = True
        for idx, p in enumerate(subset):
            extra = model.non_layer_bytes if idx == 0 else 0
            avail = p.usable_vram_bytes(reserve_frac) - extra
            cap = avail // layer_mem
            if cap < 1:
                ok = False
                break
            caps.append(cap)
        if not ok:
            continue
        weights = [p.mem_bw_gbps for p in subset]
        counts = _proportional_int_alloc(model.n_layers, caps, weights, min_each=1)
        if counts is None:
            continue

        stages: list[dict[str, Any]] = []
        cursor = 0
        compute_ms = 0.0
        used_vram = 0
        for idx, (p, count) in enumerate(zip(subset, counts)):
            extra = model.non_layer_bytes if idx == 0 else 0
            assigned = extra + count * layer_mem
            usable = p.usable_vram_bytes(reserve_frac)
            active = extra + count * active_per_layer
            stage_ms = active / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            compute_ms += stage_ms
            used_vram += assigned
            stages.append({
                "stage_index": idx,
                "peer_id": p.peer_id,
                "role": "coordinator" if idx == 0 else "worker",
                "layers_start": cursor,
                "layers_end": cursor + count - 1,
                "layer_count": count,
                "experts_assigned": model.n_experts if model.is_moe else 0,
                "shard_frac": round(count / model.n_layers, 6),
                "usable_vram_bytes": usable,
                "assigned_vram_bytes": assigned,
                "free_after_bytes": usable - assigned,
                "mem_bw_gbps": p.mem_bw_gbps,
                "compute_ms": round(stage_ms, 6),
            })
            cursor += count

        hops: list[dict[str, Any]] = []
        network_ms = 0.0
        wire_bytes = 0
        for idx in range(k - 1):
            hop = _hop_record(subset[idx], subset[idx + 1], act_bytes, "pipeline_forward")
            hops.append(hop)
            network_ms += hop["total_ms"]
            wire_bytes += act_bytes
        ret_hop = _hop_record(subset[-1], subset[0], act_bytes, "pipeline_return")
        hops.append(ret_hop)
        network_ms += ret_hop["total_ms"]
        wire_bytes += act_bytes

        cand = {
            "mode": "pipeline",
            "compute_ms": compute_ms,
            "network_ms": network_ms,
            "used_vram_bytes": used_vram,
            "wire_bytes": wire_bytes,
            "stages": stages,
            "hops": hops,
        }
        if best is None or (cand["compute_ms"] + cand["network_ms"]) < (best["compute_ms"] + best["network_ms"]):
            best = cand
    return best


def _plan_expert(
    healthy: list[MeshPeer],
    model: ModelSpec,
    act_bytes: int,
    reserve_frac: float,
) -> dict[str, Any] | None:
    if not model.is_moe or model.n_experts < 2 or len(healthy) < 2:
        return None
    shared_layer = model.shared_bytes_per_layer
    expert_b = model.bytes_per_expert_per_layer
    replicated_non_expert = model.n_layers * (shared_layer + model.kv_bytes_per_layer)
    expert_span_bytes = model.n_layers * expert_b
    best: dict[str, Any] | None = None

    for subset in _candidate_subsets(healthy, 2, model.n_experts):
        caps: list[int] = []
        ok = True
        for idx, p in enumerate(subset):
            extra = model.non_layer_bytes if idx == 0 else 0
            avail = p.usable_vram_bytes(reserve_frac) - extra - replicated_non_expert
            cap = avail // expert_span_bytes
            if cap < 1:
                ok = False
                break
            caps.append(cap)
        if not ok:
            continue
        weights = [p.mem_bw_gbps for p in subset]
        counts = _proportional_int_alloc(model.n_experts, caps, weights, min_each=1)
        if counts is None:
            continue

        stages: list[dict[str, Any]] = []
        max_layer_ms = 0.0
        used_vram = 0
        for idx, (p, exp_count) in enumerate(zip(subset, counts)):
            extra = model.non_layer_bytes if idx == 0 else 0
            assigned = extra + replicated_non_expert + exp_count * expert_span_bytes
            usable = p.usable_vram_bytes(reserve_frac)
            active_exp = min(float(exp_count), model.active_experts * (exp_count / model.n_experts))
            per_layer_active = float(shared_layer + model.kv_bytes_per_layer) + active_exp * expert_b
            layer_ms = per_layer_active / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            if layer_ms > max_layer_ms:
                max_layer_ms = layer_ms
            used_vram += assigned
            stages.append({
                "stage_index": idx,
                "peer_id": p.peer_id,
                "role": "coordinator" if idx == 0 else "worker",
                "layers_start": 0,
                "layers_end": model.n_layers - 1,
                "layer_count": model.n_layers,
                "experts_assigned": exp_count,
                "shard_frac": round(exp_count / model.n_experts, 6),
                "usable_vram_bytes": usable,
                "assigned_vram_bytes": assigned,
                "free_after_bytes": usable - assigned,
                "mem_bw_gbps": p.mem_bw_gbps,
                "compute_ms": round(model.n_layers * layer_ms, 6),
            })

        coord = subset[0]
        coord_non_layer_ms = model.non_layer_bytes / (coord.mem_bw_gbps * BYTES_PER_GB_PER_MS)
        stages[0]["compute_ms"] = round(stages[0]["compute_ms"] + coord_non_layer_ms, 6)
        compute_ms = coord_non_layer_ms + model.n_layers * max_layer_ms

        # Parallel dispatch + combine per layer across remote expert workers;
        # critical-path latency is driven by the slowest remote hop.
        hops: list[dict[str, Any]] = []
        slowest_dispatch_ms = 0.0
        slowest_combine_ms = 0.0
        wire_bytes = 0
        for worker in subset[1:]:
            d_hop = _hop_record(coord, worker, act_bytes, "expert_dispatch", repeat=model.n_layers)
            c_hop = _hop_record(worker, coord, act_bytes, "expert_combine", repeat=model.n_layers)
            hops.append(d_hop)
            hops.append(c_hop)
            if d_hop["total_ms"] > slowest_dispatch_ms:
                slowest_dispatch_ms = d_hop["total_ms"]
            if c_hop["total_ms"] > slowest_combine_ms:
                slowest_combine_ms = c_hop["total_ms"]
            wire_bytes += 2 * model.n_layers * act_bytes
        network_ms = slowest_dispatch_ms + slowest_combine_ms

        cand = {
            "mode": "expert",
            "compute_ms": compute_ms,
            "network_ms": network_ms,
            "used_vram_bytes": used_vram,
            "wire_bytes": wire_bytes,
            "stages": stages,
            "hops": hops,
        }
        if best is None or (cand["compute_ms"] + cand["network_ms"]) < (best["compute_ms"] + best["network_ms"]):
            best = cand
    return best


def _plan_tensor(
    healthy: list[MeshPeer],
    model: ModelSpec,
    act_bytes: int,
    reserve_frac: float,
) -> dict[str, Any] | None:
    if len(healthy) < 2:
        return None
    if min(p.link_bw_gbps for p in healthy) < TENSOR_MIN_LINK_BW_GBPS:
        return None

    total_shard_bytes = model.n_layers * model.per_layer_total_bytes
    active_shard_total = model.n_layers * (model.active_layer_bytes + model.kv_bytes_per_layer)
    best: dict[str, Any] | None = None

    for subset in _candidate_subsets(healthy, 2, len(healthy)):
        k = len(subset)
        caps: list[int] = []
        ok = True
        for p in subset:
            avail = p.usable_vram_bytes(reserve_frac) - model.non_layer_bytes
            if avail < 1:
                ok = False
                break
            caps.append(avail)
        if not ok:
            continue
        weights = [p.mem_bw_gbps for p in subset]
        alloc_bytes = _proportional_int_alloc(total_shard_bytes, caps, weights, min_each=1)
        if alloc_bytes is None:
            continue

        stages: list[dict[str, Any]] = []
        max_shard_ms = 0.0
        used_vram = 0
        for idx, (p, shard_b) in enumerate(zip(subset, alloc_bytes)):
            frac = shard_b / total_shard_bytes
            assigned = model.non_layer_bytes + shard_b
            usable = p.usable_vram_bytes(reserve_frac)
            shard_active = frac * active_shard_total
            shard_ms = shard_active / (p.mem_bw_gbps * BYTES_PER_GB_PER_MS)
            if shard_ms > max_shard_ms:
                max_shard_ms = shard_ms
            used_vram += assigned
            stages.append({
                "stage_index": idx,
                "peer_id": p.peer_id,
                "role": "coordinator" if idx == 0 else "worker",
                "layers_start": 0,
                "layers_end": model.n_layers - 1,
                "layer_count": model.n_layers,
                "experts_assigned": model.n_experts if model.is_moe else 0,
                "shard_frac": round(frac, 6),
                "usable_vram_bytes": usable,
                "assigned_vram_bytes": assigned,
                "free_after_bytes": usable - assigned,
                "mem_bw_gbps": p.mem_bw_gbps,
                "compute_ms": round(shard_ms, 6),
            })

        coord = subset[0]
        coord_non_layer_ms = model.non_layer_bytes / (coord.mem_bw_gbps * BYTES_PER_GB_PER_MS)
        stages[0]["compute_ms"] = round(stages[0]["compute_ms"] + coord_non_layer_ms, 6)
        compute_ms = coord_non_layer_ms + max_shard_ms

        # Ring AllReduce: 2 AllReduces per layer (attn + ffn), 2*(k-1) steps each,
        # moving ceil(act_bytes / k) bytes per step around the ring.
        step_bytes = int(math.ceil(act_bytes / k))
        allreduce_steps_per_layer = 2 * 2 * (k - 1)
        hops: list[dict[str, Any]] = []
        network_ms = 0.0
        wire_bytes = 0
        slowest_ring_ms = 0.0
        for idx in range(k):
            nxt = (idx + 1) % k
            hop = _hop_record(subset[idx], subset[nxt], step_bytes, "tensor_allreduce", repeat=model.n_layers * allreduce_steps_per_layer)
            hops.append(hop)
            if hop["total_ms"] > slowest_ring_ms:
                slowest_ring_ms = hop["total_ms"]
            wire_bytes += model.n_layers * allreduce_steps_per_layer * step_bytes
        network_ms = slowest_ring_ms

        cand = {
            "mode": "tensor",
            "compute_ms": compute_ms,
            "network_ms": network_ms,
            "used_vram_bytes": used_vram,
            "wire_bytes": wire_bytes,
            "stages": stages,
            "hops": hops,
        }
        if best is None or (cand["compute_ms"] + cand["network_ms"]) < (best["compute_ms"] + best["network_ms"]):
            best = cand
    return best


def _build_plan(
    peers: Sequence[MeshPeer | Mapping[str, Any]],
    model: ModelSpec | Mapping[str, Any],
    *,
    mode: str,
    act_quant: str,
    reserve_frac: float,
    stage_timeout_ms: float,
    is_failover: bool,
    failover_from_peer: str | None,
    original_mode: str | None,
    original_stage_count: int | None,
    include_failover_summary: bool,
) -> ParallelPlan:
    coerced_peers = _coerce_peers(peers)
    coerced_model = _coerce_model(model)
    req_mode = _strict_enum(mode, "mode", VALID_MODES)
    quant = _strict_enum(act_quant, "act_quant", tuple(ACT_QUANT_RATIO.keys()))
    rf = _strict_float(reserve_frac, "reserve_frac", min_value=0.0, exclusive_min=False, max_value=1.0, exclusive_max=True)
    timeout_ms = _strict_float(stage_timeout_ms, "stage_timeout_ms", min_value=0.0, exclusive_min=True)

    healthy = [p for p in coerced_peers if p.healthy]
    excluded = tuple(p.peer_id for p in coerced_peers if not p.healthy)
    if not healthy:
        raise ValueError("INFEASIBLE_CLUSTER: no healthy peers available")

    act_bytes = quantized_activation_bytes(coerced_model.hidden_bytes_per_token, quant)
    total_usable = sum(p.usable_vram_bytes(rf) for p in healthy)

    chosen: dict[str, Any] | None = None
    if req_mode == "local":
        chosen = _plan_local(healthy, coerced_model, rf)
        if chosen is None:
            raise ValueError("INFEASIBLE_CLUSTER: no single healthy peer fits the model")
    elif req_mode == "pipeline":
        chosen = _plan_pipeline(healthy, coerced_model, act_bytes, rf)
        if chosen is None:
            raise ValueError("INFEASIBLE_CLUSTER: pipeline split infeasible on healthy peers")
    elif req_mode == "expert":
        if not coerced_model.is_moe:
            raise ValueError("EXPERT_MODE_REQUIRES_MOE: expert parallelism requires is_moe=True")
        chosen = _plan_expert(healthy, coerced_model, act_bytes, rf)
        if chosen is None:
            raise ValueError("INFEASIBLE_CLUSTER: expert parallelism infeasible on healthy peers")
    elif req_mode == "tensor":
        if len(healthy) < 2:
            raise ValueError("INFEASIBLE_CLUSTER: tensor parallelism requires >= 2 healthy peers")
        if min(p.link_bw_gbps for p in healthy) < TENSOR_MIN_LINK_BW_GBPS:
            raise ValueError(f"TENSOR_MODE_REQUIRES_{int(TENSOR_MIN_LINK_BW_GBPS)}GBPS: min(link_bw_gbps) < {TENSOR_MIN_LINK_BW_GBPS}")
        chosen = _plan_tensor(healthy, coerced_model, act_bytes, rf)
        if chosen is None:
            raise ValueError("INFEASIBLE_CLUSTER: tensor parallelism infeasible on healthy peers")
    else:
        # auto: single-node short-circuit when 1 healthy peer fits cleanly.
        local_cand = _plan_local(healthy, coerced_model, rf)
        if local_cand is not None:
            chosen = local_cand
        else:
            cands: list[dict[str, Any]] = []
            for fn in (_plan_pipeline, _plan_expert, _plan_tensor):
                cand = fn(healthy, coerced_model, act_bytes, rf)
                if cand is not None:
                    cands.append(cand)
            if not cands:
                raise ValueError("INFEASIBLE_CLUSTER: no feasible parallelism plan on healthy peers")
            chosen = min(cands, key=lambda c: (c["compute_ms"] + c["network_ms"], c["network_ms"], c["mode"]))

    compute_ms = float(chosen["compute_ms"])
    network_ms = float(chosen["network_ms"])
    step_ms = compute_ms + network_ms
    if not math.isfinite(step_ms) or step_ms <= 0.0:
        raise ValueError("computed step_ms must be finite and > 0")
    tps = 1000.0 / step_ms

    max_stage_ms = max(float(s["compute_ms"]) for s in chosen["stages"])
    max_hop_ms = max((float(h["total_ms"]) for h in chosen["hops"]), default=0.0)
    timeout_exceeded = (step_ms > timeout_ms) or (max_stage_ms > timeout_ms) or (max_hop_ms > timeout_ms)
    warnings: list[str] = []
    if timeout_exceeded:
        warnings.append(f"stage_timeout_ms ({timeout_ms:.3f} ms) exceeded by decode step ({step_ms:.3f} ms)")

    degraded = False
    if is_failover and original_mode is not None and original_stage_count is not None:
        degraded = (chosen["mode"] != original_mode) or (len(chosen["stages"]) < original_stage_count)

    failover_by_peer: dict[str, dict[str, Any]] = {}
    if include_failover_summary:
        for st in chosen["stages"]:
            pid = str(st["peer_id"])
            rem = [p for p in coerced_peers if p.peer_id != pid]
            try:
                fp = _build_plan(
                    rem,
                    coerced_model,
                    mode="auto",
                    act_quant=quant,
                    reserve_frac=rf,
                    stage_timeout_ms=timeout_ms,
                    is_failover=True,
                    failover_from_peer=pid,
                    original_mode=chosen["mode"],
                    original_stage_count=len(chosen["stages"]),
                    include_failover_summary=False,
                )
                failover_by_peer[pid] = {
                    "feasible": True,
                    "mode": fp.mode,
                    "stage_count": len(fp.stages),
                    "peers": [str(s["peer_id"]) for s in fp.stages],
                    "step_ms": round(fp.step_ms, 6),
                    "tokens_per_sec": round(fp.tokens_per_sec, 6),
                    "degraded": fp.degraded,
                }
            except ValueError as exc:
                failover_by_peer[pid] = {
                    "feasible": False,
                    "error": str(exc),
                }

    return ParallelPlan(
        schema=SCHEMA,
        mode=str(chosen["mode"]),
        requested_mode=req_mode,
        act_quant=quant,
        act_quant_ratio=ACT_QUANT_RATIO[quant],
        act_bytes_per_hop=act_bytes,
        reserve_frac=rf,
        stage_timeout_ms=timeout_ms,
        compute_ms=compute_ms,
        network_ms=network_ms,
        step_ms=step_ms,
        tokens_per_sec=tps,
        total_model_bytes=coerced_model.total_bytes,
        total_usable_vram_bytes=total_usable,
        used_vram_bytes=int(chosen["used_vram_bytes"]),
        total_wire_bytes_per_token=int(chosen["wire_bytes"]),
        stages=tuple(chosen["stages"]),
        hops=tuple(chosen["hops"]),
        excluded_unhealthy_peers=excluded,
        stage_timeout_exceeded=timeout_exceeded,
        warnings=tuple(warnings),
        is_failover=is_failover,
        failover_from_peer=failover_from_peer,
        degraded=degraded,
        failover_by_peer=failover_by_peer,
        _source_peers=tuple(coerced_peers),
        _model=coerced_model,
    )


def plan_mesh_parallel(
    peers: Sequence[MeshPeer | Mapping[str, Any]],
    model: ModelSpec | Mapping[str, Any],
    *,
    mode: str = "auto",
    act_quant: str = "q8_0",
    reserve_frac: float = DEFAULT_RESERVE_FRAC,
    stage_timeout_ms: float = DEFAULT_STAGE_TIMEOUT_MS,
) -> ParallelPlan:
    return _build_plan(
        peers,
        model,
        mode=mode,
        act_quant=act_quant,
        reserve_frac=reserve_frac,
        stage_timeout_ms=stage_timeout_ms,
        is_failover=False,
        failover_from_peer=None,
        original_mode=None,
        original_stage_count=None,
        include_failover_summary=True,
    )


def failover_plan(
    peers: Sequence[MeshPeer | Mapping[str, Any]],
    model: ModelSpec | Mapping[str, Any],
    failed_peer_id: str,
    *,
    mode: str = "auto",
    act_quant: str = "q8_0",
    reserve_frac: float = DEFAULT_RESERVE_FRAC,
    stage_timeout_ms: float = DEFAULT_STAGE_TIMEOUT_MS,
) -> ParallelPlan:
    base = plan_mesh_parallel(
        peers,
        model,
        mode=mode,
        act_quant=act_quant,
        reserve_frac=reserve_frac,
        stage_timeout_ms=stage_timeout_ms,
    )
    return base.failover_plan(failed_peer_id)


def load_spec_json(path: str | Path) -> dict[str, Any]:
    raw_path = str(path)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path) or not raw_path.strip():
        raise ValueError("spec path must be non-empty without control characters")
    text = Path(raw_path).read_text(encoding="utf-8")
    parsed = json.loads(text, parse_constant=_reject_json_constant)
    _check_mapping_keys(parsed, "spec", _SPEC_KEYS, frozenset({"peers", "model"}))
    return dict(parsed)


def _format_summary(plan: ParallelPlan) -> str:
    lines = [
        f"schema: {plan.schema}",
        f"mode: {plan.mode} (requested: {plan.requested_mode})",
        f"act_quant: {plan.act_quant} ({plan.act_bytes_per_hop} B/hop, ratio={plan.act_quant_ratio})",
        f"step_ms: {plan.step_ms:.3f} (compute={plan.compute_ms:.3f}, network={plan.network_ms:.3f})",
        f"tokens_per_sec: {plan.tokens_per_sec:.2f}",
        f"stage_timeout_ms: {plan.stage_timeout_ms:.1f} (exceeded={plan.stage_timeout_exceeded})",
        f"stages: {len(plan.stages)}  hops: {len(plan.hops)}",
    ]
    if plan.is_failover:
        lines.append(f"failover_from: {plan.failover_from_peer} (degraded={plan.degraded})")
    for st in plan.stages:
        lines.append(
            f"  stage {st['stage_index']}: {st['peer_id']} [{st['role']}] "
            f"layers={st['layers_start']}..{st['layers_end']} "
            f"vram={st['assigned_vram_bytes']}/{st['usable_vram_bytes']} B "
            f"compute={st['compute_ms']:.3f} ms"
        )
    for w in plan.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.mesh_parallel",
        description="SandRunes SV-04 multi-node model parallelism planner",
    )
    parser.add_argument("--spec", required=True, help="Path to JSON cluster + model spec")
    parser.add_argument("--fail-peer", default=None, help="Recompute failover plan excluding this peer_id")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit strict JSON receipt")
    args = parser.parse_args(argv)

    try:
        spec = load_spec_json(args.spec)
        plan = plan_mesh_parallel(
            spec["peers"],
            spec["model"],
            mode=spec.get("mode", "auto"),
            act_quant=spec.get("act_quant", "q8_0"),
            reserve_frac=spec.get("reserve_frac", DEFAULT_RESERVE_FRAC),
            stage_timeout_ms=spec.get("stage_timeout_ms", DEFAULT_STAGE_TIMEOUT_MS),
        )
        if args.fail_peer is not None:
            plan = plan.failover_plan(args.fail_peer)
        if args.as_json:
            print(plan.to_json())
        else:
            print(_format_summary(plan))
        return 0
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
