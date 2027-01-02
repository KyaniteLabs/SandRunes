#!/usr/bin/env python3
"""MO-04: Trace-driven MoE expert placement planner."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import sys
from typing import Any

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.moe_placement_mo04.v1"
MIB_BYTES, GIB_BYTES = 1024 * 1024, 1024 * 1024 * 1024
DEFAULT_GPU_BW_GBPS, DEFAULT_CPU_BW_GBPS = 200.0, 40.0
GPU_PLACEMENT, CPU_PLACEMENT = "gpu", "cpu"
HOST_CACHE_RESERVE_GIB = 4.0
MIN_DEVICE_MOE_CACHE_MIB = 512


def _require_field(entry: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in entry:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return entry[key]


def _gini(values: Sequence[int]) -> float:
    n, total = len(values), sum(values)
    if n == 0 or total == 0:
        return 0.0
    return sum((2 * i - n - 1) * v for i, v in enumerate(sorted(values), start=1)) / (n * total)


def _distinct_density(distinct_experts: float, expert_bytes: int) -> float:
    return distinct_experts / expert_bytes if expert_bytes > 0 else 0.0


def _normalize_distinct_experts_per_block(value: Mapping[Any, Any] | None) -> dict[int, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"distinct_experts_per_block must be a mapping of layer index to distinct-expert count (got {type(value).__name__})")
    out: dict[int, float] = {}
    for raw_k, raw_v in value.items():
        if isinstance(raw_k, bool):
            raise ValueError(f"distinct_experts_per_block key {raw_k!r} must be a layer index")
        if isinstance(raw_k, int):
            layer = _pb.require_int(raw_k, "distinct_experts_per_block key", min_value=0)
        elif isinstance(raw_k, str):
            ks = _pb.require_str(raw_k, "distinct_experts_per_block key")
            if not ks.isdecimal():
                raise ValueError(f"distinct_experts_per_block key {raw_k!r} must be a non-negative layer index")
            layer = int(ks)
        else:
            raise ValueError(f"distinct_experts_per_block key {raw_k!r} must be a layer index")
        if layer in out:
            raise ValueError(f"duplicate layer index {layer} in distinct_experts_per_block")
        out[layer] = _pb.require_finite_float(raw_v, f"distinct_experts_per_block[{layer}]", min_value=0.0)
    return out


@dataclass(frozen=True)
class LayerStats:
    layer: int
    hits: int
    expert_bytes: int
    gini: float
    top_expert_share: float
    density: float
    distinct_experts: float = 0.0
    distinct_density: float = 0.0


@dataclass(frozen=True)
class PlacementPlan:
    schema: str
    layer_stats: tuple[LayerStats, ...]
    gpu_layers: tuple[int, ...]
    cpu_layers: tuple[int, ...]
    vram_budget_bytes: int
    shared_non_moe_bytes: int
    gpu_expert_budget_bytes: int
    ram_budget_bytes: int | None
    gpu_bw_gbps: float
    cpu_bw_gbps: float
    total_hits: int
    total_expert_bytes: int
    gpu_hits: int
    cpu_hits: int
    gpu_expert_bytes: int
    cpu_expert_bytes: int
    moe_cache_bytes: int
    moe_cache_mib: int
    moe_cache_cpu_share: float
    gpu_hit_rate: float
    uniform_offload_time_ms: float
    placed_time_ms: float
    predicted_speedup: float
    moe_cache_fit: bool = False
    moe_cache_host_mib: int | None = None


def _validate_trace(trace: object) -> list[LayerStats]:
    if not isinstance(trace, Mapping):
        raise ValueError(f"trace must be a JSON object (got {type(trace).__name__})")
    layers = _require_field(trace, "layers", "trace")
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence) or not layers:
        raise ValueError("trace.layers must be a non-empty list")
    seen: set[int] = set()
    stats: list[LayerStats] = []
    for idx, entry in enumerate(layers):
        ctx = f"trace.layers[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{ctx} must be a JSON object")
        layer = _pb.require_int(_require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0)
        if layer in seen:
            raise ValueError(f"duplicate layer index {layer} in trace.layers")
        seen.add(layer)
        hm = _require_field(entry, "expert_hits", ctx)
        if not isinstance(hm, Mapping) or not hm:
            raise ValueError(f"{ctx}.expert_hits must be a non-empty JSON object")
        hv = [_pb.require_int(raw_h, f"{ctx}.expert_hits[{_pb.require_str(k, ctx + '.expert_hits key')!r}]", min_value=0) for k, raw_h in hm.items()]
        tot_h = sum(hv)
        exp_b = _pb.require_int(_require_field(entry, "expert_bytes", ctx), f"{ctx}.expert_bytes", min_value=1)
        try:
            g, top_s, dens = _gini(hv), (max(hv) / tot_h) if tot_h > 0 else 0.0, tot_h / exp_b
        except OverflowError as exc:
            raise ValueError(f"{ctx}: numeric overflow computing layer statistics") from exc
        if not (math.isfinite(g) and math.isfinite(top_s) and math.isfinite(dens)):
            raise ValueError(f"{ctx}: non-finite layer statistics")
        stats.append(LayerStats(layer, tot_h, exp_b, g, top_s, dens))
    stats.sort(key=lambda s: s.layer)
    return stats


def plan_from_trace(
    trace: object, *, vram_budget_bytes: int, shared_non_moe_bytes: int,
    ram_budget_bytes: int | None = None, gpu_bw_gbps: float = DEFAULT_GPU_BW_GBPS, cpu_bw_gbps: float = DEFAULT_CPU_BW_GBPS,
    allow_disk_backed_host_cache: bool = False, host_reserve_bytes: int = 0,
    distinct_experts_per_block: Mapping[Any, Any] | None = None, prioritize_distinct_experts: bool = True,
) -> PlacementPlan:
    """Plan GPU/CPU expert placement from a trace-driven per-layer expert histogram (MO-04).

    distinct_experts_per_block optionally maps layer index -> distinct experts activated per
    verify block (arxiv:2612.47734). Under partial offload, layers touching more distinct experts
    per block win GPU residency first (distinct_density = distinct_experts / expert_bytes) unless
    prioritize_distinct_experts is False, which keeps the pure hits-per-byte density ordering.
    """
    _pb.require_bool(prioritize_distinct_experts, "prioritize_distinct_experts")
    distinct_map = _normalize_distinct_experts_per_block(distinct_experts_per_block)
    stats = _validate_trace(trace)
    if distinct_map:
        unknown = sorted(set(distinct_map) - {s.layer for s in stats})
        if unknown:
            raise ValueError(f"distinct_experts_per_block references layers absent from trace.layers: {unknown}")
        missing = sorted({s.layer for s in stats} - set(distinct_map))
        if missing:
            raise ValueError(f"distinct_experts_per_block is missing trace layers: {missing}")
        rebuilt: list[LayerStats] = []
        for s in stats:
            de, dd = distinct_map[s.layer], _distinct_density(distinct_map[s.layer], s.expert_bytes)
            if not math.isfinite(dd):
                raise ValueError(f"trace.layers[{s.layer}]: non-finite distinct_density")
            rebuilt.append(LayerStats(s.layer, s.hits, s.expert_bytes, s.gini, s.top_expert_share, s.density, de, dd))
        stats = rebuilt
    order_key = (lambda s: (-s.distinct_density, -s.density, s.layer)) if (prioritize_distinct_experts and distinct_map) else (lambda s: (-s.density, s.layer))
    vram = _pb.require_int(vram_budget_bytes, "vram_budget_bytes", min_value=1)
    shared = _pb.require_int(shared_non_moe_bytes, "shared_non_moe_bytes", min_value=0)
    if shared >= vram:
        raise ValueError(f"shared_non_moe_bytes ({shared}) must be < vram_budget_bytes ({vram})")
    ram = None if ram_budget_bytes is None else _pb.require_int(ram_budget_bytes, "ram_budget_bytes", min_value=1)
    _pb.require_bool(allow_disk_backed_host_cache, "allow_disk_backed_host_cache")
    reserve_b = _pb.require_int(host_reserve_bytes, "host_reserve_bytes", min_value=0)
    gpu_bw = _pb.require_finite_float(gpu_bw_gbps, "gpu_bw_gbps", positive=True)
    cpu_bw = _pb.require_finite_float(cpu_bw_gbps, "cpu_bw_gbps", positive=True)

    gpu_budget = vram - shared
    gpu_layers, cpu_layers, gpu_b = [], [], 0
    for entry in sorted(stats, key=order_key):
        if gpu_b + entry.expert_bytes <= gpu_budget:
            gpu_layers.append(entry.layer)
            gpu_b += entry.expert_bytes
        else:
            cpu_layers.append(entry.layer)
    gpu_layers.sort()
    cpu_layers.sort()
    gpu_set = set(gpu_layers)
    cpu_exp_b = sum(s.expert_bytes for s in stats if s.layer not in gpu_set)
    host_mib: int | None = None
    if ram is not None and cpu_exp_b > ram:
        if not allow_disk_backed_host_cache:
            raise ValueError(f"infeasible placement: offloaded expert bytes ({cpu_exp_b}) exceed ram_budget_bytes ({ram})")
        usable_ram = ram - reserve_b
        if usable_ram < 64 * MIB_BYTES:
            raise ValueError(f"infeasible host cache tier: usable ram ({usable_ram}) < 64 MiB after reserve ({reserve_b})")
        host_mib = max(64, ((usable_ram // MIB_BYTES) // 64) * 64)
    tot_h = sum(s.hits for s in stats)
    gpu_h = sum(s.hits for s in stats if s.layer in gpu_set)
    moe_mib = ((vram - shared - gpu_b) // MIB_BYTES) if cpu_layers else 0
    moe_b = moe_mib * MIB_BYTES
    moe_fit = bool(cpu_layers)
    gpu_bps, cpu_bps = gpu_bw * 1e9, cpu_bw * 1e9
    if not (math.isfinite(gpu_bps) and math.isfinite(cpu_bps)) or gpu_bps <= 0.0 or cpu_bps <= 0.0:
        raise ValueError("bandwidth overflow or non-positive value when converting GB/s to B/s")
    uni_s = placed_s = 0.0
    for e in stats:
        try:
            w = float(e.expert_bytes) * float(e.hits)
        except OverflowError as exc:
            raise ValueError(f"numeric overflow computing roofline weight for layer {e.layer}") from exc
        if not math.isfinite(w):
            raise ValueError(f"non-finite roofline weight for layer {e.layer}")
        uni_s += w / cpu_bps
        placed_s += w / (gpu_bps if e.layer in gpu_set else cpu_bps)
    uni_ms, placed_ms = uni_s * 1000.0, placed_s * 1000.0
    speedup = (uni_s / placed_s) if placed_s > 0.0 else 1.0
    if not (math.isfinite(uni_ms) and math.isfinite(placed_ms) and math.isfinite(speedup)):
        raise ValueError("non-finite time or speedup estimate")
    return PlacementPlan(
        SCHEMA, tuple(stats), tuple(gpu_layers), tuple(cpu_layers), vram, shared, gpu_budget, ram,
        gpu_bw, cpu_bw, tot_h, sum(s.expert_bytes for s in stats), gpu_h, tot_h - gpu_h, gpu_b, cpu_exp_b,
        moe_b, moe_mib, ((tot_h - gpu_h) / tot_h) if tot_h > 0 else 1.0,
        (gpu_h / tot_h) if tot_h > 0 else 0.0, uni_ms, placed_ms, speedup,
        moe_fit, host_mib,
    )


def plan_moe_cache_fit(
    model_gib: float,
    kv_gib: float = 0.0,
    *,
    vram_budget_gib: float,
    host_ram_gib: float | None = None,
    is_uma: bool = False,
    active_gib: float | None = None,
    n_layers: int | None = None,
    cache_ram_mib: int = 0,
    host_reserve_gib: float = HOST_CACHE_RESERVE_GIB,
) -> dict[str, Any]:
    """Plan MoE cache or partial expert offload when weights and KV exceed device memory."""
    m_gib = _pb.require_finite_float(model_gib, "model_gib", positive=True)
    k_gib = _pb.require_finite_float(kv_gib, "kv_gib", min_value=0.0)
    v_gib = _pb.require_finite_float(vram_budget_gib, "vram_budget_gib", positive=True)
    h_gib = None if host_ram_gib is None else _pb.require_finite_float(host_ram_gib, "host_ram_gib", positive=True)
    _pb.require_bool(is_uma, "is_uma")
    act_gib = None if active_gib is None else _pb.require_finite_float(active_gib, "active_gib", positive=True)
    layers = None if n_layers is None else _pb.require_int(n_layers, "n_layers", min_value=1)
    cram_mib = _pb.require_int(cache_ram_mib, "cache_ram_mib", min_value=0)
    res_gib = _pb.require_finite_float(host_reserve_gib, "host_reserve_gib", min_value=0.0)

    overhead_gib = max(0.35, min(1.5, m_gib * 0.05))
    total_need_gib = m_gib + k_gib + overhead_gib
    if total_need_gib <= v_gib:
        return {
            "schema": SCHEMA,
            "fits": True,
            "fits_directly": True,
            "moe_cache_fit": False,
            "partial_ncmoe": None,
            "moe_cache_host_mib": None,
            "est_device_cache_mib": 0,
            "load_mode": None,
            "total_need_gib": round(total_need_gib, 4),
            "vram_budget_gib": round(v_gib, 4),
            "flags": [],
            "guidance": "MoE weights + KV fit directly within device budget; --moe-cache-fit is not needed.",
        }

    shared_spine_gib = (
        min(m_gib, max(0.5, act_gib * 0.85))
        if act_gib is not None
        else min(m_gib, max(0.75, m_gib * 0.14))
    )
    host_experts_gib = m_gib - shared_spine_gib
    mapped_reserve_gib = min(HOST_CACHE_RESERVE_GIB, host_experts_gib) if is_uma else 0.0
    base_need_gib = shared_spine_gib + k_gib + overhead_gib + mapped_reserve_gib
    room_for_cache_gib = v_gib - base_need_gib
    min_cache_gib = MIN_DEVICE_MOE_CACHE_MIB / 1024.0
    min_device_need_gib = base_need_gib + min_cache_gib

    partial_ncmoe: int | None = None
    if is_uma and layers is not None and host_experts_gib > 0 and room_for_cache_gib > 0:
        # If full offload exceeds the budget, keeping GPU experts still leaves more than
        # the mapped reserve on the CPU. Use the remaining room for whole expert layers.
        gpu_layers = min(layers - 1, int(room_for_cache_gib / (host_experts_gib / layers)))
        if gpu_layers > 0:
            partial_ncmoe = layers - gpu_layers

    if partial_ncmoe is None and room_for_cache_gib < min_cache_gib:
        return {
            "schema": SCHEMA,
            "fits": False,
            "fits_directly": False,
            "moe_cache_fit": False,
            "partial_ncmoe": None,
            "moe_cache_host_mib": None,
            "est_device_cache_mib": 0,
            "load_mode": None,
            "total_need_gib": round(total_need_gib, 4),
            "vram_budget_gib": round(v_gib, 4),
            "min_device_need_gib": round(min_device_need_gib, 4),
            "flags": [],
            "guidance": (
                f"MoE shared spine, KV, reserves and minimum device cache ({min_device_need_gib:.2f} GiB) exceed "
                f"device budget ({v_gib:.2f} GiB); use a smaller quant or lower --ctx."
            ),
        }

    est_device_cache_mib = 0 if partial_ncmoe is not None else (int(room_for_cache_gib * 1024.0) // 64) * 64
    flags: list[str] = ["--moe-cache-fit"]
    host_mib: int | None = None
    load_mode: str | None = None
    eff_host_ram = h_gib if h_gib is not None else (v_gib if is_uma else None)
    cram_gib = cram_mib / 1024.0

    if is_uma:
        load_mode = "mmap"
        flags.extend(["--load-mode", "mmap"])
        if partial_ncmoe is not None:
            guidance = (
                f"Estimate -ncmoe {partial_ncmoe} with zero device cache within the {v_gib:.2f} GiB UMA budget. "
                "Use --moe-cache-fit --load-mode mmap to measure the actual layer sizes and choose the CPU layers."
            )
        else:
            guidance = (
                f"Use --moe-cache-fit --load-mode mmap with an estimated {est_device_cache_mib} MiB device MoE cache "
                f"after reserving {mapped_reserve_gib:.2f} GiB for mapped experts in the shared RAM."
            )
    elif eff_host_ram is not None and (m_gib + res_gib + cram_gib) > eff_host_ram:
        avail_tier_gib = eff_host_ram - res_gib - cram_gib - overhead_gib
        if avail_tier_gib >= 0.5:
            host_mib = max(512, (int(avail_tier_gib * 1024.0) // 64) * 64)
            flags.extend(["--moe-cache-host-mib", str(host_mib)])
            guidance = (
                f"MoE weights ({m_gib:.2f} GiB) exceed both dGPU VRAM ({v_gib:.2f} GiB) and host RAM after "
                f"{res_gib:.1f} GiB reserve ({eff_host_ram:.2f} GiB); emit --moe-cache-fit --moe-cache-host-mib {host_mib} "
                f"for disk-backed pinned host LRU tier (~{est_device_cache_mib} MiB GPU MoE cache)."
            )
        else:
            guidance = (
                f"MoE weights + KV ({total_need_gib:.2f} GiB) exceed dGPU VRAM ({v_gib:.2f} GiB); "
                f"emit --moe-cache-fit (~{est_device_cache_mib} MiB GPU MoE cache; host RAM {eff_host_ram:.2f} GiB leaves "
                "no extra room for --moe-cache-host-mib after 4.0 GiB OS reserve)."
            )
    else:
        guidance = (
            f"MoE weights + KV ({total_need_gib:.2f} GiB) exceed dGPU VRAM ({v_gib:.2f} GiB); "
            f"emit --moe-cache-fit (~{est_device_cache_mib} MiB GPU MoE cache; add --moe-cache-host-mib N if host RAM "
            f"is below {m_gib + res_gib:.1f} GiB)."
        )

    return {
        "schema": SCHEMA,
        "fits": True,
        "fits_directly": False,
        "moe_cache_fit": True,
        "partial_ncmoe": partial_ncmoe,
        "moe_cache_host_mib": host_mib,
        "est_device_cache_mib": est_device_cache_mib,
        "load_mode": load_mode,
        "total_need_gib": round(total_need_gib, 4),
        "vram_budget_gib": round(v_gib, 4),
        "min_device_need_gib": round(min_device_need_gib, 4),
        "flags": flags,
        "guidance": guidance,
    }


def offload_overrides(cpu_layers: Sequence[int]) -> list[str]:
    return [f"blk.{l}.ffn_.*_exps.=CPU" for l in sorted(cpu_layers)]


def build_cli_argv(plan: PlacementPlan) -> list[str]:
    argv = [tok for ov in offload_overrides(plan.cpu_layers) for tok in ("-ot", ov)]
    out = [*argv, "--moe-cache-mib", str(plan.moe_cache_mib), "--moe-cache-cpu-share", repr(round(plan.moe_cache_cpu_share, 6))]
    if plan.moe_cache_fit:
        out.append("--moe-cache-fit")
    if plan.moe_cache_host_mib is not None and plan.moe_cache_host_mib > 0:
        out.extend(["--moe-cache-host-mib", str(plan.moe_cache_host_mib)])
    return out


def plan_to_dict(plan: PlacementPlan) -> dict[str, Any]:
    pmap = {l: GPU_PLACEMENT for l in plan.gpu_layers} | {l: CPU_PLACEMENT for l in plan.cpu_layers}
    return {
        "schema": plan.schema,
        "budgets": {"vram_budget_bytes": plan.vram_budget_bytes, "shared_non_moe_bytes": plan.shared_non_moe_bytes, "gpu_expert_budget_bytes": plan.gpu_expert_budget_bytes, "ram_budget_bytes": plan.ram_budget_bytes, "gpu_bw_gbps": plan.gpu_bw_gbps, "cpu_bw_gbps": plan.cpu_bw_gbps},
        "layers": [{"layer": s.layer, "hits": s.hits, "expert_bytes": s.expert_bytes, "gini": round(s.gini, 6), "top_expert_share": round(s.top_expert_share, 6), "density": round(s.density, 9), "distinct_experts": round(s.distinct_experts, 6), "distinct_density": round(s.distinct_density, 9), "placement": pmap[s.layer]} for s in plan.layer_stats],
        "placement": {"gpu_layers": list(plan.gpu_layers), "cpu_layers": list(plan.cpu_layers), "total_hits": plan.total_hits, "total_expert_bytes": plan.total_expert_bytes, "gpu_hits": plan.gpu_hits, "cpu_hits": plan.cpu_hits, "gpu_expert_bytes": plan.gpu_expert_bytes, "cpu_expert_bytes": plan.cpu_expert_bytes, "gpu_hit_rate": round(plan.gpu_hit_rate, 6), "moe_cache_bytes": plan.moe_cache_bytes, "moe_cache_mib": plan.moe_cache_mib, "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6), "moe_cache_fit": plan.moe_cache_fit, "moe_cache_host_mib": plan.moe_cache_host_mib},
        "estimate": {"uniform_offload_time_ms": round(plan.uniform_offload_time_ms, 6), "placed_time_ms": round(plan.placed_time_ms, 6), "predicted_speedup_vs_uniform_cmoe": round(plan.predicted_speedup, 6)},
        "cli_flags": {"offload_overrides": offload_overrides(plan.cpu_layers), "moe_cache_mib": plan.moe_cache_mib, "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6), "moe_cache_fit": plan.moe_cache_fit, "moe_cache_host_mib": plan.moe_cache_host_mib, "argv": build_cli_argv(plan)},
    }


def _gib_to_bytes(value: object, name: str, *, min_value: float) -> int:
    res = _pb.require_finite_float(value, name, min_value=min_value)
    scaled = res * GIB_BYTES
    if not math.isfinite(scaled):
        raise ValueError(f"{name} overflows when converted to bytes (got {res!r})")
    return int(round(scaled))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MO-04 trace-driven MoE expert placement planner")
    for flag, kw in (
        ("--trace", {"required": True}), ("--vram-gib", {"type": float, "required": True}),
        ("--shared-gib", {"type": float, "required": True}), ("--ram-gib", {"type": float, "default": None}),
        ("--gpu-bw-gbps", {"type": float, "default": DEFAULT_GPU_BW_GBPS}), ("--cpu-bw-gbps", {"type": float, "default": DEFAULT_CPU_BW_GBPS}),
        ("--distinct-experts-per-block", {"default": None, "help": "JSON object mapping layer index to distinct experts activated per verify block (arxiv:2612.47734)"}),
        ("--no-prioritize-distinct-experts", {"action": "store_true", "help": "keep pure hits-per-byte density ordering even when distinct-expert data is supplied"}),
        ("--json", {"action": "store_true"}),
    ):
        ap.add_argument(flag, **kw)
    return ap


def _dispatch(args: argparse.Namespace) -> Any:
    with open(args.trace, "r", encoding="utf-8") as fh:
        trace = _pb.loads_strict_json(fh.read(), error_cls=ValueError)
    distinct_map = None
    if args.distinct_experts_per_block is not None:
        distinct_map = _pb.loads_strict_json(
            _pb.require_str(args.distinct_experts_per_block, "--distinct-experts-per-block"),
            error_cls=ValueError,
        )
    plan = plan_from_trace(
        trace, vram_budget_bytes=_gib_to_bytes(args.vram_gib, "--vram-gib", min_value=1e-9),
        shared_non_moe_bytes=_gib_to_bytes(args.shared_gib, "--shared-gib", min_value=0.0),
        ram_budget_bytes=None if args.ram_gib is None else _gib_to_bytes(args.ram_gib, "--ram-gib", min_value=1e-9),
        gpu_bw_gbps=_pb.require_finite_float(args.gpu_bw_gbps, "--gpu-bw-gbps"),
        cpu_bw_gbps=_pb.require_finite_float(args.cpu_bw_gbps, "--cpu-bw-gbps"),
        distinct_experts_per_block=distinct_map, prioritize_distinct_experts=not args.no_prioritize_distinct_experts,
    )
    doc = plan_to_dict(plan)
    if args.json:
        return doc
    return "\n".join([
        f"schema: {doc['schema']}",
        f"VRAM {plan.vram_budget_bytes} B (shared {plan.shared_non_moe_bytes} B, expert budget {plan.gpu_expert_budget_bytes} B)",
        f"GPU layers ({len(plan.gpu_layers)}): {list(plan.gpu_layers) if plan.gpu_layers else 'none'}",
        f"CPU layers ({len(plan.cpu_layers)}): {list(plan.cpu_layers) if plan.cpu_layers else 'none'}",
        f"GPU hit-rate {plan.gpu_hit_rate:.4f}  moe-cache {plan.moe_cache_mib} MiB  cpu-share {plan.moe_cache_cpu_share:.4f}",
        f"predicted speedup vs uniform -cmoe offload: {plan.predicted_speedup:.3f}x",
        f"flags: {' '.join(build_cli_argv(plan))}",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(OSError, json.JSONDecodeError, ValueError, OverflowError), argv=argv)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
