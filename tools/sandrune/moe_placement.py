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


def _require_field(entry: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in entry:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return entry[key]


def _gini(values: Sequence[int]) -> float:
    n, total = len(values), sum(values)
    if n == 0 or total == 0:
        return 0.0
    return sum((2 * i - n - 1) * v for i, v in enumerate(sorted(values), start=1)) / (n * total)


@dataclass(frozen=True)
class LayerStats:
    layer: int
    hits: int
    expert_bytes: int
    gini: float
    top_expert_share: float
    density: float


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
) -> PlacementPlan:
    stats = _validate_trace(trace)
    vram = _pb.require_int(vram_budget_bytes, "vram_budget_bytes", min_value=1)
    shared = _pb.require_int(shared_non_moe_bytes, "shared_non_moe_bytes", min_value=0)
    if shared >= vram:
        raise ValueError(f"shared_non_moe_bytes ({shared}) must be < vram_budget_bytes ({vram})")
    ram = None if ram_budget_bytes is None else _pb.require_int(ram_budget_bytes, "ram_budget_bytes", min_value=1)
    gpu_bw = _pb.require_finite_float(gpu_bw_gbps, "gpu_bw_gbps", positive=True)
    cpu_bw = _pb.require_finite_float(cpu_bw_gbps, "cpu_bw_gbps", positive=True)

    gpu_budget = vram - shared
    gpu_layers, cpu_layers, gpu_b = [], [], 0
    for entry in sorted(stats, key=lambda s: (-s.density, s.layer)):
        if gpu_b + entry.expert_bytes <= gpu_budget:
            gpu_layers.append(entry.layer)
            gpu_b += entry.expert_bytes
        else:
            cpu_layers.append(entry.layer)
    gpu_layers.sort()
    cpu_layers.sort()
    gpu_set = set(gpu_layers)
    cpu_exp_b = sum(s.expert_bytes for s in stats if s.layer not in gpu_set)
    if ram is not None and cpu_exp_b > ram:
        raise ValueError(f"infeasible placement: offloaded expert bytes ({cpu_exp_b}) exceed ram_budget_bytes ({ram})")
    tot_h = sum(s.hits for s in stats)
    gpu_h = sum(s.hits for s in stats if s.layer in gpu_set)
    moe_mib = ((vram - shared - gpu_b) // MIB_BYTES) if cpu_layers else 0
    moe_b = moe_mib * MIB_BYTES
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
    )


def offload_overrides(cpu_layers: Sequence[int]) -> list[str]:
    return [f"blk.{l}.ffn_.*_exps.=CPU" for l in sorted(cpu_layers)]


def build_cli_argv(plan: PlacementPlan) -> list[str]:
    argv = [tok for ov in offload_overrides(plan.cpu_layers) for tok in ("-ot", ov)]
    return [*argv, "--moe-cache-mib", str(plan.moe_cache_mib), "--moe-cache-cpu-share", repr(round(plan.moe_cache_cpu_share, 6))]


def plan_to_dict(plan: PlacementPlan) -> dict[str, Any]:
    pmap = {l: GPU_PLACEMENT for l in plan.gpu_layers} | {l: CPU_PLACEMENT for l in plan.cpu_layers}
    return {
        "schema": plan.schema,
        "budgets": {"vram_budget_bytes": plan.vram_budget_bytes, "shared_non_moe_bytes": plan.shared_non_moe_bytes, "gpu_expert_budget_bytes": plan.gpu_expert_budget_bytes, "ram_budget_bytes": plan.ram_budget_bytes, "gpu_bw_gbps": plan.gpu_bw_gbps, "cpu_bw_gbps": plan.cpu_bw_gbps},
        "layers": [{"layer": s.layer, "hits": s.hits, "expert_bytes": s.expert_bytes, "gini": round(s.gini, 6), "top_expert_share": round(s.top_expert_share, 6), "density": round(s.density, 9), "placement": pmap[s.layer]} for s in plan.layer_stats],
        "placement": {"gpu_layers": list(plan.gpu_layers), "cpu_layers": list(plan.cpu_layers), "total_hits": plan.total_hits, "total_expert_bytes": plan.total_expert_bytes, "gpu_hits": plan.gpu_hits, "cpu_hits": plan.cpu_hits, "gpu_expert_bytes": plan.gpu_expert_bytes, "cpu_expert_bytes": plan.cpu_expert_bytes, "gpu_hit_rate": round(plan.gpu_hit_rate, 6), "moe_cache_bytes": plan.moe_cache_bytes, "moe_cache_mib": plan.moe_cache_mib, "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6)},
        "estimate": {"uniform_offload_time_ms": round(plan.uniform_offload_time_ms, 6), "placed_time_ms": round(plan.placed_time_ms, 6), "predicted_speedup_vs_uniform_cmoe": round(plan.predicted_speedup, 6)},
        "cli_flags": {"offload_overrides": offload_overrides(plan.cpu_layers), "moe_cache_mib": plan.moe_cache_mib, "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6), "argv": build_cli_argv(plan)},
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
        ("--json", {"action": "store_true"}),
    ):
        ap.add_argument(flag, **kw)
    return ap


def _dispatch(args: argparse.Namespace) -> Any:
    with open(args.trace, "r", encoding="utf-8") as fh:
        trace = json.load(fh)
    plan = plan_from_trace(
        trace, vram_budget_bytes=_gib_to_bytes(args.vram_gib, "--vram-gib", min_value=1e-9),
        shared_non_moe_bytes=_gib_to_bytes(args.shared_gib, "--shared-gib", min_value=0.0),
        ram_budget_bytes=None if args.ram_gib is None else _gib_to_bytes(args.ram_gib, "--ram-gib", min_value=1e-9),
        gpu_bw_gbps=_pb.require_finite_float(args.gpu_bw_gbps, "--gpu-bw-gbps"),
        cpu_bw_gbps=_pb.require_finite_float(args.cpu_bw_gbps, "--cpu-bw-gbps"),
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
