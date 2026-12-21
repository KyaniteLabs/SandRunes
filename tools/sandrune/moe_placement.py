#!/usr/bin/env python3
"""
Trace-driven MoE expert placement planner (MO-04).

Consumes a per-layer expert-routing trace (expert hit counts + expert weight
bytes per layer), then plans which MoE layers stay GPU-resident and which are
offloaded to CPU memory via llama.cpp `-ot` tensor overrides. Remaining VRAM
headroom is allocated to `--moe-cache-mib`, and `--moe-cache-cpu-share` is
derived from the fraction of expert traffic that lands on offloaded layers.

Placement policy:
  1. Rank layers by value density (hits / expert bytes), descending, with a
     deterministic ascending layer-index tie-break.
  2. Greedily keep the highest-density layers GPU-resident while
     `shared_non_moe_bytes + gpu_expert_bytes <= vram_budget_bytes`.
  3. Offload every remaining cold layer via `-ot blk.<L>.ffn_.*_exps.=CPU`.
  4. Give the leftover VRAM headroom to `--moe-cache-mib` so the MoE cache can
     absorb the offloaded layers' hot tensors, enforcing
     `shared_non_moe_bytes + gpu_expert_bytes + moe_cache_bytes <= vram_budget_bytes`.
  5. Predict decode speedup vs a uniform `-cmoe` offload where every layer is
     CPU-resident and all expert traffic flows at `cpu_bw_gbps`.

All routines use pure Python standard library primitives with strict finite
and integer validation (zero third-party runtime dependencies, zero bare
assert). Every malformed input fails closed with ValueError.

Usage:
  python3 -m tools.sandrune.moe_placement --trace <path> --vram-gib <float> \
      --shared-gib <float> [--ram-gib <float>] [--gpu-bw-gbps <float>] \
      [--cpu-bw-gbps <float>] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "sandrune.moe_placement_mo04.v1"
MIB_BYTES = 1024 * 1024
GIB_BYTES = 1024 * 1024 * 1024
DEFAULT_GPU_BW_GBPS = 200.0
DEFAULT_CPU_BW_GBPS = 40.0
GPU_PLACEMENT = "gpu"
CPU_PLACEMENT = "cpu"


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
    """Validate that value is a finite real number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__}: {value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return result


def _require_field(entry: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in entry:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return entry[key]


def _gini(values: Sequence[int]) -> float:
    """Gini concentration of a non-negative sample: 0.0 uniform, -> 1.0 skewed."""
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    ordered = sorted(values)
    weighted = sum((2 * i - n - 1) * v for i, v in enumerate(ordered, start=1))
    return weighted / (n * total)


@dataclass(frozen=True)
class LayerStats:
    """Per-layer trace statistics and computed value density."""

    layer: int
    hits: int
    expert_bytes: int
    gini: float
    top_expert_share: float
    density: float


@dataclass(frozen=True)
class PlacementPlan:
    """Deterministic GPU/CPU expert placement plan with cache and speedup estimate."""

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
    """Validate a routing trace and compute per-layer statistics, layer ascending."""
    if not isinstance(trace, Mapping):
        raise ValueError(f"trace must be a JSON object (got {type(trace).__name__})")
    layers = _require_field(trace, "layers", "trace")
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise ValueError(f"trace.layers must be a list (got {type(layers).__name__})")
    if len(layers) == 0:
        raise ValueError("trace.layers must contain at least one layer entry")

    seen: set[int] = set()
    stats: list[LayerStats] = []
    for idx, entry in enumerate(layers):
        ctx = f"trace.layers[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{ctx} must be a JSON object (got {type(entry).__name__})")
        layer = _require_int(
            _require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0
        )
        if layer in seen:
            raise ValueError(f"duplicate layer index {layer} in trace.layers")
        seen.add(layer)
        hits_ctx = f"{ctx}.expert_hits"
        hits_map = _require_field(entry, "expert_hits", ctx)
        if not isinstance(hits_map, Mapping):
            raise ValueError(f"{hits_ctx} must be a JSON object (got {type(hits_map).__name__})")
        if len(hits_map) == 0:
            raise ValueError(f"{hits_ctx} must contain at least one expert entry")
        hits_values: list[int] = []
        for expert_key, raw_hits in hits_map.items():
            if type(expert_key) is not str or not expert_key.strip():
                raise ValueError(f"{hits_ctx} keys must be non-empty strings (got {expert_key!r})")
            if any(ord(c) < 0x20 or ord(c) == 0x7F for c in expert_key):
                raise ValueError(f"{hits_ctx} key must not contain control characters (got {expert_key!r})")
            hits_values.append(
                _require_int(raw_hits, f"{hits_ctx}[{expert_key!r}]", min_value=0)
            )
        total_hits = sum(hits_values)
        expert_bytes = _require_int(
            _require_field(entry, "expert_bytes", ctx), f"{ctx}.expert_bytes", min_value=1
        )
        try:
            gini = _gini(hits_values)
            top_expert_share = (max(hits_values) / total_hits) if total_hits > 0 else 0.0
            density = total_hits / expert_bytes
        except OverflowError as exc:
            raise ValueError(f"{ctx}: numeric overflow computing layer statistics") from exc
        if not (math.isfinite(gini) and math.isfinite(top_expert_share) and math.isfinite(density)):
            raise ValueError(f"{ctx}: non-finite layer statistics")
        stats.append(
            LayerStats(
                layer=layer,
                hits=total_hits,
                expert_bytes=expert_bytes,
                gini=gini,
                top_expert_share=top_expert_share,
                density=density,
            )
        )
    stats.sort(key=lambda s: s.layer)
    return stats


def _validate_budgets(
    *,
    vram_budget_bytes: int,
    shared_non_moe_bytes: int,
    ram_budget_bytes: int | None,
    gpu_bw_gbps: float,
    cpu_bw_gbps: float,
) -> tuple[int, int, int | None, float, float]:
    """Validate budgets and bandwidths; fail closed on non-positive or degenerate values."""
    vram = _require_int(vram_budget_bytes, "vram_budget_bytes", min_value=1)
    shared = _require_int(shared_non_moe_bytes, "shared_non_moe_bytes", min_value=0)
    if shared >= vram:
        raise ValueError(
            f"shared_non_moe_bytes ({shared}) must be < vram_budget_bytes ({vram})"
        )
    ram: int | None = None
    if ram_budget_bytes is not None:
        ram = _require_int(ram_budget_bytes, "ram_budget_bytes", min_value=1)
    gpu_bw = _require_finite_float(gpu_bw_gbps, "gpu_bw_gbps")
    if gpu_bw <= 0.0:
        raise ValueError(f"gpu_bw_gbps must be > 0 (got {gpu_bw!r})")
    cpu_bw = _require_finite_float(cpu_bw_gbps, "cpu_bw_gbps")
    if cpu_bw <= 0.0:
        raise ValueError(f"cpu_bw_gbps must be > 0 (got {cpu_bw!r})")
    return vram, shared, ram, gpu_bw, cpu_bw


def plan_from_trace(
    trace: object,
    *,
    vram_budget_bytes: int,
    shared_non_moe_bytes: int,
    ram_budget_bytes: int | None = None,
    gpu_bw_gbps: float = DEFAULT_GPU_BW_GBPS,
    cpu_bw_gbps: float = DEFAULT_CPU_BW_GBPS,
) -> PlacementPlan:
    """Plan expert placement from a routing trace. Fails closed on any invalid input."""
    stats = _validate_trace(trace)
    vram, shared, ram, gpu_bw, cpu_bw = _validate_budgets(
        vram_budget_bytes=vram_budget_bytes,
        shared_non_moe_bytes=shared_non_moe_bytes,
        ram_budget_bytes=ram_budget_bytes,
        gpu_bw_gbps=gpu_bw_gbps,
        cpu_bw_gbps=cpu_bw_gbps,
    )

    gpu_expert_budget = vram - shared
    by_density = sorted(stats, key=lambda s: (-s.density, s.layer))
    gpu_layers: list[int] = []
    cpu_layers: list[int] = []
    gpu_bytes = 0
    for entry in by_density:
        if gpu_bytes + entry.expert_bytes <= gpu_expert_budget:
            gpu_layers.append(entry.layer)
            gpu_bytes += entry.expert_bytes
        else:
            cpu_layers.append(entry.layer)
    gpu_layers.sort()
    cpu_layers.sort()

    gpu_set = set(gpu_layers)
    cpu_set = set(cpu_layers)
    gpu_expert_bytes = sum(s.expert_bytes for s in stats if s.layer in gpu_set)
    cpu_expert_bytes = sum(s.expert_bytes for s in stats if s.layer in cpu_set)
    if ram is not None and cpu_expert_bytes > ram:
        raise ValueError(
            f"infeasible placement: offloaded expert bytes ({cpu_expert_bytes}) "
            f"exceed ram_budget_bytes ({ram})"
        )

    total_hits = sum(s.hits for s in stats)
    gpu_hits = sum(s.hits for s in stats if s.layer in gpu_set)
    cpu_hits = total_hits - gpu_hits
    total_expert_bytes = sum(s.expert_bytes for s in stats)

    headroom = vram - shared - gpu_expert_bytes
    if headroom < 0:
        raise RuntimeError("internal invariant violation: negative VRAM headroom")
    moe_cache_mib = (headroom // MIB_BYTES) if cpu_layers else 0
    moe_cache_bytes = moe_cache_mib * MIB_BYTES
    if shared + gpu_expert_bytes + moe_cache_bytes > vram:
        raise RuntimeError("internal invariant violation: MoE cache exceeds VRAM budget")

    try:
        gpu_hit_rate = (gpu_hits / total_hits) if total_hits > 0 else 0.0
        cpu_share = (cpu_hits / total_hits) if total_hits > 0 else 1.0
    except OverflowError as exc:
        raise ValueError("numeric overflow computing hit-rate shares") from exc
    if not (math.isfinite(gpu_hit_rate) and math.isfinite(cpu_share)):
        raise ValueError("non-finite hit-rate shares")

    # Roofline byte-seconds model of decode expert traffic. Each expert hit is
    # charged the layer's expert weight bytes at its resident bandwidth.
    gpu_bw_bps = gpu_bw * 1e9
    cpu_bw_bps = cpu_bw * 1e9
    if not (math.isfinite(gpu_bw_bps) and math.isfinite(cpu_bw_bps)) or gpu_bw_bps <= 0.0 or cpu_bw_bps <= 0.0:
        raise ValueError("bandwidth overflow or non-positive value when converting GB/s to B/s")
    uniform_time_s = 0.0
    placed_time_s = 0.0
    for entry in stats:
        try:
            weight = float(entry.expert_bytes) * float(entry.hits)
        except OverflowError as exc:
            raise ValueError(
                f"numeric overflow computing roofline weight for layer {entry.layer}"
            ) from exc
        if not math.isfinite(weight):
            raise ValueError(
                f"non-finite roofline weight for layer {entry.layer} (values too large)"
            )
        uniform_time_s += weight / cpu_bw_bps
        if entry.layer in gpu_set:
            placed_time_s += weight / gpu_bw_bps
        else:
            placed_time_s += weight / cpu_bw_bps
    uniform_offload_time_ms = uniform_time_s * 1000.0
    placed_time_ms = placed_time_s * 1000.0
    predicted_speedup = (uniform_time_s / placed_time_s) if placed_time_s > 0.0 else 1.0
    if not (
        math.isfinite(uniform_offload_time_ms)
        and math.isfinite(placed_time_ms)
        and math.isfinite(predicted_speedup)
    ):
        raise ValueError("non-finite time or speedup estimate (values too large)")

    return PlacementPlan(
        schema=SCHEMA,
        layer_stats=tuple(stats),
        gpu_layers=tuple(gpu_layers),
        cpu_layers=tuple(cpu_layers),
        vram_budget_bytes=vram,
        shared_non_moe_bytes=shared,
        gpu_expert_budget_bytes=gpu_expert_budget,
        ram_budget_bytes=ram,
        gpu_bw_gbps=gpu_bw,
        cpu_bw_gbps=cpu_bw,
        total_hits=total_hits,
        total_expert_bytes=total_expert_bytes,
        gpu_hits=gpu_hits,
        cpu_hits=cpu_hits,
        gpu_expert_bytes=gpu_expert_bytes,
        cpu_expert_bytes=cpu_expert_bytes,
        moe_cache_bytes=moe_cache_bytes,
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=cpu_share,
        gpu_hit_rate=gpu_hit_rate,
        uniform_offload_time_ms=uniform_offload_time_ms,
        placed_time_ms=placed_time_ms,
        predicted_speedup=predicted_speedup,
    )


def offload_overrides(cpu_layers: Sequence[int]) -> list[str]:
    """llama.cpp `-ot` tensor overrides pinning each offloaded layer's experts to CPU."""
    return [f"blk.{layer}.ffn_.*_exps.=CPU" for layer in sorted(cpu_layers)]


def build_cli_argv(plan: PlacementPlan) -> list[str]:
    """Ready-to-pass CLI flags: `-ot ... --moe-cache-mib N --moe-cache-cpu-share X`."""
    argv: list[str] = []
    for override in offload_overrides(plan.cpu_layers):
        argv.extend(["-ot", override])
    argv.extend(["--moe-cache-mib", str(plan.moe_cache_mib)])
    argv.extend(["--moe-cache-cpu-share", repr(round(plan.moe_cache_cpu_share, 6))])
    return argv


def plan_to_dict(plan: PlacementPlan) -> dict[str, Any]:
    """Deterministic JSON-serializable plan document."""
    placement_by_layer = {layer: GPU_PLACEMENT for layer in plan.gpu_layers}
    placement_by_layer.update({layer: CPU_PLACEMENT for layer in plan.cpu_layers})
    return {
        "schema": plan.schema,
        "budgets": {
            "vram_budget_bytes": plan.vram_budget_bytes,
            "shared_non_moe_bytes": plan.shared_non_moe_bytes,
            "gpu_expert_budget_bytes": plan.gpu_expert_budget_bytes,
            "ram_budget_bytes": plan.ram_budget_bytes,
            "gpu_bw_gbps": plan.gpu_bw_gbps,
            "cpu_bw_gbps": plan.cpu_bw_gbps,
        },
        "layers": [
            {
                "layer": s.layer,
                "hits": s.hits,
                "expert_bytes": s.expert_bytes,
                "gini": round(s.gini, 6),
                "top_expert_share": round(s.top_expert_share, 6),
                "density": round(s.density, 9),
                "placement": placement_by_layer[s.layer],
            }
            for s in plan.layer_stats
        ],
        "placement": {
            "gpu_layers": list(plan.gpu_layers),
            "cpu_layers": list(plan.cpu_layers),
            "total_hits": plan.total_hits,
            "total_expert_bytes": plan.total_expert_bytes,
            "gpu_hits": plan.gpu_hits,
            "cpu_hits": plan.cpu_hits,
            "gpu_expert_bytes": plan.gpu_expert_bytes,
            "cpu_expert_bytes": plan.cpu_expert_bytes,
            "gpu_hit_rate": round(plan.gpu_hit_rate, 6),
            "moe_cache_bytes": plan.moe_cache_bytes,
            "moe_cache_mib": plan.moe_cache_mib,
            "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6),
        },
        "estimate": {
            "uniform_offload_time_ms": round(plan.uniform_offload_time_ms, 6),
            "placed_time_ms": round(plan.placed_time_ms, 6),
            "predicted_speedup_vs_uniform_cmoe": round(plan.predicted_speedup, 6),
        },
        "cli_flags": {
            "offload_overrides": offload_overrides(plan.cpu_layers),
            "moe_cache_mib": plan.moe_cache_mib,
            "moe_cache_cpu_share": round(plan.moe_cache_cpu_share, 6),
            "argv": build_cli_argv(plan),
        },
    }


def _gib_to_bytes(value: object, name: str, *, min_value: float) -> int:
    result = _require_finite_float(value, name)
    if result < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {result!r})")
    scaled = result * GIB_BYTES
    if not math.isfinite(scaled):
        raise ValueError(f"{name} overflows when converted to bytes (got {result!r})")
    try:
        return int(round(scaled))
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} overflows when converted to bytes (got {result!r})") from exc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="MO-04 trace-driven MoE expert placement planner"
    )
    ap.add_argument("--trace", required=True, help="Path to routing trace JSON")
    ap.add_argument("--vram-gib", type=float, required=True, help="VRAM budget in GiB (> 0)")
    ap.add_argument(
        "--shared-gib", type=float, required=True,
        help="Non-MoE VRAM (weights, KV, runtime) in GiB (>= 0, < --vram-gib)",
    )
    ap.add_argument(
        "--ram-gib", type=float, default=None,
        help="Optional host RAM budget for offloaded experts in GiB (> 0)",
    )
    ap.add_argument(
        "--gpu-bw-gbps", type=float, default=DEFAULT_GPU_BW_GBPS,
        help="GPU expert bandwidth in GB/s (> 0)",
    )
    ap.add_argument(
        "--cpu-bw-gbps", type=float, default=DEFAULT_CPU_BW_GBPS,
        help="CPU/offload bandwidth in GB/s (> 0)",
    )
    ap.add_argument("--json", action="store_true", help="Emit the JSON plan document")
    args = ap.parse_args(argv)

    try:
        with open(args.trace, "r", encoding="utf-8") as fh:
            trace = json.load(fh)
        plan = plan_from_trace(
            trace,
            vram_budget_bytes=_gib_to_bytes(args.vram_gib, "--vram-gib", min_value=1e-9),
            shared_non_moe_bytes=_gib_to_bytes(args.shared_gib, "--shared-gib", min_value=0.0),
            ram_budget_bytes=(
                None
                if args.ram_gib is None
                else _gib_to_bytes(args.ram_gib, "--ram-gib", min_value=1e-9)
            ),
            gpu_bw_gbps=_require_finite_float(args.gpu_bw_gbps, "--gpu-bw-gbps"),
            cpu_bw_gbps=_require_finite_float(args.cpu_bw_gbps, "--cpu-bw-gbps"),
        )
    except (OSError, json.JSONDecodeError, ValueError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        try:
            out = json.dumps(plan_to_dict(plan), indent=2, sort_keys=True, allow_nan=False)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(out)
        return 0

    doc = plan_to_dict(plan)
    print(f"schema: {doc['schema']}")
    print(
        f"VRAM {plan.vram_budget_bytes} B (shared {plan.shared_non_moe_bytes} B, "
        f"expert budget {plan.gpu_expert_budget_bytes} B)"
    )
    print(
        f"GPU layers ({len(plan.gpu_layers)}): "
        f"{list(plan.gpu_layers) if plan.gpu_layers else 'none'}"
    )
    print(
        f"CPU layers ({len(plan.cpu_layers)}): "
        f"{list(plan.cpu_layers) if plan.cpu_layers else 'none'}"
    )
    print(
        f"GPU hit-rate {plan.gpu_hit_rate:.4f}  moe-cache {plan.moe_cache_mib} MiB  "
        f"cpu-share {plan.moe_cache_cpu_share:.4f}"
    )
    print(f"predicted speedup vs uniform -cmoe offload: {plan.predicted_speedup:.3f}x")
    print(f"flags: {' '.join(build_cli_argv(plan))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
