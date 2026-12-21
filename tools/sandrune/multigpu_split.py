#!/usr/bin/env python3
"""
SandRunes Local Multi-GPU Split Planner (KE-14).

Plans a single-host multi-GPU `llama.cpp` layer/row split from a device
inventory and a model layout:

  - picks `--main-gpu` (highest memory bandwidth, tie-broken by usable VRAM
    then lowest index) that must fit the non-layer weights,
  - short-circuits to `--split-mode none` when one GPU fits all layers +
    KV + non-layer bytes (zero cross-GPU transport),
  - otherwise assigns contiguous layer ranges proportional to usable VRAM
    (`--split-mode layer`, `--tensor-split` normalized to 1.0), or
    `--split-mode row` only when explicitly preferred and every used GPU
    has >= 32 GB/s PCIe,
  - estimates cross-GPU transport time per token and net decode t/s versus
    a naive equal split, and emits the exact CLI flags plus a strict JSON
    receipt (`allow_nan=False`).

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Sequence

SCHEMA = "sandrune.multigpu_split_ke14.v1"
_ROW_SPLIT_MIN_PCIE_GBPS = 32.0
_INT64_MAX = (1 << 63) - 1
_INT64_MIN = -(1 << 63)


@dataclass
class GpuDevice:
    index: int
    name: str
    vram_free_bytes: int
    mem_bw_gbps: float
    pcie_bw_gbps: float
    is_uma: bool = False


@dataclass
class ModelLayout:
    n_layers: int
    layer_bytes: int
    non_layer_bytes: int
    kv_bytes_per_layer: int
    hidden_bytes_per_token: int


def _check_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an int, got {val!r}")
    if val < 0:
        raise ValueError(f"{label} must be >= 0, got {val}")
    if val > _INT64_MAX:
        raise OverflowError(f"{label} is too large: {val}")
    return val


def _check_float(val: Any, label: str, *, strictly_positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    fv = float(val)
    if math.isnan(fv):
        raise ValueError(f"{label} must not be NaN")
    if math.isinf(fv):
        raise ValueError(f"{label} must not be infinite")
    if strictly_positive:
        if fv <= 0.0:
            raise ValueError(f"{label} must be > 0.0, got {fv}")
    elif fv < 0.0:
        raise ValueError(f"{label} must be >= 0.0, got {fv}")
    return fv


def _check_name(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError(f"name must be a str, got {name!r}")
    if not name.strip():
        raise ValueError("name must not be empty or whitespace-only")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError("name must not contain control characters")
    return name


def validate_devices(devices: Any) -> list[GpuDevice]:
    if not isinstance(devices, (list, tuple)):
        raise ValueError("devices must be a list of GpuDevice")
    if not devices:
        raise ValueError("devices must not be empty")
    seen: set[int] = set()
    out: list[GpuDevice] = []
    for d in devices:
        if not isinstance(d, GpuDevice):
            raise ValueError("devices must contain GpuDevice instances")
        idx = _check_int(d.index, "index")
        if idx in seen:
            raise ValueError(f"duplicate GPU index: {idx}")
        seen.add(idx)
        _check_name(d.name)
        _check_int(d.vram_free_bytes, "vram_free_bytes")
        _check_float(d.mem_bw_gbps, "mem_bw_gbps", strictly_positive=True)
        _check_float(d.pcie_bw_gbps, "pcie_bw_gbps", strictly_positive=True)
        if not isinstance(d.is_uma, bool):
            raise ValueError("is_uma must be a bool")
        out.append(d)
    return out


def validate_model(model: Any) -> ModelLayout:
    if not isinstance(model, ModelLayout):
        raise ValueError("model must be a ModelLayout")
    for field in ("n_layers", "layer_bytes", "non_layer_bytes", "kv_bytes_per_layer", "hidden_bytes_per_token"):
        _check_int(getattr(model, field), field)
    if model.n_layers <= 0:
        raise ValueError("n_layers must be > 0")
    total_bytes = model.n_layers * (model.layer_bytes + model.kv_bytes_per_layer) + model.non_layer_bytes
    if total_bytes <= 0:
        raise ValueError("model total bytes must be > 0")
    return model


def usable_vram(d: GpuDevice, reserve_frac: float) -> int:
    frac = _check_float(reserve_frac, "reserve_frac")
    if not (0.0 <= frac < 1.0):
        raise ValueError("reserve_frac must be in [0.0, 1.0)")
    if frac == 0.0:
        return d.vram_free_bytes
    # Exact decimal floor avoids float64 rounding 2**63 - 1 up to 2**63
    # and handles arbitrarily small reserve_frac (including 5e-324).
    d_frac = decimal.Decimal(str(frac))
    exp = d_frac.as_tuple().exponent
    prec = max(60, (-exp if isinstance(exp, int) and exp < 0 else 0) + 30)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        keep = decimal.Decimal(1) - d_frac
        val = int((decimal.Decimal(d.vram_free_bytes) * keep).to_integral_value(rounding=decimal.ROUND_FLOOR))
    return max(0, min(val, d.vram_free_bytes))


def pick_main_gpu(devices: list[GpuDevice], model: ModelLayout, reserve_frac: float) -> GpuDevice:
    candidates = [d for d in devices if usable_vram(d, reserve_frac) >= model.non_layer_bytes]
    if not candidates:
        raise ValueError(
            f"INFEASIBLE_VRAM: no GPU can hold non_layer_bytes={model.non_layer_bytes}"
        )
    candidates.sort(key=lambda d: (-d.mem_bw_gbps, -usable_vram(d, reserve_frac), d.index))
    return candidates[0]


def _assign_layers(
    used: list[GpuDevice],
    model: ModelLayout,
    reserve_frac: float,
    main_position: int,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Contiguous VRAM-bounded layer assignment. Returns ranges + weights."""
    per_layer = model.layer_bytes + model.kv_bytes_per_layer
    caps = [usable_vram(d, reserve_frac) for d in used]
    total_cap = sum(caps)
    total_bytes = model.n_layers * per_layer + model.non_layer_bytes
    if total_bytes > total_cap:
        raise ValueError(
            f"INFEASIBLE_VRAM: total need {total_bytes} exceeds usable VRAM {total_cap}"
        )

    avail = [
        cap - (model.non_layer_bytes if pos == main_position else 0)
        for pos, cap in enumerate(caps)
    ]
    if any(a < 0 for a in avail):
        raise ValueError(
            f"INFEASIBLE_VRAM: main GPU {used[main_position].index} cannot hold "
            f"non_layer_bytes={model.non_layer_bytes}"
        )

    if per_layer == 0:
        counts = [0] * len(used)
        counts[main_position] = model.n_layers
    else:
        max_layers = [a // per_layer for a in avail]
        total_max_layers = sum(max_layers)
        if total_max_layers < model.n_layers:
            raise ValueError(
                f"INFEASIBLE_VRAM: indivisible layers need {model.n_layers} slots "
                f"but usable capacity fits {total_max_layers}"
            )

        total_avail = sum(avail)
        counts = []
        frac_rems: list[int] = []
        for pos, a in enumerate(avail):
            if total_avail > 0:
                q, r = divmod(model.n_layers * a, total_avail)
            else:
                q, r = 0, 0
            c = min(q, max_layers[pos])
            counts.append(c)
            frac_rems.append(r if c < max_layers[pos] else -1)

        remaining = model.n_layers - sum(counts)
        if remaining > 0:
            order_rem = sorted(
                (pos for pos in range(len(used)) if max_layers[pos] > counts[pos]),
                key=lambda pos: (
                    -frac_rems[pos],
                    -used[pos].mem_bw_gbps,
                    -(max_layers[pos] - counts[pos]),
                    used[pos].index,
                ),
            )
            for pos in order_rem:
                if remaining <= 0:
                    break
                counts[pos] += 1
                remaining -= 1

        if remaining > 0:
            order_fill = sorted(
                (pos for pos in range(len(used)) if max_layers[pos] > counts[pos]),
                key=lambda pos: (
                    -used[pos].mem_bw_gbps,
                    -(max_layers[pos] - counts[pos]),
                    used[pos].index,
                ),
            )
            for pos in order_fill:
                if remaining <= 0:
                    break
                take = min(remaining, max_layers[pos] - counts[pos])
                counts[pos] += take
                remaining -= take

    ranges: list[tuple[int, int]] = []
    assigned = 0
    for c in counts:
        ranges.append((assigned, assigned + c))
        assigned += c

    # Normalize weights to match assigned layer shares.
    weights = [c / model.n_layers for c in counts]
    wsum = sum(weights)
    if wsum <= 0.0:
        weights = [1.0 / len(weights)] * len(weights)
    else:
        weights = [w / wsum for w in weights]
    drift = 1.0 - sum(weights)
    if weights and abs(drift) > 0.0:
        target = max(range(len(weights)), key=lambda i: weights[i])
        weights[target] += drift
    return ranges, weights


def _bytes_to_ms(
    n_bytes: int,
    bw_gbps: float,
    label: str,
    *,
    hops: int = 1,
    divisor: int = 1,
) -> float:
    if n_bytes == 0 or hops == 0:
        return 0.0
    # bw_gbps is 10^9 bits/s = 1.25e8 bytes/s = 1.25e5 bytes/ms.
    # Decimal scaling avoids intermediate overflow/underflow on extreme bw_gbps.
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        num = decimal.Decimal(n_bytes) * decimal.Decimal(hops) * decimal.Decimal(8)
        den = decimal.Decimal(str(bw_gbps)) * decimal.Decimal(1_000_000) * decimal.Decimal(divisor)
        ms = num / den
    val = float(ms)
    if not math.isfinite(val):
        raise ValueError(f"estimate overflow: {label} is not finite")
    return val


def _ms_to_tps(ms: float, label: str) -> float:
    if not math.isfinite(ms) or ms <= 0.0:
        raise ValueError(f"estimate error: {label} requires positive finite latency, got {ms}")
    tps = 1000.0 / ms
    if not math.isfinite(tps):
        raise ValueError(f"estimate overflow: {label} is not finite")
    return tps


def _used_bytes_per_gpu(
    ranges: Sequence[tuple[int, int]],
    model: ModelLayout,
    non_layer_on_main: int,
    main_position: int,
) -> list[int]:
    per_gpu: list[int] = []
    for pos, (start, end) in enumerate(ranges):
        n_layers = end - start
        b = n_layers * (model.layer_bytes + model.kv_bytes_per_layer)
        if pos == main_position:
            b += non_layer_on_main
        per_gpu.append(b)
    return per_gpu


def plan_multigpu_split(
    devices: Sequence[GpuDevice],
    model: ModelLayout,
    *,
    reserve_frac: float = 0.10,
    prefer_row_split: bool = False,
) -> dict[str, Any]:
    devices = validate_devices(list(devices))
    model = validate_model(model)
    frac = _check_float(reserve_frac, "reserve_frac")
    if not (0.0 <= frac < 1.0):
        raise ValueError("reserve_frac must be in [0.0, 1.0)")
    if not isinstance(prefer_row_split, bool):
        raise ValueError("prefer_row_split must be a bool")

    order = sorted(devices, key=lambda d: d.index)

    main = pick_main_gpu(devices, model, frac)
    main_cap = usable_vram(main, frac)

    per_layer = model.layer_bytes + model.kv_bytes_per_layer
    model_total = model.n_layers * per_layer + model.non_layer_bytes
    single_fit = main_cap >= model_total

    if single_fit:
        split_mode = "none"
        used = [main]
        ranges: list[tuple[int, int]] = [(0, model.n_layers)]
        weights = [1.0]
        main_position = 0
        active_layer_positions = [0]
        stage_hops = 0
        per_gpu_bytes = [model_total]
    else:
        # Always retain main in `used` (it may hold non_layer_bytes with 0 layers).
        others_capable = [
            d
            for d in order
            if d.index != main.index and usable_vram(d, frac) >= per_layer
        ]
        used = sorted([main] + others_capable, key=lambda d: d.index)
        main_position = [d.index for d in used].index(main.index)
        ranges, weights = _assign_layers(used, model, frac, main_position)
        active_layer_positions = [pos for pos, (start, end) in enumerate(ranges) if end > start]
        stage_hops = max(0, len(active_layer_positions) - 1)
        per_gpu_bytes = _used_bytes_per_gpu(ranges, model, model.non_layer_bytes, main_position)

        # Enforce per-GPU VRAM budget (main carries non-layer bytes).
        for pos, d in enumerate(used):
            cap_d = usable_vram(d, frac)
            if per_gpu_bytes[pos] > cap_d:
                raise ValueError(
                    f"INFEASIBLE_VRAM: gpu {d.index} assigned {per_gpu_bytes[pos]} "
                    f"bytes exceeds usable {cap_d} bytes"
                )

        row_ok = (
            prefer_row_split
            and stage_hops > 0
            and min(used[pos].pcie_bw_gbps for pos in active_layer_positions) >= _ROW_SPLIT_MIN_PCIE_GBPS
        )
        split_mode = "row" if row_ok else "layer"

    # Transport model: per token, each stage hop ships the hidden state over
    # PCIe to the next active GPU.
    if stage_hops > 0:
        min_pcie = min(used[pos].pcie_bw_gbps for pos in active_layer_positions)
    else:
        min_pcie = min(d.pcie_bw_gbps for d in used)
    hidden_bytes = model.hidden_bytes_per_token
    transport_ms_per_token = _bytes_to_ms(
        hidden_bytes, min_pcie, "transport_ms_per_token", hops=stage_hops
    )

    # Net decode t/s: read own weight+KV bytes per token from own HBM;
    # time is bounded by the max-bytes GPU and slowest active memory bandwidth.
    max_bytes_gpu = max(per_gpu_bytes)
    active_mem_bws = [used[pos].mem_bw_gbps for pos in range(len(used)) if per_gpu_bytes[pos] > 0]
    slowest_bw = min(active_mem_bws)
    compute_ms_per_token = _bytes_to_ms(max_bytes_gpu, slowest_bw, "compute_ms_per_token")
    plan_ms_per_token = compute_ms_per_token + transport_ms_per_token
    if not math.isfinite(plan_ms_per_token):
        raise ValueError("estimate overflow: plan_ms_per_token is not finite")

    # Naive equal split reference across active layer GPUs.
    n_active = len(active_layer_positions) if active_layer_positions else len(used)
    naive_compute_ms = _bytes_to_ms(
        model_total, slowest_bw, "naive_compute_ms", divisor=n_active
    )
    naive_ms = naive_compute_ms + transport_ms_per_token
    if not math.isfinite(naive_ms):
        raise ValueError("estimate overflow: naive_equal_ms_per_token is not finite")

    naive_tps = _ms_to_tps(naive_ms, "naive_equal_tps")
    plan_tps = _ms_to_tps(plan_ms_per_token, "plan_tps")
    speedup = naive_ms / plan_ms_per_token
    if not math.isfinite(speedup):
        raise ValueError("estimate overflow: speedup_vs_naive is not finite")

    # `used` is sorted by GPU index, so tensor_split matches ascending index order.
    tensor_split = [round(w, 6) for w in weights]
    if tensor_split:
        drift = round(1.0 - sum(tensor_split), 6)
        if drift != 0.0:
            target = max(range(len(tensor_split)), key=lambda i: tensor_split[i])
            if tensor_split[target] + drift >= 0.0:
                tensor_split[target] = round(tensor_split[target] + drift, 6)

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "split_mode": split_mode,
        "main_gpu": main.index,
        "stage_hops": stage_hops,
        "used_gpus": [
            {
                "index": d.index,
                "name": d.name,
                "usable_vram_bytes": usable_vram(d, frac),
                "assigned_bytes": per_gpu_bytes[pos],
                "layer_range": list(ranges[pos]),
                "tensor_split": tensor_split[pos],
            }
            for pos, d in enumerate(used)
        ],
        "tensor_split": tensor_split,
        "cli": {
            "split_mode": f"--split-mode {split_mode}",
            "tensor_split": "--tensor-split " + ",".join(f"{w}" for w in tensor_split),
            "main_gpu": f"--main-gpu {main.index}",
        },
        "transport": {
            "stage_hops": stage_hops,
            "min_pcie_bw_gbps": min_pcie,
            "hidden_bytes_per_token": hidden_bytes,
            "transport_ms_per_token": round(transport_ms_per_token, 6),
        },
        "estimate": {
            "plan_ms_per_token": round(plan_ms_per_token, 6),
            "plan_tps": round(plan_tps, 3),
            "naive_equal_ms_per_token": round(naive_ms, 6),
            "naive_equal_tps": round(naive_tps, 3),
            "speedup_vs_naive": round(speedup, 3),
        },
        "model": asdict(model),
        "reserve_frac": frac,
        "prefer_row_split": prefer_row_split,
    }

    # Strict JSON roundtrip guard (allow_nan=False).
    json.dumps(receipt, allow_nan=False)
    return receipt


def _parse_spec(text: str) -> dict[str, Any]:
    if text.startswith("\ufeff"):
        raise ValueError("spec must not start with a UTF-8 BOM")

    def _reject_constant(name: str) -> float:
        raise ValueError(f"invalid JSON constant: {name}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key!r}")
            obj[key] = val
        return obj

    def _parse_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise ValueError(f"JSON float out of range: {token}")
        return val

    def _parse_int(token: str) -> int:
        if len(token.lstrip("+-")) > 20:
            raise ValueError(f"JSON integer out of range: {token[:32]}...")
        val = int(token)
        if val < _INT64_MIN or val > _INT64_MAX:
            raise ValueError(f"JSON integer out of int64 range: {val}")
        return val

    spec = json.loads(
        text,
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
        parse_float=_parse_float,
        parse_int=_parse_int,
    )
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")
    return spec


def _devices_from_spec(spec: dict[str, Any]) -> list[GpuDevice]:
    out: list[GpuDevice] = []
    devices = spec.get("devices")
    if not isinstance(devices, list):
        raise ValueError("spec missing 'devices' list")
    for d in devices:
        if not isinstance(d, dict):
            raise ValueError("each device must be an object")
        for key in ("index", "name", "vram_free_bytes", "mem_bw_gbps", "pcie_bw_gbps"):
            if key not in d:
                raise ValueError(f"spec device missing '{key}'")
        is_uma = d.get("is_uma", False)
        if not isinstance(is_uma, bool):
            raise ValueError(f"is_uma must be a bool, got {is_uma!r}")
        out.append(
            GpuDevice(
                index=d["index"],
                name=d["name"],
                vram_free_bytes=d["vram_free_bytes"],
                mem_bw_gbps=d["mem_bw_gbps"],
                pcie_bw_gbps=d["pcie_bw_gbps"],
                is_uma=is_uma,
            )
        )
    return out


def _model_from_spec(spec: dict[str, Any]) -> ModelLayout:
    m = spec.get("model")
    if not isinstance(m, dict):
        raise ValueError("spec missing 'model' object")
    for key in ("n_layers", "layer_bytes", "non_layer_bytes", "kv_bytes_per_layer", "hidden_bytes_per_token"):
        if key not in m:
            raise ValueError(f"spec model missing '{key}'")
    return ModelLayout(
        n_layers=m["n_layers"],
        layer_bytes=m["layer_bytes"],
        non_layer_bytes=m["non_layer_bytes"],
        kv_bytes_per_layer=m["kv_bytes_per_layer"],
        hidden_bytes_per_token=m["hidden_bytes_per_token"],
    )


def _format_human(receipt: dict[str, Any]) -> str:
    cli = receipt["cli"]
    est = receipt["estimate"]
    tr = receipt["transport"]
    lines = [
        f"KE-14 split plan ({receipt['schema']})",
        f"  mode:      {receipt['split_mode']} (main-gpu {receipt['main_gpu']}, stage_hops {receipt['stage_hops']})",
        f"  cli:       {cli['split_mode']} {cli['main_gpu']} {cli['tensor_split']}",
        f"  transport: {tr['transport_ms_per_token']} ms/tok (min PCIe {tr['min_pcie_bw_gbps']} Gbps, hidden {tr['hidden_bytes_per_token']} B)",
        f"  estimate:  {est['plan_tps']} t/s ({est['plan_ms_per_token']} ms/tok) vs naive {est['naive_equal_tps']} t/s ({est['speedup_vs_naive']}x)",
        "  gpus:",
    ]
    for g in receipt["used_gpus"]:
        lines.append(
            f"    [{g['index']}] {g['name']}: layers {g['layer_range'][0]}..{g['layer_range'][1]}, "
            f"bytes {g['assigned_bytes']}/{g['usable_vram_bytes']}, split {g['tensor_split']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.multigpu_split",
        description="SandRunes KE-14 local multi-GPU split planner.",
    )
    parser.add_argument("--spec", required=True, help="path to JSON spec file")
    parser.add_argument("--json", action="store_true", help="print strict JSON receipt")
    args = parser.parse_args(argv)

    try:
        with open(args.spec, "r", encoding="utf-8") as fh:
            text = fh.read()
        spec = _parse_spec(text)
        prefer_row_split = spec.get("prefer_row_split", False)
        if not isinstance(prefer_row_split, bool):
            raise ValueError(f"prefer_row_split must be a bool, got {prefer_row_split!r}")
        receipt = plan_multigpu_split(
            _devices_from_spec(spec),
            _model_from_spec(spec),
            reserve_frac=spec.get("reserve_frac", 0.10),
            prefer_row_split=prefer_row_split,
        )
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True))
    else:
        print(_format_human(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
