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
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Sequence

SCHEMA = "sandrune.multigpu_split_ke14.v1"
_ROW_SPLIT_MIN_PCIE_GBPS = 32.0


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
    if val > 2 ** 63:
        raise OverflowError(f"{label} is too large: {val}")
    return val


def _check_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    fv = float(val)
    if math.isnan(fv):
        raise ValueError(f"{label} must not be NaN")
    if math.isinf(fv):
        raise ValueError(f"{label} must not be infinite")
    if fv < 0.0:
        raise ValueError(f"{label} must be >= 0.0, got {fv}")
    return fv


def _check_name(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError(f"name must be a str, got {name!r}")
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
        _check_float(d.mem_bw_gbps, "mem_bw_gbps")
        _check_float(d.pcie_bw_gbps, "pcie_bw_gbps")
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
    return model


def usable_vram(d: GpuDevice, reserve_frac: float) -> int:
    frac = _check_float(reserve_frac, "reserve_frac")
    if not (0.0 <= frac < 1.0):
        raise ValueError("reserve_frac must be in [0.0, 1.0)")
    return int(d.vram_free_bytes * (1.0 - frac))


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
) -> tuple[list[tuple[int, int]], list[float]]:
    """Contiguous proportional layer assignment. Returns ranges + weights."""
    caps = [usable_vram(d, reserve_frac) for d in used]
    total_cap = float(sum(caps))
    total_bytes = model.n_layers * model.layer_bytes + model.non_layer_bytes + sum(
        model.kv_bytes_per_layer for _ in range(model.n_layers)
    )
    if total_bytes > total_cap:
        raise ValueError(
            f"INFEASIBLE_VRAM: total need {total_bytes} exceeds usable VRAM {total_cap}"
        )

    ranges: list[tuple[int, int]] = []
    weights: list[float] = []
    remaining = model.n_layers
    assigned = 0
    for i, d in enumerate(used):
        if i == len(used) - 1:
            n_i = remaining
            w_i = 1.0 - (sum(weights) if weights else 0.0)
        else:
            n_i = int(round(model.n_layers * caps[i] / total_cap))
            n_i = max(0, min(n_i, remaining))
            w_i = caps[i] / total_cap
        start = assigned
        end = start + n_i
        assigned = end
        remaining -= n_i
        ranges.append((start, end))
        weights.append(max(0.0, w_i))

    # Normalize weights to exactly 1.0.
    wsum = sum(weights)
    if wsum <= 0.0:
        weights = [1.0 / len(weights)] * len(weights)
    else:
        weights = [w / wsum for w in weights]
    drift = 1.0 - sum(weights)
    if weights and abs(drift) > 0.0:
        weights[0] += drift
    return ranges, weights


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
    if not isinstance(prefer_row_split, bool):
        raise ValueError("prefer_row_split must be a bool")

    order = sorted(devices, key=lambda d: d.index)

    main = pick_main_gpu(devices, model, reserve_frac)
    main_cap = usable_vram(main, reserve_frac)

    model_total = (
        model.n_layers * (model.layer_bytes + model.kv_bytes_per_layer)
        + model.non_layer_bytes
    )
    single_fit = main_cap >= model_total

    if single_fit:
        split_mode = "none"
        used = [main]
        ranges: list[tuple[int, int]] = [(0, model.n_layers)]
        weights = [1.0]
        main_position = 0
        stage_hops = 0
        per_gpu_bytes = [model_total]
    else:
        others = [d for d in order if d.index != main.index]
        # Keep GPUs that can hold at least one layer + KV.
        capable = [
            d
            for d in [main] + others
            if usable_vram(d, reserve_frac) >= model.layer_bytes + model.kv_bytes_per_layer
        ]
        used = sorted(capable, key=lambda d: d.index)
        ranges, weights = _assign_layers(used, model, reserve_frac)
        main_position = [d.index for d in used].index(main.index)
        stage_hops = len(used) - 1
        per_gpu_bytes = _used_bytes_per_gpu(ranges, model, model.non_layer_bytes, main_position)

        # Enforce per-GPU VRAM budget (main carries non-layer bytes).
        for pos, d in enumerate(used):
            if per_gpu_bytes[pos] > usable_vram(d, reserve_frac):
                raise ValueError(
                    f"INFEASIBLE_VRAM: gpu {d.index} assigned {per_gpu_bytes[pos]} "
                    f"bytes exceeds usable {usable_vram(d, reserve_frac)} bytes"
                )

        row_ok = prefer_row_split and min(d.pcie_bw_gbps for d in used) >= _ROW_SPLIT_MIN_PCIE_GBPS
        split_mode = "row" if row_ok else "layer"

    # Transport model: per token, each stage hop ships the hidden state over
    # PCIe to the next GPU.
    min_pcie = min(d.pcie_bw_gbps for d in used)
    hidden_bytes = model.hidden_bytes_per_token
    transport_ms_per_token = (
        (hidden_bytes / (min_pcie * 1e9 / 8.0)) * 1000.0 * stage_hops if stage_hops else 0.0
    )

    # Net decode t/s: read own weight+KV bytes per token from own HBM.
    total_bytes_per_token = float(model_total)
    # For layer split, every token still requires reading every layer exactly
    # once across the fleet; time is bounded by the slowest (max-bytes) GPU.
    max_bytes_gpu = max(per_gpu_bytes) if stage_hops else total_bytes_per_token
    slowest_bw = min(d.mem_bw_gbps for d in used)
    compute_ms_per_token = max_bytes_gpu / (slowest_bw * 1e9 / 8.0) * 1000.0
    plan_ms_per_token = compute_ms_per_token + transport_ms_per_token

    # Naive equal split reference: equal layer share on each GPU, same fleet.
    n_used = len(used)
    naive_bytes = total_bytes_per_token / n_used
    naive_compute_ms = naive_bytes / (slowest_bw * 1e9 / 8.0) * 1000.0
    naive_ms = naive_compute_ms + transport_ms_per_token
    naive_tps = 1000.0 / naive_ms if naive_ms > 0 else float("inf")
    plan_tps = 1000.0 / plan_ms_per_token if plan_ms_per_token > 0 else float("inf")

    tensor_split = [round(w, 6) for w in weights]

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "split_mode": split_mode,
        "main_gpu": main.index,
        "stage_hops": stage_hops,
        "used_gpus": [
            {
                "index": d.index,
                "name": d.name,
                "usable_vram_bytes": usable_vram(d, reserve_frac),
                "assigned_bytes": per_gpu_bytes[pos],
                "layer_range": list(ranges[pos]),
                "tensor_split": tensor_split[pos],
            }
            for pos, d in enumerate(used)
        ],
        "tensor_split": tensor_split,
        "cli": {
            "split_mode": f"--split-mode {split_mode}",
            "tensor_split": "--tensor-split " + ",".join(
                f"{tensor_split[ [d.index for d in used].index(idx) ]}"
                for idx in sorted(d.index for d in used)
            ),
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
            "speedup_vs_naive": round(plan_tps / naive_tps, 3) if naive_tps > 0 else 0.0,
        },
        "model": asdict(model),
        "reserve_frac": reserve_frac,
        "prefer_row_split": prefer_row_split,
    }

    # Strict JSON roundtrip guard (allow_nan=False).
    json.dumps(receipt, allow_nan=False)
    return receipt


def _parse_spec(text: str) -> dict[str, Any]:
    def _reject_constant(name: str) -> float:
        raise ValueError(f"invalid JSON constant: {name}")

    spec = json.loads(text, parse_constant=_reject_constant)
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
        out.append(
            GpuDevice(
                index=d["index"],
                name=d["name"],
                vram_free_bytes=d["vram_free_bytes"],
                mem_bw_gbps=d["mem_bw_gbps"],
                pcie_bw_gbps=d["pcie_bw_gbps"],
                is_uma=bool(d.get("is_uma", False)),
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
        receipt = plan_multigpu_split(
            _devices_from_spec(spec),
            _model_from_spec(spec),
            reserve_frac=spec.get("reserve_frac", 0.10),
            prefer_row_split=bool(spec.get("prefer_row_split", False)),
        )
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
