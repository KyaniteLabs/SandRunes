#!/usr/bin/env python3
"""SandRunes Local Multi-GPU Split Planner (KE-14)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import decimal
import json
import math
import sys
from typing import Any, Sequence

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.multigpu_split_ke14.v1"
_ROW_SPLIT_MIN_PCIE_GBPS = 32.0
_INT64_MAX, _INT64_MIN = (1 << 63) - 1, -(1 << 63)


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
    v = _pb.require_int(val, label, min_value=0)
    if v > _INT64_MAX:
        raise OverflowError(f"{label} is too large: {v}")
    return v


def _check_float(val: Any, label: str, *, strictly_positive: bool = False) -> float:
    return _pb.require_finite_float(val, label, min_value=None if strictly_positive else 0.0, positive=strictly_positive)


def _check_name(name: Any) -> str:
    return _pb.require_str(name, "name")


def validate_devices(devices: Any) -> list[GpuDevice]:
    if not isinstance(devices, (list, tuple)) or not devices:
        raise ValueError("devices must be a non-empty list of GpuDevice")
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
        _pb.require_bool(d.is_uma, "is_uma")
        out.append(d)
    return out


def validate_model(model: Any) -> ModelLayout:
    if not isinstance(model, ModelLayout):
        raise ValueError("model must be a ModelLayout")
    for f in ("n_layers", "layer_bytes", "non_layer_bytes", "kv_bytes_per_layer", "hidden_bytes_per_token"):
        _check_int(getattr(model, f), f)
    if model.n_layers <= 0 or model.n_layers * (model.layer_bytes + model.kv_bytes_per_layer) + model.non_layer_bytes <= 0:
        raise ValueError("model n_layers and total bytes must be > 0")
    return model


def usable_vram(d: GpuDevice, reserve_frac: float) -> int:
    frac = _check_float(reserve_frac, "reserve_frac")
    if not (0.0 <= frac < 1.0):
        raise ValueError("reserve_frac must be in [0.0, 1.0)")
    if frac == 0.0:
        return d.vram_free_bytes
    d_frac = decimal.Decimal(str(frac))
    exp = d_frac.as_tuple().exponent
    with decimal.localcontext() as ctx:
        ctx.prec = max(60, (-exp if isinstance(exp, int) and exp < 0 else 0) + 30)
        val = int((decimal.Decimal(d.vram_free_bytes) * (decimal.Decimal(1) - d_frac)).to_integral_value(rounding=decimal.ROUND_FLOOR))
    return max(0, min(val, d.vram_free_bytes))


def pick_main_gpu(devices: list[GpuDevice], model: ModelLayout, reserve_frac: float) -> GpuDevice:
    cands = [d for d in devices if usable_vram(d, reserve_frac) >= model.non_layer_bytes]
    if not cands:
        raise ValueError(f"INFEASIBLE_VRAM: no GPU can hold non_layer_bytes={model.non_layer_bytes}")
    cands.sort(key=lambda d: (-d.mem_bw_gbps, -usable_vram(d, reserve_frac), d.index))
    return cands[0]


def _assign_layers(used: list[GpuDevice], model: ModelLayout, reserve_frac: float, main_pos: int) -> tuple[list[tuple[int, int]], list[float]]:
    per_layer = model.layer_bytes + model.kv_bytes_per_layer
    caps = [usable_vram(d, reserve_frac) for d in used]
    total_bytes = model.n_layers * per_layer + model.non_layer_bytes
    if total_bytes > sum(caps):
        raise ValueError(f"INFEASIBLE_VRAM: total need {total_bytes} exceeds usable VRAM {sum(caps)}")
    avail = [c - (model.non_layer_bytes if i == main_pos else 0) for i, c in enumerate(caps)]
    if any(a < 0 for a in avail):
        raise ValueError(f"INFEASIBLE_VRAM: main GPU {used[main_pos].index} cannot hold non_layer_bytes={model.non_layer_bytes}")
    if per_layer == 0:
        counts = [model.n_layers if i == main_pos else 0 for i in range(len(used))]
    else:
        max_l = [a // per_layer for a in avail]
        if sum(max_l) < model.n_layers:
            raise ValueError(f"INFEASIBLE_VRAM: indivisible layers need {model.n_layers} slots but usable capacity fits {sum(max_l)}")
        tot_avail = sum(avail)
        counts, rems = [], []
        for i, a in enumerate(avail):
            q, r = divmod(model.n_layers * a, tot_avail) if tot_avail > 0 else (0, 0)
            c = min(q, max_l[i])
            counts.append(c)
            rems.append(r if c < max_l[i] else -1)
        rem = model.n_layers - sum(counts)
        for i in sorted((p for p in range(len(used)) if max_l[p] > counts[p]), key=lambda p: (-rems[p], -used[p].mem_bw_gbps, -(max_l[p] - counts[p]), used[p].index)):
            if rem <= 0:
                break
            counts[i] += 1
            rem -= 1
        for i in sorted((p for p in range(len(used)) if max_l[p] > counts[p]), key=lambda p: (-used[p].mem_bw_gbps, -(max_l[p] - counts[p]), used[p].index)):
            if rem <= 0:
                break
            take = min(rem, max_l[i] - counts[i])
            counts[i] += take
            rem -= take
    ranges, acc = [], 0
    for c in counts:
        ranges.append((acc, acc + c))
        acc += c
    weights = [c / model.n_layers for c in counts]
    wsum = sum(weights)
    weights = ([1.0 / len(weights)] * len(weights)) if wsum <= 0.0 else [w / wsum for w in weights]
    if weights and (drift := 1.0 - sum(weights)):
        weights[max(range(len(weights)), key=lambda i: weights[i])] += drift
    return ranges, weights


def _bytes_to_ms(n_bytes: int, bw_gbps: float, label: str, *, hops: int = 1, divisor: int = 1) -> float:
    if n_bytes == 0 or hops == 0:
        return 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        val = float((decimal.Decimal(n_bytes) * hops * 8) / (decimal.Decimal(str(bw_gbps)) * 1_000_000 * divisor))
    if not math.isfinite(val):
        raise ValueError(f"estimate overflow: {label} is not finite")
    return val


def _ms_to_tps(ms: float, label: str) -> float:
    if not math.isfinite(ms) or ms <= 0.0 or not math.isfinite(tps := 1000.0 / ms):
        raise ValueError(f"estimate error: {label} invalid latency {ms}")
    return tps


def plan_multigpu_split(devices: Sequence[GpuDevice], model: ModelLayout, *, reserve_frac: float = 0.10, prefer_row_split: bool = False) -> dict[str, Any]:
    devices = validate_devices(list(devices))
    model = validate_model(model)
    frac = _check_float(reserve_frac, "reserve_frac")
    if not (0.0 <= frac < 1.0):
        raise ValueError("reserve_frac must be in [0.0, 1.0)")
    _pb.require_bool(prefer_row_split, "prefer_row_split")

    order = sorted(devices, key=lambda d: d.index)
    main = pick_main_gpu(devices, model, frac)
    per_layer = model.layer_bytes + model.kv_bytes_per_layer
    model_total = model.n_layers * per_layer + model.non_layer_bytes
    if usable_vram(main, frac) >= model_total:
        split_mode, used, ranges, weights, active_pos, stage_hops, per_gpu_bytes = "none", [main], [(0, model.n_layers)], [1.0], [0], 0, [model_total]
    else:
        used = sorted([main] + [d for d in order if d.index != main.index and usable_vram(d, frac) >= per_layer], key=lambda d: d.index)
        main_pos = [d.index for d in used].index(main.index)
        ranges, weights = _assign_layers(used, model, frac, main_pos)
        active_pos = [i for i, (s, e) in enumerate(ranges) if e > s]
        stage_hops = max(0, len(active_pos) - 1)
        per_gpu_bytes = [(e - s) * per_layer + (model.non_layer_bytes if i == main_pos else 0) for i, (s, e) in enumerate(ranges)]
        for i, d in enumerate(used):
            if per_gpu_bytes[i] > (cap_d := usable_vram(d, frac)):
                raise ValueError(f"INFEASIBLE_VRAM: gpu {d.index} assigned {per_gpu_bytes[i]} exceeds usable {cap_d}")
        row_ok = prefer_row_split and stage_hops > 0 and min(used[i].pcie_bw_gbps for i in active_pos) >= _ROW_SPLIT_MIN_PCIE_GBPS
        split_mode = "row" if row_ok else "layer"

    min_pcie = min(used[i].pcie_bw_gbps for i in active_pos) if stage_hops > 0 else min(d.pcie_bw_gbps for d in used)
    xfer_ms = _bytes_to_ms(model.hidden_bytes_per_token, min_pcie, "transport_ms_per_token", hops=stage_hops)
    slowest_bw = min(used[i].mem_bw_gbps for i in range(len(used)) if per_gpu_bytes[i] > 0)
    plan_ms = _bytes_to_ms(max(per_gpu_bytes), slowest_bw, "compute_ms_per_token") + xfer_ms
    naive_ms = _bytes_to_ms(model_total, slowest_bw, "naive_compute_ms", divisor=len(active_pos) or len(used)) + xfer_ms
    if not (math.isfinite(plan_ms) and math.isfinite(naive_ms)):
        raise ValueError("estimate overflow: non-finite latency")
    naive_tps, plan_tps, speedup = _ms_to_tps(naive_ms, "naive_equal_tps"), _ms_to_tps(plan_ms, "plan_tps"), naive_ms / plan_ms
    if not math.isfinite(speedup):
        raise ValueError("estimate overflow: speedup_vs_naive is not finite")

    ts = [round(w, 6) for w in weights]
    if ts and (drift := round(1.0 - sum(ts), 6)) != 0.0:
        t = max(range(len(ts)), key=lambda i: ts[i])
        if ts[t] + drift >= 0.0:
            ts[t] = round(ts[t] + drift, 6)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "split_mode": split_mode, "main_gpu": main.index, "stage_hops": stage_hops,
        "used_gpus": [{"index": d.index, "name": d.name, "usable_vram_bytes": usable_vram(d, frac), "assigned_bytes": per_gpu_bytes[i], "layer_range": list(ranges[i]), "tensor_split": ts[i]} for i, d in enumerate(used)],
        "tensor_split": ts,
        "cli": {"split_mode": f"--split-mode {split_mode}", "tensor_split": "--tensor-split " + ",".join(f"{w}" for w in ts), "main_gpu": f"--main-gpu {main.index}"},
        "transport": {"stage_hops": stage_hops, "min_pcie_bw_gbps": min_pcie, "hidden_bytes_per_token": model.hidden_bytes_per_token, "transport_ms_per_token": round(xfer_ms, 6)},
        "estimate": {"plan_ms_per_token": round(plan_ms, 6), "plan_tps": round(plan_tps, 3), "naive_equal_ms_per_token": round(naive_ms, 6), "naive_equal_tps": round(naive_tps, 3), "speedup_vs_naive": round(speedup, 3)},
        "model": asdict(model), "reserve_frac": frac, "prefer_row_split": prefer_row_split,
    }
    json.dumps(receipt, allow_nan=False)
    return receipt


def _parse_spec(text: str) -> dict[str, Any]:
    if text.startswith("\ufeff"):
        raise ValueError("spec must not start with a UTF-8 BOM")

    def _pf(tok: str) -> float:
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(f"JSON float out of range: {tok}")
        return v

    def _pi(tok: str) -> int:
        if len(tok.lstrip("+-")) > 20:
            raise ValueError(f"JSON integer out of range: {tok[:32]}...")
        v = int(tok)
        if not (_INT64_MIN <= v <= _INT64_MAX):
            raise ValueError(f"JSON integer out of int64 range: {v}")
        return v

    spec = json.loads(text, parse_constant=_pb.reject_json_constant, object_pairs_hook=_pb.reject_duplicate_json_keys, parse_float=_pf, parse_int=_pi)
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")
    return spec


def _devices_from_spec(spec: dict[str, Any]) -> list[GpuDevice]:
    devices = spec.get("devices")
    if not isinstance(devices, list):
        raise ValueError("spec missing 'devices' list")
    out = []
    for d in devices:
        if not isinstance(d, dict):
            raise ValueError("each device must be an object")
        for k in ("index", "name", "vram_free_bytes", "mem_bw_gbps", "pcie_bw_gbps"):
            if k not in d:
                raise ValueError(f"spec device missing '{k}'")
        is_uma = _pb.require_bool(d.get("is_uma", False), "is_uma")
        out.append(GpuDevice(d["index"], d["name"], d["vram_free_bytes"], d["mem_bw_gbps"], d["pcie_bw_gbps"], is_uma))
    return out


def _model_from_spec(spec: dict[str, Any]) -> ModelLayout:
    m = spec.get("model")
    if not isinstance(m, dict):
        raise ValueError("spec missing 'model' object")
    keys = ("n_layers", "layer_bytes", "non_layer_bytes", "kv_bytes_per_layer", "hidden_bytes_per_token")
    for k in keys:
        if k not in m:
            raise ValueError(f"spec model missing '{k}'")
    return ModelLayout(*(m[k] for k in keys))


def _format_human(r: dict[str, Any]) -> str:
    cli, est, tr = r["cli"], r["estimate"], r["transport"]
    lines = [
        f"KE-14 split plan ({r['schema']})",
        f"  mode:      {r['split_mode']} (main-gpu {r['main_gpu']}, stage_hops {r['stage_hops']})",
        f"  cli:       {cli['split_mode']} {cli['main_gpu']} {cli['tensor_split']}",
        f"  transport: {tr['transport_ms_per_token']} ms/tok (min PCIe {tr['min_pcie_bw_gbps']} Gbps, hidden {tr['hidden_bytes_per_token']} B)",
        f"  estimate:  {est['plan_tps']} t/s ({est['plan_ms_per_token']} ms/tok) vs naive {est['naive_equal_tps']} t/s ({est['speedup_vs_naive']}x)",
        "  gpus:",
    ]
    lines.extend(f"    [{g['index']}] {g['name']}: layers {g['layer_range'][0]}..{g['layer_range'][1]}, bytes {g['assigned_bytes']}/{g['usable_vram_bytes']}, split {g['tensor_split']}" for g in r["used_gpus"])
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tools.sandrune.multigpu_split", description="SandRunes KE-14 local multi-GPU split planner.")
    p.add_argument("--spec", required=True)
    p.add_argument("--json", action="store_true")
    return p


def _dispatch(args: argparse.Namespace) -> Any:
    with open(args.spec, "r", encoding="utf-8") as fh:
        spec = _parse_spec(fh.read())
    pref = _pb.require_bool(spec.get("prefer_row_split", False), "prefer_row_split")
    receipt = plan_multigpu_split(_devices_from_spec(spec), _model_from_spec(spec), reserve_frac=spec.get("reserve_frac", 0.10), prefer_row_split=pref)
    return receipt if args.json else _format_human(receipt)


def main(argv: Sequence[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(ValueError, OSError, UnicodeDecodeError, OverflowError), argv=argv)


if __name__ == "__main__":
    sys.exit(main())
