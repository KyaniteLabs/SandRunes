#!/usr/bin/env python3
"""Export and validate binary SKVP v1 per-layer KV cache geometry policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

SKVP_MAGIC = b"SKVP"
SKVP_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sIII")
_LAYER_STRUCT = struct.Struct("<iiiiIIII")

GGML_TYPE_IDS: dict[str, int] = {
    "inherit": -1, "f32": 0, "f16": 1, "q4_0": 2, "q4_1": 3, "q5_0": 6, "q5_1": 7,
    "q8_0": 8, "q2_k": 10, "q3_k": 11, "q4_k": 12, "q5_k": 13, "q6_k": 14,
    "iq2_xxs": 16, "iq2_xs": 17, "iq3_xxs": 18, "iq1_s": 19, "iq4_nl": 20,
    "iq3_s": 21, "iq2_s": 22, "iq4_xs": 23, "i8": 24, "bf16": 30, "tq1_0": 34,
    "tq2_0": 35, "mxfp4": 39, "nvfp4": 40, "q1_0": 41, "q2_0": 42, "f8_e4m3": 43,
    "sph3_kv": 44, "sph2_kv": 45,
}
ID_TO_GGML_TYPE: dict[int, str] = {v: k for k, v in GGML_TYPE_IDS.items()}
_TYPE_SIZE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 20: (32, 18), 30: (1, 2), 42: (32, 10), 44: (128, 50), 45: (128, 34),
}
# Planned (possibly not yet native) selective D4 tiers: bytes per 128-dim vector for slot-weighted budgeting.
PLANNED_TIER_BYTES: dict[str, float] = {"iq4_nl": 72.0, "sph3_kv": 50.0, "sph2_kv": 34.0, "d4_2b": 34.0}
_GGUF_SCALAR_FMTS: dict[int, str] = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

_MAX_GGUF_STR_BYTES = 16 * 1024 * 1024
_MAX_GGUF_ARRAY_LEN = 1_000_000
_MAX_GGUF_META_BYTES = 64 * 1024 * 1024
_MAX_GGUF_NESTING_DEPTH = 8


@dataclass
class ModelKVLayout:
    arch: str
    n_layer: int
    n_head_kv_per_layer: list[int]
    head_dim_k: int
    head_dim_v: int

    def has_kv(self, il: int) -> bool:
        return self.n_head_kv_per_layer[il] > 0


@dataclass
class LayerPolicy:
    type_k: int = -1
    type_v: int = -1
    n_rot_k: int = -1
    n_rot_v: int = -1
    n_head_kv_k: int = 0
    head_dim_k: int = 0
    n_head_kv_v: int = 0
    head_dim_v: int = 0
    d_k: list[float] = field(default_factory=list)
    d_v: list[float] = field(default_factory=list)


@dataclass
class SKVPolicy:
    version: int
    flags: int
    layers: list[LayerPolicy]


def parse_ggml_type(spec: str | int) -> int:
    if isinstance(spec, int):
        if spec not in ID_TO_GGML_TYPE:
            raise ValueError(f"Unsupported ggml_type id: {spec}")
        return spec
    key = spec.strip().lower()
    if key in GGML_TYPE_IDS:
        return GGML_TYPE_IDS[key]
    try:
        val = int(key)
    except ValueError as exc:
        raise ValueError(f"Unknown ggml_type '{spec}'") from exc
    if val not in ID_TO_GGML_TYPE:
        raise ValueError(f"Unsupported ggml_type id: {val}")
    return val


def _consume_budget(budget: list[int] | None, size: int) -> None:
    if budget is not None:
        if size > budget[0]:
            raise ValueError("GGUF metadata exceeds total byte cap")
        budget[0] -= size


def _read_gguf_str(f, budget: list[int] | None = None) -> str:
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("Truncated GGUF string length")
    (n,) = struct.unpack("<Q", raw)
    if n > _MAX_GGUF_STR_BYTES:
        raise ValueError(f"GGUF string length {n} exceeds cap {_MAX_GGUF_STR_BYTES}")
    _consume_budget(budget, n)
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Truncated GGUF string payload")
    return data.decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int, depth: int = 0, budget: list[int] | None = None):
    if depth > _MAX_GGUF_NESTING_DEPTH:
        raise ValueError(f"GGUF metadata nesting exceeds {_MAX_GGUF_NESTING_DEPTH}")
    if vtype in _GGUF_SCALAR_FMTS:
        fmt = "<" + _GGUF_SCALAR_FMTS[vtype]
        sz = struct.calcsize(fmt)
        _consume_budget(budget, sz)
        raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Truncated GGUF scalar type {vtype}")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_gguf_str(f, budget=budget)
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        et, ln = struct.unpack("<IQ", hdr)
        if ln > _MAX_GGUF_ARRAY_LEN:
            raise ValueError(f"GGUF array length {ln} exceeds cap {_MAX_GGUF_ARRAY_LEN}")
        if et in _GGUF_SCALAR_FMTS:
            fmt = "<" + _GGUF_SCALAR_FMTS[et]
            total = struct.calcsize(fmt) * ln
            _consume_budget(budget, total)
            buf = f.read(total)
            if len(buf) != total:
                raise ValueError("Truncated GGUF scalar array")
            return [x[0] for x in struct.iter_unpack(fmt, buf)]
        return [_read_gguf_val(f, et, depth=depth + 1, budget=budget) for _ in range(ln)]
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def inspect_gguf_kv_layout(gguf_path: Path) -> ModelKVLayout:
    with gguf_path.open("rb") as f:
        hdr = f.read(24)
        if len(hdr) != 24:
            raise ValueError(f"File too short for GGUF header: {gguf_path}")
        magic, ver, _nt, n_kv = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF" or ver < 2:
            raise ValueError(f"Invalid GGUF header ({magic!r}, v={ver}) in {gguf_path}")
        if n_kv > _MAX_GGUF_ARRAY_LEN:
            raise ValueError(f"GGUF metadata entry count {n_kv} exceeds cap {_MAX_GGUF_ARRAY_LEN}")
        meta: dict[str, object] = {}
        budget = [_MAX_GGUF_META_BYTES]
        for _ in range(n_kv):
            key = _read_gguf_str(f, budget=budget)
            raw_vt = f.read(4)
            if len(raw_vt) != 4:
                raise ValueError("Truncated GGUF metadata value type")
            meta[key] = _read_gguf_val(f, struct.unpack("<I", raw_vt)[0], depth=0, budget=budget)
    arch = str(meta.get("general.architecture", ""))
    if not arch:
        raise ValueError(f"Missing general.architecture in {gguf_path}")
    n_layer = int(meta[f"{arch}.block_count"])
    raw_hkv = meta[f"{arch}.attention.head_count_kv"]
    hkv_list = [int(x) for x in raw_hkv] if isinstance(raw_hkv, list) else [int(raw_hkv)] * n_layer
    if len(hkv_list) != n_layer:
        raise ValueError(f"head_count_kv length {len(hkv_list)} != block_count {n_layer}")
    embd, n_head = meta.get(f"{arch}.embedding_length"), meta.get(f"{arch}.attention.head_count")
    default_hd = (int(embd) // int(n_head)) if (embd is not None and n_head is not None) else 0
    dk = int(meta.get(f"{arch}.attention.key_length", default_hd))
    dv = int(meta.get(f"{arch}.attention.value_length", dk))
    if dk <= 0 or dv <= 0:
        raise ValueError(f"Could not determine head_dim_k={dk}, head_dim_v={dv} from {gguf_path}")
    return ModelKVLayout(arch, n_layer, hkv_list, dk, dv)


def build_layout_from_args(n_layer: int, kv_layers: Iterable[int] | None, n_head_kv: int, head_dim_k: int, head_dim_v: int) -> ModelKVLayout:
    hkv_list = [n_head_kv] * n_layer if kv_layers is None else [n_head_kv if il in set(kv_layers) else 0 for il in range(n_layer)]
    return ModelKVLayout("custom", n_layer, hkv_list, head_dim_k, head_dim_v)


def _rademacher_signs(layer_idx: int, role: str, n_head_kv: int, head_dim: int, seed: int) -> list[float]:
    total, out, block = n_head_kv * head_dim, [], 0
    while len(out) < total:
        for b in hashlib.sha256(f"m3-skvp:{seed}:{layer_idx}:{role}:{block}".encode("ascii")).digest():
            for bit in range(8):
                if len(out) >= total:
                    break
                out.append(1.0 if ((b >> bit) & 1) else -1.0)
        block += 1
    return out


def _fixture_scales(layer_idx: int, role: str, n_head_kv: int, head_dim: int, seed: int, include_rademacher: bool) -> list[float]:
    signs = _rademacher_signs(layer_idx, role, n_head_kv, head_dim, seed) if include_rademacher else [1.0] * (n_head_kv * head_dim)
    vals: list[float] = []
    for h in range(n_head_kv):
        hf = 1.0 + 0.15 * float(h)
        for c in range(head_dim):
            wave = 0.75 + 0.5 * (0.5 + 0.5 * math.sin(0.17 * float(c) + 0.43 * float(layer_idx) + 0.71 * float(h)))
            s = float(struct.unpack("<f", struct.pack("<f", hf * wave * (1.125 if c >= head_dim // 2 else 0.875)))[0])
            vals.append(s * signs[h * head_dim + c])
    return vals


def _validate_scales(vals: list[float], n_elem: int, il: int, role: str) -> list[float]:
    if len(vals) != n_elem:
        raise ValueError(f"Layer {il} {role} scale count {len(vals)} != expected {n_elem}")
    out: list[float] = []
    for v in vals:
        fv = float(struct.unpack("<f", struct.pack("<f", float(v)))[0])
        if not math.isfinite(fv) or abs(fv) < 1e-6 or abs(fv) > 1e6:
            raise ValueError(f"Layer {il} {role} scale value out of allowed range [1e-6, 1e6]: {v}")
        out.append(fv)
    return out


def _load_calib_scales(calib_path: Path | None) -> dict[tuple[int, str], list[float]]:
    if calib_path is None:
        return {}
    out: dict[tuple[int, str], list[float]] = {}
    if calib_path.suffix == ".npz":
        import numpy as np
        data = np.load(calib_path)
        for k in data.files:
            parts = k.split("_")
            if len(parts) == 3 and parts[0] == "layer" and parts[2] in ("k", "v"):
                out[(int(parts[1]), parts[2])] = [float(x) for x in data[k].reshape(-1).tolist()]
        return out
    raw = json.loads(calib_path.read_text(encoding="utf-8"))
    for key, val in raw.get("components", raw).items():
        if isinstance(val, dict) and {"layer_idx", "role", "scales"} <= set(val):
            out[(int(val["layer_idx"]), str(val["role"]).lower())] = [float(x) for x in val["scales"]]
        elif isinstance(val, list) and key.startswith("layer_"):
            parts = key.split("_")
            if len(parts) == 3 and parts[2] in ("k", "v"):
                out[(int(parts[1]), parts[2])] = [float(x) for x in val]
    return out


def _vec_bytes(type_id: int, head_dim: int) -> float:
    if type_id not in _TYPE_SIZE_INFO:
        raise ValueError(f"Unsupported type_id={type_id} ({ID_TO_GGML_TYPE.get(type_id)}) for budget calculation")
    blck, tbytes = _TYPE_SIZE_INFO[type_id]
    if head_dim % blck != 0:
        raise ValueError(f"head_dim={head_dim} not divisible by block size {blck} for type_id={type_id}")
    return float((head_dim // blck) * tbytes)


def _tier_bytes(spec: int | str, head_dim: int) -> float:
    """Bytes per vector for a native ggml_type id or a planned tier name (e.g. 'd4_2b')."""
    if isinstance(spec, str):
        if spec not in PLANNED_TIER_BYTES:
            raise ValueError(f"Unknown planned tier {spec!r}")
        return PLANNED_TIER_BYTES[spec]
    return _vec_bytes(spec, head_dim)


def compute_skv_effective_bpb(
    layout: ModelKVLayout, type_map: dict[int, tuple[int | str, int | str]], *,
    sliding_layers: Iterable[int] = (), seq_lens: Iterable[int] = (4096, 8192, 16384),
    sliding_window: int = 256, ubatch_pad: int = 512,
) -> dict[str, dict[str, float]]:
    swa_set = set(sliding_layers)
    out: dict[str, dict[str, float]] = {}
    for sl in seq_lens:
        be = ee = bp = ep = 0.0
        for il, (tk, tv) in type_map.items():
            hkv = float(layout.n_head_kv_per_layer[il])
            if hkv <= 0:
                continue
            bps = hkv * (_tier_bytes(tk, layout.head_dim_k) + _tier_bytes(tv, layout.head_dim_v))
            eps = hkv * float(layout.head_dim_k + layout.head_dim_v)
            se = float(min(int(sl), int(sliding_window))) if (il in swa_set and sliding_window > 0) else float(sl)
            sp = float(min(int(sl), int(sliding_window) + int(ubatch_pad))) if (il in swa_set and sliding_window > 0) else float(sl)
            be, ee, bp, ep = be + bps * se, ee + eps * se, bp + bps * sp, ep + eps * sp
        out[str(sl)] = {"effective_bpb": round((be * 8.0) / max(1.0, ee), 4), "sandrune_padded_bpb": round((bp * 8.0) / max(1.0, ep), 4)}
    return out


def _select_selective_35b_types(
    layout: ModelKVLayout, sdata: dict[str, object], *,
    sliding_layers: Iterable[int], sliding_window: int,
    eval_seq_lens: tuple[int, ...], budget_bpb: float, ubatch_pad: int = 512,
) -> tuple[dict[int, tuple[int, int]], dict[str, dict[str, float]]]:
    kv_layers = [il for il in range(layout.n_layer) if layout.has_kv(il)]
    if not kv_layers:
        raise ValueError("Layout has no KV layers")
    comps = sdata.get("components", {})
    if not isinstance(comps, dict) or not comps:
        raise ValueError("sensitivity_json missing non-empty 'components' map")
    t_iq4, t_sph3, t_sph2 = GGML_TYPE_IDS["iq4_nl"], GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"]
    meta = {
        (int(e["layer_idx"]), str(e["role"]).lower()): (bool(e.get("safe", False)), float(e.get("delta_metric", 0.0)))
        for e in comps.values() if isinstance(e, dict) and "layer_idx" in e and "role" in e
    }
    _is_safe = lambda il, r: meta.get((il, r), (False, 0.0))[0]  # noqa: E731
    _fits = lambda tm: all(st["effective_bpb"] <= budget_bpb + 1e-6 and st["sandrune_padded_bpb"] <= budget_bpb + 1e-6 for st in compute_skv_effective_bpb(layout, tm, sliding_layers=sliding_layers, seq_lens=eval_seq_lens, sliding_window=sliding_window, ubatch_pad=ubatch_pad).values())  # noqa: E731
    _set = lambda tm, il, r, tid: tm.__setitem__(il, (tid, tm[il][1]) if r == "k" else (tm[il][0], tid))  # noqa: E731
    ranked = sorted(((il, r) for il in kv_layers for r in ("k", "v")), key=lambda ir: meta.get(ir, (False, 0.0))[1], reverse=True)
    tmap = {il: (t_sph2 if _is_safe(il, "k") else t_iq4, t_sph2 if _is_safe(il, "v") else t_iq4) for il in kv_layers}
    if not _fits(tmap):
        tmap = {il: (t_sph2, t_sph2) for il in kv_layers}
        for il, role in ranked:
            if not _is_safe(il, role):
                prev = tmap[il][0 if role == "k" else 1]
                _set(tmap, il, role, t_iq4)
                if not _fits(tmap):
                    _set(tmap, il, role, prev)
    for il, role in ranked:
        if _is_safe(il, role):
            prev = tmap[il][0 if role == "k" else 1]
            _set(tmap, il, role, t_sph3)
            if not _fits(tmap):
                _set(tmap, il, role, prev)
    by_seq = compute_skv_effective_bpb(layout, tmap, sliding_layers=sliding_layers, seq_lens=eval_seq_lens, sliding_window=sliding_window, ubatch_pad=ubatch_pad)
    for skey, st in by_seq.items():
        if st["effective_bpb"] > budget_bpb + 1e-6 or st["sandrune_padded_bpb"] > budget_bpb + 1e-6:
            raise ValueError(f"selective_35b exceeded budget {budget_bpb} at seq={skey}: exact={st['effective_bpb']}, padded={st['sandrune_padded_bpb']}")
    return tmap, by_seq


def plan_selective_d4_2b_tiers(
    layout: ModelKVLayout, sdata: dict[str, object], *,
    sliding_layers: Iterable[int] = (), sliding_window: int = 256, eval_seq_lens: tuple[int, ...] = (4096, 8192, 16384),
    budget_bpb: float = 3.125, ubatch_pad: int = 512, three_tier: bool = False,
) -> tuple[dict[int, tuple[str, str]], dict[str, dict[str, float]], list[str]]:
    """Slot-weighted selective D4-2b planner (Law-23 Type II rescue) in tier-name space.

    safe=false components -> 'iq4_nl' (protected), safe=true -> 'd4_2b' (planned 2.125 bpb lattice tier, no native
    ggml type yet). With three_tier=True the most sensitive safe components are greedily upgraded to 'sph3_kv' while
    the exact and Sandrune-padded slot-weighted budgets hold. Fails closed if protection alone exceeds the budget.
    """
    kv_layers = [il for il in range(layout.n_layer) if layout.has_kv(il)]
    if not kv_layers:
        raise ValueError("Layout has no KV layers")
    comps = sdata.get("components", {})
    if not isinstance(comps, dict) or not comps:
        raise ValueError("sensitivity_json missing non-empty 'components' map")
    meta = {
        (int(e["layer_idx"]), str(e["role"]).lower()): (bool(e.get("safe", False)), float(e.get("delta_metric", 0.0)))
        for e in comps.values() if isinstance(e, dict) and "layer_idx" in e and "role" in e
    }
    _is_safe = lambda il, r: meta.get((il, r), (False, 0.0))[0]  # noqa: E731
    _budget = lambda tm: compute_skv_effective_bpb(layout, tm, sliding_layers=sliding_layers, seq_lens=eval_seq_lens, sliding_window=sliding_window, ubatch_pad=ubatch_pad)  # noqa: E731
    _fits = lambda tm: all(st["effective_bpb"] <= budget_bpb + 1e-6 and st["sandrune_padded_bpb"] <= budget_bpb + 1e-6 for st in _budget(tm).values())  # noqa: E731
    tiers = {il: (("d4_2b" if _is_safe(il, "k") else "iq4_nl"), ("d4_2b" if _is_safe(il, "v") else "iq4_nl")) for il in kv_layers}
    if not _fits(tiers):
        raise ValueError(f"selective D4-2b protection exceeds budget {budget_bpb} bpb: {_budget(tiers)}")
    upgraded: list[str] = []
    if three_tier:
        ranked = sorted(((il, r) for il in kv_layers for r in ("k", "v")), key=lambda ir: meta.get(ir, (False, 0.0))[1], reverse=True)
        for il, role in ranked:
            if not _is_safe(il, role):
                continue
            prev = tiers[il]
            tiers[il] = ("sph3_kv", prev[1]) if role == "k" else (prev[0], "sph3_kv")
            if _fits(tiers):
                upgraded.append(f"L{il:02d}_{role}")
            else:
                tiers[il] = prev
    by_seq = _budget(tiers)
    for skey, st in by_seq.items():
        if st["effective_bpb"] > budget_bpb + 1e-6 or st["sandrune_padded_bpb"] > budget_bpb + 1e-6:
            raise ValueError(f"selective D4-2b exceeded budget {budget_bpb} at seq={skey}: exact={st['effective_bpb']}, padded={st['sandrune_padded_bpb']}")
    return tiers, by_seq, upgraded


def _default_rot_for_type(type_id: int, role: str, head_dim: int) -> int:
    if type_id in (GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"]):
        return min(128, head_dim)
    return (min(128, head_dim) if role == "k" else min(64, head_dim)) if type_id >= 0 else -1


def _policy_flags(layers: list[LayerPolicy]) -> int:
    has_tr = any(lp.type_k >= 0 or lp.type_v >= 0 or lp.n_rot_k >= 0 or lp.n_rot_v >= 0 for lp in layers)
    return (1 if has_tr else 0) | (2 if any(lp.d_k or lp.d_v for lp in layers) else 0)


def build_skv_policy(
    layout: ModelKVLayout, *, mode: str, n_rot_k: int = -1, n_rot_v: int = -1,
    type_k: str | None = None, type_v: str | None = None, sensitivity_json: Path | None = None,
    calib_path: Path | None = None, unsafe_type: str = "q8_0", safe_type: str = "iq4_nl",
    unsafe_v_type: str | None = None, safe_v_type: str | None = None, protect_full_layer: bool = False,
    test_fixture_scales: bool = False, attach_identity_scales: bool = False, include_rademacher: bool = True,
    force_rademacher_iq4: bool = False, sliding_layers: Iterable[int] = (), sliding_window: int = 256,
    eval_seq_lens: tuple[int, ...] = (4096, 8192, 16384), budget_bpb: float = 3.50, seed: int = 2026,
) -> SKVPolicy:
    calib_map = _load_calib_scales(calib_path)
    sens_map: dict[tuple[int, str], bool] = {}
    unsafe_layers: set[int] = set()
    sel35_tmap: dict[int, tuple[int, int]] = {}
    if mode in ("sensitivity_mixed", "selective_35b"):
        if sensitivity_json is None:
            raise ValueError(f"{mode} mode requires --sensitivity-json")
        sdata = json.loads(sensitivity_json.read_text(encoding="utf-8"))
        if mode == "sensitivity_mixed":
            for e in sdata.get("components", {}).values():
                il, role, safe = int(e["layer_idx"]), str(e["role"]).lower(), bool(e["safe"])
                sens_map[(il, role)] = safe
                if not safe:
                    unsafe_layers.add(il)
        else:
            sel35_tmap, _ = _select_selective_35b_types(layout, sdata, sliding_layers=sliding_layers, sliding_window=sliding_window, eval_seq_lens=eval_seq_lens, budget_bpb=budget_bpb)
    tk_u, tk_s = parse_ggml_type(unsafe_type), parse_ggml_type(safe_type)
    tv_u, tv_s = parse_ggml_type(unsafe_v_type) if unsafe_v_type else tk_u, parse_ggml_type(safe_v_type) if safe_v_type else tk_s
    tk_ov, tv_ov = parse_ggml_type(type_k) if type_k else -1, parse_ggml_type(type_v) if type_v else -1
    layers: list[LayerPolicy] = []
    for il in range(layout.n_layer):
        if not layout.has_kv(il):
            layers.append(LayerPolicy())
            continue
        hkv, dk, dv = layout.n_head_kv_per_layer[il], layout.head_dim_k, layout.head_dim_v
        lp = LayerPolicy(n_rot_k=n_rot_k, n_rot_v=n_rot_v)
        if mode == "identity":
            lp.n_rot_k = lp.n_rot_v = -1
            lp.n_head_kv_k, lp.head_dim_k, lp.d_k = hkv, dk, [1.0] * (hkv * dk)
            lp.n_head_kv_v, lp.head_dim_v, lp.d_v = hkv, dv, [1.0] * (hkv * dv)
        elif mode in ("rht_equil", "sensitivity_mixed", "asym_iq4_sph3", "selective_35b"):
            if mode == "rht_equil":
                lp.type_k, lp.type_v = tk_ov, tv_ov
            elif mode == "asym_iq4_sph3":
                lp.type_k, lp.type_v = GGML_TYPE_IDS["iq4_nl"], GGML_TYPE_IDS["sph3_kv"]
            elif mode == "selective_35b":
                lp.type_k, lp.type_v = sel35_tmap[il]
            else:
                k_safe = (il not in unsafe_layers) if protect_full_layer else sens_map.get((il, "k"), False)
                v_safe = (il not in unsafe_layers) if protect_full_layer else sens_map.get((il, "v"), False)
                lp.type_k, lp.type_v = (tk_s if k_safe else tk_u), (tv_s if v_safe else tv_u)
            if mode in ("asym_iq4_sph3", "selective_35b"):
                lp.n_rot_k = lp.n_rot_k if lp.n_rot_k >= 0 else _default_rot_for_type(lp.type_k, "k", dk)
                lp.n_rot_v = lp.n_rot_v if lp.n_rot_v >= 0 else _default_rot_for_type(lp.type_v, "v", dv)
            need_def = mode in ("rht_equil", "asym_iq4_sph3", "selective_35b")
            for role, dim, rtype in (("k", dk, lp.type_k), ("v", dv, lp.type_v)):
                is_sph = rtype in (GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"])
                use_rad = include_rademacher and (is_sph or force_rademacher_iq4) if mode in ("asym_iq4_sph3", "selective_35b") else include_rademacher
                n_elem = hkv * dim
                raw = calib_map.get((il, role))
                if raw is not None:
                    scales = _validate_scales(raw, n_elem, il, role)
                    if use_rad:
                        scales = [s * sg for s, sg in zip(scales, _rademacher_signs(il, role, hkv, dim, seed))]
                elif test_fixture_scales:
                    scales = _fixture_scales(il, role, hkv, dim, seed, use_rad)
                elif attach_identity_scales or need_def:
                    if need_def and not calib_map and not test_fixture_scales and not attach_identity_scales:
                        raise ValueError(f"{mode} requires --calib-path, --test-fixture-scales, or --attach-identity-scales")
                    scales = _rademacher_signs(il, role, hkv, dim, seed) if use_rad else [1.0] * n_elem
                else:
                    scales = []
                if scales:
                    if role == "k":
                        lp.n_head_kv_k, lp.head_dim_k, lp.d_k = hkv, dim, scales
                    else:
                        lp.n_head_kv_v, lp.head_dim_v, lp.d_v = hkv, dim, scales
        else:
            raise ValueError(f"Unknown export mode: {mode}")
        layers.append(lp)
    return SKVPolicy(version=SKVP_VERSION, flags=_policy_flags(layers), layers=layers)


def build_layer_type_policy(layout: ModelKVLayout, layer_types: dict[int, int], *, seed: int = 2026, attach_scales: bool = True) -> SKVPolicy:
    layers: list[LayerPolicy] = []
    for il in range(layout.n_layer):
        if not layout.has_kv(il) or il not in layer_types:
            layers.append(LayerPolicy())
            continue
        tid = int(layer_types[il])
        if tid not in ID_TO_GGML_TYPE or tid < 0:
            raise ValueError(f"Unsupported ggml_type id {tid} for layer {il}")
        hkv, dk, dv = layout.n_head_kv_per_layer[il], layout.head_dim_k, layout.head_dim_v
        lp = LayerPolicy(type_k=tid, type_v=tid, n_rot_k=_default_rot_for_type(tid, "k", dk), n_rot_v=_default_rot_for_type(tid, "v", dv))
        if attach_scales:
            lp.n_head_kv_k, lp.head_dim_k, lp.d_k = hkv, dk, _fixture_scales(il, "k", hkv, dk, seed, True)
            lp.n_head_kv_v, lp.head_dim_v, lp.d_v = hkv, dv, _fixture_scales(il, "v", hkv, dv, seed, True)
        layers.append(lp)
    return SKVPolicy(version=SKVP_VERSION, flags=_policy_flags(layers), layers=layers)


def write_skv(policy: SKVPolicy, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(_HEADER_STRUCT.pack(SKVP_MAGIC, policy.version, len(policy.layers), policy.flags))
        for lp in policy.layers:
            f.write(_LAYER_STRUCT.pack(lp.type_k, lp.type_v, lp.n_rot_k, lp.n_rot_v, lp.n_head_kv_k, lp.head_dim_k, lp.n_head_kv_v, lp.head_dim_v))
            if lp.d_k:
                f.write(struct.pack(f"<{len(lp.d_k)}f", *lp.d_k))
            if lp.d_v:
                f.write(struct.pack(f"<{len(lp.d_v)}f", *lp.d_v))
    tmp_path.replace(out_path)


def read_skv(path: Path) -> SKVPolicy:
    data = path.read_bytes()
    if len(data) < _HEADER_STRUCT.size:
        raise ValueError(f"SKVP file too small ({len(data)} B): {path}")
    magic, version, n_layer, flags = _HEADER_STRUCT.unpack_from(data, 0)
    if magic != SKVP_MAGIC or version != SKVP_VERSION or flags > 3:
        raise ValueError(f"Invalid SKVP header (magic={magic!r}, version={version}, flags={flags}) in {path}")
    off, layers = _HEADER_STRUCT.size, []
    for il in range(n_layer):
        if off + _LAYER_STRUCT.size > len(data):
            raise ValueError(f"Truncated SKVP layer {il} header in {path}")
        tk, tv, rk, rv, hkv_k, dk, hkv_v, dv = _LAYER_STRUCT.unpack_from(data, off)
        off += _LAYER_STRUCT.size
        if tk not in ID_TO_GGML_TYPE or tv not in ID_TO_GGML_TYPE or rk < -1 or rv < -1:
            raise ValueError(f"Invalid layer {il} header in {path}")
        d_k: list[float] = []
        d_v: list[float] = []
        for role, n_el in (("d_k", hkv_k * dk), ("d_v", hkv_v * dv)):
            if n_el > 0:
                if off + n_el * 4 > len(data):
                    raise ValueError(f"Truncated {role} at layer {il} in {path}")
                arr = _validate_scales(list(struct.unpack_from(f"<{n_el}f", data, off)), n_el, il, role)
                off += n_el * 4
                if role == "d_k":
                    d_k = arr
                else:
                    d_v = arr
        layers.append(LayerPolicy(tk, tv, rk, rv, hkv_k, dk, hkv_v, dv, d_k, d_v))
    if off != len(data):
        raise ValueError(f"Trailing {len(data) - off} bytes in {path}")
    if flags != _policy_flags(layers):
        raise ValueError(f"SKVP flags mismatch in {path}: got {flags}, expected {_policy_flags(layers)}")
    return SKVPolicy(version=version, flags=flags, layers=layers)


def validate_skv(path: Path, expected_layout: ModelKVLayout | None = None) -> dict[str, object]:
    pol = read_skv(path)
    if expected_layout is not None and len(pol.layers) != expected_layout.n_layer:
        raise ValueError(f"n_layer {len(pol.layers)} != {expected_layout.n_layer}")
    kv_count = equil_count = 0
    tk_hist: dict[str, int] = {}
    tv_hist: dict[str, int] = {}
    for il, lp in enumerate(pol.layers):
        if expected_layout is not None and not expected_layout.has_kv(il):
            if lp.d_k or lp.d_v:
                raise ValueError(f"Non-KV layer {il} has equilibration vectors")
            continue
        if expected_layout is not None:
            hkv = expected_layout.n_head_kv_per_layer[il]
            if lp.d_k and (lp.n_head_kv_k != hkv or lp.head_dim_k != expected_layout.head_dim_k):
                raise ValueError(f"Layer {il} d_k shape mismatch")
            if lp.d_v and (lp.n_head_kv_v != hkv or lp.head_dim_v != expected_layout.head_dim_v):
                raise ValueError(f"Layer {il} d_v shape mismatch")
        kv_count += int(lp.type_k >= 0 or lp.type_v >= 0 or bool(lp.d_k) or bool(lp.d_v))
        equil_count += int(bool(lp.d_k or lp.d_v))
        tk_hist[ID_TO_GGML_TYPE[lp.type_k]] = tk_hist.get(ID_TO_GGML_TYPE[lp.type_k], 0) + 1
        tv_hist[ID_TO_GGML_TYPE[lp.type_v]] = tv_hist.get(ID_TO_GGML_TYPE[lp.type_v], 0) + 1
    return {
        "path": str(path), "bytes": path.stat().st_size, "version": pol.version, "flags": pol.flags,
        "n_layer": len(pol.layers), "active_layers": kv_count, "equil_layers": equil_count,
        "type_k_hist": tk_hist, "type_v_hist": tv_hist,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export and validate Sandrune SKVP v1 KV policies")
    p.add_argument("--mode", choices=["identity", "rht_equil", "asym_iq4_sph3", "selective_35b", "sensitivity_mixed", "validate"], required=True)
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--n-layers", type=int, default=0)
    p.add_argument("--kv-layers", type=str, default="")
    p.add_argument("--n-head-kv", type=int, default=0)
    p.add_argument("--head-dim-k", type=int, default=128)
    p.add_argument("--head-dim-v", type=int, default=128)
    p.add_argument("--n-rot-k", type=int, default=-1)
    p.add_argument("--n-rot-v", type=int, default=-1)
    p.add_argument("--type-k", default=None)
    p.add_argument("--type-v", default=None)
    p.add_argument("--sensitivity-json", type=Path)
    p.add_argument("--calib-path", type=Path)
    p.add_argument("--unsafe-type", default="q8_0")
    p.add_argument("--safe-type", default="iq4_nl")
    p.add_argument("--unsafe-v-type", default=None)
    p.add_argument("--safe-v-type", default=None)
    p.add_argument("--protect-full-layer", action="store_true")
    p.add_argument("--test-fixture-scales", action="store_true")
    p.add_argument("--attach-identity-scales", action="store_true")
    p.add_argument("--no-rademacher", action="store_true")
    p.add_argument("--force-rademacher-iq4", action="store_true")
    p.add_argument("--sliding-layers", type=str, default="")
    p.add_argument("--sliding-window", type=int, default=256)
    p.add_argument("--eval-seq-lens", type=str, default="4096,8192,16384")
    p.add_argument("--budget-bpb", type=float, default=3.50)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    layout: ModelKVLayout | None = None
    if args.gguf is not None:
        layout = inspect_gguf_kv_layout(args.gguf)
    elif args.n_layers > 0:
        kv_layers = [int(x) for x in args.kv_layers.split(",") if x.strip()] if args.kv_layers else None
        layout = build_layout_from_args(args.n_layers, kv_layers, args.n_head_kv, args.head_dim_k, args.head_dim_v)
    if args.mode == "validate":
        if args.output is None:
            raise SystemExit("--output required in validate mode")
        print(json.dumps(validate_skv(args.output, layout), indent=2))
        return 0
    if layout is None or args.output is None:
        raise SystemExit("Must pass (--gguf or --n-layers) and --output")
    sliding_layers = [int(x) for x in args.sliding_layers.split(",") if x.strip()] if args.sliding_layers else []
    eval_seq_lens = tuple(int(x) for x in args.eval_seq_lens.split(",") if x.strip())
    policy = build_skv_policy(
        layout, mode=args.mode, n_rot_k=args.n_rot_k, n_rot_v=args.n_rot_v,
        type_k=args.type_k, type_v=args.type_v, sensitivity_json=args.sensitivity_json,
        calib_path=args.calib_path, unsafe_type=args.unsafe_type, safe_type=args.safe_type,
        unsafe_v_type=args.unsafe_v_type, safe_v_type=args.safe_v_type,
        protect_full_layer=args.protect_full_layer, test_fixture_scales=args.test_fixture_scales,
        attach_identity_scales=args.attach_identity_scales, include_rademacher=not args.no_rademacher,
        force_rademacher_iq4=args.force_rademacher_iq4, sliding_layers=sliding_layers,
        sliding_window=args.sliding_window, eval_seq_lens=eval_seq_lens, budget_bpb=args.budget_bpb, seed=args.seed,
    )
    write_skv(policy, args.output)
    summary = validate_skv(args.output, layout)
    tmap = {il: (lp.type_k, lp.type_v) for il, lp in enumerate(policy.layers) if layout.has_kv(il) and lp.type_k >= 0 and lp.type_v >= 0}
    if tmap and all(tk in _TYPE_SIZE_INFO and tv in _TYPE_SIZE_INFO for tk, tv in tmap.values()):
        summary["effective_bpb_by_seq_len"] = compute_skv_effective_bpb(layout, tmap, sliding_layers=sliding_layers, seq_lens=eval_seq_lens, sliding_window=args.sliding_window)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
