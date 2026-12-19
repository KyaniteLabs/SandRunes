#!/usr/bin/env python3
"""Export and validate binary SKVP v1 per-layer KV cache geometry policies.

Format (all little-endian, consumed by src/llama-kv-cache.cpp via SANDRUNE_KV_POLICY):
  Header (16 B):
    magic[4]   = b"SKVP"
    version    = uint32(1)
    n_layer    = uint32(n_layer_all)
    flags      = uint32(bit0: types/rot override present, bit1: d_k/d_v present)
  Per layer il in 0..n_layer-1:
    record     = struct("<iiiiIIII",
                        type_k, type_v, n_rot_k, n_rot_v,
                        n_head_kv_k, head_dim_k, n_head_kv_v, head_dim_v)
    d_k        = float32[n_head_kv_k * head_dim_k] (if nonzero)
    d_v        = float32[n_head_kv_v * head_dim_v] (if nonzero)
"""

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
    "inherit": -1,
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "q2_k": 10,
    "q3_k": 11,
    "q4_k": 12,
    "q5_k": 13,
    "q6_k": 14,
    "iq2_xxs": 16,
    "iq2_xs": 17,
    "iq3_xxs": 18,
    "iq1_s": 19,
    "iq4_nl": 20,
    "iq3_s": 21,
    "iq2_s": 22,
    "iq4_xs": 23,
    "i8": 24,
    "bf16": 30,
    "tq1_0": 34,
    "tq2_0": 35,
    "mxfp4": 39,
    "nvfp4": 40,
    "q1_0": 41,
    "q2_0": 42,
    "f8_e4m3": 43,
    "sph3_kv": 44,
    "sph2_kv": 45,
}
ID_TO_GGML_TYPE: dict[int, str] = {v: k for k, v in GGML_TYPE_IDS.items()}

# (blck_size, type_size_bytes) for slot-weighted KV budget calculation.
_TYPE_SIZE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # f32
    1: (1, 2),      # f16
    2: (32, 18),    # q4_0
    3: (32, 20),    # q4_1
    6: (32, 22),    # q5_0
    7: (32, 24),    # q5_1
    8: (32, 34),    # q8_0
    20: (32, 18),   # iq4_nl
    30: (1, 2),     # bf16
    42: (32, 10),   # q2_0
    44: (128, 50),  # sph3_kv
    45: (128, 34),  # sph2_kv
}

_GGUF_SCALAR_FMTS: dict[int, str] = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


@dataclass
class ModelKVLayout:
    """Minimal per-layer KV geometry extracted from a GGUF header or CLI args."""

    arch: str
    n_layer: int
    n_head_kv_per_layer: list[int]
    head_dim_k: int
    head_dim_v: int

    def has_kv(self, il: int) -> bool:
        return self.n_head_kv_per_layer[il] > 0


@dataclass
class LayerPolicy:
    """Per-layer policy payload matching skv_layer_policy in src/llama-kv-cache.cpp."""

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
    """Complete SKVP v1 policy container."""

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


_MAX_GGUF_STR_BYTES = 16 * 1024 * 1024
_MAX_GGUF_ARRAY_LEN = 1_000_000
_MAX_GGUF_META_BYTES = 64 * 1024 * 1024
_MAX_GGUF_NESTING_DEPTH = 8


def _read_gguf_str(f, budget: list[int] | None = None) -> str:
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("Truncated GGUF string length")
    (n,) = struct.unpack("<Q", raw)
    if n > _MAX_GGUF_STR_BYTES:
        raise ValueError(f"GGUF string length {n} exceeds cap {_MAX_GGUF_STR_BYTES}")
    if budget is not None:
        if n > budget[0]:
            raise ValueError("GGUF metadata exceeds total byte cap")
        budget[0] -= n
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
        if budget is not None:
            if sz > budget[0]:
                raise ValueError("GGUF metadata exceeds total byte cap")
            budget[0] -= sz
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
            esz = struct.calcsize(fmt)
            total = esz * ln
            if budget is not None:
                if total > budget[0]:
                    raise ValueError("GGUF metadata exceeds total byte cap")
                budget[0] -= total
            buf = f.read(total)
            if len(buf) != total:
                raise ValueError("Truncated GGUF scalar array")
            return [x[0] for x in struct.iter_unpack(fmt, buf)]
        return [_read_gguf_val(f, et, depth=depth + 1, budget=budget) for _ in range(ln)]
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def inspect_gguf_kv_layout(gguf_path: Path) -> ModelKVLayout:
    """Read block_count, head_count_kv per layer, key_length, value_length from GGUF."""
    with gguf_path.open("rb") as f:
        hdr = f.read(24)
        if len(hdr) != 24:
            raise ValueError(f"File too short for GGUF header: {gguf_path}")
        magic, ver, _n_tens, n_kv = struct.unpack("<4sIQQ", hdr)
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
            (vtype,) = struct.unpack("<I", raw_vt)
            val = _read_gguf_val(f, vtype, depth=0, budget=budget)
            meta[key] = val

    arch = str(meta.get("general.architecture", ""))
    if not arch:
        raise ValueError(f"Missing general.architecture in {gguf_path}")

    n_layer = int(meta[f"{arch}.block_count"])
    raw_hkv = meta[f"{arch}.attention.head_count_kv"]
    if isinstance(raw_hkv, list):
        n_head_kv_per_layer = [int(x) for x in raw_hkv]
    else:
        n_head_kv_per_layer = [int(raw_hkv)] * n_layer

    if len(n_head_kv_per_layer) != n_layer:
        raise ValueError(f"head_count_kv length {len(n_head_kv_per_layer)} != block_count {n_layer}")

    embd = meta.get(f"{arch}.embedding_length")
    n_head = meta.get(f"{arch}.attention.head_count")
    default_hd = (int(embd) // int(n_head)) if (embd is not None and n_head is not None) else 0
    dk = int(meta.get(f"{arch}.attention.key_length", default_hd))
    dv = int(meta.get(f"{arch}.attention.value_length", dk))
    if dk <= 0 or dv <= 0:
        raise ValueError(f"Could not determine head_dim_k={dk}, head_dim_v={dv} from {gguf_path}")

    return ModelKVLayout(
        arch=arch,
        n_layer=n_layer,
        n_head_kv_per_layer=n_head_kv_per_layer,
        head_dim_k=dk,
        head_dim_v=dv,
    )


def build_layout_from_args(
    n_layer: int,
    kv_layers: Iterable[int] | None,
    n_head_kv: int,
    head_dim_k: int,
    head_dim_v: int,
) -> ModelKVLayout:
    if kv_layers is None:
        hkv_list = [n_head_kv] * n_layer
    else:
        kv_set = set(kv_layers)
        hkv_list = [n_head_kv if il in kv_set else 0 for il in range(n_layer)]
    return ModelKVLayout(
        arch="custom",
        n_layer=n_layer,
        n_head_kv_per_layer=hkv_list,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
    )


def _rademacher_signs(layer_idx: int, role: str, n_head_kv: int, head_dim: int, seed: int) -> list[float]:
    total = n_head_kv * head_dim
    out: list[float] = []
    block = 0
    while len(out) < total:
        digest = hashlib.sha256(f"m3-skvp:{seed}:{layer_idx}:{role}:{block}".encode("ascii")).digest()
        for b in digest:
            for bit in range(8):
                if len(out) >= total:
                    break
                out.append(1.0 if ((b >> bit) & 1) else -1.0)
        block += 1
    return out


def _fixture_scales(layer_idx: int, role: str, n_head_kv: int, head_dim: int, seed: int, include_rademacher: bool) -> list[float]:
    """Deterministic kernel/GQA-parity test fixture scales (explicit opt-in only, NOT calibrated)."""
    signs = _rademacher_signs(layer_idx, role, n_head_kv, head_dim, seed) if include_rademacher else [1.0] * (n_head_kv * head_dim)
    vals: list[float] = []
    for h in range(n_head_kv):
        head_factor = 1.0 + 0.15 * float(h)
        for c in range(head_dim):
            # Vary smoothly within [0.5, 2.0] and differentiate [0..63] vs [64..127]
            wave = 0.75 + 0.5 * (0.5 + 0.5 * math.sin(0.17 * float(c) + 0.43 * float(layer_idx) + 0.71 * float(h)))
            half_bias = 1.125 if c >= (head_dim // 2) else 0.875
            s = float(struct.unpack("<f", struct.pack("<f", head_factor * wave * half_bias))[0])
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
    if calib_path.suffix == ".npz":
        import numpy as np

        data = np.load(calib_path)
        out: dict[tuple[int, str], list[float]] = {}
        for k in data.files:
            # Expect keys like layer_02_k or layer_2_v
            parts = k.split("_")
            if len(parts) == 3 and parts[0] == "layer" and parts[2] in ("k", "v"):
                out[(int(parts[1]), parts[2])] = [float(x) for x in data[k].reshape(-1).tolist()]
        return out

    raw = json.loads(calib_path.read_text(encoding="utf-8"))
    out = {}
    comps = raw.get("components", raw)
    for key, val in comps.items():
        if isinstance(val, dict) and "layer_idx" in val and "role" in val and "scales" in val:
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


def compute_skv_effective_bpb(
    layout: ModelKVLayout,
    type_map: dict[int, tuple[int, int]],
    *,
    sliding_layers: Iterable[int] = (),
    seq_lens: Iterable[int] = (4096, 8192, 16384),
    sliding_window: int = 256,
    ubatch_pad: int = 512,
) -> dict[str, dict[str, float]]:
    """Compute exact and Sandrune-padded slot-weighted KV bpb across context lengths."""
    swa_set = set(sliding_layers)
    out: dict[str, dict[str, float]] = {}
    for sl in seq_lens:
        tot_bytes_exact = 0.0
        tot_elems_exact = 0.0
        tot_bytes_padded = 0.0
        tot_elems_padded = 0.0
        for il, (tk, tv) in type_map.items():
            hkv = float(layout.n_head_kv_per_layer[il])
            if hkv <= 0:
                continue
            bytes_per_slot = hkv * (_vec_bytes(tk, layout.head_dim_k) + _vec_bytes(tv, layout.head_dim_v))
            elems_per_slot = hkv * float(layout.head_dim_k + layout.head_dim_v)
            if il in swa_set and sliding_window > 0:
                slots_exact = float(min(int(sl), int(sliding_window)))
                slots_padded = float(min(int(sl), int(sliding_window) + int(ubatch_pad)))
            else:
                slots_exact = float(sl)
                slots_padded = float(sl)
            tot_bytes_exact += bytes_per_slot * slots_exact
            tot_elems_exact += elems_per_slot * slots_exact
            tot_bytes_padded += bytes_per_slot * slots_padded
            tot_elems_padded += elems_per_slot * slots_padded
        out[str(sl)] = {
            "effective_bpb": round((tot_bytes_exact * 8.0) / max(1.0, tot_elems_exact), 4),
            "sandrune_padded_bpb": round((tot_bytes_padded * 8.0) / max(1.0, tot_elems_padded), 4),
        }
    return out


def _select_selective_35b_types(
    layout: ModelKVLayout,
    sdata: dict[str, object],
    *,
    sliding_layers: Iterable[int],
    sliding_window: int,
    eval_seq_lens: tuple[int, ...],
    budget_bpb: float,
    ubatch_pad: int = 512,
) -> tuple[dict[int, tuple[int, int]], dict[str, dict[str, float]]]:
    """Greedy component-level allocator matching eval_m3.py under exact and padded bpb caps."""
    kv_layers = [il for il in range(layout.n_layer) if layout.has_kv(il)]
    if not kv_layers:
        raise ValueError("Layout has no KV layers")

    comps = sdata.get("components", {})
    if not isinstance(comps, dict) or not comps:
        raise ValueError("sensitivity_json missing non-empty 'components' map")

    t_iq4 = GGML_TYPE_IDS["iq4_nl"]
    t_sph3 = GGML_TYPE_IDS["sph3_kv"]
    t_sph2 = GGML_TYPE_IDS["sph2_kv"]

    comp_meta: dict[tuple[int, str], tuple[bool, float]] = {}
    for _ckey, entry in comps.items():
        if isinstance(entry, dict) and "layer_idx" in entry and "role" in entry:
            il = int(entry["layer_idx"])
            role = str(entry["role"]).lower()
            comp_meta[(il, role)] = (
                bool(entry.get("safe", False)),
                float(entry.get("delta_metric", 0.0)),
            )

    def _is_safe(il: int, role: str) -> bool:
        return comp_meta.get((il, role), (False, 0.0))[0]

    def _delta(il: int, role: str) -> float:
        return comp_meta.get((il, role), (False, 0.0))[1]

    def _fits(tmap: dict[int, tuple[int, int]]) -> bool:
        by_seq = compute_skv_effective_bpb(
            layout,
            tmap,
            sliding_layers=sliding_layers,
            seq_lens=eval_seq_lens,
            sliding_window=sliding_window,
            ubatch_pad=ubatch_pad,
        )
        return all(
            st["effective_bpb"] <= budget_bpb + 1e-6 and st["sandrune_padded_bpb"] <= budget_bpb + 1e-6
            for st in by_seq.values()
        )

    def _set_comp(tmap: dict[int, tuple[int, int]], il: int, role: str, tid: int) -> None:
        tk, tv = tmap[il]
        tmap[il] = (tid, tv) if role == "k" else (tk, tid)

    def _get_comp(tmap: dict[int, tuple[int, int]], il: int, role: str) -> int:
        return tmap[il][0] if role == "k" else tmap[il][1]

    ranked = sorted(
        [(il, role) for il in kv_layers for role in ("k", "v")],
        key=lambda ir: _delta(ir[0], ir[1]),
        reverse=True,
    )

    tmap: dict[int, tuple[int, int]] = {
        il: (t_iq4 if not _is_safe(il, "k") else t_sph2, t_iq4 if not _is_safe(il, "v") else t_sph2)
        for il in kv_layers
    }
    if not _fits(tmap):
        tmap = {il: (t_sph2, t_sph2) for il in kv_layers}
        for il, role in ranked:
            if not _is_safe(il, role):
                prev = _get_comp(tmap, il, role)
                _set_comp(tmap, il, role, t_iq4)
                if not _fits(tmap):
                    _set_comp(tmap, il, role, prev)

    for il, role in ranked:
        if _is_safe(il, role):
            prev = _get_comp(tmap, il, role)
            _set_comp(tmap, il, role, t_sph3)
            if not _fits(tmap):
                _set_comp(tmap, il, role, prev)

    by_seq = compute_skv_effective_bpb(
        layout,
        tmap,
        sliding_layers=sliding_layers,
        seq_lens=eval_seq_lens,
        sliding_window=sliding_window,
        ubatch_pad=ubatch_pad,
    )
    for skey, st in by_seq.items():
        if st["effective_bpb"] > budget_bpb + 1e-6 or st["sandrune_padded_bpb"] > budget_bpb + 1e-6:
            raise ValueError(
                f"selective_35b exceeded budget {budget_bpb} at seq={skey}: "
                f"exact={st['effective_bpb']}, padded={st['sandrune_padded_bpb']}"
            )
    return tmap, by_seq


def _default_rot_for_type(type_id: int, role: str, head_dim: int) -> int:
    if type_id in (GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"]):
        return min(128, head_dim)
    if type_id >= 0:
        return min(128, head_dim) if role == "k" else min(64, head_dim)
    return -1


def build_skv_policy(
    layout: ModelKVLayout,
    *,
    mode: str,
    n_rot_k: int = -1,
    n_rot_v: int = -1,
    type_k: str | None = None,
    type_v: str | None = None,
    sensitivity_json: Path | None = None,
    calib_path: Path | None = None,
    unsafe_type: str = "q8_0",
    safe_type: str = "iq4_nl",
    unsafe_v_type: str | None = None,
    safe_v_type: str | None = None,
    protect_full_layer: bool = False,
    test_fixture_scales: bool = False,
    attach_identity_scales: bool = False,
    include_rademacher: bool = True,
    force_rademacher_iq4: bool = False,
    sliding_layers: Iterable[int] = (),
    sliding_window: int = 256,
    eval_seq_lens: tuple[int, ...] = (4096, 8192, 16384),
    budget_bpb: float = 3.50,
    seed: int = 2026,
) -> SKVPolicy:
    """Build an SKVPolicy object for identity, rht_equil, asym_iq4_sph3, selective_35b, or sensitivity_mixed."""
    calib_map = _load_calib_scales(calib_path)
    sens_map: dict[tuple[int, str], bool] = {}
    unsafe_layers: set[int] = set()
    sel35_tmap: dict[int, tuple[int, int]] = {}

    if mode in ("sensitivity_mixed", "selective_35b"):
        if sensitivity_json is None:
            raise ValueError(f"{mode} mode requires --sensitivity-json")
        sdata = json.loads(sensitivity_json.read_text(encoding="utf-8"))
        if mode == "sensitivity_mixed":
            for _comp_key, entry in sdata.get("components", {}).items():
                il = int(entry["layer_idx"])
                role = str(entry["role"]).lower()
                is_safe = bool(entry["safe"])
                sens_map[(il, role)] = is_safe
                if not is_safe:
                    unsafe_layers.add(il)
        else:
            sel35_tmap, _ = _select_selective_35b_types(
                layout,
                sdata,
                sliding_layers=sliding_layers,
                sliding_window=sliding_window,
                eval_seq_lens=eval_seq_lens,
                budget_bpb=budget_bpb,
            )

    tk_unsafe = parse_ggml_type(unsafe_type)
    tk_safe = parse_ggml_type(safe_type)
    tv_unsafe = parse_ggml_type(unsafe_v_type) if unsafe_v_type else tk_unsafe
    tv_safe = parse_ggml_type(safe_v_type) if safe_v_type else tk_safe
    tk_override = parse_ggml_type(type_k) if type_k else -1
    tv_override = parse_ggml_type(type_v) if type_v else -1

    layers: list[LayerPolicy] = []
    any_type_or_rot = False
    any_equil = False

    for il in range(layout.n_layer):
        if not layout.has_kv(il):
            layers.append(LayerPolicy())
            continue

        hkv = layout.n_head_kv_per_layer[il]
        dk = layout.head_dim_k
        dv = layout.head_dim_v
        lp = LayerPolicy(n_rot_k=n_rot_k, n_rot_v=n_rot_v)

        if mode == "identity":
            lp.n_rot_k = -1
            lp.n_rot_v = -1
            lp.n_head_kv_k, lp.head_dim_k = hkv, dk
            lp.n_head_kv_v, lp.head_dim_v = hkv, dv
            lp.d_k = [1.0] * (hkv * dk)
            lp.d_v = [1.0] * (hkv * dv)
        elif mode in ("rht_equil", "sensitivity_mixed", "asym_iq4_sph3", "selective_35b"):
            if mode == "rht_equil":
                lp.type_k = tk_override
                lp.type_v = tv_override
            elif mode == "asym_iq4_sph3":
                lp.type_k = GGML_TYPE_IDS["iq4_nl"]
                lp.type_v = GGML_TYPE_IDS["sph3_kv"]
                if lp.n_rot_k < 0:
                    lp.n_rot_k = _default_rot_for_type(lp.type_k, "k", dk)
                if lp.n_rot_v < 0:
                    lp.n_rot_v = _default_rot_for_type(lp.type_v, "v", dv)
            elif mode == "selective_35b":
                lp.type_k, lp.type_v = sel35_tmap[il]
                if lp.n_rot_k < 0:
                    lp.n_rot_k = _default_rot_for_type(lp.type_k, "k", dk)
                if lp.n_rot_v < 0:
                    lp.n_rot_v = _default_rot_for_type(lp.type_v, "v", dv)
            elif mode == "sensitivity_mixed":
                if protect_full_layer:
                    k_safe = il not in unsafe_layers
                    v_safe = il not in unsafe_layers
                else:
                    k_safe = sens_map.get((il, "k"), False)
                    v_safe = sens_map.get((il, "v"), False)
                lp.type_k = tk_safe if k_safe else tk_unsafe
                lp.type_v = tv_safe if v_safe else tv_unsafe

            need_scales_default = mode in ("rht_equil", "asym_iq4_sph3", "selective_35b")
            # Attach scales if supplied by calib, requested fixture, or identity scales
            for role, dim, rtype in (("k", dk, lp.type_k), ("v", dv, lp.type_v)):
                is_spherical = rtype in (GGML_TYPE_IDS["sph3_kv"], GGML_TYPE_IDS["sph2_kv"])
                if mode in ("asym_iq4_sph3", "selective_35b"):
                    use_rademacher = include_rademacher and (is_spherical or force_rademacher_iq4)
                else:
                    use_rademacher = include_rademacher

                n_elem = hkv * dim
                raw_scales = calib_map.get((il, role))
                if raw_scales is not None:
                    scales = _validate_scales(raw_scales, n_elem, il, role)
                    if use_rademacher:
                        signs = _rademacher_signs(il, role, hkv, dim, seed)
                        scales = [s * sg for s, sg in zip(scales, signs)]
                elif test_fixture_scales:
                    scales = _fixture_scales(il, role, hkv, dim, seed, use_rademacher)
                elif attach_identity_scales or need_scales_default:
                    if need_scales_default and not calib_map and not test_fixture_scales and not attach_identity_scales:
                        raise ValueError(f"{mode} requires --calib-path, --test-fixture-scales, or --attach-identity-scales")
                    signs = _rademacher_signs(il, role, hkv, dim, seed) if use_rademacher else [1.0] * n_elem
                    scales = list(signs)
                else:
                    scales = []

                if scales:
                    if role == "k":
                        lp.n_head_kv_k, lp.head_dim_k, lp.d_k = hkv, dim, scales
                    else:
                        lp.n_head_kv_v, lp.head_dim_v, lp.d_v = hkv, dim, scales
        else:
            raise ValueError(f"Unknown export mode: {mode}")

        if lp.type_k >= 0 or lp.type_v >= 0 or lp.n_rot_k >= 0 or lp.n_rot_v >= 0:
            any_type_or_rot = True
        if lp.d_k or lp.d_v:
            any_equil = True
        layers.append(lp)

    flags = (1 if any_type_or_rot else 0) | (2 if any_equil else 0)
    return SKVPolicy(version=SKVP_VERSION, flags=flags, layers=layers)


def build_layer_type_policy(
    layout: ModelKVLayout,
    layer_types: dict[int, int],
    *,
    seed: int = 2026,
    attach_scales: bool = True,
) -> SKVPolicy:
    """Build an SKVP policy from an explicit per-layer ggml type map.

    Used by the serve KV-policy planner for vendor-scoped selective policies
    (for example iq4_nl on full-attention layers and sph3_kv elsewhere). Each
    listed KV layer gets the same type for K and V; unlisted or non-KV layers
    inherit the runtime default (-1). When ``attach_scales`` is set, deterministic
    in-range equilibration scales are attached so the policy exercises the
    equilibration path; they are planning fixtures, not calibrated values.
    """
    layers: list[LayerPolicy] = []
    any_type_or_rot = False
    any_equil = False
    for il in range(layout.n_layer):
        if not layout.has_kv(il) or il not in layer_types:
            layers.append(LayerPolicy())
            continue
        tid = int(layer_types[il])
        if tid not in ID_TO_GGML_TYPE or tid < 0:
            raise ValueError(f"Unsupported ggml_type id {tid} for layer {il}")
        hkv = layout.n_head_kv_per_layer[il]
        dk = layout.head_dim_k
        dv = layout.head_dim_v
        lp = LayerPolicy(
            type_k=tid,
            type_v=tid,
            n_rot_k=_default_rot_for_type(tid, "k", dk),
            n_rot_v=_default_rot_for_type(tid, "v", dv),
        )
        any_type_or_rot = True
        if attach_scales:
            lp.n_head_kv_k, lp.head_dim_k = hkv, dk
            lp.n_head_kv_v, lp.head_dim_v = hkv, dv
            lp.d_k = _fixture_scales(il, "k", hkv, dk, seed, True)
            lp.d_v = _fixture_scales(il, "v", hkv, dv, seed, True)
            any_equil = True
        layers.append(lp)
    flags = (1 if any_type_or_rot else 0) | (2 if any_equil else 0)
    return SKVPolicy(version=SKVP_VERSION, flags=flags, layers=layers)


def write_skv(policy: SKVPolicy, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(_HEADER_STRUCT.pack(SKVP_MAGIC, policy.version, len(policy.layers), policy.flags))
        for lp in policy.layers:
            f.write(
                _LAYER_STRUCT.pack(
                    lp.type_k,
                    lp.type_v,
                    lp.n_rot_k,
                    lp.n_rot_v,
                    lp.n_head_kv_k,
                    lp.head_dim_k,
                    lp.n_head_kv_v,
                    lp.head_dim_v,
                )
            )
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

    off = _HEADER_STRUCT.size
    layers: list[LayerPolicy] = []
    for il in range(n_layer):
        if off + _LAYER_STRUCT.size > len(data):
            raise ValueError(f"Truncated SKVP layer {il} header in {path}")
        tk, tv, rk, rv, hkv_k, dk, hkv_v, dv = _LAYER_STRUCT.unpack_from(data, off)
        off += _LAYER_STRUCT.size
        if tk not in ID_TO_GGML_TYPE or tv not in ID_TO_GGML_TYPE:
            raise ValueError(f"Invalid type ({tk}, {tv}) at layer {il} in {path}")
        if rk < -1 or rv < -1:
            raise ValueError(f"Invalid n_rot ({rk}, {rv}) at layer {il} in {path}")

        n_dk = hkv_k * dk
        n_dv = hkv_v * dv
        d_k: list[float] = []
        d_v: list[float] = []
        if n_dk > 0:
            need = n_dk * 4
            if off + need > len(data):
                raise ValueError(f"Truncated d_k at layer {il} in {path}")
            d_k = list(struct.unpack_from(f"<{n_dk}f", data, off))
            _validate_scales(d_k, n_dk, il, "d_k")
            off += need
        if n_dv > 0:
            need = n_dv * 4
            if off + need > len(data):
                raise ValueError(f"Truncated d_v at layer {il} in {path}")
            d_v = list(struct.unpack_from(f"<{n_dv}f", data, off))
            _validate_scales(d_v, n_dv, il, "d_v")
            off += need

        layers.append(
            LayerPolicy(
                type_k=tk,
                type_v=tv,
                n_rot_k=rk,
                n_rot_v=rv,
                n_head_kv_k=hkv_k,
                head_dim_k=dk,
                n_head_kv_v=hkv_v,
                head_dim_v=dv,
                d_k=d_k,
                d_v=d_v,
            )
        )

    if off != len(data):
        raise ValueError(f"Trailing {len(data) - off} bytes in {path}")

    any_type_or_rot = any(
        lp.type_k != -1 or lp.type_v != -1 or lp.n_rot_k != -1 or lp.n_rot_v != -1
        for lp in layers
    )
    any_equil = any(bool(lp.d_k or lp.d_v) for lp in layers)
    expected_flags = (1 if any_type_or_rot else 0) | (2 if any_equil else 0)
    if flags != expected_flags:
        raise ValueError(
            f"SKVP flags mismatch in {path}: got {flags}, expected {expected_flags}"
        )

    return SKVPolicy(version=version, flags=flags, layers=layers)


def validate_skv(path: Path, expected_layout: ModelKVLayout | None = None) -> dict[str, object]:
    pol = read_skv(path)
    if expected_layout is not None and len(pol.layers) != expected_layout.n_layer:
        raise ValueError(f"n_layer {len(pol.layers)} != {expected_layout.n_layer}")
    kv_count = 0
    equil_count = 0
    type_k_hist: dict[str, int] = {}
    type_v_hist: dict[str, int] = {}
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
        if lp.type_k >= 0 or lp.type_v >= 0 or lp.d_k or lp.d_v:
            kv_count += 1
        if lp.d_k or lp.d_v:
            equil_count += 1
        tk_name = ID_TO_GGML_TYPE[lp.type_k]
        tv_name = ID_TO_GGML_TYPE[lp.type_v]
        type_k_hist[tk_name] = type_k_hist.get(tk_name, 0) + 1
        type_v_hist[tv_name] = type_v_hist.get(tv_name, 0) + 1
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "version": pol.version,
        "flags": pol.flags,
        "n_layer": len(pol.layers),
        "active_layers": kv_count,
        "equil_layers": equil_count,
        "type_k_hist": type_k_hist,
        "type_v_hist": type_v_hist,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export and validate Sandrune SKVP v1 KV policies")
    p.add_argument(
        "--mode",
        choices=["identity", "rht_equil", "asym_iq4_sph3", "selective_35b", "sensitivity_mixed", "validate"],
        required=True,
    )
    p.add_argument("-o", "--output", type=Path, help="Output .skv path (or input path in validate mode)")
    p.add_argument("--gguf", type=Path, help="GGUF model to inspect per-layer KV geometry from")
    p.add_argument("--n-layers", type=int, default=0)
    p.add_argument("--kv-layers", type=str, default="", help="Comma-separated KV layer indices")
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
    p.add_argument("--sliding-layers", type=str, default="", help="Comma-separated SWA layer indices")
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

    if layout is None:
        raise SystemExit("Must pass --gguf or --n-layers")
    if args.output is None:
        raise SystemExit("--output is required")

    sliding_layers = [int(x) for x in args.sliding_layers.split(",") if x.strip()] if args.sliding_layers else []
    eval_seq_lens = tuple(int(x) for x in args.eval_seq_lens.split(",") if x.strip())

    policy = build_skv_policy(
        layout,
        mode=args.mode,
        n_rot_k=args.n_rot_k,
        n_rot_v=args.n_rot_v,
        type_k=args.type_k,
        type_v=args.type_v,
        sensitivity_json=args.sensitivity_json,
        calib_path=args.calib_path,
        unsafe_type=args.unsafe_type,
        safe_type=args.safe_type,
        unsafe_v_type=args.unsafe_v_type,
        safe_v_type=args.safe_v_type,
        protect_full_layer=args.protect_full_layer,
        test_fixture_scales=args.test_fixture_scales,
        attach_identity_scales=args.attach_identity_scales,
        include_rademacher=not args.no_rademacher,
        force_rademacher_iq4=args.force_rademacher_iq4,
        sliding_layers=sliding_layers,
        sliding_window=args.sliding_window,
        eval_seq_lens=eval_seq_lens,
        budget_bpb=args.budget_bpb,
        seed=args.seed,
    )
    write_skv(policy, args.output)
    summary = validate_skv(args.output, layout)
    tmap = {
        il: (lp.type_k, lp.type_v)
        for il, lp in enumerate(policy.layers)
        if layout.has_kv(il) and lp.type_k >= 0 and lp.type_v >= 0
    }
    if tmap and all(tk in _TYPE_SIZE_INFO and tv in _TYPE_SIZE_INFO for tk, tv in tmap.values()):
        summary["effective_bpb_by_seq_len"] = compute_skv_effective_bpb(
            layout,
            tmap,
            sliding_layers=sliding_layers,
            seq_lens=eval_seq_lens,
            sliding_window=args.sliding_window,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
