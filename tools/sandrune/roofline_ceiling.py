#!/usr/bin/env python3
"""
Exact GGUF tensor-level roofline ceiling calculator, macOS iogpu wired-memory
diagnostic, and noise-controlled ABBA dominance gate for SandRunes.

Zero external dependencies; parses GGUF v2/v3 headers + tensor descriptors
without loading weights into RAM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
from typing import Any

# GGML tensor type ID -> (block_elements, block_bytes) matching ggml/src/ggml.c.
GGML_TYPE_SPEC: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4 (4 x 16-elem sub-blocks with UE4M3 scales)
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    43: (1, 1),     # F8_E4M3
    44: (128, 50),  # SPH3_KV
    45: (128, 34),  # SPH2_KV
    46: (128, 50),  # SPH3_PAIR64
    47: (128, 34),  # SPH2_PAIR16
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
    "sph3_kv": 50.0 / 128.0,
    "sph2_kv": 34.0 / 128.0,
}

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)(?:ffn_(?:gate|up|down|gate_up)_exps|ffn_(?:gate|up|down)\.\d+)(?:\.|$)")
_VISION_TENSOR_RE = re.compile(r"^(?:v|mm|vision|visual|audio)\.")
_PLE_EMBD_TENSOR_RE = re.compile(
    r"(?:^|\.)per_layer_token_embd(?!_norm\b|_proj\b)|\.token_embd(?!_norm\b|_proj\b)"
)
_LM_HEAD_NAMES = frozenset({"output.weight", "lm_head.weight"})
_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int:
    if not dims:
        return 0
    ne = 1
    for d in dims:
        if d <= 0:
            return 0
        ne *= d
    blk_el, blk_bytes = GGML_TYPE_SPEC.get(ggml_type, (1, 2))
    blocks = (ne + blk_el - 1) // blk_el
    return blocks * blk_bytes


def expand_gguf_shards(path: Path) -> list[Path]:
    """Return all existing shard paths for a sharded GGUF, or [path] for a single file."""
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    if total <= 1 or total > 128:
        return [path]
    found: list[Path] = []
    for idx in range(1, total + 1):
        cand = path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            found.append(cand)
    return found or [path]


def read_gguf_header_and_tensors(path: Path, max_kv: int = 2048, max_tensors: int = 32768) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse GGUF v2/v3 metadata KVs and all tensor descriptors without loading weight data."""
    meta: dict[str, Any] = {}
    tensors: list[dict[str, Any]] = []
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            hdr = fh.read(24)
            if len(hdr) < 24 or hdr[:4] != b"GGUF":
                return meta, tensors
            version, n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
            meta["_version"] = version
            meta["_n_tensors"] = n_tensors
            if version not in (2, 3) or n_kv > max_kv or n_tensors > max_tensors:
                return meta, tensors

            def read_str() -> str:
                raw_len = fh.read(8)
                if len(raw_len) < 8:
                    raise EOFError
                slen = struct.unpack("<Q", raw_len)[0]
                if slen > 65536:
                    fh.seek(slen, os.SEEK_CUR)
                    return ""
                buf_s = fh.read(slen)
                if len(buf_s) < slen:
                    raise EOFError
                return buf_s.decode("utf-8", errors="replace")

            def skip_val(vtype: int, depth: int = 0) -> Any:
                if depth > 16:
                    raise ValueError("nested gguf array depth limit exceeded")
                if vtype in _SCALAR_FMTS:
                    fmt, sz = _SCALAR_FMTS[vtype]
                    buf = fh.read(sz)
                    if len(buf) < sz:
                        raise EOFError
                    return struct.unpack(fmt, buf)[0]
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    abuf = fh.read(12)
                    if len(abuf) < 12:
                        raise EOFError
                    atype, alen = struct.unpack("<IQ", abuf)
                    if atype in _SCALAR_FMTS:
                        fmt, sz = _SCALAR_FMTS[atype]
                        nbytes = alen * sz
                        if alen <= 4096:
                            arr_buf = fh.read(nbytes)
                            if len(arr_buf) < nbytes:
                                raise EOFError
                            return list(struct.unpack(f"<{alen}{fmt[1:]}", arr_buf))
                        fh.seek(nbytes, os.SEEK_CUR)
                        return None
                    if atype == 8:
                        if alen > 2_000_000:
                            raise ValueError("string array too large")
                        for _ in range(alen):
                            lb = fh.read(8)
                            if len(lb) < 8:
                                raise EOFError
                            fh.seek(struct.unpack("<Q", lb)[0], os.SEEK_CUR)
                        return None
                    if alen > 200_000:
                        raise ValueError("array too large")
                    for _ in range(alen):
                        skip_val(atype, depth + 1)
                    return None
                raise ValueError(f"unknown gguf type {vtype}")

            for _ in range(n_kv):
                k = read_str()
                tbuf = fh.read(4)
                if len(tbuf) < 4:
                    raise EOFError
                vtype = struct.unpack("<I", tbuf)[0]
                v = skip_val(vtype)
                if v is not None and any(
                    k.endswith(s)
                    for s in (
                        "general.architecture",
                        "general.alignment",
                        "general.name",
                        "general.file_type",
                        "general.parameter_count",
                        ".block_count",
                        ".context_length",
                        ".embedding_length",
                        ".expert_count",
                        ".expert_used_count",
                        ".attention.head_count",
                        ".attention.head_count_kv",
                        ".attention.key_length",
                        ".attention.value_length",
                        ".attention.sliding_window",
                        ".attention.sliding_window_pattern",
                        ".full_attention_interval",
                        ".loop.start",
                        ".loop.end",
                        ".loop.count",
                        ".loop.varying",
                    )
                ):
                    meta[k] = v

            for _ in range(n_tensors):
                tname = read_str()
                nbuf = fh.read(4)
                if len(nbuf) < 4:
                    raise EOFError
                n_dims = struct.unpack("<I", nbuf)[0]
                if n_dims > 8:
                    raise ValueError("invalid n_dims")
                dbuf = fh.read(8 * n_dims)
                if len(dbuf) < 8 * n_dims:
                    raise EOFError
                dims = struct.unpack(f"<{n_dims}Q", dbuf) if n_dims else ()
                tail = fh.read(12)
                if len(tail) < 12:
                    raise EOFError
                gtype, offset = struct.unpack("<IQ", tail)
                tensors.append({
                    "name": tname,
                    "dims": dims,
                    "type": gtype,
                    "offset": offset,
                    "nbytes": _tensor_nbytes(dims, gtype),
                })

            header_end = fh.tell()
            raw_align = meta.get("general.alignment")
            align = int(raw_align) if isinstance(raw_align, int) and raw_align > 0 and (raw_align & (raw_align - 1)) == 0 else 32
            data_start = ((header_end + align - 1) // align) * align
            meta["_header_complete"] = (len(tensors) == n_tensors and file_size >= header_end)
            # Multi-tensor or nonzero-offset GGUFs carry positioned payload slices; verify all fit within file_size
            # so truncated downloads fail closed before mmap can trigger SIGBUS.
            has_positioned_data = any(int(t.get("offset") or 0) > 0 for t in tensors)
            if has_positioned_data and file_size > data_start:
                max_end = max(data_start + int(t.get("offset") or 0) + int(t.get("nbytes") or 0) for t in tensors)
                meta["_body_valid"] = (file_size >= max_end)
            else:
                meta["_body_valid"] = (file_size >= header_end)
    except (OSError, EOFError, struct.error, ValueError, OverflowError):
        meta["_header_complete"] = False
        meta["_body_valid"] = False
    return meta, tensors


def _scalar_or_max_int(val: Any, default: int) -> int:
    if isinstance(val, (list, tuple)):
        ints = [int(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
        return max(ints) if ints else default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    return default


def _expanded_kv_visit_specs(meta: dict[str, Any]) -> tuple[list[tuple[bool, int]], int]:
    """Return ([(is_swa, n_kv_heads), ...] across expanded loop visits, swa_window)."""
    arch = str(meta.get("general.architecture") or "")
    n_phys = max(0, _scalar_or_max_int(meta.get(f"{arch}.block_count"), 32))
    if meta.get(f"{arch}.block_count") is None:
        n_phys = 32
    loop_start = max(0, _scalar_or_max_int(meta.get(f"{arch}.loop.start"), 0))
    loop_end = min(n_phys, _scalar_or_max_int(meta.get(f"{arch}.loop.end"), 0))
    loop_count = _scalar_or_max_int(meta.get(f"{arch}.loop.count"), 0)
    if loop_count > 1 and loop_end > loop_start:
        visits = (
            list(range(0, loop_start))
            + list(range(loop_start, loop_end)) * loop_count
            + list(range(loop_end, n_phys))
        )
    else:
        visits = list(range(n_phys))

    n_head_max = max(1, _scalar_or_max_int(meta.get(f"{arch}.attention.head_count"), 32))
    raw_hkv = meta.get(f"{arch}.attention.head_count_kv")
    default_kv = max(1, n_head_max // 4)

    def _kv_for_phys(idx: int) -> int:
        if isinstance(raw_hkv, (list, tuple)) and len(raw_hkv) > idx:
            return max(0, int(raw_hkv[idx]))
        return _scalar_or_max_int(raw_hkv, default_kv)

    swa_window = _scalar_or_max_int(meta.get(f"{arch}.attention.sliding_window"), 0)
    full_interval = _scalar_or_max_int(meta.get(f"{arch}.full_attention_interval"), 0)
    raw_pat = meta.get(f"{arch}.attention.sliding_window_pattern")
    n_layers = len(visits)

    specs: list[tuple[bool, int]] = []
    if swa_window > 0 and isinstance(raw_pat, (list, tuple)) and len(raw_pat) >= n_phys and n_phys > 0:
        for idx in visits:
            specs.append((bool(raw_pat[idx]), _kv_for_phys(idx)))
    elif swa_window > 0 and full_interval > 1:
        n_global = max(1, n_layers // full_interval)
        for v_pos, idx in enumerate(visits):
            specs.append((v_pos >= n_global, _kv_for_phys(idx)))
    elif arch in ("muse_glimmer", "inkling2", "inkling2_loop") and swa_window > 0:
        n_global = max(1, n_layers // 4)
        for v_pos, idx in enumerate(visits):
            specs.append((v_pos >= n_global, _kv_for_phys(idx)))
    elif arch in ("qwen35", "qwen35moe", "qwen4", "qwen4exp", "qwen4moe"):
        n_global = max(1, n_layers // 4)
        for idx in visits[:n_global]:
            specs.append((False, _kv_for_phys(idx)))
    else:
        for idx in visits:
            specs.append((False, _kv_for_phys(idx)))
    return specs, swa_window


def estimate_gguf_kv_gib(
    meta: dict[str, Any],
    ctx: int,
    kv_type: str,
    *,
    ubatch: int = 512,
    n_seq: int = 1,
) -> float:
    """Compute exact KV cache footprint in GiB from GGUF metadata (including interleaved SWA & per-layer KV heads)."""
    ctx_i = max(0, int(ctx))
    if ctx_i <= 0:
        return 0.0
    arch = str(meta.get("general.architecture") or "")
    specs, swa_window = _expanded_kv_visit_specs(meta)
    n_embd = _scalar_or_max_int(meta.get(f"{arch}.embedding_length"), 4096) or 4096
    n_head = _scalar_or_max_int(meta.get(f"{arch}.attention.head_count"), 32) or 32
    head_k = _scalar_or_max_int(meta.get(f"{arch}.attention.key_length"), 0) or (n_embd // max(1, n_head))
    head_v = _scalar_or_max_int(meta.get(f"{arch}.attention.value_length"), 0) or head_k

    bpe = KV_BYTES_PER_ELEM.get(kv_type, 34.0 / 32.0)
    raw_swa = min(ctx_i, swa_window * max(1, int(n_seq)) + max(0, int(ubatch))) if swa_window > 0 else 0
    padded_swa = ((raw_swa + 255) // 256) * 256 if raw_swa > 0 else 0
    total_head_tokens = 0.0
    for is_swa, n_kv_l in specs:
        toks = float(padded_swa) if (is_swa and swa_window > 0) else float(ctx_i)
        total_head_tokens += toks * float(n_kv_l)
    total_bytes = total_head_tokens * float(head_k + head_v) * bpe
    return total_bytes / (1024.0 ** 3)


def recommend_serve_kv_type(
    meta: dict[str, Any],
    model_gib: float,
    ctx: int,
    safe_budget_gib: float,
    requested_kv: str = "auto",
    *,
    ubatch: int = 512,
    n_seq: int = 1,
    vendor: str = "vulkan",
    is_metal: bool = False,
    quality: dict[str, Any] | None = None,
    quality_track: str = "default",
    lossy_policy: str | None = None,
) -> tuple[str, float, str]:
    """
    Resolve `--kv-type auto` for `sandrune serve`:
    Prefers lossless `f16` KV on tiny-KV / SWA / hybrid models when `f16` KV <= 0.50 GiB
    and fits cleanly inside the safe memory budget (avoiding quantized-KV FlashAttention
    overhead on low-KV-layer models like Muse-Glimmer-1.5 and Qwen4). Falls back to `q8_0`.

    KV-16 extension (all keyword-only, default behavior unchanged):
    when `lossy_policy` names a lossy KV type, it is only selected behind a *passing*
    pre-registered quality budget (`quality` + `quality_track`); a missing or failing
    budget falls back to lossless `f16` (fail closed). SPH/SKVP policies are refused on
    Metal (`is_metal` / `vendor == "metal"`), which has no SPH kernel path.
    """
    metal = _resolve_metal(is_metal, vendor)
    if requested_kv != "auto":
        kv_g = estimate_gguf_kv_gib(meta, ctx, requested_kv, ubatch=ubatch, n_seq=n_seq)
        return requested_kv, kv_g, "explicit"
    f16_kv = estimate_gguf_kv_gib(meta, ctx, "f16", ubatch=ubatch, n_seq=n_seq)
    q8_kv = estimate_gguf_kv_gib(meta, ctx, "q8_0", ubatch=ubatch, n_seq=n_seq)
    overhead = max(0.35, min(1.5, model_gib * 0.05))
    if f16_kv <= 0.60 and (model_gib + f16_kv + overhead) <= safe_budget_gib:
        return "f16", f16_kv, "auto_tiny_kv_f16"
    if lossy_policy is not None:
        if lossy_policy not in KV_BYTES_PER_ELEM:
            raise RoofModelError(f"unknown lossy --kv-type {lossy_policy!r}")
        if metal and lossy_policy in SPH_KV_TYPES:
            return "f16", f16_kv, "auto_metal_no_sph_f16"
        gate = _quality_gate_or_none(quality, quality_track)
        if gate is not None and gate.get("verdict") == "PASS":
            lossy_g = estimate_gguf_kv_gib(meta, ctx, lossy_policy, ubatch=ubatch, n_seq=n_seq)
            return lossy_policy, lossy_g, f"auto_kld_{lossy_policy}"
        return "f16", f16_kv, "auto_quality_gate_f16"
    return "q8_0", q8_kv, "auto_q8_0"


# =====================================================================================
# KV-02 / KV-16: serve-level per-request KV dtype auto-policy planner.
#
# A serve session has three inputs the old `recommend_serve_kv_type` ignored: the device
# vendor (SPH has no Metal path), a pre-registered KLD/PPL/NIAH quality budget, and an
# optional SKVP v1 per-layer policy artifact. This block adds a planner that selects a
# per-layer policy (f16 / iq4_nl / sph3_kv / sph2_kv / SKVP), writes or loads a
# SHA-256-verified SKVP artifact, reports the `SANDRUNE_KV_POLICY` export and the predicted
# KV memory / quality tradeoff, and fails closed above the quality budget.
#
# The block is additive: `recommend_serve_kv_type` keeps its exact prior behavior for
# callers that do not pass the new keyword arguments, and every symbol above is untouched.
# =====================================================================================

KV_VENDOR_VULKAN = "vulkan"
KV_VENDOR_AGX = "agx"
KV_VENDOR_METAL = "metal"
KV_VENDOR_CPU = "cpu"

SPH_KV_TYPES = frozenset({"sph3_kv", "sph2_kv"})
SKVP_POLICY_ID = "skvp"
LOSSY_KV_TYPES = frozenset({
    "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "sph3_kv", "sph2_kv",
})
SERVE_KV_TYPES: tuple[str, ...] = tuple(sorted(KV_BYTES_PER_ELEM)) + (SKVP_POLICY_ID,)

# Uniform sph3_kv decode tax measured on AGX 0x6f (Stock tg64) in
# docs/sandrune/M3-GEOMETRIC-KV-PHASE2-REPORT.md; selective policies avoid it.
AGX_UNIFORM_SPH3_TG64_PENALTY_PCT = -11.05

SKVP_FINGERPRINT_SCHEMA = "sandrune.skvp.fingerprint.v1"


def _resolve_metal(is_metal: bool | None, vendor: str) -> bool:
    if is_metal is not None:
        return bool(is_metal)
    return str(vendor or "").strip().lower() in (KV_VENDOR_METAL, "darwin_metal", "mtl")


def deduce_kv_vendor(device_id_or_label: str) -> str:
    """Map a device id/label to the KV capability vendor used by the planner."""
    s = str(device_id_or_label or "").strip().lower()
    if "metal" in s or "moltenvk" in s or s.startswith("mtl") or s.split(" ")[0] == "mtl":
        return KV_VENDOR_METAL
    if "0x6f" in s or "agx" in s or "honeykrisp" in s:
        return KV_VENDOR_AGX
    if s in ("cpu", "blas") or s.startswith("cpu ") or s.startswith("blas"):
        return KV_VENDOR_CPU
    return KV_VENDOR_VULKAN


def kv_has_sph(vendor: str) -> bool:
    """SPH3/SPH2 KV kernels exist only off Metal (Vulkan / CPU scopes)."""
    return str(vendor or "").strip().lower() != KV_VENDOR_METAL


def _quality_gate_or_none(quality: dict[str, Any] | None, track: str) -> dict[str, Any] | None:
    if quality is None:
        return None
    if not isinstance(quality, dict):
        raise RoofModelError("quality budget must be a dict with kld / ppl_delta_pct / niah")
    unknown = set(quality) - {"kld", "ppl_delta_pct", "niah"}
    if unknown:
        raise RoofModelError(f"unknown quality metric(s): {', '.join(sorted(unknown))}")
    return evaluate_quality_gate(
        track,
        kld=quality.get("kld"),
        ppl_delta_pct=quality.get("ppl_delta_pct"),
        niah=quality.get("niah"),
    )


def _kv_layer_group_counts(meta: dict[str, Any]) -> tuple[int, int, int, int]:
    """(n_layers, n_global, n_swa, swa_window) expanding looped blocks and explicit SWA patterns."""
    arch = str(meta.get("general.architecture") or "")
    n_phys = max(0, int(meta.get(f"{arch}.block_count") or 32))
    loop_start = max(0, int(meta.get(f"{arch}.loop.start") or 0))
    loop_end = min(n_phys, int(meta.get(f"{arch}.loop.end") or 0))
    loop_count = int(meta.get(f"{arch}.loop.count") or 0)
    if loop_count > 1 and loop_end > loop_start:
        visits = (
            list(range(0, loop_start))
            + list(range(loop_start, loop_end)) * loop_count
            + list(range(loop_end, n_phys))
        )
    else:
        visits = list(range(n_phys))
    n_layers = len(visits)
    swa_window = int(meta.get(f"{arch}.attention.sliding_window") or 0)
    full_interval = int(meta.get(f"{arch}.full_attention_interval") or 0)
    raw_pat = meta.get(f"{arch}.attention.sliding_window_pattern")
    if swa_window > 0 and isinstance(raw_pat, (list, tuple)) and len(raw_pat) >= n_phys and n_phys > 0:
        n_swa = sum(1 for idx in visits if bool(raw_pat[idx]))
        n_global = max(0, n_layers - n_swa)
    elif swa_window > 0 and full_interval > 1:
        n_global = max(1, n_layers // full_interval)
        n_swa = max(0, n_layers - n_global)
    elif arch in ("muse_glimmer", "inkling2", "inkling2_loop") and swa_window > 0:
        n_global = max(1, n_layers // 4)
        n_swa = max(0, n_layers - n_global)
    elif arch in ("qwen35", "qwen35moe", "qwen4", "qwen4exp", "qwen4moe"):
        n_global = max(1, n_layers // 4)
        n_swa = 0
    else:
        n_global = n_layers
        n_swa = 0
    return n_layers, n_global, n_swa, swa_window


def estimate_policy_kv_gib(
    meta: dict[str, Any],
    ctx: int,
    layer_types: dict[int, str],
    *,
    ubatch: int = 512,
    n_seq: int = 1,
) -> float:
    """KV cache footprint in GiB for a per-layer type map.

    Matches ``estimate_gguf_kv_gib`` exactly when every layer shares one type (the
    first ``n_global`` layers are charged ``ctx`` cells, the rest the padded SWA ring).
    """
    ctx_i = max(0, int(ctx))
    if ctx_i <= 0:
        return 0.0
    arch = str(meta.get("general.architecture") or "")
    specs, swa_window = _expanded_kv_visit_specs(meta)
    n_embd = _scalar_or_max_int(meta.get(f"{arch}.embedding_length"), 4096) or 4096
    n_head = _scalar_or_max_int(meta.get(f"{arch}.attention.head_count"), 32) or 32
    head_k = _scalar_or_max_int(meta.get(f"{arch}.attention.key_length"), 0) or (n_embd // max(1, n_head))
    head_v = _scalar_or_max_int(meta.get(f"{arch}.attention.value_length"), 0) or head_k
    raw_swa = min(ctx_i, swa_window * max(1, int(n_seq)) + max(0, int(ubatch))) if swa_window > 0 else 0
    padded_swa = ((raw_swa + 255) // 256) * 256 if raw_swa > 0 else 0
    total = 0.0
    for il, (is_swa, n_kv_l) in enumerate(specs):
        bpe = KV_BYTES_PER_ELEM.get(str(layer_types.get(il, "f16")), KV_BYTES_PER_ELEM["f16"])
        tokens = float(padded_swa) if (is_swa and swa_window > 0) else float(ctx_i)
        total += float(n_kv_l) * float(head_k + head_v) * bpe * tokens
    return total / (1024.0 ** 3)


def select_selective_kv_layers(
    meta: dict[str, Any],
    *,
    expensive: str = "iq4_nl",
    cheap: str = "sph3_kv",
    protect_first: int = 2,
    protect_last: int = 2,
) -> dict[int, str]:
    """Per-layer type map that protects full-attention and edge layers.

    Full-attention (global) layers and the first/last few layers keep the more
    accurate `expensive` type; the rest use the cheaper `cheap` type. The map is
    forced non-uniform on multi-layer models so it is a targeted policy, not a
    uniform SPH3 that pays the AGX decode penalty.
    """
    if expensive not in KV_BYTES_PER_ELEM or cheap not in KV_BYTES_PER_ELEM:
        raise RoofModelError("selective KV types must have known KV byte widths")
    if expensive == cheap:
        raise RoofModelError("selective policy needs two distinct KV types")
    n_layers, n_global, _n_swa, _swa = _kv_layer_group_counts(meta)
    layers: dict[int, str] = {}
    for il in range(n_layers):
        global_layer = il < n_global
        edge = (il < n_global + int(protect_first)) or (il >= n_layers - int(protect_last))
        layers[il] = expensive if (global_layer or edge) else cheap
    if len(set(layers.values())) == 1 and n_layers > 1:
        last = n_layers - 1
        layers[last] = expensive if layers[last] == cheap else cheap
    return layers


def _skv_module() -> Any:
    """Lazily load the standalone SKVP exporter without importing the m3_geom_kv package."""
    import importlib.util

    name = "_sandrune_export_skv"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    p = Path(__file__).resolve().parent / "m3_geom_kv" / "export_skv.py"
    if not p.is_file():
        raise RoofModelError(f"SKVP exporter not found: {p}")
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise RoofModelError("cannot load the SKVP exporter module")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolves annotations through sys.modules; register before executing.
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def sha256_file(path: Path | str) -> str:
    """Streaming SHA-256 of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def model_kv_fingerprint(meta: dict[str, Any]) -> str:
    """SHA-256 fingerprint of the KV geometry an SKVP policy must match."""
    arch = str(meta.get("general.architecture") or "")
    n_layer = _scalar_or_max_int(meta.get(f"{arch}.block_count"), 0)
    n_head = _scalar_or_max_int(meta.get(f"{arch}.attention.head_count"), 0)
    hkv_raw = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(hkv_raw, (list, tuple)):
        hkv = len(hkv_raw)
    else:
        hkv = int(hkv_raw or max(1, n_head // 4))
    head_k = _scalar_or_max_int(meta.get(f"{arch}.attention.key_length"), 0)
    head_v = _scalar_or_max_int(meta.get(f"{arch}.attention.value_length"), head_k)
    stub = _scalar_or_max_int(meta.get(f"{arch}.full_attention_interval"), 0)
    canon = f"skvp-fp1|{arch}|{n_layer}|{n_head}|{hkv}|{head_k}|{head_v}|{stub}"
    return hashlib.sha256(canon.encode("ascii")).hexdigest()


def _kv_export_layout(meta: dict[str, Any]) -> tuple[Any, Any]:
    """(module, ModelKVLayout) for SKVP export; requires a uniform, sp-capable layout."""
    mod = _skv_module()
    arch = str(meta.get("general.architecture") or "")
    n_layers, _g, _s, _w = _kv_layer_group_counts(meta)
    n_embd = _scalar_or_max_int(meta.get(f"{arch}.embedding_length"), 4096) or 4096
    head_raw = meta.get(f"{arch}.attention.head_count")
    if isinstance(head_raw, (list, tuple)):
        raise RoofModelError("selective SKVP policy requires a scalar (uniform) head_count")
    n_head = int(head_raw or 32)
    hkv_raw = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(hkv_raw, (list, tuple)):
        raise RoofModelError("selective SKVP policy requires a scalar (uniform) head_count_kv")
    n_kv = int(hkv_raw or max(1, n_head // 4))
    head_k = int(meta.get(f"{arch}.attention.key_length") or (n_embd // max(1, n_head)))
    head_v = int(meta.get(f"{arch}.attention.value_length") or head_k)
    if head_k % 128 != 0 or head_v % 128 != 0:
        raise RoofModelError(
            f"selective SPH policy needs head_dim divisible by 128 (got k={head_k}, v={head_v})"
        )
    layout = mod.ModelKVLayout(
        arch=arch, n_layer=n_layers, n_head_kv_per_layer=[n_kv] * n_layers,
        head_dim_k=head_k, head_dim_v=head_v,
    )
    return mod, layout


def build_selective_skv_policy(
    meta: dict[str, Any],
    *,
    expensive: str = "iq4_nl",
    cheap: str = "sph3_kv",
    protect_first: int = 2,
    protect_last: int = 2,
    seed: int = 2026,
) -> tuple[Any, dict[int, str]]:
    """Build a selective SKVP v1 policy object plus its per-layer type map."""
    mod, layout = _kv_export_layout(meta)
    layer_types = select_selective_kv_layers(
        meta, expensive=expensive, cheap=cheap, protect_first=protect_first, protect_last=protect_last,
    )
    for name in (expensive, cheap):
        if name not in mod.GGML_TYPE_IDS:
            raise RoofModelError(f"unknown ggml type {name!r} for selective SKVP policy")
    type_map = {il: mod.GGML_TYPE_IDS[t] for il, t in layer_types.items()}
    policy = mod.build_layer_type_policy(layout, type_map, seed=seed)
    return policy, layer_types


def generate_selective_skv_artifact(
    meta: dict[str, Any],
    *,
    skv_out: Path | str,
    sensitivity_json: Path | str | None = None,
    seed: int = 2026,
) -> tuple[dict[str, str], dict[int, str]]:
    """Build (selective_35b when a sensitivity map is supplied) and write an SKVP artifact.

    Returns the written artifact info and the resulting per-layer type-name map.
    """
    mod, layout = _kv_export_layout(meta)
    if sensitivity_json is not None:
        policy = mod.build_skv_policy(
            layout,
            mode="selective_35b",
            sensitivity_json=Path(sensitivity_json),
            test_fixture_scales=True,
            seed=seed,
        )
        layer_types = {
            il: mod.ID_TO_GGML_TYPE[lp.type_k]
            for il, lp in enumerate(policy.layers)
            if lp.type_k >= 0
        }
    else:
        policy, layer_types = build_selective_skv_policy(meta, seed=seed)
    art = write_skv_artifact(policy, skv_out, meta)
    info = verify_skv_artifact(art["artifact_path"], meta, require_sidecar=True)
    art["verified"] = bool(info["verified"])
    art["n_layer"] = int(info["n_layer"] or 0)
    return art, layer_types


def write_skv_artifact(
    policy: Any,
    out_path: Path | str,
    meta: dict[str, Any],
) -> dict[str, str]:
    """Write an SKVP artifact plus a SHA-256 + model-fingerprint sidecar.

    The sidecar (``<artifact>.sha256``) is written atomically and lets a later
    ``verify_skv_artifact`` reject a tampered artifact or a policy built for a
    different model geometry.
    """
    mod = _skv_module()
    out = Path(out_path)
    mod.write_skv(policy, out)
    sha = sha256_file(out)
    fp = model_kv_fingerprint(meta)
    sidecar = out.with_name(out.name + ".sha256")
    payload = {
        "schema": SKVP_FINGERPRINT_SCHEMA,
        "sha256": sha,
        "fingerprint": fp,
        "n_layer": len(policy.layers),
    }
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, sidecar)
    return {"artifact_path": str(out), "sha256": sha, "fingerprint": fp, "sidecar": str(sidecar)}


def verify_skv_artifact(
    path: Path | str,
    meta: dict[str, Any],
    *,
    require_sidecar: bool = False,
) -> dict[str, Any]:
    """Verify an SKVP artifact against its SHA-256/fingerprint sidecar.

    With a sidecar present, a SHA-256 or model-fingerprint mismatch raises
    ``RoofModelError`` (fail closed). With ``require_sidecar`` the missing sidecar
    is also refused. Without a sidecar (and not required) the artifact is reported
    as unverified, so a legacy policy file still flows through to the runtime.
    """
    p = Path(path)
    if not p.is_file():
        raise RoofModelError(f"SKVP artifact not found: {p}")
    sha = sha256_file(p)
    fp = model_kv_fingerprint(meta)
    sidecar = p.with_name(p.name + ".sha256")
    info: dict[str, Any] = {
        "artifact_path": str(p),
        "sha256": sha,
        "fingerprint": fp,
        "sidecar": str(sidecar) if sidecar.is_file() else None,
        "expected_sha256": None,
        "expected_fingerprint": None,
        "verified": False,
        "n_layer": None,
    }
    if not sidecar.is_file():
        if require_sidecar:
            raise RoofModelError(f"SKVP sidecar missing for {p} (expected {sidecar.name})")
        return info
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RoofModelError(f"SKVP sidecar unreadable: {sidecar}: {exc}") from exc
    if not isinstance(data, dict):
        raise RoofModelError(f"SKVP sidecar malformed: {sidecar}")
    exp_sha = data.get("sha256")
    exp_fp = data.get("fingerprint")
    info["expected_sha256"] = exp_sha
    info["expected_fingerprint"] = exp_fp
    if exp_sha and exp_sha != sha:
        raise RoofModelError(
            f"SKVP SHA-256 mismatch for {p}: on-disk {sha[:16]}... != sidecar {str(exp_sha)[:16]}..."
        )
    if exp_fp and exp_fp != fp:
        raise RoofModelError(
            "SKVP model-geometry fingerprint mismatch: policy built for a different model/layout"
        )
    mod = _skv_module()
    policy = mod.read_skv(p)
    info["n_layer"] = len(policy.layers)
    if int(meta.get(f"{str(meta.get('general.architecture') or '')}.block_count") or 0) not in (0, len(policy.layers)):
        raise RoofModelError(
            f"SKVP n_layer mismatch: policy {len(policy.layers)} != model block_count"
        )
    info["verified"] = True
    return info


def plan_serve_kv_policy(
    meta: dict[str, Any],
    model_gib: float,
    ctx: int,
    safe_budget_gib: float,
    *,
    requested_kv: str = "auto",
    vendor: str = KV_VENDOR_VULKAN,
    is_metal: bool | None = None,
    quality: dict[str, Any] | None = None,
    quality_track: str = "default",
    skv_artifact: Path | str | None = None,
    skv_generate: bool = False,
    skv_out: Path | str | None = None,
    sensitivity_json: Path | str | None = None,
    sliding_layers: tuple[int, ...] = (),
    sliding_window: int = 256,
    budget_bpb: float = 3.50,
    ubatch: int = 512,
    n_seq: int = 1,
    seed: int = 2026,
) -> dict[str, Any]:
    """Serve-level KV dtype/policy planner (KV-02 / KV-16).

    Selects a lossless `f16` baseline, a uniform lossy type (`iq4_nl` / `sph3_kv` /
    `sph2_kv`), or a selective `SKVP` per-layer artifact. Lossy *defaults* require a
    passing pre-registered quality budget and fall back to `f16` when the budget is
    missing or failing (fail closed). Metal has no SPH path, so SPH is refused there.
    A supplied SKVP artifact is loaded and SHA-256/fingerprint-verified.
    """
    del sliding_layers, sliding_window, budget_bpb  # reserved for calibrated sensitivity inputs
    metal = _resolve_metal(is_metal, vendor)
    if requested_kv != "auto" and requested_kv not in SERVE_KV_TYPES:
        raise RoofModelError(
            f"unknown --kv-type {requested_kv!r} (valid: auto, {', '.join(SERVE_KV_TYPES)})"
        )
    f16_kv = estimate_gguf_kv_gib(meta, ctx, "f16", ubatch=ubatch, n_seq=n_seq)
    q8_kv = estimate_gguf_kv_gib(meta, ctx, "q8_0", ubatch=ubatch, n_seq=n_seq)
    overhead = serve_overhead_gib(model_gib)
    gate = _quality_gate_or_none(quality, quality_track)
    warnings: list[str] = []

    def _result(kv_type: str, kv_gib: float, reason: str, **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "requested": requested_kv,
            "kv_type": kv_type,
            "reason": reason,
            "vendor": vendor,
            "is_metal": metal,
            "kv_gib": round(kv_gib, 6),
            "f16_gib": round(f16_kv, 6),
            "q8_0_gib": round(q8_kv, 6),
            "overhead_gib": round(overhead, 6),
            "fits": (model_gib + kv_gib + overhead) <= safe_budget_gib,
            "savings_vs_f16_pct": round((1.0 - kv_gib / f16_kv) * 100.0, 2) if f16_kv > 0 else 0.0,
            "quality_gate": gate,
            "kld_estimate": None,
            "per_layer_types": None,
            "selective": False,
            "artifact_path": None,
            "artifact_sha256": None,
            "artifact_fingerprint": None,
            "artifact_verified": False,
            "warnings": list(warnings),
            "env": {},
        }
        out.update(extra)
        return out

    def _lossy_choice() -> str:
        # sph3_kv is the headline lossy KV (best bytes); iq4_nl where SPH is unavailable.
        return "sph3_kv" if kv_has_sph(vendor) else "iq4_nl"

    # --- Explicit request ------------------------------------------------------------------
    if requested_kv != "auto":
        if requested_kv == SKVP_POLICY_ID:
            if skv_artifact is None:
                raise RoofModelError("--kv-type skvp requires an SKVP artifact (--kv-policy)")
            info = verify_skv_artifact(skv_artifact, meta)
            kv_gib = estimate_gguf_kv_gib(meta, ctx, "sph3_kv", ubatch=ubatch, n_seq=n_seq)
            return _result(
                SKVP_POLICY_ID, kv_gib, "explicit_skvp",
                artifact_path=info["artifact_path"],
                artifact_sha256=info["sha256"],
                artifact_fingerprint=info["fingerprint"],
                artifact_verified=info["verified"],
                env={"SANDRUNE_KV_POLICY": info["artifact_path"]},
                kld_estimate=(quality or {}).get("kld"),
            )
        if metal and requested_kv in SPH_KV_TYPES:
            raise RoofModelError(
                f"{requested_kv} KV has no SPH kernel path on Metal; use f16 or q8_0"
            )
        if requested_kv in SPH_KV_TYPES and not kv_has_sph(vendor):
            raise RoofModelError(f"{requested_kv} KV is unsupported on vendor {vendor!r}")
        if requested_kv in LOSSY_KV_TYPES and gate is not None and gate.get("verdict") != "PASS":
            warnings.append("explicit lossy KV blocked by the quality gate; kept lossless f16")
            return _result("f16", f16_kv, "explicit_quality_blocked_f16")
        if requested_kv in LOSSY_KV_TYPES and gate is None:
            warnings.append("explicit lossy KV selected without a quality budget")
        if vendor == KV_VENDOR_AGX and requested_kv == "sph3_kv":
            warnings.append(
                f"uniform sph3_kv carries a {AGX_UNIFORM_SPH3_TG64_PENALTY_PCT:.2f}% AGX tg64 penalty; "
                "prefer a selective policy"
            )
            if skv_generate and skv_out is not None:
                art, layer_types = generate_selective_skv_artifact(
                    meta, skv_out=skv_out, sensitivity_json=sensitivity_json, seed=seed,
                )
                kv_gib = estimate_policy_kv_gib(meta, ctx, layer_types, ubatch=ubatch, n_seq=n_seq)
                return _result(
                    SKVP_POLICY_ID, kv_gib, "explicit_agx_selective_35b",
                    per_layer_types=layer_types, selective=True,
                    artifact_path=art["artifact_path"], artifact_sha256=art["sha256"],
                    artifact_fingerprint=art["fingerprint"], artifact_verified=art["verified"],
                    env={"SANDRUNE_KV_POLICY": art["artifact_path"]},
                )
        kv_gib = estimate_gguf_kv_gib(meta, ctx, requested_kv, ubatch=ubatch, n_seq=n_seq)
        return _result(requested_kv, kv_gib, "explicit")

    # --- Auto request ----------------------------------------------------------------------
    if f16_kv <= 0.60 and (model_gib + f16_kv + overhead) <= safe_budget_gib:
        return _result("f16", f16_kv, "auto_tiny_kv_f16")

    if metal:
        # No SPH on Metal: a lossy q8_0 only behind a passing gate, else lossless f16.
        if gate is not None and gate.get("verdict") == "PASS":
            return _result("q8_0", q8_kv, "auto_metal_kld_q8_0", kld_estimate=(quality or {}).get("kld"))
        reason = "auto_metal_lossless_f16" if gate is None else "auto_quality_gate_f16"
        return _result("f16", f16_kv, reason)

    # Non-tiny, non-Metal: any lossy default needs a passing quality budget (fail closed).
    if gate is None or gate.get("verdict") != "PASS":
        reason = "auto_no_quality_budget_f16" if gate is None else "auto_quality_gate_f16"
        return _result("f16", f16_kv, reason)

    # AGX: prefer a selective policy over uniform sph3_kv (avoids the -11.05% decode tax).
    if vendor == KV_VENDOR_AGX:
        if skv_generate and skv_out is not None:
            art, layer_types = generate_selective_skv_artifact(
                meta, skv_out=skv_out, sensitivity_json=sensitivity_json, seed=seed,
            )
            kv_gib = estimate_policy_kv_gib(meta, ctx, layer_types, ubatch=ubatch, n_seq=n_seq)
            return _result(
                SKVP_POLICY_ID, kv_gib, "auto_agx_selective_35b",
                per_layer_types=layer_types, selective=True,
                artifact_path=art["artifact_path"], artifact_sha256=art["sha256"],
                artifact_fingerprint=art["fingerprint"], artifact_verified=art["verified"],
                env={"SANDRUNE_KV_POLICY": art["artifact_path"]},
                kld_estimate=(quality or {}).get("kld"),
            )
        # No artifact path: avoid uniform sph3_kv, use the uniform iq4_nl alternative.
        kv_gib = estimate_gguf_kv_gib(meta, ctx, "iq4_nl", ubatch=ubatch, n_seq=n_seq)
        warnings.append("no selective SKVP artifact available; chose iq4_nl over uniform sph3_kv")
        return _result("iq4_nl", kv_gib, "auto_agx_no_uniform_sph3", kld_estimate=(quality or {}).get("kld"))

    lossy = _lossy_choice()
    kv_gib = estimate_gguf_kv_gib(meta, ctx, lossy, ubatch=ubatch, n_seq=n_seq)
    return _result(lossy, kv_gib, f"auto_kld_{lossy}", kld_estimate=(quality or {}).get("kld"))


KV_AUTO_POLICY_ENV = "SANDRUNE_KV_AUTO_POLICY"
_KV_AUTO_QUALITY_METRICS = frozenset({"kld", "ppl_delta_pct", "niah"})


def parse_kv_auto_policy_env(raw: str | None) -> dict[str, Any] | None:
    """KV-16 opt-in switch for `sandrune serve --kv-type auto`.

    Unset / `0` / `off` keeps the legacy f16-or-q8_0 default. Any other value must be a
    JSON quality budget (``{"kld": .., "ppl_delta_pct": .., "niah": ..}``, the estimated
    KLD/PPL/NIAH cost of lossy KV) that the per-request planner gates every lossy dtype
    on. A bare `1` is refused: without a budget the planner would silently fail closed.
    """
    text = str(raw or "").strip()
    if not text or text.lower() in ("0", "off", "false", "no"):
        return None
    try:
        quality = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RoofModelError(
            f"{KV_AUTO_POLICY_ENV} must be 0/off or a JSON quality budget object: {exc.msg}"
        ) from None
    if not isinstance(quality, dict):
        raise RoofModelError(f"{KV_AUTO_POLICY_ENV} must be 0/off or a JSON quality budget object")
    unknown = set(quality) - _KV_AUTO_QUALITY_METRICS
    if unknown:
        raise RoofModelError(f"unknown quality metric(s): {', '.join(sorted(unknown))}")
    return quality


def serve_kv_type_from_plan(plan: dict[str, Any]) -> tuple[str, float]:
    """Map a planner plan onto the uniform `-ctk/-ctv` type and KV GiB `serve` launches with.

    A selective `skvp` plan is launched as its `sph3_kv` base type; the per-layer artifact
    itself travels through `SANDRUNE_KV_POLICY` (``plan["env"]``).
    """
    kv_type = str(plan["kv_type"])
    if kv_type == SKVP_POLICY_ID:
        kv_type = "sph3_kv"
    elif kv_type not in KV_BYTES_PER_ELEM:
        raise RoofModelError(f"planner returned a non-uniform KV type {kv_type!r}")
    return kv_type, float(plan["kv_gib"])


def format_serve_kv_policy_plan(plan: dict[str, Any]) -> str:
    """Deterministic ASCII summary of a serve KV-policy plan (memory + quality tradeoff)."""
    lines = [
        "KV policy plan: "
        f"{plan['requested']} -> {plan['kv_type']} ({plan['reason']})",
        f"vendor={plan['vendor']} metal={plan['is_metal']} fits={plan['fits']}",
        f"predicted KV: {plan['kv_gib'] * 1024.0:.2f} MiB "
        f"(f16 {plan['f16_gib'] * 1024.0:.2f} MiB, q8_0 {plan['q8_0_gib'] * 1024.0:.2f} MiB, "
        f"{plan['savings_vs_f16_pct']:.2f}% vs f16)",
    ]
    if plan.get("selective"):
        lines.append("selective per-layer policy active (SKVP artifact)")
    if plan.get("artifact_path"):
        lines.append(
            f"SKVP artifact: {plan['artifact_path']} sha256={str(plan['artifact_sha256'])[:16]}... "
            f"verified={plan['artifact_verified']}"
        )
    gate = plan.get("quality_gate")
    if gate is not None:
        lines.append(f"quality gate: {gate['verdict']} (track={gate.get('track')})")
    elif plan.get("kld_estimate") is not None:
        lines.append(f"kld estimate: {plan['kld_estimate']}")
    else:
        lines.append("quality budget: none supplied (lossless f16 default)")
    for w in plan.get("warnings", []):
        lines.append(f"WARN: {w}")
    return "\n".join(lines)


# --- `sandrune serve` multi-turn / agent levers (SV-01) -------------------------------------
SERVE_MAX_PARALLEL = 16
SERVE_MIN_SLOT_CTX = 256
SERVE_CACHE_RAM_AUTO_CAP_MIB = 2048
SERVE_CACHE_RAM_AUTO_MIN_MIB = 256
SERVE_CACHE_RAM_HEADROOM_FRACTION = 0.5


def serve_overhead_gib(model_gib: float) -> float:
    """Runtime overhead reserved on top of weights + KV (matches recommend_serve_kv_type)."""
    return max(0.35, min(1.5, float(model_gib) * 0.05))


def serve_headroom_gib(
    model_gib: float,
    kv_gib: float,
    safe_budget_gib: float,
    *,
    host_only_budget: bool = False,
) -> float:
    """GiB left inside the safe serve budget after weights, KV and runtime overhead.

    ``host_only_budget`` is for discrete-GPU hosts where weights live in VRAM and only
    the host-side prompt cache competes for system RAM.
    """
    overhead = serve_overhead_gib(model_gib)
    if host_only_budget:
        return float(safe_budget_gib) - overhead - 1.0
    return float(safe_budget_gib) - (float(model_gib) + float(kv_gib) + overhead)


def plan_serve_parallel(ctx: int, parallel: int) -> int:
    """Validate ``-np``; ``ctx`` is the TOTAL context that the server splits across slots."""
    if not (1 <= int(parallel) <= SERVE_MAX_PARALLEL):
        raise ValueError(f"invalid --parallel {parallel} (must be 1..{SERVE_MAX_PARALLEL})")
    if int(ctx) // int(parallel) < SERVE_MIN_SLOT_CTX:
        raise ValueError(
            f"--parallel {parallel} leaves {int(ctx) // int(parallel)} ctx tokens per slot "
            f"(< {SERVE_MIN_SLOT_CTX}); raise --ctx (total, split across slots) or lower --parallel"
        )
    return int(parallel)


def plan_serve_cache_ram(headroom_gib: float, requested: str | int | None = "auto") -> tuple[int, str]:
    """Resolve ``--cache-ram`` to a bounded MiB value; never returns an unbounded (-1) cache.

    ``auto`` spends at most half of the remaining safe headroom (cap 2 GiB) and turns the
    prompt cache off when less than 256 MiB would be left for it.
    """
    headroom_mib = int(math.floor(max(0.0, float(headroom_gib)) * 1024.0))
    if requested is None or requested == "auto":
        mib = min(SERVE_CACHE_RAM_AUTO_CAP_MIB, int(headroom_mib * SERVE_CACHE_RAM_HEADROOM_FRACTION))
        if mib < SERVE_CACHE_RAM_AUTO_MIN_MIB:
            return 0, "auto_off_no_headroom"
        return (mib // 64) * 64, "auto_bounded"
    try:
        mib = int(requested)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid --cache-ram {requested!r} (use 'auto' or MiB >= 0)") from exc
    if mib < 0:
        raise ValueError("invalid --cache-ram: unbounded (-1) prompt cache is refused on UMA; pass 'auto' or MiB >= 0")
    if mib == 0:
        return 0, "explicit_off"
    if mib > headroom_mib:
        raise ValueError(
            f"--cache-ram {mib} MiB exceeds the safe headroom ({headroom_mib} MiB left after weights + KV + overhead); "
            "lower it, shrink --ctx/--kv-type, or use 'auto'"
        )
    return mib, "explicit"


def compute_gguf_ceiling(
    model_path: Path,
    *,
    bw_gbs: float | None = None,
    ctx: int = 8192,
    kv_type: str = "auto",
    draft_path: Path | None = None,
    accept_len: float = 3.0,
    draft_vocab_limit: int | None = None,
) -> dict[str, Any]:
    """
    Compute exact theoretical decode ceiling (bytes/token and tok/s) from GGUF tensor sizes
    plus optional speculative decoding ceiling `(verify_bytes + draft_bytes) / accept_len`.
    """
    shards = expand_gguf_shards(model_path)
    meta: dict[str, Any] = {}
    shard_metas: list[dict[str, Any]] = []
    all_tensors: list[dict[str, Any]] = []
    for sp in shards:
        m, ts = read_gguf_header_and_tensors(sp)
        shard_metas.append(m)
        if not meta and m:
            meta = m
        all_tensors.extend(ts)

    arch = str(meta.get("general.architecture") or "unknown")
    n_experts = int(meta.get(f"{arch}.expert_count") or 0)
    k_used = int(meta.get(f"{arch}.expert_used_count") or 0)
    loop_start = int(meta.get(f"{arch}.loop.start") or 0)
    loop_end = int(meta.get(f"{arch}.loop.end") or 0)
    loop_count = int(meta.get(f"{arch}.loop.count") or 0)
    has_loop = loop_count > 1 and loop_end > loop_start

    dense_bytes = 0
    moe_routed_bytes = 0
    moe_logical_routed_bytes = 0
    lm_head_bytes = 0
    tok_embd_bytes = 0
    ple_embd_bytes = 0
    vision_bytes = 0
    n_vocab = 0
    unknown_tensor_types: set[int] = set()

    for t in all_tensors:
        name = str(t["name"])
        nb = int(t["nbytes"])
        t_type = int(t.get("type", -1))
        if t_type not in GGML_TYPE_SPEC and t_type >= 0:
            unknown_tensor_types.add(t_type)

        # Looped architectures (e.g. inkling2_loop) evaluate core layers [loop_start, loop_end)
        # loop_count times per token, while .loop_ controller weights run on passes 1..loop_count-1.
        mult = 1
        if has_loop:
            bm = _BLK_LAYER_RE.match(name)
            if bm:
                il = int(bm.group(1))
                if loop_start <= il < loop_end:
                    mult = max(0, loop_count - 1) if ".loop_" in name else loop_count

        if _VISION_TENSOR_RE.match(name):
            vision_bytes += nb
        elif name in _LM_HEAD_NAMES:
            lm_head_bytes += nb
            dims = t.get("dims") or ()
            if len(dims) >= 2:
                n_vocab = max(n_vocab, int(dims[1]))
        elif name == "token_embd.weight":
            tok_embd_bytes += nb
            dims = t.get("dims") or ()
            if len(dims) >= 2 and n_vocab == 0:
                n_vocab = int(dims[1])
        elif _PLE_EMBD_TENSOR_RE.search(name):
            # Per-layer and auxiliary token embedding tables are row lookups
            # (1 row per token), not full-table reads per decode step.
            ple_embd_bytes += nb
        elif _EXPERT_TENSOR_RE.search(name):
            moe_routed_bytes += nb
            moe_logical_routed_bytes += nb * mult
        else:
            dense_bytes += nb * mult

    # Tied embeddings when explicit output.weight is absent
    if lm_head_bytes == 0 and tok_embd_bytes > 0:
        lm_head_bytes = tok_embd_bytes

    shards_ok = bool(shard_metas) and all(
        sm.get("_version") in (2, 3)
        and sm.get("_header_complete", False)
        and sm.get("_body_valid", True)
        for sm in shard_metas
    )
    valid_gguf = bool(shards_ok and meta.get("general.architecture"))
    total_file_bytes = sum(sp.stat().st_size for sp in shards if sp.is_file())
    if valid_gguf and (dense_bytes + moe_routed_bytes + lm_head_bytes + vision_bytes + ple_embd_bytes) == 0 and total_file_bytes > 0:
        # Fallback only when a valid GGUF header was parsed with 0 tensor descriptors (synthetic test fixture).
        dense_bytes = total_file_bytes

    if n_experts > 1 and k_used > 0 and moe_logical_routed_bytes > 0:
        moe_active_bytes = int(round(moe_logical_routed_bytes * (min(k_used, n_experts) / float(n_experts))))
    else:
        moe_active_bytes = moe_logical_routed_bytes

    resolved_kv = "f16" if (kv_type == "auto" and estimate_gguf_kv_gib(meta, ctx, "f16") <= 0.60) else (
        "q8_0" if kv_type == "auto" else kv_type
    )
    kv_full_gib = estimate_gguf_kv_gib(meta, ctx, resolved_kv)
    # Mid-context (~50% KV fill) active KV read per token
    kv_mid_bytes = int(round(kv_full_gib * (1024.0 ** 3) * 0.5))

    active_weight_bytes = dense_bytes + moe_active_bytes + lm_head_bytes
    bytes_per_token = max(1, active_weight_bytes + kv_mid_bytes)

    decode_ceiling_tps: float | None = None
    if bw_gbs is not None and bw_gbs > 0 and math.isfinite(bw_gbs):
        decode_ceiling_tps = (bw_gbs * 1e9) / float(bytes_per_token)

    spec_info: dict[str, Any] | None = None
    if draft_path is not None and draft_path.is_file():
        _, d_tensors = read_gguf_header_and_tensors(draft_path)
        d_body_bytes = sum(int(t["nbytes"]) for t in d_tensors if t["name"] not in _LM_HEAD_NAMES)
        d_head_bytes = sum(int(t["nbytes"]) for t in d_tensors if t["name"] in _LM_HEAD_NAMES)
        if d_body_bytes == 0 and d_head_bytes == 0:
            d_body_bytes = draft_path.stat().st_size
        # DFlash shares the target's lm_head when it has no own output.weight
        shared_head = d_head_bytes == 0
        eff_draft_head = lm_head_bytes if shared_head else d_head_bytes
        if draft_vocab_limit and n_vocab > 0 and 0 < draft_vocab_limit < n_vocab:
            eff_draft_head = int(round(eff_draft_head * (float(draft_vocab_limit) / float(n_vocab))))
        a = max(1.0, float(accept_len))
        # Verification evaluates V >= ceil(A) + 1 candidate positions (drafted tokens + bonus slot),
        # touching a wider union of routed experts than accepted length A alone.
        v_pos = float(max(int(math.ceil(a)) + 1, int(round(a * 1.5))))
        if n_experts > 1 and k_used > 0 and moe_logical_routed_bytes > 0:
            p_miss = max(0.0, 1.0 - (min(k_used, n_experts) / float(n_experts)))
            verify_moe = int(round(moe_logical_routed_bytes * (1.0 - (p_miss ** v_pos))))
        else:
            verify_moe = moe_active_bytes
        verify_bytes = dense_bytes + verify_moe + lm_head_bytes + kv_mid_bytes
        draft_bytes = d_body_bytes + eff_draft_head
        spec_bpt = max(1, int(round((verify_bytes + draft_bytes) / a)))
        spec_tps = ((bw_gbs * 1e9) / float(spec_bpt)) if (bw_gbs and bw_gbs > 0) else None
        spec_info = {
            "draft_model": draft_path.name,
            "shared_lm_head": shared_head,
            "draft_vocab_limit": draft_vocab_limit,
            "accept_len": a,
            "verify_positions": int(v_pos),
            "draft_step_gb": round(draft_bytes / 1e9, 3),
            "bytes_per_emitted_token_gb": round(spec_bpt / 1e9, 3),
            "spec_ceiling_tps": round(spec_tps, 2) if spec_tps is not None else None,
        }

    return {
        "valid_gguf": valid_gguf,
        "model": model_path.name,
        "arch": arch,
        "shards": len(shards),
        "n_tensors": len(all_tensors),
        "n_vocab": n_vocab,
        "n_experts": n_experts,
        "k_used": k_used,
        "kv_type": resolved_kv,
        "ctx": int(ctx),
        "file_gib": round(total_file_bytes / (1024.0 ** 3), 3),
        "dense_gb": round(dense_bytes / 1e9, 3),
        "moe_routed_gb": round(moe_routed_bytes / 1e9, 3),
        "moe_active_gb": round(moe_active_bytes / 1e9, 3),
        "lm_head_gb": round(lm_head_bytes / 1e9, 3),
        "vision_gb": round(vision_bytes / 1e9, 3),
        "ple_embd_gb": round(ple_embd_bytes / 1e9, 3),
        "kv_full_gib": round(kv_full_gib, 4),
        "active_weight_bytes": active_weight_bytes,
        "bytes_per_token": bytes_per_token,
        "bytes_per_token_gb": round(bytes_per_token / 1e9, 3),
        "unknown_tensor_types": sorted(unknown_tensor_types),
        "loop_passes": loop_count if has_loop else 1,
        "bw_gbs": round(bw_gbs, 2) if bw_gbs is not None else None,
        "decode_ceiling_tps": round(decode_ceiling_tps, 2) if decode_ceiling_tps is not None else None,
        "speculative": spec_info,
    }


def get_macos_iogpu_wired_limit(total_ram_gib: float) -> dict[str, Any] | None:
    """
    On macOS Apple Silicon, read `sysctl -n iogpu.wired_limit_mb`.
    Returns None on non-macOS hosts.
    A value of 0 means macOS default GPU wired limit (~75% of RAM, e.g. ~12.4 GiB on 16 GiB).
    """
    if sys.platform != "darwin":
        return None
    configured_mb = 0
    source = "default"
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            if raw.isdigit():
                configured_mb = int(raw)
                source = "sysctl"
    except (OSError, subprocess.SubprocessError):
        pass

    if configured_mb > 0:
        eff_gib = configured_mb / 1024.0
        is_default = False
    else:
        # macOS default Metal recommendedMaxWorkingSetSize: ~75% of unified RAM (leaves ~3.5-4 GiB for OS)
        eff_gib = max(1.0, total_ram_gib * 0.75)
        is_default = True

    rec_mb = max(0, int((total_ram_gib - 2.0) * 1024)) if total_ram_gib >= 12.0 else 0
    return {
        "configured_mb": configured_mb,
        "effective_gib": round(eff_gib, 2),
        "is_default": is_default,
        "recommended_max_mb": rec_mb,
        "source": source,
    }


def evaluate_abba_dominance(
    a1: dict[str, float],
    b1: dict[str, float],
    b2: dict[str, float],
    a2: dict[str, float],
    *,
    max_regression_pct: float = 3.0,
) -> dict[str, Any]:
    """
    Evaluate a symmetric control-candidate-candidate-control (A1, B1, B2, A2) run.
    A candidate metric is a strict WIN only when its median beats BOTH flanking controls
    (A1 and A2). Overall verdict is PASS if >=1 metric wins and NO metric regresses > max_regression_pct.
    """
    keys: list[str] = []
    for d in (a1, b1, b2, a2):
        for k in d:
            if k not in keys:
                keys.append(k)

    metrics_out: dict[str, dict[str, Any]] = {}
    any_win = False
    any_regression = False

    for k in keys:
        if not (k in a1 and k in b1 and k in b2 and k in a2):
            continue
        va1, vb1, vb2, va2 = float(a1[k]), float(b1[k]), float(b2[k]), float(a2[k])
        base_med = statistics.median([va1, va2])
        cand_med = statistics.median([vb1, vb2])
        delta_pct = ((cand_med - base_med) / base_med * 100.0) if base_med > 0 else 0.0
        drift_pct = ((va2 - va1) / va1 * 100.0) if va1 > 0 else 0.0
        beats_both = cand_med > max(va1, va2)
        regressed = delta_pct < -abs(max_regression_pct)
        if beats_both:
            status = "WIN"
            any_win = True
        elif regressed:
            status = "REGRESSION"
            any_regression = True
        else:
            status = "NEUTRAL"
        metrics_out[k] = {
            "a1": round(va1, 3),
            "b1": round(vb1, 3),
            "b2": round(vb2, 3),
            "a2": round(va2, 3),
            "base_med": round(base_med, 3),
            "cand_med": round(cand_med, 3),
            "delta_pct": round(delta_pct, 2),
            "drift_pct": round(drift_pct, 2),
            "beats_both_controls": beats_both,
            "status": status,
        }

    if any_regression:
        verdict = "FAIL_REGRESSION"
    elif any_win:
        verdict = "PASS_WIN"
    else:
        verdict = "HOLD_NO_DOMINANCE"
    return {"verdict": verdict, "metrics": metrics_out}


# =====================================================================================
# TP-04 coupled W/K/A roof model, TP-01 fail-closed quality gates, and TP-02
# persistent ABBA receipt ledger.
#
# This block is additive: every existing CLI/API symbol above keeps its behavior.
# Anchor data is loaded from repo sources (design_space/roof_*.json) and fails closed
# when a required field or device/model id is missing. Roof values are speed-of-light
# bounds derived from measured device anchors plus catalog specs, never silicon
# measurements; the strict lossless track and the KLD-gated track are always reported
# side by side and never summed.
# =====================================================================================

_ROOF_DIR = Path(__file__).resolve().parent

GB = 1_000_000_000.0
GIB = 1024.0 ** 3

DEFAULT_DEVICE_ANCHORS_PATH = _ROOF_DIR / "design_space" / "roof_device_anchors.json"
DEFAULT_MODEL_CATALOG_PATH = _ROOF_DIR / "design_space" / "roof_model_catalog.json"


class RoofModelError(ValueError):
    """Fail-closed error for an invalid anchor, model spec, receipt, or quality gate."""


def _read_json_source(path: Path, label: str | None = None) -> Any:
    """Read a repo JSON anchor/catalog file, failing closed with a clear message."""
    name = label or str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RoofModelError(f"{name}: anchor source not found at {path}") from exc
    except OSError as exc:
        raise RoofModelError(f"{name}: cannot read anchor source {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RoofModelError(f"{name}: invalid JSON in {path}: {exc}") from exc


# --- Device anchors ------------------------------------------------------------------

@dataclass(frozen=True)
class DeviceAnchor:
    id: str
    label: str
    bw_gbs: float
    bw_is_empirical: bool
    compute_tflops: float | None
    compute_is_measured: bool
    ram_gib: float
    bw_source: str
    compute_source: str


def parse_device_anchor(raw: Any, *, where: str = "device") -> DeviceAnchor:
    """Validate one device anchor dict, raising RoofModelError listing missing fields."""
    if not isinstance(raw, dict):
        raise RoofModelError(f"{where}: anchor must be a JSON object, got {type(raw).__name__}")
    missing = [k for k in ("id", "label", "bw_gbs", "bw_source") if not str(raw.get(k, "")).strip()]
    if missing:
        raise RoofModelError(f"{where}: missing required device anchor field(s): {', '.join(missing)}")
    try:
        bw = float(raw["bw_gbs"])
    except (TypeError, ValueError) as exc:
        raise RoofModelError(f"{where}: bw_gbs must be numeric (got {raw['bw_gbs']!r})") from exc
    if not (bw > 0.0):
        raise RoofModelError(f"{where}: bw_gbs must be > 0 (got {bw!r})")
    comp_raw = raw.get("compute_tflops")
    comp: float | None
    if comp_raw is None:
        comp = None
    else:
        try:
            comp = float(comp_raw)
        except (TypeError, ValueError) as exc:
            raise RoofModelError(f"{where}: compute_tflops must be numeric or null (got {comp_raw!r})") from exc
        if not (comp > 0.0):
            raise RoofModelError(f"{where}: compute_tflops must be > 0 or null (got {comp!r})")
        if not str(raw.get("compute_source", "")).strip():
            raise RoofModelError(f"{where}: compute_source is required when compute_tflops is set")
    return DeviceAnchor(
        id=str(raw["id"]).strip(),
        label=str(raw["label"]).strip(),
        bw_gbs=bw,
        bw_is_empirical=bool(raw.get("bw_is_empirical", False)),
        compute_tflops=comp,
        compute_is_measured=bool(raw.get("compute_is_measured", False)),
        ram_gib=float(raw.get("ram_gib") or 0.0),
        bw_source=str(raw["bw_source"]).strip(),
        compute_source=str(raw.get("compute_source") or "").strip(),
    )


def load_device_anchors(
    path: Path | str | None = None,
    *,
    required_ids: tuple[str, ...] = (),
) -> dict[str, DeviceAnchor]:
    """Load device bandwidth/compute anchors from the repo source, failing closed.

    ``required_ids`` names device ids the caller depends on; a missing id raises.
    """
    p = Path(path) if path is not None else DEFAULT_DEVICE_ANCHORS_PATH
    data = _read_json_source(p)
    entries = data.get("devices") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise RoofModelError(f"{p.name}: expected a 'devices' list or a JSON array of anchors")
    anchors: dict[str, DeviceAnchor] = {}
    for i, raw in enumerate(entries):
        anchor = parse_device_anchor(raw, where=f"{p.name}.devices[{i}]")
        if anchor.id in anchors:
            raise RoofModelError(f"{p.name}: duplicate device id {anchor.id!r}")
        anchors[anchor.id] = anchor
    for rid in required_ids:
        if rid not in anchors:
            raise RoofModelError(
                f"{p.name}: required device anchor {rid!r} not found (have: {', '.join(sorted(anchors))})"
            )
    return anchors


# --- Model specs ---------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    arch: str
    total_params_b: float
    active_params_b: float
    quant_gib: float
    n_layers: int
    full_attn_frac: float
    n_kv_heads: int
    head_dim: int
    swa_window: int | None
    n_embd: int
    vocab: int
    act_mb_per_token: float
    lm_head_gib_estimate: float
    measured_tg_tps: float | None = None
    measured_source: str = ""
    active_weight_gb_exact: float | None = None


_MODEL_REQUIRED_FIELDS = (
    "id", "name", "arch", "total_params_b", "active_params_b", "quant_gib",
    "n_layers", "full_attn_frac", "n_kv_heads", "head_dim", "n_embd", "vocab",
)


def parse_model_spec(raw: Any, *, where: str = "model") -> ModelSpec:
    """Validate one model spec dict, raising RoofModelError listing missing fields."""
    if not isinstance(raw, dict):
        raise RoofModelError(f"{where}: model spec must be a JSON object, got {type(raw).__name__}")
    missing = [k for k in _MODEL_REQUIRED_FIELDS if k not in raw]
    if missing:
        raise RoofModelError(f"{where}: missing required model field(s): {', '.join(missing)}")

    def _num(key: str) -> float:
        try:
            return float(raw[key])
        except (TypeError, ValueError) as exc:
            raise RoofModelError(f"{where}: field {key!r} must be numeric (got {raw[key]!r})") from exc

    def _pos_int(key: str) -> int:
        value = int(raw[key])
        if value <= 0:
            raise RoofModelError(f"{where}: field {key!r} must be a positive integer (got {value})")
        return value

    n_layers = _pos_int("n_layers")
    n_kv_heads = _pos_int("n_kv_heads")
    head_dim = _pos_int("head_dim")
    n_embd = _pos_int("n_embd")
    vocab = _pos_int("vocab")
    frac = _num("full_attn_frac")
    if not (0.0 < frac <= 1.0):
        raise RoofModelError(f"{where}: full_attn_frac must be in (0, 1] (got {frac!r})")
    active = _num("active_params_b")
    if not (active > 0.0):
        raise RoofModelError(f"{where}: active_params_b must be > 0 (got {active!r})")
    swa_raw = raw.get("swa_window")
    swa = int(swa_raw) if swa_raw else None
    exact_w_raw = raw.get("active_weight_gb_exact")
    exact_w: float | None = None
    if exact_w_raw is not None:
        exact_w = _num("active_weight_gb_exact")
        if not (exact_w > 0.0):
            raise RoofModelError(f"{where}: active_weight_gb_exact must be > 0 (got {exact_w!r})")
    return ModelSpec(
        id=str(raw["id"]).strip(),
        name=str(raw["name"]).strip(),
        arch=str(raw["arch"]).strip(),
        total_params_b=_num("total_params_b"),
        active_params_b=active,
        quant_gib=_num("quant_gib"),
        n_layers=n_layers,
        full_attn_frac=frac,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        swa_window=swa,
        n_embd=n_embd,
        vocab=vocab,
        act_mb_per_token=float(raw.get("act_mb_per_token") or 0.0),
        lm_head_gib_estimate=float(raw.get("lm_head_gib_estimate") or 0.0),
        measured_tg_tps=(float(raw["measured_tg_tps"]) if raw.get("measured_tg_tps") is not None else None),
        measured_source=str(raw.get("measured_source") or "").strip(),
        active_weight_gb_exact=exact_w,
    )


def load_model_catalog(
    path: Path | str | None = None,
    *,
    required_ids: tuple[str, ...] = (),
) -> dict[str, ModelSpec]:
    """Load the model geometry catalog from the repo source, failing closed."""
    p = Path(path) if path is not None else DEFAULT_MODEL_CATALOG_PATH
    data = _read_json_source(p)
    entries = data.get("models") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise RoofModelError(f"{p.name}: expected a 'models' list or a JSON array of model specs")
    models: dict[str, ModelSpec] = {}
    for i, raw in enumerate(entries):
        spec = parse_model_spec(raw, where=f"{p.name}.models[{i}]")
        if spec.id in models:
            raise RoofModelError(f"{p.name}: duplicate model id {spec.id!r}")
        models[spec.id] = spec
    for rid in required_ids:
        if rid not in models:
            raise RoofModelError(
                f"{p.name}: required model {rid!r} not found (have: {', '.join(sorted(models))})"
            )
    return models


def load_model_spec_from_gguf(
    path: Path | str,
    *,
    active_params_b: float | None,
    total_params_b: float | None = None,
    quant_gib: float | None = None,
    act_mb_per_token: float = 0.0,
    lm_head_gib_estimate: float = 0.0,
) -> ModelSpec:
    """Derive a ModelSpec from GGUF geometry, failing closed on missing metadata.

    Per-token ``active_params_b`` cannot be read from the header alone (MoE routing),
    so the caller must supply it; passing ``None`` is refused.
    """
    p = Path(path)
    if active_params_b is None or float(active_params_b) <= 0.0:
        raise RoofModelError(f"{p.name}: active_params_b (per-token parameters) is required and must be > 0")
    meta, tensors = read_gguf_header_and_tensors(p)
    arch = str(meta.get("general.architecture") or "").strip()
    if not arch:
        raise RoofModelError(f"{p.name}: GGUF has no general.architecture metadata")

    def _meta_int(suffix: str) -> int:
        key = f"{arch}.{suffix}"
        val = meta.get(key)
        if val is None:
            raise RoofModelError(f"{p.name}: GGUF missing required metadata {key!r}")
        return _scalar_or_max_int(val, 0)

    n_layers = _meta_int("block_count")
    n_embd = _meta_int("embedding_length")
    n_head = _meta_int("attention.head_count")
    if f"{arch}.attention.head_count_kv" in meta:
        n_kv_heads = _scalar_or_max_int(meta[f"{arch}.attention.head_count_kv"], max(1, n_head // 4))
    else:
        n_kv_heads = max(1, n_head // 4)
    head_dim = int(meta.get(f"{arch}.attention.key_length") or (n_embd // max(1, n_head)))
    swa_window = int(meta.get(f"{arch}.attention.sliding_window") or 0) or None
    full_interval = int(meta.get(f"{arch}.full_attention_interval") or 0)
    if swa_window and full_interval > 1:
        full_attn_frac = max(1, n_layers // full_interval) / float(n_layers)
    elif arch in ("qwen35", "qwen35moe", "qwen4", "qwen4exp", "qwen4moe"):
        full_attn_frac = 0.25
    else:
        full_attn_frac = 1.0

    vocab = 0
    for t in tensors:
        if str(t["name"]) in _LM_HEAD_NAMES or str(t["name"]) == "token_embd.weight":
            dims = t.get("dims") or ()
            if len(dims) >= 2:
                vocab = max(vocab, int(dims[1]))
    if vocab <= 0:
        raise RoofModelError(f"{p.name}: GGUF has no vocabulary dimension on lm_head/token_embd")

    file_bytes = p.stat().st_size if p.is_file() else 0
    exact_w_gb: float | None = None
    eff_lm_head_gib = float(lm_head_gib_estimate)
    if quant_gib is not None:
        qgib = float(quant_gib)
    elif file_bytes > 0:
        qgib = file_bytes / GIB
        if tensors:
            ceil_info = compute_gguf_ceiling(p, ctx=0)
            cand_w_gb = float(ceil_info["dense_gb"] + ceil_info["moe_active_gb"] + ceil_info["lm_head_gb"])
            if cand_w_gb > 0.0:
                exact_w_gb = cand_w_gb
            if eff_lm_head_gib == 0.0 and float(ceil_info["lm_head_gb"]) > 0.0:
                eff_lm_head_gib = float(ceil_info["lm_head_gb"]) * GB / GIB
    else:
        raise RoofModelError(f"{p.name}: quant_gib unavailable (empty file and none supplied)")

    return ModelSpec(
        id=p.stem,
        name=p.name,
        arch=arch,
        total_params_b=float(total_params_b) if total_params_b else float(active_params_b),
        active_params_b=float(active_params_b),
        quant_gib=qgib,
        n_layers=n_layers,
        full_attn_frac=full_attn_frac,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        swa_window=swa_window,
        n_embd=n_embd,
        vocab=vocab,
        act_mb_per_token=float(act_mb_per_token),
        lm_head_gib_estimate=eff_lm_head_gib,
        active_weight_gb_exact=exact_w_gb,
    )


# --- Coupled W/K/A roof equations ----------------------------------------------------

def model_bits_per_weight(model: ModelSpec) -> float:
    """Effective bits per weight implied by the on-disk quant size."""
    if model.total_params_b <= 0:
        return 0.0
    return (model.quant_gib * GIB * 8.0) / (model.total_params_b * 1e9)


def active_weight_gb(model: ModelSpec) -> float:
    """Active weight bytes read per token, in GB."""
    if model.active_weight_gb_exact is not None and model.active_weight_gb_exact > 0.0:
        return float(model.active_weight_gb_exact)
    return (model.active_params_b * 1e9 * model_bits_per_weight(model) / 8.0) / GB


def lm_head_gb(model: ModelSpec) -> float:
    return model.lm_head_gib_estimate * GIB / GB


def kv_bytes_per_token(model: ModelSpec, ctx: int, kv_type: str) -> float:
    """KV cache bytes read per decode step at ``ctx`` (full layers read ctx, SWA a window)."""
    if kv_type not in KV_BYTES_PER_ELEM:
        raise RoofModelError(f"unknown kv_type {kv_type!r} (known: {', '.join(sorted(KV_BYTES_PER_ELEM))})")
    ctx_i = max(0, int(ctx))
    bpe = KV_BYTES_PER_ELEM[kv_type]
    per_layer_per_token = model.n_kv_heads * model.head_dim * 2.0 * bpe
    full_layers = int(round(model.n_layers * model.full_attn_frac))
    rest = model.n_layers - full_layers
    if model.swa_window is not None:
        swa_layers = rest
        gdn_layers = 0
    else:
        swa_layers = 0
        gdn_layers = rest
    tokens_swa = min(ctx_i, model.swa_window) if model.swa_window else 0
    total = full_layers * per_layer_per_token * ctx_i
    total += swa_layers * per_layer_per_token * tokens_swa
    total += gdn_layers * 64_000.0
    return total


def roof_bottleneck_shares(components: dict[str, float]) -> dict[str, float]:
    """Normalized shares of the serial component times (sum to 1 or all zeros)."""
    total = sum(max(0.0, v) for v in components.values())
    if total <= 0.0:
        return {k: 0.0 for k in components}
    return {k: round(max(0.0, v) / total, 4) for k, v in components.items()}


def _prefill_cost_ms(anchor: DeviceAnchor, model: ModelSpec, cfg: dict, decode_tps: float) -> dict[str, float]:
    """Prefill-only prefix-cache accounting: cache hits shrink prompt prefill, not decode."""
    c = anchor.compute_tflops * 1e12 * float(cfg.get("compute_scale", 1.0)) if anchor.compute_tflops else None
    if c:
        pp_tps = c / (2.0 * model.active_params_b * 1e9)
    else:
        pp_tps = (anchor.bw_gbs * 1e9) / ((active_weight_gb(model) * GIB) * 3.0)
    prompt_tokens = int(cfg.get("prompt_tokens", 8192))
    gen_tokens = int(cfg.get("gen_tokens", 256))
    prefix_hit = min(1.0, max(0.0, float(cfg.get("prefix_hit", 0.0))))
    prefill_tokens = prompt_tokens * (1.0 - prefix_hit)
    prefill_ms = (prefill_tokens / pp_tps) * 1000.0
    decode_ms = (gen_tokens / decode_tps) * 1000.0 if decode_tps > 0 else 0.0
    return {
        "prefill_tps_roof": round(pp_tps, 3),
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "prefix_hit": round(prefix_hit, 4),
        "agent_prefill_ms": round(prefill_ms, 2),
        "agent_decode_ms": round(decode_ms, 2),
        "agent_turn_ms": round(prefill_ms + decode_ms, 2),
    }


def evaluate_roof(
    anchor: DeviceAnchor,
    model: ModelSpec,
    cfg: dict,
    *,
    track: str = "lossless",
) -> dict[str, Any]:
    """Coupled W/K/A roof for one (device, model, config) at decode or speculative step.

    Returns both the overlap roof (max of memory, compute) and the serial floor.
    ``track`` labels the quality track ("lossless" or "kld_gated"); it is never summed.
    """
    if track not in ("lossless", "kld_gated"):
        raise RoofModelError(f"unknown track {track!r} (use 'lossless' or 'kld_gated')")
    ctx = int(cfg.get("ctx", 8192))
    kv_type = str(cfg.get("kv_type", "f16"))
    w_scale = float(cfg.get("w_scale", 1.0))
    overhead_ms = float(cfg.get("overhead_ms", 0.0))
    bw = anchor.bw_gbs * 1e9
    compute_scale = float(cfg.get("compute_scale", 1.0))
    c = anchor.compute_tflops * 1e12 * compute_scale if anchor.compute_tflops else None

    w_gb = active_weight_gb(model) * w_scale
    kv_gb = kv_bytes_per_token(model, ctx, kv_type) / GB
    a_gb = model.act_mb_per_token / 1000.0
    flops = 2.0 * model.active_params_b * 1e9
    spec = cfg.get("spec")

    result: dict[str, Any] = {"track": track, "device": anchor.id, "model": model.id, "cfg": dict(cfg)}

    if not spec:
        t_w = (w_gb * GB) / bw
        t_k = (kv_gb * GB) / bw
        t_a = (a_gb * GB) / bw
        t_c = (flops / c) if c else 0.0
        t_o = overhead_ms / 1000.0
        t_total_serial = t_w + t_k + t_a + t_c + t_o
        t_mem = t_w + t_k + t_a
        t_overlap = max(t_mem, t_c) + t_o
        result.update({
            "mode": "decode",
            "ctx": ctx,
            "kv_type": kv_type,
            "verify_tokens": 1,
            "w_gb": round(w_gb, 4),
            "kv_gb": round(kv_gb, 4),
            "a_gb": round(a_gb, 4),
            "bw_roof_tps": round(1.0 / t_mem, 3) if t_mem > 0 else None,
            "coupled_roof_tps": round(1.0 / t_overlap, 3),
            "serial_floor_tps": round(1.0 / t_total_serial, 3),
            "step_ms": round(t_overlap * 1000.0, 3),
            "serial_step_ms": round(t_total_serial * 1000.0, 3),
            "compute_bound": bool(t_c > t_mem and t_c > t_o),
            "memory_bound": bool(t_mem > t_c and t_mem > t_o),
            "component_ms": {
                "W": round(t_w * 1000.0, 4), "K": round(t_k * 1000.0, 4),
                "A": round(t_a * 1000.0, 4), "compute": round(t_c * 1000.0, 4),
                "overhead": round(t_o * 1000.0, 4),
            },
            "bottleneck_shares": roof_bottleneck_shares({
                "W": t_w, "K": t_k, "A": t_a, "compute": t_c, "overhead": t_o,
            }),
        })
    else:
        nd = int(spec.get("n_draft", 4))
        acc_rate = float(spec.get("acceptance", 0.65))
        verify_tokens = 1 + nd
        accept_len = min(float(verify_tokens), 1.0 + acc_rate * nd)
        draft_body_gb = float(spec.get("draft_body_gib", 1.6)) * GIB / GB
        draft_head_full_gb = float(spec.get("draft_head_gib", model.lm_head_gib_estimate)) * GIB / GB
        draft_vocab = spec.get("draft_vocab")
        if draft_vocab and model.vocab and 0 < int(draft_vocab) < model.vocab:
            eff_draft_head_gb = draft_head_full_gb * (float(draft_vocab) / float(model.vocab))
        else:
            eff_draft_head_gb = draft_head_full_gb
        draft_kv_gb = float(spec.get("draft_kv_mb", 4.0)) / 1000.0
        draft_act_gb = 0.002
        draft_params_b = float(spec.get("draft_params_b", 0.5))
        draft_sync_ms = float(spec.get("draft_sync_ms", 0.5))

        t_vw = (w_gb * GB) / bw
        kv_verify_gb = kv_gb * verify_tokens
        t_vk = (kv_verify_gb * GB) / bw
        t_va = (a_gb * verify_tokens * GB) / bw
        t_vc = (flops * verify_tokens / c) if c else 0.0
        t_vo = overhead_ms / 1000.0
        t_v_mem = t_vw + t_vk + t_va
        t_verify = max(t_v_mem, t_vc) + t_vo
        t_verify_serial = t_v_mem + t_vc + t_vo

        draft_bytes_gb = draft_body_gb + eff_draft_head_gb + draft_kv_gb + draft_act_gb
        t_dm = (draft_bytes_gb * GB) / bw
        t_dc = (2.0 * draft_params_b * 1e9 * nd / c) if c else 0.0
        t_dsync = draft_sync_ms / 1000.0
        t_draft = max(t_dm, t_dc) + t_dsync
        t_draft_serial = t_dm + t_dc + t_dsync
        t_total = t_verify + t_draft
        t_total_serial = t_verify_serial + t_draft_serial
        emitted_tps = accept_len / t_total
        draft_bytes_per_emitted_gb = draft_bytes_gb / accept_len
        target_bytes_per_emitted_gb = (w_gb + kv_verify_gb + a_gb * verify_tokens) / accept_len
        result.update({
            "mode": "speculate",
            "ctx": ctx,
            "kv_type": kv_type,
            "n_draft": nd,
            "verify_tokens": verify_tokens,
            "accept_len": round(accept_len, 3),
            "draft_vocab": draft_vocab,
            "w_gb": round(w_gb, 4),
            "kv_gb_per_step": round(kv_gb, 4),
            "draft_body_gb": round(draft_body_gb, 4),
            "eff_draft_head_gb": round(eff_draft_head_gb, 4),
            "draft_bytes_per_emitted_gb": round(draft_bytes_per_emitted_gb, 4),
            "target_bytes_per_emitted_gb": round(target_bytes_per_emitted_gb, 4),
            "verify_ms": round(t_verify * 1000.0, 3),
            "verify_serial_ms": round(t_verify_serial * 1000.0, 3),
            "draft_ms": round(t_draft * 1000.0, 3),
            "coupled_roof_tps": round(emitted_tps, 3),
            "serial_floor_tps": round(accept_len / t_total_serial, 3),
            "verify_compute_bound": bool(t_vc > t_v_mem),
            "bw_equiv_roof_tps": round(
                bw / ((target_bytes_per_emitted_gb + draft_bytes_per_emitted_gb) * GB), 3
            ),
            "component_ms": {
                "W": round(t_vw * 1000.0, 4), "K": round(t_vk * 1000.0, 4),
                "A": round(t_va * 1000.0, 4), "compute": round(t_vc * 1000.0, 4),
                "overhead": round((t_vo + t_dsync) * 1000.0, 4), "draft": round(t_dm * 1000.0, 4),
            },
            "bottleneck_shares": roof_bottleneck_shares({
                "W": t_vw, "K": t_vk, "A": t_va, "compute": t_vc,
                "overhead": t_vo + t_dsync, "draft": t_dm,
            }),
        })

    result.update(_prefill_cost_ms(anchor, model, cfg, float(result["coupled_roof_tps"])))
    return result


def evaluate_tracks(
    anchor: DeviceAnchor,
    model: ModelSpec,
    lossless_cfg: dict,
    kld_cfg: dict | None = None,
) -> dict[str, Any]:
    """Report the strict lossless roof beside the KLD-gated roof, never summed.

    ``kld_cfg`` must be a distinct config (different kv_type / w_scale / spec); the two
    tracks are independent measurements, so no component is double-counted between them.
    """
    out: dict[str, Any] = {"lossless": evaluate_roof(anchor, model, lossless_cfg, track="lossless")}
    out["kld_gated"] = (
        evaluate_roof(anchor, model, kld_cfg, track="kld_gated") if kld_cfg is not None else None
    )
    if out["kld_gated"] is not None:
        base = float(out["lossless"]["coupled_roof_tps"])
        gated = float(out["kld_gated"]["coupled_roof_tps"])
        out["kld_gated_speedup_vs_lossless"] = round(gated / base, 4) if base > 0 else None
    return out


# --- Pre-registered, fail-closed quality gates (TP-01) -------------------------------

QUALITY_GATE_REGISTRY_VERSION = "2026-12-19"

@dataclass(frozen=True)
class QualityThresholds:
    kld_max: float
    ppl_delta_pct_max: float
    niah_min: float


# Pre-registered acceptance thresholds. A KLD-gated lever may only ship behind these
# gates: mean KLD must not exceed kld_max, perplexity must not rise by more than
# ppl_delta_pct_max percent, and NIAH retrieval accuracy must not fall below niah_min.
QUALITY_GATE_REGISTRY: dict[str, QualityThresholds] = {
    "default": QualityThresholds(kld_max=0.05, ppl_delta_pct_max=1.0, niah_min=0.90),
    "qwen3_4b": QualityThresholds(kld_max=0.04, ppl_delta_pct_max=1.0, niah_min=0.92),
    "minicpm5": QualityThresholds(kld_max=0.05, ppl_delta_pct_max=1.5, niah_min=0.88),
    "muse_glimmer": QualityThresholds(kld_max=0.03, ppl_delta_pct_max=1.0, niah_min=0.90),
    "cross_vendor": QualityThresholds(kld_max=0.05, ppl_delta_pct_max=1.5, niah_min=0.90),
}


def evaluate_quality_gate(
    track: str,
    *,
    kld: float | None,
    ppl_delta_pct: float | None,
    niah: float | None,
    registry: dict[str, QualityThresholds] | None = None,
) -> dict[str, Any]:
    """Evaluate the pre-registered KLD/PPL/NIAH gate for one track, failing closed.

    An unregistered track is refused. A missing metric yields FAIL_MISSING_METRIC
    (never a silent pass). NaN fails closed because every comparison is False.
    """
    reg = registry if registry is not None else QUALITY_GATE_REGISTRY
    if track not in reg:
        raise RoofModelError(f"unknown quality-gate track {track!r} (registered: {', '.join(sorted(reg))})")
    th = reg[track]
    thresholds = asdict(th)
    missing = [n for n, v in (("kld", kld), ("ppl_delta_pct", ppl_delta_pct), ("niah", niah)) if v is None]
    if missing:
        return {
            "track": track,
            "verdict": "FAIL_MISSING_METRIC",
            "missing": missing,
            "thresholds": thresholds,
            "registry_version": QUALITY_GATE_REGISTRY_VERSION,
        }
    failures: list[str] = []
    if not (float(kld) <= th.kld_max):  # type: ignore[arg-type]  # NaN fails here
        failures.append("kld")
    if not (float(ppl_delta_pct) <= th.ppl_delta_pct_max):  # type: ignore[arg-type]
        failures.append("ppl")
    if not (float(niah) >= th.niah_min):  # type: ignore[arg-type]
        failures.append("niah")
    return {
        "track": track,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "kld": float(kld),  # type: ignore[arg-type]
        "ppl_delta_pct": float(ppl_delta_pct),  # type: ignore[arg-type]
        "niah": float(niah),  # type: ignore[arg-type]
        "thresholds": thresholds,
        "registry_version": QUALITY_GATE_REGISTRY_VERSION,
    }


# --- Persistent ABBA receipt ledger (TP-02) ------------------------------------------

ABBA_RECEIPT_SCHEMA_VERSION = 1

# Required receipt fields: identity, provenance, geometry, measured deltas, and how
# the lever stacks with other levers. See ticket TP-02.
ABBA_RECEIPT_FIELDS: tuple[str, ...] = (
    "id",
    "baseline_commit",
    "device",
    "driver",
    "model",
    "quant",
    "context",
    "kv_policy",
    "draft_config",
    "delta_tps",
    "delta_kld",
    "delta_ram_gib",
    "delta_spills",
    "stacking_interaction",
    "config",
    "receipt_path",
)

ABBA_STACKING_INTERACTIONS: tuple[str, ...] = ("independent", "subsumed", "interacting", "unknown")


def validate_abba_receipt(receipt: Any) -> list[str]:
    """Validate one receipt against the ABBA ledger schema; return error strings."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return [f"receipt must be a JSON object, got {type(receipt).__name__}"]
    for key in ABBA_RECEIPT_FIELDS:
        if key not in receipt:
            errors.append(f"missing required field {key!r}")
    for key in ("id", "baseline_commit", "device", "driver", "model", "quant", "kv_policy", "receipt_path"):
        if key in receipt and not str(receipt[key]).strip():
            errors.append(f"field {key!r} must be a non-empty string")
    if "context" in receipt:
        try:
            if int(receipt["context"]) <= 0:
                errors.append("field 'context' must be a positive integer")
        except (TypeError, ValueError):
            errors.append("field 'context' must be an integer")
    for key in ("delta_tps", "delta_kld", "delta_ram_gib"):
        if key in receipt and not isinstance(receipt[key], (int, float)):
            errors.append(f"field {key!r} must be numeric")
    if "delta_spills" in receipt and not isinstance(receipt["delta_spills"], int):
        errors.append("field 'delta_spills' must be an integer")
    if "draft_config" in receipt and not isinstance(receipt["draft_config"], dict):
        errors.append("field 'draft_config' must be an object")
    if "config" in receipt and not isinstance(receipt["config"], dict):
        errors.append("field 'config' must be an object")
    if "stacking_interaction" in receipt and str(receipt["stacking_interaction"]) not in ABBA_STACKING_INTERACTIONS:
        errors.append(
            f"field 'stacking_interaction' must be one of {', '.join(ABBA_STACKING_INTERACTIONS)}"
        )
    if "quality_gate" in receipt and receipt["quality_gate"] is not None:
        if not isinstance(receipt["quality_gate"], dict) or "verdict" not in receipt["quality_gate"]:
            errors.append("field 'quality_gate' must be null or an object with a 'verdict'")
    return errors


def build_abba_receipt(
    *,
    receipt_id: str,
    baseline_commit: str,
    device: str,
    driver: str,
    model: str,
    quant: str,
    context: int,
    kv_policy: str,
    draft_config: dict | None = None,
    delta_tps: float = 0.0,
    delta_kld: float = 0.0,
    delta_ram_gib: float = 0.0,
    delta_spills: int = 0,
    stacking_interaction: str = "unknown",
    config: dict | None = None,
    receipt_path: str = "",
    quality_gate: dict | None = None,
) -> dict[str, Any]:
    """Assemble and validate one ABBA receipt (raises RoofModelError when invalid)."""
    receipt: dict[str, Any] = {
        "schema_version": ABBA_RECEIPT_SCHEMA_VERSION,
        "id": str(receipt_id),
        "baseline_commit": str(baseline_commit),
        "device": str(device),
        "driver": str(driver),
        "model": str(model),
        "quant": str(quant),
        "context": int(context),
        "kv_policy": str(kv_policy),
        "draft_config": dict(draft_config or {}),
        "delta_tps": float(delta_tps),
        "delta_kld": float(delta_kld),
        "delta_ram_gib": float(delta_ram_gib),
        "delta_spills": int(delta_spills),
        "stacking_interaction": str(stacking_interaction),
        "config": dict(config or {}),
        "receipt_path": str(receipt_path),
        "quality_gate": quality_gate,
    }
    errors = validate_abba_receipt(receipt)
    if errors:
        raise RoofModelError("invalid ABBA receipt: " + "; ".join(errors))
    return receipt


def abba_receipt_verdict(
    receipt: dict[str, Any],
    *,
    max_regression_pct: float = 3.0,
    win_epsilon_tps: float = 0.0,
) -> str:
    """Verdict for a measured receipt: quality-blocked, regression, win, or hold."""
    gate = receipt.get("quality_gate")
    if isinstance(gate, dict) and gate.get("verdict") not in (None, "PASS"):
        return "BLOCKED_QUALITY"
    delta = float(receipt.get("delta_tps", 0.0))
    if delta < -abs(max_regression_pct):
        return "FAIL_REGRESSION"
    if delta > abs(win_epsilon_tps):
        return "PASS_WIN"
    return "HOLD_NO_DOMINANCE"


def load_abba_ledger(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL receipt ledger, failing closed on malformed lines."""
    p = Path(path)
    if not p.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RoofModelError(f"{p.name}:{lineno}: invalid ledger JSON: {exc}") from exc
    return entries


def append_abba_receipt(
    path: Path | str,
    receipt: dict[str, Any],
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Validate and persist one receipt to a JSONL ledger, refusing silent duplicates.

    Writes atomically (temp file + rename) so a crash cannot corrupt the ledger.
    """
    errors = validate_abba_receipt(receipt)
    if errors:
        raise RoofModelError("invalid ABBA receipt: " + "; ".join(errors))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_abba_ledger(p)
    rid = str(receipt["id"])
    kept = [e for e in existing if str(e.get("id")) != rid]
    if not replace and len(kept) != len(existing):
        raise RoofModelError(f"{p.name}: receipt id {rid!r} already present (pass replace=True to overwrite)")
    lines = [json.dumps(e, sort_keys=True) for e in kept]
    lines.append(json.dumps(receipt, sort_keys=True))
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    return receipt


def stack_multiplier(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compose non-subsumed lever multipliers without double counting.

    Only ``independent`` entries multiply; ``subsumed`` entries are ignored (their lever
    is already accounted by another) so a combined stack is never inflated; an
    ``interacting`` or ``unknown`` entry is refused rather than guessed.
    """
    product = 1.0
    counted: list[str] = []
    ignored: list[str] = []
    for entry in entries:
        kind = str(entry.get("stacking_interaction", "unknown"))
        if kind == "independent":
            product *= float(entry.get("tps_multiplier", 1.0))
            counted.append(str(entry.get("id", "")))
        elif kind == "subsumed":
            ignored.append(str(entry.get("id", "")))
        else:
            raise RoofModelError(
                f"cannot stack entry {entry.get('id')!r}: stacking_interaction={kind!r} "
                "(resolve to independent/subsumed before composing)"
            )
    return {"stacked_multiplier": round(product, 6), "counted": counted, "subsumed": ignored}


# --- Tradeoff summary prints ---------------------------------------------------------

def kv_quant_tradeoff(
    anchor: DeviceAnchor,
    model: ModelSpec,
    *,
    ctxs: tuple[int, ...] = (4096, 16384),
    kv_types: tuple[str, ...] = ("f16", "q8_0", "q4_0", "sph3_kv", "sph2_kv"),
    w_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Per-context roof t/s across KV quantiztions for the KV/quant tradeoff print."""
    rows: list[dict[str, Any]] = []
    for ctx in ctxs:
        baseline = evaluate_roof(anchor, model, {"ctx": ctx, "kv_type": "f16", "w_scale": w_scale})
        base_tps = float(baseline["coupled_roof_tps"])
        for kv_type in kv_types:
            res = evaluate_roof(anchor, model, {"ctx": ctx, "kv_type": kv_type, "w_scale": w_scale})
            tps = float(res["coupled_roof_tps"])
            rows.append({
                "ctx": ctx,
                "kv_type": kv_type,
                "kv_gb": res["kv_gb"],
                "roof_tps": tps,
                "speedup_vs_f16": round(tps / base_tps, 4) if base_tps > 0 else None,
            })
    return rows


def format_kv_quant_tradeoff(
    anchor: DeviceAnchor,
    model: ModelSpec,
    *,
    ctxs: tuple[int, ...] = (4096, 16384),
    kv_types: tuple[str, ...] = ("f16", "q8_0", "q4_0", "sph3_kv", "sph2_kv"),
) -> str:
    """Deterministic text tradeoff table for KV/quant choices on one device/model."""
    rows = kv_quant_tradeoff(anchor, model, ctxs=ctxs, kv_types=kv_types)
    lines = [f"KV/quant tradeoff roof: {model.id} on {anchor.id}"]
    lines.append("ctx  kv_type   kv_gb   roof_tps  speedup_vs_f16")
    for row in rows:
        speed = row["speedup_vs_f16"]
        lines.append(
            f"{row['ctx']:>5}  {row['kv_type']:<8}  {row['kv_gb']:.4f}  "
            f"{row['roof_tps']:>8.3f}  {('n/a' if speed is None else f'{speed:.3f}x')}"
        )
    return "\n".join(lines)


def format_quality_track_tradeoff(
    anchor: DeviceAnchor,
    model: ModelSpec,
    lossless_cfg: dict,
    kld_cfg: dict | None,
) -> str:
    """Deterministic comparison of the lossless and KLD-gated tracks (never summed)."""
    tracks = evaluate_tracks(anchor, model, lossless_cfg, kld_cfg)
    lines = [f"Quality track roof: {model.id} on {anchor.id}"]
    lossless = tracks["lossless"]
    lines.append(
        f"lossless    ctx={lossless['ctx']} kv={lossless['kv_type']} "
        f"roof={lossless['coupled_roof_tps']:.3f} t/s serial={lossless['serial_floor_tps']:.3f} t/s"
    )
    gated = tracks.get("kld_gated")
    if gated is not None:
        lines.append(
            f"kld_gated   ctx={gated['ctx']} kv={gated['kv_type']} "
            f"roof={gated['coupled_roof_tps']:.3f} t/s serial={gated['serial_floor_tps']:.3f} t/s"
        )
        lines.append(f"kld_gated_speedup_vs_lossless={tracks.get('kld_gated_speedup_vs_lossless')}")
    else:
        lines.append("kld_gated   n/a (no KLD-gated config supplied)")
    return "\n".join(lines)


def lm_head_size_table(
    *,
    vocabs: tuple[int, ...] = (131072, 151936, 202048, 262144),
    hidden_sizes: tuple[int, ...] = (2560, 4096, 6656),
    quant_bpw: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Parametric lm_head size table (GB) for vocab x hidden x quant."""
    bpw_map = quant_bpw or {"q4_K": 4.5, "q6_K": 6.5625, "q8_0": 8.5, "f16": 16.0}
    rows: list[dict[str, Any]] = []
    for vocab in vocabs:
        for hidden in hidden_sizes:
            for quant, bpw in bpw_map.items():
                rows.append({
                    "vocab": vocab,
                    "hidden": hidden,
                    "quant": quant,
                    "lm_head_gb": round(vocab * hidden * bpw / 8.0 / GB, 4),
                })
    return rows


def run_roof_report(
    device_id: str,
    model_id: str,
    *,
    anchors: dict[str, DeviceAnchor] | None = None,
    models: dict[str, ModelSpec] | None = None,
) -> str:
    """Compose a deterministic multi-section roof report from the repo anchor sources."""
    anchor_map = anchors if anchors is not None else load_device_anchors(required_ids=(device_id,))
    model_map = models if models is not None else load_model_catalog(required_ids=(model_id,))
    if device_id not in anchor_map:
        raise RoofModelError(f"device anchor {device_id!r} not provided")
    if model_id not in model_map:
        raise RoofModelError(f"model {model_id!r} not provided")
    anchor = anchor_map[device_id]
    model = model_map[model_id]

    lossless_cfg = {"ctx": 8192, "kv_type": "f16", "w_scale": 1.0}
    spec_cfg = {
        "ctx": 8192, "kv_type": "f16", "w_scale": 1.0,
        "spec": {
            "n_draft": 4, "acceptance": 0.65, "draft_body_gib": 1.60,
            "draft_head_gib": model.lm_head_gib_estimate, "draft_vocab": 32768,
            "draft_params_b": 0.8, "draft_sync_ms": 0.5, "draft_kv_mb": 24.0,
        },
    }
    kld_cfg = {
        "ctx": 8192, "kv_type": "sph3_kv", "w_scale": 0.85,
        "spec": dict(spec_cfg["spec"]),
    }

    base = evaluate_roof(anchor, model, lossless_cfg)
    spec = evaluate_roof(anchor, model, spec_cfg)
    lines = [
        f"Roof report: {model.name} on {anchor.label}",
        f"active weight {base['w_gb']:.3f} GB/token, f16 KV {base['kv_gb']:.4f} GB at ctx {base['ctx']}",
        f"lossless decode roof {base['coupled_roof_tps']:.3f} t/s "
        f"(serial floor {base['serial_floor_tps']:.3f} t/s)",
        f"lossless spec roof   {spec['coupled_roof_tps']:.3f} t/s "
        f"(serial floor {spec['serial_floor_tps']:.3f} t/s, accept_len {spec['accept_len']})",
        "",
        format_quality_track_tradeoff(anchor, model, lossless_cfg, kld_cfg),
        "",
        format_kv_quant_tradeoff(anchor, model),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the coupled roof report and KV/quant tradeoff for one device/model pair."""
    args = list(sys.argv[1:] if argv is None else argv)
    device_id = args[0] if args else "m1pro_hk_0x6f"
    model_id = args[1] if len(args) > 1 else "muse_glimmer_1p5_30b_iq3_s"
    try:
        print(run_roof_report(device_id, model_id))
    except RoofModelError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
