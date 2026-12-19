#!/usr/bin/env python3
"""
Exact GGUF tensor-level roofline ceiling calculator, macOS iogpu wired-memory
diagnostic, and noise-controlled ABBA dominance gate for SandRunes.

Zero external dependencies; parses GGUF v2/v3 headers + tensor descriptors
without loading weights into RAM.
"""

from __future__ import annotations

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
    19: (256, 56),  # IQ1_S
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
    40: (128, 18),  # Q1_0
    41: (32, 18),   # NVFP4 (approx)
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
_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)(?:ffn_(?:gate|up|down|gate_up)_exps|ffn_(?:gate|up|down)\.\d+)(?:\.|$)")
_VISION_TENSOR_RE = re.compile(r"^(?:v|mm|vision|visual|audio)\.")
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
                return fh.read(slen).decode("utf-8", errors="replace")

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
                        fh.seek(alen * _SCALAR_FMTS[atype][1], os.SEEK_CUR)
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
                        ".full_attention_interval",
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
                gtype, _offset = struct.unpack("<IQ", tail)
                tensors.append({
                    "name": tname,
                    "dims": dims,
                    "type": gtype,
                    "nbytes": _tensor_nbytes(dims, gtype),
                })
    except (OSError, EOFError, struct.error, ValueError, OverflowError):
        pass
    return meta, tensors


def estimate_gguf_kv_gib(
    meta: dict[str, Any],
    ctx: int,
    kv_type: str,
    *,
    ubatch: int = 512,
    n_seq: int = 1,
) -> float:
    """Compute exact KV cache footprint in GiB from GGUF metadata (including interleaved SWA).

    ``ctx`` is the total context (``-c``); with ``n_seq`` server slots the SWA ring grows to
    ``window * n_seq + ubatch`` cells while global-attention layers still share ``ctx`` cells.
    """
    ctx_i = max(0, int(ctx))
    if ctx_i <= 0:
        return 0.0
    arch = str(meta.get("general.architecture") or "")
    n_layers = int(meta.get(f"{arch}.block_count") or 32)
    n_embd = int(meta.get(f"{arch}.embedding_length") or 4096)
    n_head = int(meta.get(f"{arch}.attention.head_count") or 32)
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv") or max(1, n_head // 4))
    head_k = int(meta.get(f"{arch}.attention.key_length") or (n_embd // max(1, n_head)))
    head_v = int(meta.get(f"{arch}.attention.value_length") or head_k)
    swa_window = int(meta.get(f"{arch}.attention.sliding_window") or 0)
    full_interval = int(meta.get(f"{arch}.full_attention_interval") or 0)

    if swa_window > 0 and full_interval > 1:
        n_global = max(1, n_layers // full_interval)
        n_swa = max(0, n_layers - n_global)
    elif arch == "muse_glimmer" and swa_window > 0:
        n_global = max(1, n_layers // 4)
        n_swa = max(0, n_layers - n_global)
    elif arch in ("qwen35", "qwen35moe", "qwen4", "qwen4exp", "qwen4moe"):
        n_global = max(1, n_layers // 4)
        n_swa = 0
    else:
        n_global = n_layers
        n_swa = 0

    bpe = KV_BYTES_PER_ELEM.get(kv_type, 34.0 / 32.0)
    if swa_window > 0 and n_swa > 0:
        raw_swa = min(ctx_i, swa_window * max(1, int(n_seq)) + max(0, int(ubatch)))
        padded_swa = ((raw_swa + 255) // 256) * 256 if raw_swa > 0 else 0
        eff_layer_tokens = float(n_global) * float(ctx_i) + float(n_swa) * float(padded_swa)
    else:
        eff_layer_tokens = float(n_global) * float(ctx_i)
    total_bytes = eff_layer_tokens * float(n_kv) * float(head_k + head_v) * bpe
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
) -> tuple[str, float, str]:
    """
    Resolve `--kv-type auto` for `sandrune serve`:
    Prefers lossless `f16` KV on tiny-KV / SWA / hybrid models when `f16` KV <= 0.50 GiB
    and fits cleanly inside the safe memory budget (avoiding quantized-KV FlashAttention
    overhead on low-KV-layer models like Muse-Glimmer-1.5 and Qwen4). Falls back to `q8_0`.
    """
    if requested_kv != "auto":
        kv_g = estimate_gguf_kv_gib(meta, ctx, requested_kv, ubatch=ubatch, n_seq=n_seq)
        return requested_kv, kv_g, "explicit"
    f16_kv = estimate_gguf_kv_gib(meta, ctx, "f16", ubatch=ubatch, n_seq=n_seq)
    q8_kv = estimate_gguf_kv_gib(meta, ctx, "q8_0", ubatch=ubatch, n_seq=n_seq)
    overhead = max(0.35, min(1.5, model_gib * 0.05))
    if f16_kv <= 0.60 and (model_gib + f16_kv + overhead) <= safe_budget_gib:
        return "f16", f16_kv, "auto_tiny_kv_f16"
    return "q8_0", q8_kv, "auto_q8_0"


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
    all_tensors: list[dict[str, Any]] = []
    for sp in shards:
        m, ts = read_gguf_header_and_tensors(sp)
        if not meta and m:
            meta = m
        all_tensors.extend(ts)

    arch = str(meta.get("general.architecture") or "unknown")
    n_experts = int(meta.get(f"{arch}.expert_count") or 0)
    k_used = int(meta.get(f"{arch}.expert_used_count") or 0)

    dense_bytes = 0
    moe_routed_bytes = 0
    lm_head_bytes = 0
    tok_embd_bytes = 0
    vision_bytes = 0
    n_vocab = 0

    for t in all_tensors:
        name = str(t["name"])
        nb = int(t["nbytes"])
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
        elif _EXPERT_TENSOR_RE.search(name):
            moe_routed_bytes += nb
        else:
            dense_bytes += nb

    # Tied embeddings when explicit output.weight is absent
    if lm_head_bytes == 0 and tok_embd_bytes > 0:
        lm_head_bytes = tok_embd_bytes

    total_file_bytes = sum(sp.stat().st_size for sp in shards if sp.is_file())
    if (dense_bytes + moe_routed_bytes + lm_head_bytes + vision_bytes) == 0 and total_file_bytes > 0:
        # Fallback if synthetic test GGUF has 0 tensors
        dense_bytes = total_file_bytes

    if n_experts > 1 and k_used > 0 and moe_routed_bytes > 0:
        moe_active_bytes = int(round(moe_routed_bytes * (min(k_used, n_experts) / float(n_experts))))
    else:
        moe_active_bytes = moe_routed_bytes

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
        # Union of routed experts across verification block of length ceil(a)
        if n_experts > 1 and k_used > 0 and moe_routed_bytes > 0:
            p_miss = max(0.0, 1.0 - (min(k_used, n_experts) / float(n_experts)))
            verify_moe = int(round(moe_routed_bytes * (1.0 - (p_miss ** a))))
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
            "draft_step_gb": round(draft_bytes / 1e9, 3),
            "bytes_per_emitted_token_gb": round(spec_bpt / 1e9, 3),
            "spec_ceiling_tps": round(spec_tps, 2) if spec_tps is not None else None,
        }

    return {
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
        "kv_full_gib": round(kv_full_gib, 4),
        "bytes_per_token": bytes_per_token,
        "bytes_per_token_gb": round(bytes_per_token / 1e9, 3),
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
