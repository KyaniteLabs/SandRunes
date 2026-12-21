#!/usr/bin/env python3
"""SV-03 disaggregated prefill/decode router and quantized KV transfer estimator.

Evaluates colocated execution (prefill + decode on a single node, zero KV
transfer) against disaggregated execution (prefill on node P, quantized KV
transfer at ``transfer_kv_dtype`` over ``min(P.net_bw_gbps, D.net_bw_gbps)``
with ``max(P.rtt_ms, D.rtt_ms)``, decode on node D).

Disaggregation is selected only when it strictly lowers end-to-end latency
versus the best feasible colocated node (or when no colocated node fits), and
both P and D satisfy VRAM capacity and ``transfer_kv_dtype`` support.

Pure Python standard library, strictly ASCII, fail-closed on malformed inputs.

Usage:
  python3 -m tools.sandrune.disagg_pd --spec /path/to/spec.json [--json]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

SCHEMA = "sandrune.disagg_pd_sv03.v1"

# Exact KV cache byte ratio relative to f16 (2 bytes/element).
# f16:    2/2 = 1.0
# q8_0:   (34/32)/2 = 34/64 = 0.53125
# q4_0:   (18/32)/2 = 18/64 = 0.28125
# iq4_nl: (18/32)/2 = 18/64 = 0.28125
# sph3:   (50/128)/2 = 50/256 = 0.1953125
KV_COMPRESSION_RATIOS: dict[str, float] = {
    "f16": 1.0,
    "q8_0": 0.53125,
    "q4_0": 0.28125,
    "iq4_nl": 0.28125,
    "sph3": 0.1953125,
}

DEFAULT_KV_DTYPES: tuple[str, ...] = tuple(KV_COMPRESSION_RATIOS.keys())

# 1 Gbps (SI) = 1e9 bits/s = 125_000_000 bytes/s = 125_000 bytes/ms.
_BYTES_PER_MS_PER_GBPS = 125_000.0
_MAX_CROSSOVER_SEARCH_TOKENS = 1_000_000_000_000

_SPEC_ROOT_KEYS = frozenset({"nodes", "request", "transfer_kv_dtype"})
_NODE_KEYS = frozenset({
    "node_id",
    "prefill_tps",
    "decode_tps",
    "free_vram_bytes",
    "net_bw_gbps",
    "rtt_ms",
    "kv_dtypes_supported",
})
_REQUEST_KEYS = frozenset({
    "prompt_tokens",
    "expected_gen_tokens",
    "kv_bytes_per_token_f16",
    "preferred_kv_dtype",
})


@dataclass(frozen=True)
class ComputeNode:
    node_id: str
    prefill_tps: float
    decode_tps: float
    free_vram_bytes: int
    net_bw_gbps: float
    rtt_ms: float
    kv_dtypes_supported: tuple[str, ...] = DEFAULT_KV_DTYPES


@dataclass(frozen=True)
class PrefillDecodeRequest:
    prompt_tokens: int
    expected_gen_tokens: int
    kv_bytes_per_token_f16: float
    preferred_kv_dtype: str = "f16"


@dataclass(frozen=True)
class _ValidatedNode:
    node_id: str
    prefill_tps: float
    decode_tps: float
    free_vram_bytes: int
    net_bw_gbps: float
    rtt_ms: float
    kv_dtypes_supported: frozenset[str]


@dataclass(frozen=True)
class _ColocatedEval:
    node_id: str
    ttft_ms: float
    kv_transfer_ms: float
    decode_ms: float
    total_ms: float
    kv_transfer_bytes: int
    vram_bytes: int
    kv_dtype: str


@dataclass(frozen=True)
class _DisaggEval:
    prefill_node: str
    decode_node: str
    ttft_ms: float
    kv_transfer_ms: float
    decode_ms: float
    total_ms: float
    kv_transfer_bytes: int
    prefill_vram_bytes: int
    decode_vram_bytes: int
    effective_bw_gbps: float
    effective_rtt_ms: float
    kv_dtype: str


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_node_id(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"node_id must be a string, got {type(value).__name__}")
    if _has_control_chars(value):
        raise ValueError(f"node_id must not contain control characters: {value!r}")
    if not value or not value.strip():
        raise ValueError("node_id must be non-empty")
    if value != value.strip():
        raise ValueError(f"node_id must not have leading or trailing whitespace: {value!r}")
    return value


def _validate_kv_dtype(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {type(value).__name__}")
    if _has_control_chars(value):
        raise ValueError(f"{label} must not contain control characters: {value!r}")
    norm = value.strip().lower()
    if norm not in KV_COMPRESSION_RATIOS:
        supported = ", ".join(DEFAULT_KV_DTYPES)
        raise ValueError(f"unknown {label} {value!r}; expected one of: {supported}")
    if value != norm:
        raise ValueError(f"{label} must be canonical lowercase without whitespace, got {value!r}")
    return norm


def _validate_finite_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{label} must be >= 0, got {fval!r}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{label} must be > 0, got {fval!r}")
    return fval


def _validate_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {value!r}")
    if value <= 0:
        raise ValueError(f"{label} must be > 0, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    return value


def _checked_finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} overflowed to non-finite value: {value!r}")
    return value


def _checked_kv_bytes(tokens: int, kv_bytes_per_token_f16: float, ratio: float, label: str) -> int:
    try:
        raw = float(tokens) * kv_bytes_per_token_f16 * ratio
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float range") from exc
    if not math.isfinite(raw) or raw < 0.0:
        raise ValueError(f"{label} is non-finite: {raw!r}")
    return math.ceil(raw)


def _validate_dtypes_supported(value: object, node_id: str) -> frozenset[str]:
    if isinstance(value, (str, bytes, dict)) or not isinstance(value, (list, tuple, set, frozenset)):
        raise ValueError(
            f"node {node_id!r} kv_dtypes_supported must be a sequence or set of dtype names"
        )
    if not value:
        raise ValueError(f"node {node_id!r} kv_dtypes_supported must be non-empty")
    out: set[str] = set()
    for item in value:
        out.add(_validate_kv_dtype(item, f"node {node_id!r} kv_dtypes_supported entry"))
    return frozenset(out)


def _validate_nodes(nodes: object) -> list[_ValidatedNode]:
    if isinstance(nodes, (str, bytes, dict)) or not isinstance(nodes, Sequence):
        raise ValueError("nodes must be a non-empty sequence of ComputeNode")
    if not nodes:
        raise ValueError("nodes must be non-empty")
    seen: set[str] = set()
    validated: list[_ValidatedNode] = []
    for idx, node in enumerate(nodes):
        if not isinstance(node, ComputeNode):
            raise ValueError(f"nodes[{idx}] must be a ComputeNode, got {type(node).__name__}")
        nid = _validate_node_id(node.node_id)
        if nid in seen:
            raise ValueError(f"duplicate node_id: {nid!r}")
        seen.add(nid)
        prefix = f"node {nid!r}"
        prefill_tps = _validate_finite_float(node.prefill_tps, f"{prefix} prefill_tps")
        decode_tps = _validate_finite_float(node.decode_tps, f"{prefix} decode_tps")
        free_vram = _validate_positive_int(node.free_vram_bytes, f"{prefix} free_vram_bytes")
        net_bw = _validate_finite_float(node.net_bw_gbps, f"{prefix} net_bw_gbps")
        rtt_ms = _validate_finite_float(node.rtt_ms, f"{prefix} rtt_ms", allow_zero=True)
        dtypes = _validate_dtypes_supported(node.kv_dtypes_supported, nid)
        validated.append(
            _ValidatedNode(
                node_id=nid,
                prefill_tps=prefill_tps,
                decode_tps=decode_tps,
                free_vram_bytes=free_vram,
                net_bw_gbps=net_bw,
                rtt_ms=rtt_ms,
                kv_dtypes_supported=dtypes,
            )
        )
    return validated


def _validate_request(request: object) -> PrefillDecodeRequest:
    if not isinstance(request, PrefillDecodeRequest):
        raise ValueError(f"request must be a PrefillDecodeRequest, got {type(request).__name__}")
    prompt_tokens = _validate_positive_int(request.prompt_tokens, "prompt_tokens")
    gen_tokens = _validate_positive_int(request.expected_gen_tokens, "expected_gen_tokens")
    kv_bpt = _validate_finite_float(request.kv_bytes_per_token_f16, "kv_bytes_per_token_f16")
    pref_dtype = _validate_kv_dtype(request.preferred_kv_dtype, "preferred_kv_dtype")
    # Ensure total token count stays safely representable.
    _validate_positive_int(prompt_tokens + gen_tokens, "total_tokens")
    return PrefillDecodeRequest(
        prompt_tokens=prompt_tokens,
        expected_gen_tokens=gen_tokens,
        kv_bytes_per_token_f16=kv_bpt,
        preferred_kv_dtype=pref_dtype,
    )


def _eval_colocated(
    node: _ValidatedNode,
    prompt_tokens: int,
    gen_tokens: int,
    kv_bytes_per_token_f16: float,
    kv_dtype: str,
) -> _ColocatedEval:
    ratio = KV_COMPRESSION_RATIOS[kv_dtype]
    vram_bytes = _checked_kv_bytes(
        prompt_tokens + gen_tokens,
        kv_bytes_per_token_f16,
        ratio,
        f"colocated vram_bytes for {node.node_id!r}",
    )
    ttft_ms = _checked_finite((float(prompt_tokens) / node.prefill_tps) * 1000.0, "colocated ttft_ms")
    decode_ms = _checked_finite((float(gen_tokens) / node.decode_tps) * 1000.0, "colocated decode_ms")
    total_ms = _checked_finite(ttft_ms + decode_ms, "colocated total_ms")
    return _ColocatedEval(
        node_id=node.node_id,
        ttft_ms=ttft_ms,
        kv_transfer_ms=0.0,
        decode_ms=decode_ms,
        total_ms=total_ms,
        kv_transfer_bytes=0,
        vram_bytes=vram_bytes,
        kv_dtype=kv_dtype,
    )


def _eval_disagg(
    p_node: _ValidatedNode,
    d_node: _ValidatedNode,
    prompt_tokens: int,
    gen_tokens: int,
    kv_bytes_per_token_f16: float,
    transfer_kv_dtype: str,
) -> _DisaggEval:
    ratio = KV_COMPRESSION_RATIOS[transfer_kv_dtype]
    xfer_bytes = _checked_kv_bytes(
        prompt_tokens,
        kv_bytes_per_token_f16,
        ratio,
        f"kv_transfer_bytes for {p_node.node_id!r}->{d_node.node_id!r}",
    )
    d_vram_bytes = _checked_kv_bytes(
        prompt_tokens + gen_tokens,
        kv_bytes_per_token_f16,
        ratio,
        f"decode vram_bytes for {d_node.node_id!r}",
    )
    eff_bw_gbps = min(p_node.net_bw_gbps, d_node.net_bw_gbps)
    eff_rtt_ms = max(p_node.rtt_ms, d_node.rtt_ms)
    bytes_per_ms = _checked_finite(eff_bw_gbps * _BYTES_PER_MS_PER_GBPS, "bytes_per_ms")
    xfer_ms = _checked_finite(eff_rtt_ms + (float(xfer_bytes) / bytes_per_ms), "kv_transfer_ms")
    prefill_ms = _checked_finite((float(prompt_tokens) / p_node.prefill_tps) * 1000.0, "prefill_ms")
    ttft_ms = _checked_finite(prefill_ms + xfer_ms, "disagg ttft_ms")
    decode_ms = _checked_finite((float(gen_tokens) / d_node.decode_tps) * 1000.0, "disagg decode_ms")
    total_ms = _checked_finite(ttft_ms + decode_ms, "disagg total_ms")
    return _DisaggEval(
        prefill_node=p_node.node_id,
        decode_node=d_node.node_id,
        ttft_ms=ttft_ms,
        kv_transfer_ms=xfer_ms,
        decode_ms=decode_ms,
        total_ms=total_ms,
        kv_transfer_bytes=xfer_bytes,
        prefill_vram_bytes=xfer_bytes,
        decode_vram_bytes=d_vram_bytes,
        effective_bw_gbps=eff_bw_gbps,
        effective_rtt_ms=eff_rtt_ms,
        kv_dtype=transfer_kv_dtype,
    )


def _exact_disagg_beats_colocated(
    p_node: _ValidatedNode,
    d_node: _ValidatedNode,
    c_node: _ValidatedNode,
    prompt_tokens: int,
    gen_tokens: int,
    kv_bytes_per_token_f16: float,
    transfer_kv_dtype: str,
) -> bool:
    ratio = KV_COMPRESSION_RATIOS[transfer_kv_dtype]
    raw_bytes = float(prompt_tokens) * kv_bytes_per_token_f16 * ratio
    if not math.isfinite(raw_bytes) or raw_bytes < 0.0:
        return False
    xfer_bytes = math.ceil(raw_bytes)
    eff_bw_gbps = min(p_node.net_bw_gbps, d_node.net_bw_gbps)
    eff_rtt_ms = max(p_node.rtt_ms, d_node.rtt_ms)
    bytes_per_ms = eff_bw_gbps * _BYTES_PER_MS_PER_GBPS
    pd_total = (
        (float(prompt_tokens) / p_node.prefill_tps) * 1000.0
        + eff_rtt_ms
        + (float(xfer_bytes) / bytes_per_ms)
        + (float(gen_tokens) / d_node.decode_tps) * 1000.0
    )
    c_total = (
        (float(prompt_tokens) / c_node.prefill_tps) * 1000.0
        + (float(gen_tokens) / c_node.decode_tps) * 1000.0
    )
    return math.isfinite(pd_total) and math.isfinite(c_total) and (pd_total < c_total)


def _intersect_interval(
    intervals: list[tuple[int, int | None]],
    lo: int,
    hi: int | None,
) -> list[tuple[int, int | None]]:
    out: list[tuple[int, int | None]] = []
    for a, b in intervals:
        na = max(a, lo)
        if b is None and hi is None:
            nb: int | None = None
        elif b is None:
            nb = hi
        elif hi is None:
            nb = b
        else:
            nb = min(b, hi)
        if nb is None or na <= nb:
            out.append((na, nb))
    return out


def _compute_crossover_prompt_tokens(
    nodes: list[_ValidatedNode],
    gen_tokens: int,
    kv_bytes_per_token_f16: float,
    preferred_kv_dtype: str,
    transfer_kv_dtype: str,
) -> int | None:
    """Return minimum prompt length L >= 1 where some dtype-compatible disaggregated
    pair strictly beats every dtype-compatible colocated node on end-to-end latency.
    Returns None if no such finite prompt length exists (up to 1e12 tokens).
    """
    coloc_nodes = [n for n in nodes if preferred_kv_dtype in n.kv_dtypes_supported]
    xfer_nodes = [n for n in nodes if transfer_kv_dtype in n.kv_dtypes_supported]
    if len(xfer_nodes) < 2 or not coloc_nodes:
        return None

    ratio = KV_COMPRESSION_RATIOS[transfer_kv_dtype]
    best: int | None = None

    for p_node in xfer_nodes:
        for d_node in xfer_nodes:
            if p_node.node_id == d_node.node_id:
                continue
            eff_bw = min(p_node.net_bw_gbps, d_node.net_bw_gbps)
            eff_rtt = max(p_node.rtt_ms, d_node.rtt_ms)
            bytes_per_ms = eff_bw * _BYTES_PER_MS_PER_GBPS
            alpha_pd = (1000.0 / p_node.prefill_tps) + ((kv_bytes_per_token_f16 * ratio) / bytes_per_ms)
            beta_pd = eff_rtt + (float(gen_tokens) / d_node.decode_tps) * 1000.0
            ceil_slack_ms = 1.0 / bytes_per_ms
            if not (math.isfinite(alpha_pd) and math.isfinite(beta_pd) and math.isfinite(ceil_slack_ms)):
                continue

            allowed: list[tuple[int, int | None]] = [(1, _MAX_CROSSOVER_SEARCH_TOKENS)]
            for c_node in coloc_nodes:
                alpha_c = 1000.0 / c_node.prefill_tps
                beta_c = (float(gen_tokens) / c_node.decode_tps) * 1000.0
                slope_diff = alpha_c - alpha_pd
                intercept_diff = beta_pd - beta_c

                if slope_diff > 0.0:
                    if intercept_diff < 0.0:
                        lo = 1
                    else:
                        raw_lo = intercept_diff / slope_diff
                        if not math.isfinite(raw_lo) or raw_lo >= _MAX_CROSSOVER_SEARCH_TOKENS:
                            allowed = []
                            break
                        lo = max(1, int(math.floor(raw_lo)) + 1)
                    # Account for up to <1 byte ceil rounding in kv_transfer_bytes.
                    hi_raw = (intercept_diff + ceil_slack_ms) / slope_diff
                    if math.isfinite(hi_raw) and hi_raw >= 0.0:
                        hi_probe = min(_MAX_CROSSOVER_SEARCH_TOKENS, max(lo, int(math.floor(hi_raw)) + 2))
                    else:
                        hi_probe = min(_MAX_CROSSOVER_SEARCH_TOKENS, lo + 64)
                    # Refine forward if ceil pushes the crossing up by a token or two.
                    if not _exact_disagg_beats_colocated(
                        p_node, d_node, c_node, lo, gen_tokens, kv_bytes_per_token_f16, transfer_kv_dtype
                    ):
                        if not _exact_disagg_beats_colocated(
                            p_node, d_node, c_node, hi_probe, gen_tokens, kv_bytes_per_token_f16, transfer_kv_dtype
                        ):
                            allowed = []
                            break
                        left, right = lo, hi_probe
                        while left < right:
                            mid = (left + right) // 2
                            if _exact_disagg_beats_colocated(
                                p_node, d_node, c_node, mid, gen_tokens, kv_bytes_per_token_f16, transfer_kv_dtype
                            ):
                                right = mid
                            else:
                                left = mid + 1
                        lo = left
                    allowed = _intersect_interval(allowed, lo, None)
                elif slope_diff < 0.0:
                    # Disaggregation can only win for shorter prompts against this colocated node.
                    neg_slope = -slope_diff
                    if intercept_diff >= 0.0:
                        allowed = []
                        break
                    raw_hi = (-intercept_diff) / neg_slope
                    if not math.isfinite(raw_hi) or raw_hi < 1.0:
                        allowed = []
                        break
                    hi = min(_MAX_CROSSOVER_SEARCH_TOKENS, int(math.floor(raw_hi)))
                    while hi >= 1 and not _exact_disagg_beats_colocated(
                        p_node, d_node, c_node, hi, gen_tokens, kv_bytes_per_token_f16, transfer_kv_dtype
                    ):
                        hi -= 1
                    if hi < 1:
                        allowed = []
                        break
                    allowed = _intersect_interval(allowed, 1, hi)
                else:
                    if not _exact_disagg_beats_colocated(
                        p_node, d_node, c_node, 1, gen_tokens, kv_bytes_per_token_f16, transfer_kv_dtype
                    ):
                        allowed = []
                        break

                if not allowed:
                    break

            if not allowed:
                continue
            cand = allowed[0][0]
            if best is None or cand < best:
                best = cand

    return best


def _colocated_to_dict(ev: _ColocatedEval | None) -> dict[str, Any] | None:
    if ev is None:
        return None
    return {
        "node_id": ev.node_id,
        "ttft_ms": ev.ttft_ms,
        "kv_transfer_ms": ev.kv_transfer_ms,
        "decode_ms": ev.decode_ms,
        "total_ms": ev.total_ms,
        "kv_transfer_bytes": ev.kv_transfer_bytes,
        "vram_bytes": ev.vram_bytes,
        "kv_dtype": ev.kv_dtype,
    }


def _disagg_to_dict(ev: _DisaggEval | None) -> dict[str, Any] | None:
    if ev is None:
        return None
    return {
        "prefill_node": ev.prefill_node,
        "decode_node": ev.decode_node,
        "ttft_ms": ev.ttft_ms,
        "kv_transfer_ms": ev.kv_transfer_ms,
        "decode_ms": ev.decode_ms,
        "total_ms": ev.total_ms,
        "kv_transfer_bytes": ev.kv_transfer_bytes,
        "prefill_vram_bytes": ev.prefill_vram_bytes,
        "decode_vram_bytes": ev.decode_vram_bytes,
        "effective_bw_gbps": ev.effective_bw_gbps,
        "effective_rtt_ms": ev.effective_rtt_ms,
        "kv_dtype": ev.kv_dtype,
    }


def plan_prefill_decode_split(
    nodes: Sequence[ComputeNode],
    request: PrefillDecodeRequest,
    *,
    transfer_kv_dtype: str = "q8_0",
) -> dict[str, Any]:
    """Plan colocated vs disaggregated prefill/decode execution.

    Returns a deterministic receipt dict compliant with strict RFC-8259 JSON
    (no NaN/Infinity values). Raises ValueError on invalid inputs or when no
    feasible colocated or disaggregated placement satisfies VRAM and dtype
    constraints.
    """
    v_nodes = _validate_nodes(nodes)
    v_req = _validate_request(request)
    xfer_dtype = _validate_kv_dtype(transfer_kv_dtype, "transfer_kv_dtype")

    colocated_candidates: list[_ColocatedEval] = []
    for node in v_nodes:
        if v_req.preferred_kv_dtype not in node.kv_dtypes_supported:
            continue
        ev = _eval_colocated(
            node,
            v_req.prompt_tokens,
            v_req.expected_gen_tokens,
            v_req.kv_bytes_per_token_f16,
            v_req.preferred_kv_dtype,
        )
        if node.free_vram_bytes >= ev.vram_bytes:
            colocated_candidates.append(ev)

    disagg_candidates: list[_DisaggEval] = []
    for p_node in v_nodes:
        if xfer_dtype not in p_node.kv_dtypes_supported:
            continue
        for d_node in v_nodes:
            if p_node.node_id == d_node.node_id:
                continue
            if xfer_dtype not in d_node.kv_dtypes_supported:
                continue
            ev = _eval_disagg(
                p_node,
                d_node,
                v_req.prompt_tokens,
                v_req.expected_gen_tokens,
                v_req.kv_bytes_per_token_f16,
                xfer_dtype,
            )
            if p_node.free_vram_bytes >= ev.prefill_vram_bytes and d_node.free_vram_bytes >= ev.decode_vram_bytes:
                disagg_candidates.append(ev)

    best_coloc = (
        min(colocated_candidates, key=lambda c: (c.total_ms, c.ttft_ms, c.node_id))
        if colocated_candidates
        else None
    )
    best_disagg = (
        min(
            disagg_candidates,
            key=lambda d: (d.total_ms, d.ttft_ms, d.kv_transfer_bytes, d.prefill_node, d.decode_node),
        )
        if disagg_candidates
        else None
    )

    if best_coloc is None and best_disagg is None:
        raise ValueError(
            "no feasible colocated or disaggregated placement satisfies VRAM and KV dtype constraints"
        )

    crossover = _compute_crossover_prompt_tokens(
        v_nodes,
        v_req.expected_gen_tokens,
        v_req.kv_bytes_per_token_f16,
        v_req.preferred_kv_dtype,
        xfer_dtype,
    )

    use_disagg = best_disagg is not None and (
        best_coloc is None or best_disagg.total_ms < best_coloc.total_ms
    )

    if use_disagg:
        assert best_disagg is not None
        speedup = (
            _checked_finite(best_coloc.total_ms / best_disagg.total_ms, "speedup_vs_colocated")
            if best_coloc is not None
            else None
        )
        reason = (
            "disaggregated_only_feasible"
            if best_coloc is None
            else "disaggregated_lower_total_ms"
        )
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "mode": "disaggregated",
            "prefill_node": best_disagg.prefill_node,
            "decode_node": best_disagg.decode_node,
            "preferred_kv_dtype": v_req.preferred_kv_dtype,
            "transfer_kv_dtype": xfer_dtype,
            "kv_compression_ratio": KV_COMPRESSION_RATIOS[xfer_dtype],
            "prompt_tokens": v_req.prompt_tokens,
            "expected_gen_tokens": v_req.expected_gen_tokens,
            "kv_bytes_per_token_f16": v_req.kv_bytes_per_token_f16,
            "ttft_ms": best_disagg.ttft_ms,
            "kv_transfer_ms": best_disagg.kv_transfer_ms,
            "decode_ms": best_disagg.decode_ms,
            "total_ms": best_disagg.total_ms,
            "kv_transfer_bytes": best_disagg.kv_transfer_bytes,
            "prefill_vram_bytes": best_disagg.prefill_vram_bytes,
            "decode_vram_bytes": best_disagg.decode_vram_bytes,
            "effective_bw_gbps": best_disagg.effective_bw_gbps,
            "effective_rtt_ms": best_disagg.effective_rtt_ms,
            "speedup_vs_colocated": speedup,
            "crossover_prompt_tokens": crossover,
            "best_colocated": _colocated_to_dict(best_coloc),
            "best_disaggregated": _disagg_to_dict(best_disagg),
            "reason": reason,
        }
    else:
        assert best_coloc is not None
        if best_disagg is None:
            reason = "colocated_no_feasible_disagg_pair"
        else:
            reason = "colocated_faster_or_equal"
        receipt = {
            "schema": SCHEMA,
            "mode": "colocated",
            "prefill_node": best_coloc.node_id,
            "decode_node": best_coloc.node_id,
            "preferred_kv_dtype": v_req.preferred_kv_dtype,
            "transfer_kv_dtype": xfer_dtype,
            "kv_compression_ratio": KV_COMPRESSION_RATIOS[xfer_dtype],
            "prompt_tokens": v_req.prompt_tokens,
            "expected_gen_tokens": v_req.expected_gen_tokens,
            "kv_bytes_per_token_f16": v_req.kv_bytes_per_token_f16,
            "ttft_ms": best_coloc.ttft_ms,
            "kv_transfer_ms": 0.0,
            "decode_ms": best_coloc.decode_ms,
            "total_ms": best_coloc.total_ms,
            "kv_transfer_bytes": 0,
            "prefill_vram_bytes": best_coloc.vram_bytes,
            "decode_vram_bytes": best_coloc.vram_bytes,
            "effective_bw_gbps": None,
            "effective_rtt_ms": 0.0,
            "speedup_vs_colocated": 1.0,
            "crossover_prompt_tokens": crossover,
            "best_colocated": _colocated_to_dict(best_coloc),
            "best_disaggregated": _disagg_to_dict(best_disagg),
            "reason": reason,
        }

    # Verify strict RFC-8259 serializability before returning.
    json.dumps(receipt, allow_nan=False)
    return receipt


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON numeric constant rejected: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _check_keys(obj: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        raise ValueError(f"unknown {label} key(s): {', '.join(extra)}")


def parse_spec_json_text(text: str) -> tuple[list[ComputeNode], PrefillDecodeRequest, str]:
    raw = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(raw, dict):
        raise ValueError("spec JSON root must be an object")
    _check_keys(raw, _SPEC_ROOT_KEYS, "spec")
    if "nodes" not in raw:
        raise ValueError("spec JSON missing required key 'nodes'")
    if "request" not in raw:
        raise ValueError("spec JSON missing required key 'request'")

    raw_nodes = raw["nodes"]
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("spec JSON 'nodes' must be a non-empty array")
    nodes: list[ComputeNode] = []
    for idx, entry in enumerate(raw_nodes):
        if not isinstance(entry, dict):
            raise ValueError(f"nodes[{idx}] must be an object")
        _check_keys(entry, _NODE_KEYS, f"nodes[{idx}]")
        for req_key in ("node_id", "prefill_tps", "decode_tps", "free_vram_bytes", "net_bw_gbps", "rtt_ms"):
            if req_key not in entry:
                raise ValueError(f"nodes[{idx}] missing required key '{req_key}'")
        dtypes_raw = entry.get("kv_dtypes_supported", list(DEFAULT_KV_DTYPES))
        if isinstance(dtypes_raw, (str, bytes, dict)) or not isinstance(dtypes_raw, list):
            raise ValueError(f"nodes[{idx}].kv_dtypes_supported must be a JSON array")
        nodes.append(
            ComputeNode(
                node_id=entry["node_id"],
                prefill_tps=entry["prefill_tps"],
                decode_tps=entry["decode_tps"],
                free_vram_bytes=entry["free_vram_bytes"],
                net_bw_gbps=entry["net_bw_gbps"],
                rtt_ms=entry["rtt_ms"],
                kv_dtypes_supported=tuple(dtypes_raw),
            )
        )

    raw_req = raw["request"]
    if not isinstance(raw_req, dict):
        raise ValueError("spec JSON 'request' must be an object")
    _check_keys(raw_req, _REQUEST_KEYS, "request")
    for req_key in ("prompt_tokens", "expected_gen_tokens", "kv_bytes_per_token_f16"):
        if req_key not in raw_req:
            raise ValueError(f"request missing required key '{req_key}'")
    request = PrefillDecodeRequest(
        prompt_tokens=raw_req["prompt_tokens"],
        expected_gen_tokens=raw_req["expected_gen_tokens"],
        kv_bytes_per_token_f16=raw_req["kv_bytes_per_token_f16"],
        preferred_kv_dtype=raw_req.get("preferred_kv_dtype", "f16"),
    )

    transfer_kv_dtype = raw.get("transfer_kv_dtype", "q8_0")
    return nodes, request, transfer_kv_dtype


def load_spec_json(path: str | Path) -> tuple[list[ComputeNode], PrefillDecodeRequest, str]:
    text = Path(path).read_text(encoding="utf-8")
    return parse_spec_json_text(text)


def format_receipt_json(receipt: dict[str, Any]) -> str:
    return json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)


def format_receipt_text(receipt: dict[str, Any]) -> str:
    crossover = receipt["crossover_prompt_tokens"]
    crossover_str = str(crossover) if crossover is not None else "none"
    return (
        f"mode={receipt['mode']} "
        f"prefill={receipt['prefill_node']} "
        f"decode={receipt['decode_node']} "
        f"ttft_ms={receipt['ttft_ms']:.3f} "
        f"kv_transfer_ms={receipt['kv_transfer_ms']:.3f} "
        f"decode_ms={receipt['decode_ms']:.3f} "
        f"total_ms={receipt['total_ms']:.3f} "
        f"kv_transfer_bytes={receipt['kv_transfer_bytes']} "
        f"transfer_kv_dtype={receipt['transfer_kv_dtype']} "
        f"crossover_prompt_tokens={crossover_str} "
        f"reason={receipt['reason']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SV-03 disaggregated prefill/decode split and KV transfer planner"
    )
    parser.add_argument("--spec", required=True, help="Path to JSON planning spec")
    parser.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON receipt")
    args = parser.parse_args(argv)

    try:
        nodes, request, transfer_kv_dtype = load_spec_json(args.spec)
        receipt = plan_prefill_decode_split(
            nodes,
            request,
            transfer_kv_dtype=transfer_kv_dtype,
        )
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(format_receipt_json(receipt))
    else:
        print(format_receipt_text(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
