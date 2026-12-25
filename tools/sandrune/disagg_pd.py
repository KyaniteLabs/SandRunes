#!/usr/bin/env python3
"""SV-03 disaggregated prefill/decode router and quantized KV transfer estimator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.disagg_pd_sv03.v1"
KV_COMPRESSION_RATIOS: dict[str, float] = dict(_pb.load_planner_catalog("disagg_pd_kv_ratios"))
DEFAULT_KV_DTYPES: tuple[str, ...] = tuple(KV_COMPRESSION_RATIOS.keys())
_BYTES_PER_MS_PER_GBPS, _MAX_CROSSOVER_SEARCH_TOKENS = 125_000.0, 1_000_000_000_000
_SPEC_ROOT_KEYS = frozenset({"nodes", "request", "transfer_kv_dtype"})
_NODE_KEYS = frozenset({"node_id", "prefill_tps", "decode_tps", "free_vram_bytes", "net_bw_gbps", "rtt_ms", "kv_dtypes_supported"})
_REQUEST_KEYS = frozenset({"prompt_tokens", "expected_gen_tokens", "kv_bytes_per_token_f16", "preferred_kv_dtype"})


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


def _validate_node_id(value: object) -> str:
    s = _pb.require_str(value, "node_id")
    if s != s.strip():
        raise ValueError(f"node_id must not have leading or trailing whitespace: {value!r}")
    return s


def _validate_kv_dtype(value: object, label: str) -> str:
    s = _pb.require_str(value, label, allow_empty=True)
    norm = s.strip().lower()
    if norm not in KV_COMPRESSION_RATIOS:
        raise ValueError(f"unknown {label} {value!r}; expected one of: {', '.join(DEFAULT_KV_DTYPES)}")
    if s != norm:
        raise ValueError(f"{label} must be canonical lowercase without whitespace, got {value!r}")
    return norm


def _validate_finite_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    try:
        return _pb.require_finite_float(value, label, min_value=0.0 if allow_zero else None, positive=not allow_zero)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float range") from exc


def _validate_positive_int(value: object, label: str) -> int:
    v = _pb.require_int(value, label, min_value=1)
    try:
        fval = float(v)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    return v


def _checked_finite(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} overflowed to non-finite value: {value!r}")
    return value


def _checked_kv_bytes(tokens: int, kv_bpt_f16: float, ratio: float, label: str) -> int:
    try:
        raw = float(tokens) * kv_bpt_f16 * ratio
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float range") from exc
    if not math.isfinite(raw) or raw < 0.0:
        raise ValueError(f"{label} is non-finite: {raw!r}")
    return math.ceil(raw)


def _validate_nodes(nodes: object) -> list[_ValidatedNode]:
    if isinstance(nodes, (str, bytes, dict)) or not isinstance(nodes, Sequence) or not nodes:
        raise ValueError("nodes must be a non-empty sequence of ComputeNode")
    seen: set[str] = set()
    out: list[_ValidatedNode] = []
    for idx, node in enumerate(nodes):
        if not isinstance(node, ComputeNode):
            raise ValueError(f"nodes[{idx}] must be a ComputeNode, got {type(node).__name__}")
        nid = _validate_node_id(node.node_id)
        if nid in seen:
            raise ValueError(f"duplicate node_id: {nid!r}")
        seen.add(nid)
        ds = node.kv_dtypes_supported
        if isinstance(ds, (str, bytes, dict)) or not isinstance(ds, (list, tuple, set, frozenset)) or not ds:
            raise ValueError(f"node {nid!r} kv_dtypes_supported must be a non-empty sequence or set of dtype names")
        dtypes = frozenset(_validate_kv_dtype(item, f"node {nid!r} kv_dtypes_supported entry") for item in ds)
        pfx = f"node {nid!r}"
        out.append(_ValidatedNode(
            nid, _validate_finite_float(node.prefill_tps, f"{pfx} prefill_tps"),
            _validate_finite_float(node.decode_tps, f"{pfx} decode_tps"),
            _validate_positive_int(node.free_vram_bytes, f"{pfx} free_vram_bytes"),
            _validate_finite_float(node.net_bw_gbps, f"{pfx} net_bw_gbps"),
            _validate_finite_float(node.rtt_ms, f"{pfx} rtt_ms", allow_zero=True), dtypes,
        ))
    return out


def _validate_request(request: object) -> PrefillDecodeRequest:
    if not isinstance(request, PrefillDecodeRequest):
        raise ValueError(f"request must be a PrefillDecodeRequest, got {type(request).__name__}")
    pt = _validate_positive_int(request.prompt_tokens, "prompt_tokens")
    gt = _validate_positive_int(request.expected_gen_tokens, "expected_gen_tokens")
    _validate_positive_int(pt + gt, "total_tokens")
    return PrefillDecodeRequest(pt, gt, _validate_finite_float(request.kv_bytes_per_token_f16, "kv_bytes_per_token_f16"), _validate_kv_dtype(request.preferred_kv_dtype, "preferred_kv_dtype"))


def _eval_colocated(node: _ValidatedNode, pt: int, gt: int, kv_bpt: float, dtype: str) -> _ColocatedEval:
    vram = _checked_kv_bytes(pt + gt, kv_bpt, KV_COMPRESSION_RATIOS[dtype], f"colocated vram_bytes for {node.node_id!r}")
    ttft = _checked_finite((float(pt) / node.prefill_tps) * 1000.0, "colocated ttft_ms")
    dec = _checked_finite((float(gt) / node.decode_tps) * 1000.0, "colocated decode_ms")
    return _ColocatedEval(node.node_id, ttft, 0.0, dec, _checked_finite(ttft + dec, "colocated total_ms"), 0, vram, dtype)


def _eval_disagg(p: _ValidatedNode, d: _ValidatedNode, pt: int, gt: int, kv_bpt: float, dtype: str) -> _DisaggEval:
    ratio = KV_COMPRESSION_RATIOS[dtype]
    xfer_b = _checked_kv_bytes(pt, kv_bpt, ratio, f"kv_transfer_bytes for {p.node_id!r}->{d.node_id!r}")
    d_vram = _checked_kv_bytes(pt + gt, kv_bpt, ratio, f"decode vram_bytes for {d.node_id!r}")
    eff_bw, eff_rtt = min(p.net_bw_gbps, d.net_bw_gbps), max(p.rtt_ms, d.rtt_ms)
    xfer_ms = _checked_finite(eff_rtt + float(xfer_b) / _checked_finite(eff_bw * _BYTES_PER_MS_PER_GBPS, "bytes_per_ms"), "kv_transfer_ms")
    ttft = _checked_finite((float(pt) / p.prefill_tps) * 1000.0 + xfer_ms, "disagg ttft_ms")
    dec = _checked_finite((float(gt) / d.decode_tps) * 1000.0, "disagg decode_ms")
    return _DisaggEval(p.node_id, d.node_id, ttft, xfer_ms, dec, _checked_finite(ttft + dec, "disagg total_ms"), xfer_b, xfer_b, d_vram, eff_bw, eff_rtt, dtype)


def _exact_disagg_beats_colocated(p: _ValidatedNode, d: _ValidatedNode, c: _ValidatedNode, pt: int, gt: int, kv_bpt: float, dtype: str) -> bool:
    raw_b = float(pt) * kv_bpt * KV_COMPRESSION_RATIOS[dtype]
    if not math.isfinite(raw_b) or raw_b < 0.0:
        return False
    pd = (float(pt) / p.prefill_tps) * 1000.0 + max(p.rtt_ms, d.rtt_ms) + math.ceil(raw_b) / (min(p.net_bw_gbps, d.net_bw_gbps) * _BYTES_PER_MS_PER_GBPS) + (float(gt) / d.decode_tps) * 1000.0
    ct = (float(pt) / c.prefill_tps) * 1000.0 + (float(gt) / c.decode_tps) * 1000.0
    return math.isfinite(pd) and math.isfinite(ct) and pd < ct


def _intersect_interval(intervals: list[tuple[int, int | None]], lo: int, hi: int | None) -> list[tuple[int, int | None]]:
    out: list[tuple[int, int | None]] = []
    for a, b in intervals:
        na = max(a, lo)
        nb = hi if b is None else (b if hi is None else min(b, hi))
        if nb is None or na <= nb:
            out.append((na, nb))
    return out


def _compute_crossover_prompt_tokens(nodes: list[_ValidatedNode], gt: int, kv_bpt: float, pref_dtype: str, xfer_dtype: str) -> int | None:
    coloc = [n for n in nodes if pref_dtype in n.kv_dtypes_supported]
    xfer = [n for n in nodes if xfer_dtype in n.kv_dtypes_supported]
    if len(xfer) < 2 or not coloc:
        return None
    ratio, best = KV_COMPRESSION_RATIOS[xfer_dtype], None
    for p in xfer:
        for d in xfer:
            if p.node_id == d.node_id:
                continue
            bpms = min(p.net_bw_gbps, d.net_bw_gbps) * _BYTES_PER_MS_PER_GBPS
            alpha_pd = 1000.0 / p.prefill_tps + (kv_bpt * ratio) / bpms
            beta_pd = max(p.rtt_ms, d.rtt_ms) + (float(gt) / d.decode_tps) * 1000.0
            slack = 1.0 / bpms
            if not (math.isfinite(alpha_pd) and math.isfinite(beta_pd) and math.isfinite(slack)):
                continue
            allowed: list[tuple[int, int | None]] = [(1, _MAX_CROSSOVER_SEARCH_TOKENS)]
            for c in coloc:
                sd = 1000.0 / c.prefill_tps - alpha_pd
                idiff = beta_pd - (float(gt) / c.decode_tps) * 1000.0
                if sd > 0.0:
                    if idiff < 0.0:
                        lo = 1
                    else:
                        raw_lo = idiff / sd
                        if not math.isfinite(raw_lo) or raw_lo >= _MAX_CROSSOVER_SEARCH_TOKENS:
                            allowed = []
                            break
                        lo = max(1, int(math.floor(raw_lo)) + 1)
                    hi_raw = (idiff + slack) / sd
                    hi_probe = min(_MAX_CROSSOVER_SEARCH_TOKENS, max(lo, int(math.floor(hi_raw)) + 2)) if (math.isfinite(hi_raw) and hi_raw >= 0.0) else min(_MAX_CROSSOVER_SEARCH_TOKENS, lo + 64)
                    if not _exact_disagg_beats_colocated(p, d, c, lo, gt, kv_bpt, xfer_dtype):
                        if not _exact_disagg_beats_colocated(p, d, c, hi_probe, gt, kv_bpt, xfer_dtype):
                            allowed = []
                            break
                        left, right = lo, hi_probe
                        while left < right:
                            mid = (left + right) // 2
                            if _exact_disagg_beats_colocated(p, d, c, mid, gt, kv_bpt, xfer_dtype):
                                right = mid
                            else:
                                left = mid + 1
                        lo = left
                    allowed = _intersect_interval(allowed, lo, None)
                elif sd < 0.0:
                    if idiff >= 0.0 or not math.isfinite(raw_hi := (-idiff) / (-sd)) or raw_hi < 1.0:
                        allowed = []
                        break
                    hi = min(_MAX_CROSSOVER_SEARCH_TOKENS, int(math.floor(raw_hi)))
                    while hi >= 1 and not _exact_disagg_beats_colocated(p, d, c, hi, gt, kv_bpt, xfer_dtype):
                        hi -= 1
                    if hi < 1:
                        allowed = []
                        break
                    allowed = _intersect_interval(allowed, 1, hi)
                elif not _exact_disagg_beats_colocated(p, d, c, 1, gt, kv_bpt, xfer_dtype):
                    allowed = []
                    break
                if not allowed:
                    break
            if allowed and (best is None or allowed[0][0] < best):
                best = allowed[0][0]
    return best


def plan_prefill_decode_split(nodes: Sequence[ComputeNode], request: PrefillDecodeRequest, transfer_kv_dtype: str = "q8_0") -> dict[str, Any]:
    """Plan colocated vs disaggregated prefill/decode execution."""
    v_nodes, v_req = _validate_nodes(nodes), _validate_request(request)
    xfer_dtype = _validate_kv_dtype(transfer_kv_dtype, "transfer_kv_dtype")
    coloc_cands = [
        ev for n in v_nodes if v_req.preferred_kv_dtype in n.kv_dtypes_supported
        and n.free_vram_bytes >= (ev := _eval_colocated(n, v_req.prompt_tokens, v_req.expected_gen_tokens, v_req.kv_bytes_per_token_f16, v_req.preferred_kv_dtype)).vram_bytes
    ]
    disagg_cands = [
        ev for p in v_nodes if xfer_dtype in p.kv_dtypes_supported
        for d in v_nodes if p.node_id != d.node_id and xfer_dtype in d.kv_dtypes_supported
        and p.free_vram_bytes >= (ev := _eval_disagg(p, d, v_req.prompt_tokens, v_req.expected_gen_tokens, v_req.kv_bytes_per_token_f16, xfer_dtype)).prefill_vram_bytes
        and d.free_vram_bytes >= ev.decode_vram_bytes
    ]
    best_coloc = min(coloc_cands, key=lambda c: (c.total_ms, c.ttft_ms, c.node_id)) if coloc_cands else None
    best_disagg = min(disagg_cands, key=lambda d: (d.total_ms, d.ttft_ms, d.kv_transfer_bytes, d.prefill_node, d.decode_node)) if disagg_cands else None
    if best_coloc is None and best_disagg is None:
        raise ValueError("no feasible colocated or disaggregated placement satisfies VRAM and KV dtype constraints")
    crossover = _compute_crossover_prompt_tokens(v_nodes, v_req.expected_gen_tokens, v_req.kv_bytes_per_token_f16, v_req.preferred_kv_dtype, xfer_dtype)
    base = {
        "schema": SCHEMA, "preferred_kv_dtype": v_req.preferred_kv_dtype, "transfer_kv_dtype": xfer_dtype,
        "kv_compression_ratio": KV_COMPRESSION_RATIOS[xfer_dtype], "prompt_tokens": v_req.prompt_tokens,
        "expected_gen_tokens": v_req.expected_gen_tokens, "kv_bytes_per_token_f16": v_req.kv_bytes_per_token_f16,
        "crossover_prompt_tokens": crossover,
        "best_colocated": asdict(best_coloc) if best_coloc is not None else None,
        "best_disaggregated": asdict(best_disagg) if best_disagg is not None else None,
    }
    if best_disagg is not None and (best_coloc is None or best_disagg.total_ms < best_coloc.total_ms):
        receipt = {
            **base, "mode": "disaggregated", "prefill_node": best_disagg.prefill_node, "decode_node": best_disagg.decode_node,
            "ttft_ms": best_disagg.ttft_ms, "kv_transfer_ms": best_disagg.kv_transfer_ms, "decode_ms": best_disagg.decode_ms,
            "total_ms": best_disagg.total_ms, "kv_transfer_bytes": best_disagg.kv_transfer_bytes,
            "prefill_vram_bytes": best_disagg.prefill_vram_bytes, "decode_vram_bytes": best_disagg.decode_vram_bytes,
            "effective_bw_gbps": best_disagg.effective_bw_gbps, "effective_rtt_ms": best_disagg.effective_rtt_ms,
            "speedup_vs_colocated": _checked_finite(best_coloc.total_ms / best_disagg.total_ms, "speedup_vs_colocated") if best_coloc is not None else None,
            "reason": "disaggregated_only_feasible" if best_coloc is None else "disaggregated_lower_total_ms",
        }
    else:
        assert best_coloc is not None  # guaranteed non-None when disagg is not selected
        receipt = {
            **base, "mode": "colocated", "prefill_node": best_coloc.node_id, "decode_node": best_coloc.node_id,
            "ttft_ms": best_coloc.ttft_ms, "kv_transfer_ms": 0.0, "decode_ms": best_coloc.decode_ms,
            "total_ms": best_coloc.total_ms, "kv_transfer_bytes": 0,
            "prefill_vram_bytes": best_coloc.vram_bytes, "decode_vram_bytes": best_coloc.vram_bytes,
            "effective_bw_gbps": None, "effective_rtt_ms": 0.0, "speedup_vs_colocated": 1.0,
            "reason": "colocated_no_feasible_disagg_pair" if best_disagg is None else "colocated_faster_or_equal",
        }
    json.dumps(receipt, allow_nan=False)
    return receipt


def _check_keys(obj: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    if (extra := sorted(set(obj) - allowed)):
        raise ValueError(f"unknown {label} key(s): {', '.join(extra)}")


def parse_spec_json_text(text: str) -> tuple[list[ComputeNode], PrefillDecodeRequest, str]:
    raw = _pb.loads_strict_json(text, reject_duplicates=True)
    if not isinstance(raw, dict):
        raise ValueError("spec JSON root must be an object")
    _check_keys(raw, _SPEC_ROOT_KEYS, "spec")
    for req_k in ("nodes", "request"):
        if req_k not in raw:
            raise ValueError(f"spec JSON missing required key '{req_k}'")
    if not isinstance(raw["nodes"], list) or not raw["nodes"]:
        raise ValueError("spec JSON 'nodes' must be a non-empty array")
    nodes: list[ComputeNode] = []
    for idx, entry in enumerate(raw["nodes"]):
        if not isinstance(entry, dict):
            raise ValueError(f"nodes[{idx}] must be an object")
        _check_keys(entry, _NODE_KEYS, f"nodes[{idx}]")
        for req_k in ("node_id", "prefill_tps", "decode_tps", "free_vram_bytes", "net_bw_gbps", "rtt_ms"):
            if req_k not in entry:
                raise ValueError(f"nodes[{idx}] missing required key '{req_k}'")
        dr = entry.get("kv_dtypes_supported", list(DEFAULT_KV_DTYPES))
        if isinstance(dr, (str, bytes, dict)) or not isinstance(dr, list):
            raise ValueError(f"nodes[{idx}].kv_dtypes_supported must be a JSON array")
        nodes.append(ComputeNode(entry["node_id"], entry["prefill_tps"], entry["decode_tps"], entry["free_vram_bytes"], entry["net_bw_gbps"], entry["rtt_ms"], tuple(dr)))
    rr = raw["request"]
    if not isinstance(rr, dict):
        raise ValueError("spec JSON 'request' must be an object")
    _check_keys(rr, _REQUEST_KEYS, "request")
    for req_k in ("prompt_tokens", "expected_gen_tokens", "kv_bytes_per_token_f16"):
        if req_k not in rr:
            raise ValueError(f"request missing required key '{req_k}'")
    return nodes, PrefillDecodeRequest(rr["prompt_tokens"], rr["expected_gen_tokens"], rr["kv_bytes_per_token_f16"], rr.get("preferred_kv_dtype", "f16")), raw.get("transfer_kv_dtype", "q8_0")


def load_spec_json(path: str | Path) -> tuple[list[ComputeNode], PrefillDecodeRequest, str]:
    return parse_spec_json_text(Path(path).read_text(encoding="utf-8"))


def format_receipt_json(receipt: dict[str, Any]) -> str:
    return _pb.dumps_strict_json(receipt)


def format_receipt_text(r: dict[str, Any]) -> str:
    co = str(r["crossover_prompt_tokens"]) if r["crossover_prompt_tokens"] is not None else "none"
    return (f"mode={r['mode']} prefill={r['prefill_node']} decode={r['decode_node']} ttft_ms={r['ttft_ms']:.3f} "
            f"kv_transfer_ms={r['kv_transfer_ms']:.3f} decode_ms={r['decode_ms']:.3f} total_ms={r['total_ms']:.3f} "
            f"kv_transfer_bytes={r['kv_transfer_bytes']} transfer_kv_dtype={r['transfer_kv_dtype']} "
            f"crossover_prompt_tokens={co} reason={r['reason']}")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SV-03 disaggregated prefill/decode split and KV transfer planner")
    ap.add_argument("--spec", required=True, help="Path to JSON planning spec")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON receipt")
    return ap


def _dispatch(args: argparse.Namespace) -> Any:
    nodes, req, xfer = load_spec_json(args.spec)
    receipt = plan_prefill_decode_split(nodes, req, transfer_kv_dtype=xfer)
    return receipt if args.json else format_receipt_text(receipt)


def main(argv: list[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(ValueError, OSError, UnicodeDecodeError, OverflowError), argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
