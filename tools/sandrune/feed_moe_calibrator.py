#!/usr/bin/env python3
"""
FEED: Corpus-free MoE router decision-boundary calibration (arXiv:2612.29854).

Generates synthetic calibration hidden states directly from MoE router weight
vectors w_i - alpha * w_j (starting at the exact decision-boundary normal
alpha = 1.0) with RMSNorm scale matching and Top-K router verification,
eliminating expert starvation and calibration-corpus bias with zero external
text corpus.

Pure Python standard library; no third-party dependencies.

Usage:
  python3 -m tools.sandrune.feed_moe_calibrator calibrate --in-json spec.json [--json]
  python3 -m tools.sandrune.feed_moe_calibrator calibrate --gguf model.gguf [--top-k 2] [--json]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any

SCHEMA = "sandrune.feed_moe_calibration.v1"

ERROR_INVALID_INPUT = "INVALID_INPUT"
ERROR_INVALID_GGUF = "INVALID_GGUF"

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q8_0 = 8
_GGML_TYPE_BF16 = 30

_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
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

_ROUTER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
_ROUTER_BIAS_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.bias$")
_NORM_RE = re.compile(r"^blk\.(\d+)\.ffn_norm\.weight$")


class FeedCalibratorError(ValueError):
    """Fail-closed error carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _decode_tensor_1d(raw: bytes, ggml_type: int, count: int, name: str) -> list[float]:
    if ggml_type == _GGML_TYPE_F32:
        need = count * 4
        if len(raw) < need:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: truncated F32 tensor")
        return list(struct.unpack(f"<{count}f", raw[:need]))
    if ggml_type == _GGML_TYPE_F16:
        need = count * 2
        if len(raw) < need:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: truncated F16 tensor")
        return list(struct.unpack(f"<{count}e", raw[:need]))
    if ggml_type == _GGML_TYPE_BF16:
        need = count * 2
        if len(raw) < need:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: truncated BF16 tensor")
        vals = struct.unpack(f"<{count}H", raw[:need])
        return [_bf16_to_f32(v) for v in vals]
    if ggml_type == _GGML_TYPE_Q8_0:
        if count % 32 != 0:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: Q8_0 element count {count} not divisible by 32")
        n_blocks = count // 32
        need = n_blocks * 34
        if len(raw) < need:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: truncated Q8_0 tensor")
        out: list[float] = []
        for b in range(n_blocks):
            off = b * 34
            scale = _f16_to_f32(struct.unpack_from("<H", raw, off)[0])
            qs = struct.unpack_from("<32b", raw, off + 2)
            out.extend(scale * float(q) for q in qs)
        return out
    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: unsupported ggml type {ggml_type}")


def _tensor_nbytes(ggml_type: int, count: int, name: str) -> int:
    if ggml_type == _GGML_TYPE_F32:
        return count * 4
    if ggml_type in (_GGML_TYPE_F16, _GGML_TYPE_BF16):
        return count * 2
    if ggml_type == _GGML_TYPE_Q8_0:
        if count % 32 != 0:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: Q8_0 count {count} not divisible by 32")
        return (count // 32) * 34
    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: unsupported ggml type {ggml_type}")


def read_gguf_moe_routers(path: Path | str) -> dict[int, dict[str, Any]]:
    """Read MoE router gate weights, optional biases, and FFN RMSNorm scales from a GGUF file."""
    p = Path(path)
    if not p.is_file():
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"GGUF file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 24:
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: file too small to be a GGUF")

    with p.open("rb") as fh:
        hdr = fh.read(24)
        if hdr[:4] != b"GGUF":
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: invalid GGUF magic")
        version, n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
        if version not in (2, 3):
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: unsupported GGUF version {version}")
        if n_kv > 8192 or n_tensors > 65536:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: header counts out of bounds")

        def read_str() -> str:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated string length")
            slen = struct.unpack("<Q", raw_len)[0]
            if slen > 1_048_576:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: string length {slen} exceeds cap")
            data = fh.read(slen)
            if len(data) < slen:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated string body")
            return data.decode("utf-8", errors="strict")

        def skip_val(vtype: int, depth: int = 0) -> Any:
            if depth > 16:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: nested metadata depth exceeded")
            if vtype in _GGUF_SCALAR_FMTS:
                fmt, sz = _GGUF_SCALAR_FMTS[vtype]
                buf = fh.read(sz)
                if len(buf) < sz:
                    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated scalar KV")
                return struct.unpack(fmt, buf)[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                abuf = fh.read(12)
                if len(abuf) < 12:
                    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated array header")
                atype, alen = struct.unpack("<IQ", abuf)
                if atype in _GGUF_SCALAR_FMTS:
                    _, sz = _GGUF_SCALAR_FMTS[atype]
                    fh.seek(alen * sz, os.SEEK_CUR)
                    return None
                if atype == 8:
                    for _ in range(alen):
                        lb = fh.read(8)
                        if len(lb) < 8:
                            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated string array element")
                        fh.seek(struct.unpack("<Q", lb)[0], os.SEEK_CUR)
                    return None
                for _ in range(alen):
                    skip_val(atype, depth + 1)
                return None
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: unknown metadata value type {vtype}")

        alignment = 32
        for _ in range(n_kv):
            key = read_str()
            tbuf = fh.read(4)
            if len(tbuf) < 4:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated KV type")
            vtype = struct.unpack("<I", tbuf)[0]
            val = skip_val(vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        descriptors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = read_str()
            nd_buf = fh.read(4)
            if len(nd_buf) < 4:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated tensor ndims")
            ndims = struct.unpack("<I", nd_buf)[0]
            if ndims > 8:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: invalid ndims {ndims} for {name}")
            d_buf = fh.read(8 * ndims)
            if len(d_buf) < 8 * ndims:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated tensor dims for {name}")
            dims = list(struct.unpack(f"<{ndims}Q", d_buf)) if ndims else []
            meta_buf = fh.read(12)
            if len(meta_buf) < 12:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated tensor meta for {name}")
            ggml_type, offset = struct.unpack("<IQ", meta_buf)
            descriptors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})

        pos = fh.tell()
        rem = pos % alignment
        data_offset = pos + (alignment - rem if rem else 0)

        layers: dict[int, dict[str, Any]] = {}
        for d in descriptors:
            tname = str(d["name"])
            m_router = _ROUTER_RE.match(tname)
            m_bias = _ROUTER_BIAS_RE.match(tname)
            m_norm = _NORM_RE.match(tname)
            if not (m_router or m_bias or m_norm):
                continue
            dims = d["dims"]
            count = math.prod(dims) if dims else 0
            if count <= 0:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: empty tensor shape")
            nbytes = _tensor_nbytes(int(d["type"]), count, tname)
            abs_off = data_offset + int(d["offset"])
            if abs_off + nbytes > file_size:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: tensor bytes exceed file size")
            fh.seek(abs_off, os.SEEK_SET)
            raw = fh.read(nbytes)
            vals = _decode_tensor_1d(raw, int(d["type"]), count, tname)

            if m_router:
                if len(dims) != 2:
                    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: expected 2D [D, E] router tensor, got {dims}")
                d_model, n_experts = int(dims[0]), int(dims[1])
                rows = [vals[e * d_model : (e + 1) * d_model] for e in range(n_experts)]
                il = int(m_router.group(1))
                layers.setdefault(il, {})["router_weights"] = rows
            elif m_bias:
                il = int(m_bias.group(1))
                layers.setdefault(il, {})["router_bias"] = vals
            elif m_norm:
                il = int(m_norm.group(1))
                layers.setdefault(il, {})["norm_weight"] = vals

    return {il: payload for il, payload in sorted(layers.items()) if "router_weights" in payload}


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm2(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _validate_matrix(router_weights: Sequence[Sequence[float]]) -> list[list[float]]:
    if not isinstance(router_weights, Sequence) or isinstance(router_weights, (str, bytes)) or len(router_weights) < 2:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "router_weights must contain at least 2 expert rows")
    out: list[list[float]] = []
    width: int | None = None
    for idx, row in enumerate(router_weights):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or not row:
            raise FeedCalibratorError(ERROR_INVALID_INPUT, f"router_weights[{idx}] must be a non-empty float sequence")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise FeedCalibratorError(ERROR_INVALID_INPUT, f"router_weights[{idx}] width {len(row)} != {width}")
        f_row: list[float] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise FeedCalibratorError(ERROR_INVALID_INPUT, f"router_weights[{idx}] contains non-numeric value")
            fv = float(val)
            if not math.isfinite(fv):
                raise FeedCalibratorError(ERROR_INVALID_INPUT, f"router_weights[{idx}] contains non-finite value")
            f_row.append(fv)
        out.append(f_row)
    return out


def _validate_vec(vec: Sequence[float] | None, length: int, name: str, default_val: float) -> list[float]:
    if vec is None:
        return [default_val] * length
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) != length:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, f"{name} must have length {length}")
    out: list[float] = []
    for val in vec:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise FeedCalibratorError(ERROR_INVALID_INPUT, f"{name} contains non-numeric value")
        fv = float(val)
        if not math.isfinite(fv):
            raise FeedCalibratorError(ERROR_INVALID_INPUT, f"{name} contains non-finite value")
        out.append(fv)
    return out


def _rmsnorm_match(diff: Sequence[float], gamma: Sequence[float], eps: float) -> list[float]:
    mean_sq = sum(v * v for v in diff) / float(len(diff))
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [g * v * inv_rms for g, v in zip(gamma, diff)]


def generate_feed_calibration(
    router_weights: Sequence[Sequence[float]],
    norm_weight: Sequence[float] | None = None,
    router_bias: Sequence[float] | None = None,
    *,
    top_k: int = 2,
    samples_per_expert: int = 4,
    eps: float = 1e-6,
    alpha_schedule: Sequence[float] = (1.0, 0.5, 0.25, 0.0),
) -> dict[str, Any]:
    """Generate corpus-free FEED boundary-normal calibration tokens for one MoE router."""
    w = _validate_matrix(router_weights)
    n_experts = len(w)
    d_model = len(w[0])
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > n_experts:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, f"top_k must be in [1, {n_experts}]")
    if isinstance(samples_per_expert, bool) or not isinstance(samples_per_expert, int) or samples_per_expert < 1:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "samples_per_expert must be >= 1")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "eps must be finite and > 0")
    gamma = _validate_vec(norm_weight, d_model, "norm_weight", 1.0)
    bias = _validate_vec(router_bias, n_experts, "router_bias", 0.0)

    norms = [_norm2(row) for row in w]
    samples: list[list[float]] = []
    sample_meta: list[dict[str, Any]] = []
    per_expert_counts = [0] * n_experts
    margins: list[float] = []
    verified_count = 0

    for i in range(n_experts):
        wi = w[i]
        ni = norms[i]
        # Rank closest decision boundaries by descending cosine similarity.
        neighbors: list[tuple[float, int]] = []
        for j in range(n_experts):
            if j == i:
                continue
            denom = ni * norms[j]
            cos = _dot(wi, w[j]) / denom if denom > 0.0 else 0.0
            neighbors.append((cos, j))
        neighbors.sort(key=lambda pair: (-pair[0], pair[1]))

        picked = 0
        for alpha in alpha_schedule:
            if picked >= samples_per_expert:
                break
            if alpha == 0.0:
                candidates = [(-1, 0.0)]
            else:
                candidates = [(j, alpha) for _, j in neighbors]
            for j, a_val in candidates:
                if picked >= samples_per_expert:
                    break
                if j < 0:
                    diff = list(wi)
                else:
                    wj = w[j]
                    diff = [wi[k] - a_val * wj[k] for k in range(d_model)]
                if _norm2(diff) <= 1e-12:
                    continue
                x = _rmsnorm_match(diff, gamma, float(eps))
                scores = [_dot(w[e], x) + bias[e] for e in range(n_experts)]
                ranked = sorted(range(n_experts), key=lambda e: (-scores[e], e))
                topk_set = ranked[:top_k]
                if i not in topk_set:
                    continue
                kth_idx = ranked[top_k] if top_k < n_experts else ranked[-1]
                margin = scores[i] - scores[kth_idx]
                samples.append(x)
                sample_meta.append({
                    "target_expert": i,
                    "neighbor_expert": j if j >= 0 else None,
                    "alpha": float(a_val),
                    "router_rank": ranked.index(i),
                    "margin": round(margin, 8),
                })
                margins.append(margin)
                per_expert_counts[i] += 1
                verified_count += 1
                picked += 1

    n_samples = len(samples)
    if n_samples > 0:
        channel_importance = [
            sum(s[k] * s[k] for s in samples) / float(n_samples)
            for k in range(d_model)
        ]
        mean_margin = sum(margins) / float(n_samples)
        min_margin = min(margins)
    else:
        channel_importance = [0.0] * d_model
        mean_margin = 0.0
        min_margin = 0.0

    starved_experts = sum(1 for c in per_expert_counts if c == 0)
    # Tighter routing boundary margins imply higher quantization sensitivity.
    feed_sensitivity = 1.0 / max(mean_margin, 1e-4)

    return {
        "schema": SCHEMA,
        "n_experts": n_experts,
        "d_model": d_model,
        "top_k": top_k,
        "samples_per_expert": samples_per_expert,
        "n_samples": n_samples,
        "verified_fraction": round(verified_count / float(n_samples), 6) if n_samples else 0.0,
        "starved_experts": starved_experts,
        "per_expert_counts": per_expert_counts,
        "mean_margin": round(mean_margin, 8),
        "min_margin": round(min_margin, 8),
        "feed_sensitivity": round(feed_sensitivity, 8),
        "channel_importance": [round(v, 8) for v in channel_importance],
        "samples": samples,
        "sample_meta": sample_meta,
    }


def _load_json_spec(path: str) -> Mapping[str, Any]:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        obj = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, f"cannot read JSON spec {path}: {exc}") from exc
    if not isinstance(obj, Mapping):
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "JSON spec root must be an object")
    return obj


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.feed_moe_calibrator",
        description="FEED corpus-free MoE router decision-boundary calibrator (arXiv:2612.29854).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_cal = sub.add_parser("calibrate", help="Generate router-verified synthetic MoE calibration vectors")
    src = p_cal.add_mutually_exclusive_group(required=True)
    src.add_argument("--in-json", dest="in_json", default=None, help="JSON file with router_weights and optional norm_weight/router_bias")
    src.add_argument("--gguf", dest="gguf", default=None, help="GGUF file containing blk.<l>.ffn_gate_inp.weight")
    p_cal.add_argument("--top-k", type=int, default=2, help="Router Top-K active experts (default: 2)")
    p_cal.add_argument("--samples-per-expert", type=int, default=4, help="Verified synthetic samples per expert (default: 4)")
    p_cal.add_argument("--json", action="store_true", help="Emit strict JSON receipt")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.in_json is not None:
            spec = _load_json_spec(args.in_json)
            if "router_weights" not in spec:
                raise FeedCalibratorError(ERROR_INVALID_INPUT, "spec missing required 'router_weights'")
            res = generate_feed_calibration(
                spec["router_weights"],
                norm_weight=spec.get("norm_weight"),
                router_bias=spec.get("router_bias"),
                top_k=args.top_k,
                samples_per_expert=args.samples_per_expert,
            )
            payload: dict[str, Any] = res
        else:
            layers = read_gguf_moe_routers(args.gguf)
            if not layers:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{args.gguf}: no blk.<l>.ffn_gate_inp.weight tensors found")
            layer_results: dict[str, Any] = {}
            total_starved = 0
            for il, ldata in layers.items():
                lres = generate_feed_calibration(
                    ldata["router_weights"],
                    norm_weight=ldata.get("norm_weight"),
                    router_bias=ldata.get("router_bias"),
                    top_k=args.top_k,
                    samples_per_expert=args.samples_per_expert,
                )
                total_starved += int(lres["starved_experts"])
                layer_results[str(il)] = {
                    k: v for k, v in lres.items() if k not in ("samples", "sample_meta")
                }
            payload = {
                "schema": SCHEMA,
                "gguf": str(args.gguf),
                "n_layers": len(layer_results),
                "starved_experts": total_starved,
                "layers": layer_results,
            }

        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        else:
            if "layers" in payload:
                print(
                    f"schema={payload['schema']} layers={payload['n_layers']} "
                    f"starved_experts={payload['starved_experts']}"
                )
            else:
                print(
                    f"schema={payload['schema']} experts={payload['n_experts']} "
                    f"samples={payload['n_samples']} starved_experts={payload['starved_experts']} "
                    f"mean_margin={payload['mean_margin']:.6f} sensitivity={payload['feed_sensitivity']:.6f}"
                )
        return 0
    except FeedCalibratorError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        if isinstance(exc.code, int) and exc.code != 0:
            return 2
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
