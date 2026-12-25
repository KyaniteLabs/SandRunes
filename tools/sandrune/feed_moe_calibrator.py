#!/usr/bin/env python3
"""FEED: Corpus-free MoE router decision-boundary calibration (arXiv:2612.29854)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
import os
from pathlib import Path
import re
import struct
from typing import Any

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.feed_moe_calibration.v1"
ERROR_INVALID_INPUT, ERROR_INVALID_GGUF = "INVALID_INPUT", "INVALID_GGUF"
_GGML_TYPE_F32, _GGML_TYPE_F16, _GGML_TYPE_Q8_0, _GGML_TYPE_BF16 = 0, 1, 8, 30
_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    int(k): (v[0], int(v[1])) for k, v in _pb.load_planner_catalog("feed_moe_calibrator_gguf_scalar_fmts").items()
}
_ROUTER_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
_ROUTER_BIAS_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.bias$")
_NORM_RE = re.compile(r"^blk\.(\d+)\.ffn_norm\.weight$")


class FeedCalibratorError(ValueError):
    """Fail-closed error carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _tensor_nbytes(ggml_type: int, count: int, name: str) -> int:
    if ggml_type not in (_GGML_TYPE_F32, _GGML_TYPE_F16, _GGML_TYPE_BF16, _GGML_TYPE_Q8_0):
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: unsupported ggml type {ggml_type}")
    if ggml_type == _GGML_TYPE_Q8_0 and count % 32 != 0:
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: Q8_0 count {count} not divisible by 32")
    return _pb.tensor_nbytes((count,), ggml_type)


def _decode_tensor_1d(raw: bytes, ggml_type: int, count: int, name: str) -> list[float]:
    need = _tensor_nbytes(ggml_type, count, name)
    if len(raw) < need:
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{name}: truncated tensor")
    if ggml_type == _GGML_TYPE_F32:
        return list(struct.unpack(f"<{count}f", raw[:need]))
    if ggml_type == _GGML_TYPE_F16:
        return list(struct.unpack(f"<{count}e", raw[:need]))
    if ggml_type == _GGML_TYPE_BF16:
        return [_bf16_to_f32(v) for v in struct.unpack(f"<{count}H", raw[:need])]
    out: list[float] = []
    for b in range(count // 32):
        off = b * 34
        scale = _f16_to_f32(struct.unpack_from("<H", raw, off)[0])
        out.extend(scale * float(q) for q in struct.unpack_from("<32b", raw, off + 2))
    return out


def read_gguf_moe_routers(path: Path | str) -> dict[int, dict[str, Any]]:
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 24:
        raise FeedCalibratorError(ERROR_INVALID_GGUF, f"GGUF missing or truncated: {p}")
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        hdr = fh.read(24)
        if hdr[:4] != b"GGUF":
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: invalid GGUF magic")
        version, n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
        if version not in (2, 3) or n_kv > 8192 or n_tensors > 65536:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: unsupported GGUF version or header counts")

        def read_exact(n: int, what: str) -> bytes:
            buf = fh.read(n)
            if len(buf) < n:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: truncated {what}")
            return buf

        def read_str() -> str:
            slen = struct.unpack("<Q", read_exact(8, "string length"))[0]
            if slen > 1_048_576:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: string length {slen} exceeds cap")
            return read_exact(slen, "string body").decode("utf-8", errors="strict")

        def skip_val(vtype: int, depth: int = 0) -> Any:
            if depth > 16:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: nested metadata depth exceeded")
            if vtype in _GGUF_SCALAR_FMTS:
                fmt, sz = _GGUF_SCALAR_FMTS[vtype]
                return struct.unpack(fmt, read_exact(sz, "scalar KV"))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                atype, alen = struct.unpack("<IQ", read_exact(12, "array header"))
                if atype in _GGUF_SCALAR_FMTS:
                    fh.seek(alen * _GGUF_SCALAR_FMTS[atype][1], os.SEEK_CUR)
                elif atype == 8:
                    for _ in range(alen):
                        fh.seek(struct.unpack("<Q", read_exact(8, "string array len"))[0], os.SEEK_CUR)
                else:
                    for _ in range(alen):
                        skip_val(atype, depth + 1)
                return None
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: unknown metadata value type {vtype}")

        alignment = 32
        for _ in range(n_kv):
            key = read_str()
            val = skip_val(struct.unpack("<I", read_exact(4, "KV type"))[0])
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        descs = []
        for _ in range(n_tensors):
            name = read_str()
            ndims = struct.unpack("<I", read_exact(4, "tensor ndims"))[0]
            if ndims > 8:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{p}: invalid ndims {ndims} for {name}")
            dims = list(struct.unpack(f"<{ndims}Q", read_exact(8 * ndims, "tensor dims"))) if ndims else []
            gtype, off = struct.unpack("<IQ", read_exact(12, "tensor meta"))
            descs.append((name, dims, gtype, off))

        pos = fh.tell()
        data_offset = pos + ((alignment - (pos % alignment)) if pos % alignment else 0)
        layers: dict[int, dict[str, Any]] = {}
        for tname, dims, gtype, off in descs:
            mr, mb, mn = _ROUTER_RE.match(tname), _ROUTER_BIAS_RE.match(tname), _NORM_RE.match(tname)
            if not (mr or mb or mn):
                continue
            count = math.prod(dims) if dims else 0
            if count <= 0:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: empty tensor shape")
            nbytes = _tensor_nbytes(int(gtype), count, tname)
            if data_offset + int(off) + nbytes > file_size:
                raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: tensor bytes exceed file size")
            fh.seek(data_offset + int(off), os.SEEK_SET)
            vals = _decode_tensor_1d(fh.read(nbytes), int(gtype), count, tname)
            if mr:
                if len(dims) != 2:
                    raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{tname}: expected 2D [D, E] router tensor, got {dims}")
                dm, ne = int(dims[0]), int(dims[1])
                layers.setdefault(int(mr.group(1)), {})["router_weights"] = [vals[e * dm : (e + 1) * dm] for e in range(ne)]
            elif mb:
                layers.setdefault(int(mb.group(1)), {})["router_bias"] = vals
            elif mn:
                layers.setdefault(int(mn.group(1)), {})["norm_weight"] = vals
    return {il: d for il, d in sorted(layers.items()) if "router_weights" in d}


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm2(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _validate_vec(vec: Sequence[float] | None, length: int, name: str, default_val: float) -> list[float]:
    if vec is None:
        return [default_val] * length
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence) or len(vec) != length:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, f"{name} must have length {length}")
    return [_pb.require_finite_float(v, name, error_cls=lambda m: FeedCalibratorError(ERROR_INVALID_INPUT, m)) for v in vec]


def _validate_matrix(rw: Sequence[Sequence[float]]) -> list[list[float]]:
    if isinstance(rw, (str, bytes)) or not isinstance(rw, Sequence) or len(rw) < 2:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "router_weights must contain at least 2 expert rows")
    if isinstance(rw[0], (str, bytes)) or not isinstance(rw[0], Sequence) or not rw[0]:
        raise FeedCalibratorError(ERROR_INVALID_INPUT, "router_weights[0] must be a non-empty float sequence")
    width = len(rw[0])
    return [_validate_vec(row, width, f"router_weights[{i}]", 0.0) for i, row in enumerate(rw)]


def generate_feed_calibration(
    router_weights: Sequence[Sequence[float]], norm_weight: Sequence[float] | None = None,
    router_bias: Sequence[float] | None = None, *, top_k: int = 2, samples_per_expert: int = 4,
    eps: float = 1e-6, alpha_schedule: Sequence[float] = (1.0, 0.5, 0.25, 0.0),
) -> dict[str, Any]:
    w = _validate_matrix(router_weights)
    n_exp, d_model = len(w), len(w[0])
    _pb.require_int(top_k, "top_k", min_value=1, max_value=n_exp, error_cls=lambda m: FeedCalibratorError(ERROR_INVALID_INPUT, m))
    _pb.require_int(samples_per_expert, "samples_per_expert", min_value=1, error_cls=lambda m: FeedCalibratorError(ERROR_INVALID_INPUT, m))
    eps_f = _pb.require_finite_float(eps, "eps", positive=True, error_cls=lambda m: FeedCalibratorError(ERROR_INVALID_INPUT, m))
    gamma = _validate_vec(norm_weight, d_model, "norm_weight", 1.0)
    bias = _validate_vec(router_bias, n_exp, "router_bias", 0.0)

    norms = [_norm2(row) for row in w]
    samples, sample_meta, per_exp, margins = [], [], [0] * n_exp, []
    for i in range(n_exp):
        wi, ni = w[i], norms[i]
        neighbors = sorted(((_dot(wi, w[j]) / (ni * norms[j]) if ni * norms[j] > 0.0 else 0.0, j) for j in range(n_exp) if j != i), key=lambda p: (-p[0], p[1]))
        picked = 0
        for alpha in alpha_schedule:
            cands = [(-1, 0.0)] if alpha == 0.0 else [(j, alpha) for _, j in neighbors]
            for j, a_val in cands:
                if picked >= samples_per_expert:
                    break
                diff = list(wi) if j < 0 else [wi[k] - a_val * w[j][k] for k in range(d_model)]
                if _norm2(diff) <= 1e-12:
                    continue
                inv_rms = 1.0 / math.sqrt(sum(v * v for v in diff) / d_model + eps_f)
                x = [g * v * inv_rms for g, v in zip(gamma, diff)]
                scores = [_dot(w[e], x) + bias[e] for e in range(n_exp)]
                ranked = sorted(range(n_exp), key=lambda e: (-scores[e], e))
                if i not in ranked[:top_k]:
                    continue
                margin = scores[i] - scores[ranked[top_k] if top_k < n_exp else ranked[-1]]
                samples.append(x)
                sample_meta.append({"target_expert": i, "neighbor_expert": j if j >= 0 else None, "alpha": float(a_val), "router_rank": ranked.index(i), "margin": round(margin, 8)})
                margins.append(margin)
                per_exp[i] += 1
                picked += 1
    ns = len(samples)
    ch_imp = [sum(s[k] * s[k] for s in samples) / ns for k in range(d_model)] if ns else [0.0] * d_model
    mean_m, min_m = (sum(margins) / ns, min(margins)) if ns else (0.0, 0.0)
    return {
        "schema": SCHEMA, "n_experts": n_exp, "d_model": d_model, "top_k": top_k, "samples_per_expert": samples_per_expert,
        "n_samples": ns, "verified_fraction": 1.0 if ns else 0.0, "starved_experts": sum(1 for c in per_exp if c == 0),
        "per_expert_counts": per_exp, "mean_margin": round(mean_m, 8), "min_margin": round(min_m, 8),
        "feed_sensitivity": round(1.0 / max(mean_m, 1e-4), 8), "channel_importance": [round(v, 8) for v in ch_imp],
        "samples": samples, "sample_meta": sample_meta,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tools.sandrune.feed_moe_calibrator", description="FEED corpus-free MoE router decision-boundary calibrator.")
    pc = p.add_subparsers(dest="command", required=True).add_parser("calibrate")
    src = pc.add_mutually_exclusive_group(required=True)
    src.add_argument("--in-json", dest="in_json", default=None)
    src.add_argument("--gguf", dest="gguf", default=None)
    pc.add_argument("--top-k", type=int, default=2)
    pc.add_argument("--samples-per-expert", type=int, default=4)
    pc.add_argument("--json", action="store_true")
    return p


def _dispatch(args: argparse.Namespace) -> Any:
    if args.in_json is not None:
        try:
            spec = _pb.load_json_spec(args.in_json, reject_duplicates=False, require_object=True)
        except ValueError as exc:
            raise FeedCalibratorError(ERROR_INVALID_INPUT, str(exc)) from exc
        if "router_weights" not in spec:
            raise FeedCalibratorError(ERROR_INVALID_INPUT, "spec missing required 'router_weights'")
        payload: dict[str, Any] = generate_feed_calibration(spec["router_weights"], norm_weight=spec.get("norm_weight"), router_bias=spec.get("router_bias"), top_k=args.top_k, samples_per_expert=args.samples_per_expert)
    else:
        layers = read_gguf_moe_routers(args.gguf)
        if not layers:
            raise FeedCalibratorError(ERROR_INVALID_GGUF, f"{args.gguf}: no blk.<l>.ffn_gate_inp.weight tensors found")
        lres_map, starved = {}, 0
        for il, ldata in layers.items():
            lres = generate_feed_calibration(ldata["router_weights"], norm_weight=ldata.get("norm_weight"), router_bias=ldata.get("router_bias"), top_k=args.top_k, samples_per_expert=args.samples_per_expert)
            starved += int(lres["starved_experts"])
            lres_map[str(il)] = {k: v for k, v in lres.items() if k not in ("samples", "sample_meta")}
        payload = {"schema": SCHEMA, "gguf": str(args.gguf), "n_layers": len(lres_map), "starved_experts": starved, "layers": lres_map}
    if args.json:
        return payload
    if "layers" in payload:
        return f"schema={payload['schema']} layers={payload['n_layers']} starved_experts={payload['starved_experts']}"
    return f"schema={payload['schema']} experts={payload['n_experts']} samples={payload['n_samples']} starved_experts={payload['starved_experts']} mean_margin={payload['mean_margin']:.6f} sensitivity={payload['feed_sensitivity']:.6f}"


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(FeedCalibratorError,), argv=argv)
    except SystemExit as exc:
        return 2 if (isinstance(exc.code, int) and exc.code != 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
