"""MO-12: Activation sparsity exploitation planner and segment-skipping verifier.

Models activation sparsity across FFN activations (relu, relu2, swiglu, geglu)
and plans per-layer FFN segment-skipping dispatch with a fail-closed KLD
capability gate.

Pure Python 3 stdlib. Schema: sandrune.act_sparsity_mo12.v1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, List, Sequence

SCHEMA = "sandrune.act_sparsity_mo12.v1"

ACTIVATION_KINDS = ("relu", "relu2", "swiglu", "geglu")

GATE_PASS = "GATE_PASS"
GATE_UNVERIFIED_OPT_IN = "GATE_UNVERIFIED_OPT_IN"
GATE_KLD_FAILED = "GATE_KLD_FAILED"

MAX_FINITE = 1e12
MAX_SEGMENT_SIZE = 10**9
MAX_DIM = 2**31 - 1
MAX_QUANT_BPW = 64.0


def _norm_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _check_no_control_chars(value: str, name: str) -> None:
    for ch in value:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError(f"{name} carries control characters")


def _finite_float(value: Any, name: str) -> float:
    """Strict finite float; bool rejected; huge ints -> ValueError not OverflowError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} magnitude exceeds float range: {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if abs(fval) > MAX_FINITE:
        raise ValueError(f"{name} magnitude exceeds bound 1e12: {value!r}")
    return _norm_zero(fval)


def _positive_int(value: Any, name: str, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, str):
        _check_no_control_chars(value, name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _fraction(value: float, name: str) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return _norm_zero(value)


def _validate_magnitude_rows(layer_magnitudes: Any) -> List[List[float]]:
    if not isinstance(layer_magnitudes, list):
        raise ValueError("layer_magnitudes must be a list of per-layer lists")
    if not layer_magnitudes:
        raise ValueError("layer_magnitudes must be non-empty")
    rows: List[List[float]] = []
    for li, row in enumerate(layer_magnitudes):
        if not isinstance(row, list):
            raise ValueError(f"layer {li} magnitudes must be a list")
        if not row:
            raise ValueError(f"layer {li} magnitudes must be non-empty")
        out: List[float] = []
        for vi, v in enumerate(row):
            if isinstance(v, str):
                _check_no_control_chars(v, f"layer {li} value {vi}")
                raise ValueError(f"layer {li} value {vi} must be a number, got str")
            out.append(_finite_float(v, f"layer {li} value {vi}"))
        rows.append(out)
    return rows


def profile_activation_sparsity(
    layer_magnitudes: List[List[float]],
    *,
    threshold: float = 0.0,
    segment_size: int = 32,
) -> dict:
    """Per-layer scalar and contiguous-segment activation sparsity profile.

    Scalar sparsity counts individual near-zero activations. Segment sparsity
    counts elements belonging to whole ``segment_size`` blocks (or the partial
    tail block) whose max abs <= threshold, weighted by element count: GPU
    kernels can only skip coalesced segments, so scattered zeros are not
    skippable and a short tail segment only represents its actual elements.
    """
    rows = _validate_magnitude_rows(layer_magnitudes)
    thr = _finite_float(threshold, "threshold")
    if thr < 0.0:
        raise ValueError(f"threshold must be non-negative, got {thr!r}")
    seg = _positive_int(segment_size, "segment_size", MAX_SEGMENT_SIZE)

    layers: List[dict] = []
    for li, row in enumerate(rows):
        n = len(row)
        scalar_zeros = sum(1 for v in row if abs(v) <= thr)
        n_blocks = (n + seg - 1) // seg
        dead_blocks = 0
        dead_elements = 0
        for bi in range(n_blocks):
            chunk = row[bi * seg : (bi + 1) * seg]
            if max(abs(v) for v in chunk) <= thr:
                dead_blocks += 1
                dead_elements += len(chunk)
        scalar_sparsity = _norm_zero(scalar_zeros / n)
        segment_sparsity = _norm_zero(dead_elements / n)
        layers.append(
            {
                "layer": li,
                "elements": n,
                "segments": n_blocks,
                "scalar_zero_count": scalar_zeros,
                "dead_segment_count": dead_blocks,
                "dead_element_count": dead_elements,
                "scalar_sparsity": scalar_sparsity,
                "segment_sparsity": segment_sparsity,
                "bandwidth_saved_fraction": segment_sparsity,
                "segment_skippable": dead_blocks > 0,
            }
        )

    total_scalar = sum(l["scalar_zero_count"] for l in layers)
    total_dead_elements = sum(l["dead_element_count"] for l in layers)
    total_elements = sum(l["elements"] for l in layers)
    agg_scalar = _norm_zero(total_scalar / total_elements)
    agg_segment = _norm_zero(total_dead_elements / total_elements)
    return {
        "schema": SCHEMA,
        "threshold": thr,
        "segment_size": seg,
        "layers": len(layers),
        "elements": total_elements,
        "scalar_sparsity": agg_scalar,
        "segment_sparsity": agg_segment,
        "bandwidth_saved_fraction": agg_segment,
        "per_layer": layers,
    }


def _validate_profile(profile: Any) -> tuple[int, List[tuple[int, float]]]:
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")
    if profile.get("schema") != SCHEMA:
        raise ValueError(f"profile schema mismatch, expected {SCHEMA}")
    seg = _positive_int(profile.get("segment_size"), "segment_size", MAX_SEGMENT_SIZE)
    per_layer = profile.get("per_layer")
    if not isinstance(per_layer, list) or not per_layer:
        raise ValueError("profile per_layer must be a non-empty list")
    validated: List[tuple[int, float]] = []
    for entry in per_layer:
        if not isinstance(entry, dict):
            raise ValueError("profile per_layer entries must be dicts")
        if "layer" not in entry:
            raise ValueError("profile per_layer entry missing 'layer'")
        layer_id = _non_negative_int(entry["layer"], "layer")
        if "segment_sparsity" not in entry:
            raise ValueError("profile per_layer entry missing 'segment_sparsity'")
        seg_sp = _fraction(
            _finite_float(entry["segment_sparsity"], "segment_sparsity"),
            "segment_sparsity",
        )
        validated.append((layer_id, seg_sp))
    return seg, validated


def plan_sparse_ffn_dispatch(
    profile: dict,
    *,
    hidden_dim: int,
    ffn_dim: int,
    quant_bpw: float,
    min_segment_sparsity: float = 0.40,
    kld_measured: float | None = None,
    kld_max: float = 0.02,
) -> dict:
    """Capability + break-even + KLD gate for per-layer FFN segment skipping.

    Dense FFN weights read per token: gate+up matrices, quant_bpw bits/weight.
    Sparse path adds a bitmap of ffn_dim / segment_size bytes per layer.
    Fail-closed: missing KLD measurement -> GATE_UNVERIFIED_OPT_IN; measured
    KLD above kld_max -> GATE_KLD_FAILED. Both disable all skipping.
    """
    seg, validated_layers = _validate_profile(profile)
    hd = _positive_int(hidden_dim, "hidden_dim", MAX_DIM)
    fd = _positive_int(ffn_dim, "ffn_dim", MAX_DIM)
    bpw = _finite_float(quant_bpw, "quant_bpw")
    if bpw <= 0.0 or bpw > MAX_QUANT_BPW:
        raise ValueError(f"quant_bpw must be within (0, {MAX_QUANT_BPW:g}], got {bpw!r}")
    min_sp = _fraction(_finite_float(min_segment_sparsity, "min_segment_sparsity"), "min_segment_sparsity")
    kmax = _finite_float(kld_max, "kld_max")
    if kmax < 0.0:
        raise ValueError("kld_max must be non-negative")
    kmeas: float | None = None
    if kld_measured is not None:
        kmeas = _finite_float(kld_measured, "kld_measured")
        if kmeas < 0.0:
            raise ValueError(f"kld_measured must be non-negative, got {kmeas!r}")

    if kmeas is None:
        gate_status = GATE_UNVERIFIED_OPT_IN
        gate_pass = False
    elif kmeas > kmax:
        gate_status = GATE_KLD_FAILED
        gate_pass = False
    else:
        gate_status = GATE_PASS
        gate_pass = True

    dense_bytes = _norm_zero(2.0 * fd * hd * bpw / 8.0)
    bitmap_bytes = _norm_zero(float(fd) / float(seg))
    if not math.isfinite(dense_bytes) or dense_bytes <= 0.0:
        raise ValueError(f"dense_bytes must be finite and positive, got {dense_bytes!r}")
    if not math.isfinite(bitmap_bytes) or bitmap_bytes <= 0.0:
        raise ValueError(f"bitmap_bytes must be finite and positive, got {bitmap_bytes!r}")

    per_layer: List[dict] = []
    enabled_mask: List[int] = []
    total_dense = 0.0
    total_sparse = 0.0
    for layer_id, seg_sp in validated_layers:
        skipped_bytes = seg_sp * dense_bytes
        sparse_bytes = _norm_zero(dense_bytes - skipped_bytes + bitmap_bytes)
        if not math.isfinite(sparse_bytes) or sparse_bytes <= 0.0:
            raise ValueError(
                f"sparse_bytes must be finite and positive, got {sparse_bytes!r}"
            )
        segment_ok = seg_sp >= min_sp
        breakeven_ok = sparse_bytes < dense_bytes
        enabled = bool(gate_pass and segment_ok and breakeven_ok)
        enabled_mask.append(1 if enabled else 0)
        if enabled:
            speedup = _norm_zero(dense_bytes / sparse_bytes)
            if not math.isfinite(speedup) or speedup < 1.0:
                raise ValueError(
                    f"predicted_ffn_speedup must be finite and >= 1.0, got {speedup!r}"
                )
            bytes_saved = _norm_zero(dense_bytes - sparse_bytes)
        else:
            speedup = 1.0
            bytes_saved = 0.0
        per_layer.append(
            {
                "layer": layer_id,
                "segment_sparsity": seg_sp,
                "segment_eligible": segment_ok,
                "breakeven_ok": breakeven_ok,
                "dense_bytes_per_token": dense_bytes,
                "sparse_bytes_per_token": sparse_bytes,
                "bitmap_overhead_bytes": bitmap_bytes,
                "bytes_saved_per_token": bytes_saved,
                "predicted_ffn_speedup": speedup,
                "enabled": enabled,
            }
        )
        total_dense += dense_bytes
        total_sparse += sparse_bytes if enabled else dense_bytes

    total_dense = _norm_zero(total_dense)
    total_sparse = _norm_zero(total_sparse)
    if not math.isfinite(total_dense) or total_dense <= 0.0:
        raise ValueError(
            f"total_dense must be finite and positive, got {total_dense!r}"
        )
    if not math.isfinite(total_sparse) or total_sparse <= 0.0:
        raise ValueError(
            f"total_sparse must be finite and positive, got {total_sparse!r}"
        )

    enabled_count = sum(enabled_mask)
    if enabled_count == 0:
        aggregate_speedup = 1.0
    else:
        aggregate_speedup = _norm_zero(total_dense / total_sparse)
        if not math.isfinite(aggregate_speedup) or aggregate_speedup < 1.0:
            raise ValueError(
                f"predicted_decode_ffn_speedup must be finite and >= 1.0, got {aggregate_speedup!r}"
            )
    return {
        "schema": SCHEMA,
        "gate_status": gate_status,
        "gate_pass": gate_pass,
        "kld_measured": kmeas,
        "kld_max": kmax,
        "min_segment_sparsity": min_sp,
        "hidden_dim": hd,
        "ffn_dim": fd,
        "quant_bpw": bpw,
        "dense_bytes_per_token_total": total_dense,
        "sparse_bytes_per_token_total": total_sparse,
        "predicted_decode_ffn_speedup": aggregate_speedup,
        "enabled_layers": enabled_count,
        "total_layers": len(enabled_mask),
        "enable_bitmask": enabled_mask,
        "per_layer": per_layer,
    }


def _no_duplicate_keys(pairs: List[tuple[str, Any]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _strict_parse_float(token: str) -> float:
    try:
        value = float(token)
    except OverflowError as exc:
        raise ValueError(f"JSON float out of range: {token}") from exc
    if not math.isfinite(value):
        raise ValueError(f"JSON float not finite: {token}")
    return _norm_zero(value)


def loads_strict(text: str) -> Any:
    """RFC-8259-strict JSON load: no duplicate keys, no inf/nan, bounded floats."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_float=_strict_parse_float,
            parse_constant=lambda tok: (_ for _ in ()).throw(
                ValueError(f"non-standard JSON constant: {tok}")
            ),
        )
    except RecursionError as exc:
        raise ValueError("JSON payload nesting too deep") from exc


def dumps_strict(obj: Any) -> str:
    """Strict RFC-8259 JSON dump (allow_nan=False)."""
    return json.dumps(obj, allow_nan=False, sort_keys=True)


def _read_stdin_payload() -> Any:
    raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError("empty JSON payload on stdin")
    try:
        return loads_strict(raw)
    except RecursionError as exc:
        raise ValueError("JSON payload nesting too deep") from exc


def _cmd_profile(args: argparse.Namespace) -> dict:
    payload = _read_stdin_payload()
    return profile_activation_sparsity(
        payload,
        threshold=args.threshold,
        segment_size=args.segment_size,
    )


def _cmd_plan(args: argparse.Namespace) -> dict:
    payload = _read_stdin_payload()
    kld: float | None = args.kld_measured
    return plan_sparse_ffn_dispatch(
        payload,
        hidden_dim=args.hidden_dim,
        ffn_dim=args.ffn_dim,
        quant_bpw=args.quant_bpw,
        min_segment_sparsity=args.min_segment_sparsity,
        kld_measured=kld,
        kld_max=args.kld_max,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act_sparsity",
        description="MO-12 activation sparsity planner (payload on stdin, JSON)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="profile activation sparsity")
    p_profile.add_argument("--threshold", type=float, default=0.0)
    p_profile.add_argument("--segment-size", type=int, default=32)
    p_profile.add_argument("--json", action="store_true")
    p_profile.set_defaults(func=_cmd_profile)

    p_plan = sub.add_parser("plan", help="plan sparse FFN dispatch")
    p_plan.add_argument("--hidden-dim", type=int, required=True)
    p_plan.add_argument("--ffn-dim", type=int, required=True)
    p_plan.add_argument("--quant-bpw", type=float, required=True)
    p_plan.add_argument("--min-segment-sparsity", type=float, default=0.40)
    p_plan.add_argument("--kld-measured", type=float, default=None)
    p_plan.add_argument("--kld-max", type=float, default=0.02)
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=_cmd_plan)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
        if args.json:
            output = dumps_strict(result)
        else:
            gate = result.get("gate_status")
            if gate is not None:
                output = (
                    f"gate={gate} enabled={result['enabled_layers']}/{result['total_layers']}"
                    f" speedup={result['predicted_decode_ffn_speedup']:.3f}"
                )
            else:
                output = (
                    f"layers={result['layers']} scalar={result['scalar_sparsity']:.4f}"
                    f" segment={result['segment_sparsity']:.4f}"
                    f" saved={result['bandwidth_saved_fraction']:.4f}"
                )
    except (
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
        OSError,
        UnicodeDecodeError,
        RecursionError,
    ) as exc:
        msg = " ".join(str(exc).splitlines())
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
