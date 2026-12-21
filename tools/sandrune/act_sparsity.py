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
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, List, Mapping, Sequence

try:
    from tools.sandrune.roofline_ceiling import read_gguf_header_and_tensors
except ImportError:
    from roofline_ceiling import read_gguf_header_and_tensors

SCHEMA = "sandrune.act_sparsity_mo12.v1"

ACTIVATION_KINDS = ("relu", "relu2", "swiglu", "geglu")
RELU2_ARCHITECTURES = frozenset({
    "nemotron_h",
    "nemotron_h_moe",
    "nemotron",
    "arcee",
    "plm",
    "jais2",
    "ergo",
})
RELU2_ACTIVATION_TAGS = frozenset({
    "relu2",
    "sqr_relu",
    "relu_sqr",
    "squared_relu",
    "relu^2",
})
_FFN_TENSOR_RE = re.compile(
    r"^blk\.(\d+)\.(ffn_(?:up|down|gate)(?:_exps|_shexp)?)\.weight$"
)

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


def _detect_activation_kind(arch: str, meta: Mapping[str, Any], model_name: str) -> str:
    if arch in RELU2_ARCHITECTURES:
        return "relu2"
    act_keys = (
        f"{arch}.feed_forward_activation",
        f"{arch}.ffn_activation",
        "general.activation",
    )
    for key in act_keys:
        raw = meta.get(key)
        if isinstance(raw, str):
            tag = raw.strip().lower()
            if tag in RELU2_ACTIVATION_TAGS:
                return "relu2"
            if tag == "relu":
                return "relu"
            if tag in ("geglu", "gelu", "gelu_pytorch_tanh"):
                return "geglu"
            if tag in ("swiglu", "silu"):
                return "swiglu"
    low_name = model_name.lower()
    if "nemotron-h" in low_name or "nemotron_h" in low_name or "cascade-3" in low_name:
        return "relu2"
    return "unknown"


def inspect_gguf_sparsity_eligibility(model_path: str | Path) -> dict:
    """Inspect a GGUF header and tensor table for MO-12 ReLU2 sparsity eligibility."""
    path = Path(model_path)
    if not path.is_file():
        return {
            "schema": SCHEMA,
            "status": "MISSING_MODEL",
            "path": str(path),
            "eligible": False,
            "arch": "",
            "activation_kind": "unknown",
            "is_moe": False,
            "has_gate_proj": False,
            "n_layers": 0,
            "hidden_dim": 0,
            "ffn_dim": 0,
            "quant_bpw": 0.0,
            "per_layer_geometry": [],
            "reason": "model file not found",
        }

    with path.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF":
        return {
            "schema": SCHEMA,
            "status": "INVALID_GGUF",
            "path": str(path),
            "eligible": False,
            "arch": "",
            "activation_kind": "unknown",
            "is_moe": False,
            "has_gate_proj": False,
            "n_layers": 0,
            "hidden_dim": 0,
            "ffn_dim": 0,
            "quant_bpw": 0.0,
            "per_layer_geometry": [],
            "reason": "file header is not GGUF",
        }

    meta, tensors = read_gguf_header_and_tensors(path)
    if meta.get("_version") not in (2, 3):
        return {
            "schema": SCHEMA,
            "status": "INVALID_GGUF",
            "path": str(path),
            "eligible": False,
            "arch": "",
            "activation_kind": "unknown",
            "is_moe": False,
            "has_gate_proj": False,
            "n_layers": 0,
            "hidden_dim": 0,
            "ffn_dim": 0,
            "quant_bpw": 0.0,
            "per_layer_geometry": [],
            "reason": "unsupported or truncated GGUF version",
        }

    arch = str(meta.get("general.architecture", "")).strip().lower()
    model_name = str(meta.get("general.name", path.name))
    act_kind = _detect_activation_kind(arch, meta, model_name)

    def _meta_int(suffix: str) -> int:
        val = meta.get(f"{arch}.{suffix}")
        return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else 0

    n_layers_meta = _meta_int("block_count")
    hidden_meta = _meta_int("embedding_length")
    ffn_meta = _meta_int("expert_feed_forward_length") or _meta_int("feed_forward_length")
    n_expert = _meta_int("expert_count")

    layer_map: dict[int, dict[str, Any]] = {}
    total_ffn_bytes = 0
    total_ffn_elems = 0
    any_gate = False
    any_moe = n_expert > 0

    for t in tensors:
        tname = t.get("name", "")
        m = _FFN_TENSOR_RE.match(tname)
        if not m:
            continue
        il = int(m.group(1))
        role = m.group(2)
        dims = tuple(int(d) for d in t.get("dims", ()))
        nbytes = int(t.get("nbytes", 0))
        elems = 1
        for d in dims:
            elems *= d
        rec = layer_map.setdefault(il, {
            "layer": il,
            "up_dims": None,
            "down_dims": None,
            "has_gate": False,
            "is_moe": False,
            "nbytes": 0,
            "elems": 0,
        })
        if "gate" in role:
            rec["has_gate"] = True
            any_gate = True
        if role.endswith("_exps"):
            rec["is_moe"] = True
            any_moe = True
        if role.startswith("ffn_up") and rec["up_dims"] is None:
            rec["up_dims"] = list(dims)
        elif role.startswith("ffn_down") and rec["down_dims"] is None:
            rec["down_dims"] = list(dims)
        rec["nbytes"] += nbytes
        rec["elems"] += elems
        total_ffn_bytes += nbytes
        total_ffn_elems += elems

    per_layer_geom: List[dict[str, Any]] = []
    inferred_hd = hidden_meta
    inferred_fd = ffn_meta
    for il in sorted(layer_map.keys()):
        rec = layer_map[il]
        bpw = (rec["nbytes"] * 8.0 / rec["elems"]) if rec["elems"] > 0 else 0.0
        up_dims = rec["up_dims"]
        if up_dims and len(up_dims) >= 2:
            if inferred_hd == 0:
                inferred_hd = up_dims[0]
            if inferred_fd == 0:
                inferred_fd = up_dims[1]
        per_layer_geom.append({
            "layer": il,
            "up_dims": up_dims,
            "down_dims": rec["down_dims"],
            "has_gate": rec["has_gate"],
            "is_moe": rec["is_moe"],
            "nbytes": rec["nbytes"],
            "bpw": round(bpw, 4),
        })

    quant_bpw = (total_ffn_bytes * 8.0 / total_ffn_elems) if total_ffn_elems > 0 else 0.0
    eligible = act_kind in ("relu2", "relu")
    reason = (
        f"detected {act_kind} architecture ({arch or 'by-name'})"
        if eligible
        else f"activation kind '{act_kind}' not eligible for ReLU/ReLU2 sparsity skipping"
    )
    return {
        "schema": SCHEMA,
        "status": "OK",
        "path": str(path),
        "eligible": eligible,
        "arch": arch,
        "model_name": model_name,
        "activation_kind": act_kind,
        "is_moe": any_moe,
        "has_gate_proj": any_gate,
        "n_layers": n_layers_meta or len(per_layer_geom),
        "hidden_dim": inferred_hd,
        "ffn_dim": inferred_fd,
        "n_expert": n_expert,
        "quant_bpw": round(quant_bpw, 4),
        "per_layer_geometry": per_layer_geom,
        "reason": reason,
    }


def calibrate_relu2_layer_sparsity(
    layer_pre_activations: List[List[float]],
    *,
    threshold: float = 0.0,
    segment_size: int = 32,
) -> dict:
    """Apply ReLU^2 (max(0, x)^2) and emit active ratios + segment-skip bitmaps."""
    rows = _validate_magnitude_rows(layer_pre_activations)
    relu2_rows: List[List[float]] = []
    for li, row in enumerate(rows):
        out_row: List[float] = []
        for vi, x in enumerate(row):
            if x <= 0.0:
                out_row.append(0.0)
            else:
                y = x * x
                if not math.isfinite(y):
                    raise ValueError(f"layer {li} value {vi} overflowed relu2")
                out_row.append(_norm_zero(y))
        relu2_rows.append(out_row)

    prof = profile_activation_sparsity(
        relu2_rows, threshold=threshold, segment_size=segment_size
    )
    thr = prof["threshold"]
    seg = prof["segment_size"]
    skip_schedule: List[dict] = []
    for li, row in enumerate(relu2_rows):
        n_blocks = (len(row) + seg - 1) // seg
        bitmap: List[int] = []
        for bi in range(n_blocks):
            chunk = row[bi * seg : (bi + 1) * seg]
            bitmap.append(1 if max(abs(v) for v in chunk) <= thr else 0)
        layer_entry = prof["per_layer"][li]
        active_ch = _norm_zero(1.0 - layer_entry["scalar_sparsity"])
        active_seg = _norm_zero(1.0 - layer_entry["segment_sparsity"])
        layer_entry["active_channel_ratio"] = active_ch
        layer_entry["active_segment_ratio"] = active_seg
        skip_schedule.append({
            "layer": li,
            "segments": n_blocks,
            "dead_segment_count": layer_entry["dead_segment_count"],
            "active_segment_count": n_blocks - layer_entry["dead_segment_count"],
            "active_channel_ratio": active_ch,
            "active_segment_ratio": active_seg,
            "skip_ratio": layer_entry["segment_sparsity"],
            "dead_segment_bitmap": bitmap,
        })

    prof["activation_kind"] = "relu2"
    prof["active_channel_ratio"] = _norm_zero(1.0 - prof["scalar_sparsity"])
    prof["active_segment_ratio"] = _norm_zero(1.0 - prof["segment_sparsity"])
    prof["segment_skip_schedule"] = skip_schedule
    return prof


BenchRunner = Callable[[list[str], Mapping[str, str], float], tuple[int, str, str]]


def _default_bench_runner(
    argv: list[str], env: Mapping[str, str], timeout_s: float
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv,
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"executable not found: {argv[0]}"
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), f"TIMEOUT: {exc.stderr or ''}"


def _parse_llama_bench_json(stdout: str) -> tuple[float | None, float | None]:
    raw = stdout.strip()
    if not raw:
        return None, None
    data = loads_strict(raw)
    if not isinstance(data, list):
        return None, None
    pp_tps: float | None = None
    tg_tps: float | None = None
    for row in data:
        if not isinstance(row, dict):
            continue
        avg_ts = row.get("avg_ts")
        if not isinstance(avg_ts, (int, float)) or isinstance(avg_ts, bool):
            continue
        f_ts = float(avg_ts)
        if not math.isfinite(f_ts) or f_ts <= 0.0:
            continue
        n_prompt = row.get("n_prompt", 0)
        n_gen = row.get("n_gen", 0)
        if isinstance(n_prompt, int) and n_prompt > 0 and n_gen == 0:
            pp_tps = f_ts
        elif isinstance(n_gen, int) and n_gen > 0 and n_prompt == 0:
            tg_tps = f_ts
    return pp_tps, tg_tps


def run_sparsity_bench_abba(
    model_path: str | Path,
    *,
    bench_bin: str = "llama-bench",
    pp: int = 512,
    tg: int = 128,
    reps: int = 2,
    env_dense: Mapping[str, str] | None = None,
    env_sparse: Mapping[str, str] | None = None,
    timeout_s: float = 300.0,
    base_env: Mapping[str, str] | None = None,
    runner: BenchRunner | None = None,
) -> dict:
    """Symmetric ABBA llama-bench harness for dense vs sparse FFN execution."""
    _positive_int(pp, "pp", MAX_DIM)
    _positive_int(tg, "tg", MAX_DIM)
    _positive_int(reps, "reps", 20)
    timeout = _finite_float(timeout_s, "timeout_s")
    if timeout <= 0.0:
        raise ValueError("timeout_s must be positive")
    if not isinstance(bench_bin, str) or not bench_bin.strip():
        raise ValueError("bench_bin must be a non-empty str")
    _check_no_control_chars(bench_bin, "bench_bin")

    path = Path(model_path)
    if not path.is_file():
        return {
            "schema": SCHEMA,
            "status": "MISSING_MODEL",
            "path": str(path),
            "pp": pp,
            "tg": tg,
            "reps": reps,
            "dense_pp_tps": None,
            "sparse_pp_tps": None,
            "pp_speedup": None,
            "dense_tg_tps": None,
            "sparse_tg_tps": None,
            "tg_speedup": None,
            "runs": [],
        }

    argv = [
        bench_bin,
        "-m", str(path),
        "-p", str(pp),
        "-n", str(tg),
        "-r", "1",
        "-o", "json",
    ]
    exec_fn = runner if runner is not None else _default_bench_runner
    parent_env = dict(os.environ if base_env is None else base_env)
    dense_over = dict(env_dense or {})
    sparse_over = dict(env_sparse or {})

    schedule = ["dense", "sparse", "sparse", "dense"] * reps
    dense_pp: List[float] = []
    sparse_pp: List[float] = []
    dense_tg: List[float] = []
    sparse_tg: List[float] = []
    runs: List[dict] = []
    failed = False

    for idx, label in enumerate(schedule):
        run_env = dict(parent_env)
        overrides = dense_over if label == "dense" else sparse_over
        for k, v in overrides.items():
            run_env[str(k)] = str(v)

        rc, stdout, stderr = exec_fn(list(argv), run_env, timeout)
        pp_tps = None
        tg_tps = None
        parse_err = None
        if rc == 0:
            try:
                pp_tps, tg_tps = _parse_llama_bench_json(stdout)
            except ValueError as exc:
                parse_err = str(exc)
                failed = True
        else:
            failed = True

        runs.append({
            "index": idx,
            "label": label,
            "rc": rc,
            "pp_tps": pp_tps,
            "tg_tps": tg_tps,
            "parse_error": parse_err,
            "stderr_tail": (stderr or "")[-300:],
        })
        if label == "dense":
            if pp_tps is not None:
                dense_pp.append(pp_tps)
            if tg_tps is not None:
                dense_tg.append(tg_tps)
        else:
            if pp_tps is not None:
                sparse_pp.append(pp_tps)
            if tg_tps is not None:
                sparse_tg.append(tg_tps)

    d_pp = statistics.median(dense_pp) if dense_pp else None
    s_pp = statistics.median(sparse_pp) if sparse_pp else None
    d_tg = statistics.median(dense_tg) if dense_tg else None
    s_tg = statistics.median(sparse_tg) if sparse_tg else None
    return {
        "schema": SCHEMA,
        "status": "RUN_FAILED" if failed else "OK",
        "path": str(path),
        "bench_bin": bench_bin,
        "pp": pp,
        "tg": tg,
        "reps": reps,
        "dense_pp_tps": round(d_pp, 4) if d_pp is not None else None,
        "sparse_pp_tps": round(s_pp, 4) if s_pp is not None else None,
        "pp_speedup": round(s_pp / d_pp, 6) if (d_pp and s_pp) else None,
        "dense_tg_tps": round(d_tg, 4) if d_tg is not None else None,
        "sparse_tg_tps": round(s_tg, 4) if s_tg is not None else None,
        "tg_speedup": round(s_tg / d_tg, 6) if (d_tg and s_tg) else None,
        "runs": runs,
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


def _cmd_inspect(args: argparse.Namespace) -> dict:
    return inspect_gguf_sparsity_eligibility(args.model)


def _cmd_calibrate(args: argparse.Namespace) -> dict:
    payload = _read_stdin_payload()
    return calibrate_relu2_layer_sparsity(
        payload,
        threshold=args.threshold,
        segment_size=args.segment_size,
    )


def _cmd_bench(args: argparse.Namespace) -> dict:
    return run_sparsity_bench_abba(
        args.model,
        bench_bin=args.bench_bin,
        pp=args.pp,
        tg=args.tg,
        reps=args.reps,
        timeout_s=args.timeout_s,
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

    p_insp = sub.add_parser("inspect", help="inspect GGUF for ReLU2 sparsity eligibility")
    p_insp.add_argument("--model", required=True)
    p_insp.add_argument("--json", action="store_true")
    p_insp.set_defaults(func=_cmd_inspect)

    p_cal = sub.add_parser("calibrate", help="calibrate ReLU2 pre-activations on stdin")
    p_cal.add_argument("--threshold", type=float, default=0.0)
    p_cal.add_argument("--segment-size", type=int, default=32)
    p_cal.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_bench = sub.add_parser("bench", help="run ABBA llama-bench harness")
    p_bench.add_argument("--model", required=True)
    p_bench.add_argument("--bench-bin", default="llama-bench")
    p_bench.add_argument("--pp", type=int, default=512)
    p_bench.add_argument("--tg", type=int, default=128)
    p_bench.add_argument("--reps", type=int, default=2)
    p_bench.add_argument("--timeout-s", type=float, default=300.0)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)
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
            elif "eligible" in result:
                output = (
                    f"status={result['status']} eligible={result['eligible']}"
                    f" arch={result['arch']} act={result['activation_kind']}"
                    f" layers={result['n_layers']} bpw={result['quant_bpw']}"
                )
            elif "pp_speedup" in result:
                output = (
                    f"status={result['status']} pp_speedup={result['pp_speedup']}"
                    f" tg_speedup={result['tg_speedup']}"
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
