"""MO-12: Activation sparsity exploitation planner and segment-skipping verifier."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any, Callable, List, Mapping, Sequence

try:
    from . import planner_base as _pb
    from .roofline_ceiling import read_gguf_header_and_tensors
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]
    from roofline_ceiling import read_gguf_header_and_tensors  # type: ignore[no-redef]

SCHEMA = "sandrune.act_sparsity_mo12.v1"
ACTIVATION_KINDS = ("relu", "relu2", "swiglu", "geglu")
RELU2_ARCHITECTURES = frozenset(_pb.load_planner_catalog("act_sparsity_relu2_architectures"))
RELU2_ACTIVATION_TAGS = frozenset(_pb.load_planner_catalog("act_sparsity_relu2_tags"))
_FFN_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(ffn_(?:up|down|gate)(?:_exps|_shexp)?)\.weight$")
GATE_PASS, GATE_UNVERIFIED_OPT_IN, GATE_KLD_FAILED = "GATE_PASS", "GATE_UNVERIFIED_OPT_IN", "GATE_KLD_FAILED"
MAX_FINITE, MAX_SEGMENT_SIZE, MAX_DIM, MAX_QUANT_BPW = 1e12, 10**9, 2**31 - 1, 64.0
BenchRunner = Callable[[list[str], Mapping[str, str], float], tuple[int, str, str]]


def _norm_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _finite_float(value: Any, name: str) -> float:
    try:
        fval = _pb.require_finite_float(value, name)
    except OverflowError as exc:
        raise ValueError(f"{name} magnitude exceeds float range: {value!r}") from exc
    if abs(fval) > MAX_FINITE:
        raise ValueError(f"{name} magnitude exceeds bound 1e12: {value!r}")
    return _norm_zero(fval)


def _positive_int(value: Any, name: str, max_value: int | None = None) -> int:
    return _pb.require_int(value, name, min_value=1, max_value=max_value)


def _fraction(value: float, name: str) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return _norm_zero(value)


def _validate_magnitude_rows(layer_magnitudes: Any) -> List[List[float]]:
    if not isinstance(layer_magnitudes, list) or not layer_magnitudes:
        raise ValueError("layer_magnitudes must be a non-empty list of per-layer lists")
    rows: List[List[float]] = []
    for li, row in enumerate(layer_magnitudes):
        if not isinstance(row, list) or not row:
            raise ValueError(f"layer {li} magnitudes must be a non-empty list")
        out: List[float] = []
        for vi, v in enumerate(row):
            if isinstance(v, str):
                _pb.reject_control_chars(v, f"layer {li} value {vi}")
                raise ValueError(f"layer {li} value {vi} must be a number, got str")
            out.append(_finite_float(v, f"layer {li} value {vi}"))
        rows.append(out)
    return rows


def profile_activation_sparsity(layer_magnitudes: List[List[float]], *, threshold: float = 0.0, segment_size: int = 32) -> dict:
    """Per-layer scalar and contiguous-segment activation sparsity profile."""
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
        dead_blocks = dead_elems = 0
        for bi in range(n_blocks):
            chunk = row[bi * seg : (bi + 1) * seg]
            if max(abs(v) for v in chunk) <= thr:
                dead_blocks += 1
                dead_elems += len(chunk)
        seg_sp = _norm_zero(dead_elems / n)
        layers.append({
            "layer": li, "elements": n, "segments": n_blocks, "scalar_zero_count": scalar_zeros,
            "dead_segment_count": dead_blocks, "dead_element_count": dead_elems,
            "scalar_sparsity": _norm_zero(scalar_zeros / n), "segment_sparsity": seg_sp,
            "bandwidth_saved_fraction": seg_sp, "segment_skippable": dead_blocks > 0,
        })
    tot_elems = sum(l["elements"] for l in layers)
    agg_seg = _norm_zero(sum(l["dead_element_count"] for l in layers) / tot_elems)
    return {
        "schema": SCHEMA, "threshold": thr, "segment_size": seg, "layers": len(layers), "elements": tot_elems,
        "scalar_sparsity": _norm_zero(sum(l["scalar_zero_count"] for l in layers) / tot_elems),
        "segment_sparsity": agg_seg, "bandwidth_saved_fraction": agg_seg, "per_layer": layers,
    }


def _validate_profile(profile: Any) -> tuple[int, List[tuple[int, float]]]:
    if not isinstance(profile, dict) or profile.get("schema") != SCHEMA:
        raise ValueError(f"profile must be a dict with schema {SCHEMA}")
    seg = _positive_int(profile.get("segment_size"), "segment_size", MAX_SEGMENT_SIZE)
    per_layer = profile.get("per_layer")
    if not isinstance(per_layer, list) or not per_layer:
        raise ValueError("profile per_layer must be a non-empty list")
    out: List[tuple[int, float]] = []
    for entry in per_layer:
        if not isinstance(entry, dict) or "layer" not in entry or "segment_sparsity" not in entry:
            raise ValueError("profile per_layer entries must contain 'layer' and 'segment_sparsity'")
        lid = entry["layer"]
        if isinstance(lid, str):
            _pb.reject_control_chars(lid, "layer")
        out.append((_pb.require_int(lid, "layer", min_value=0), _fraction(_finite_float(entry["segment_sparsity"], "segment_sparsity"), "segment_sparsity")))
    return seg, out


def plan_sparse_ffn_dispatch(
    profile: dict, *, hidden_dim: int, ffn_dim: int, quant_bpw: float,
    min_segment_sparsity: float = 0.40, kld_measured: float | None = None, kld_max: float = 0.02,
) -> dict:
    """Capability, break-even, and fail-closed KLD gate for per-layer FFN segment skipping."""
    seg, validated_layers = _validate_profile(profile)
    hd, fd = _positive_int(hidden_dim, "hidden_dim", MAX_DIM), _positive_int(ffn_dim, "ffn_dim", MAX_DIM)
    bpw = _finite_float(quant_bpw, "quant_bpw")
    if bpw <= 0.0 or bpw > MAX_QUANT_BPW:
        raise ValueError(f"quant_bpw must be within (0, {MAX_QUANT_BPW:g}], got {bpw!r}")
    min_sp = _fraction(_finite_float(min_segment_sparsity, "min_segment_sparsity"), "min_segment_sparsity")
    kmax = _finite_float(kld_max, "kld_max")
    if kmax < 0.0:
        raise ValueError("kld_max must be non-negative")
    kmeas = None if kld_measured is None else _finite_float(kld_measured, "kld_measured")
    if kmeas is not None and kmeas < 0.0:
        raise ValueError(f"kld_measured must be non-negative, got {kmeas!r}")
    gate_status = GATE_UNVERIFIED_OPT_IN if kmeas is None else (GATE_KLD_FAILED if kmeas > kmax else GATE_PASS)
    gate_pass = gate_status == GATE_PASS

    dense_bytes = _norm_zero(2.0 * fd * hd * bpw / 8.0)
    bitmap_bytes = _norm_zero(float(fd) / float(seg))
    if not (math.isfinite(dense_bytes) and dense_bytes > 0.0 and math.isfinite(bitmap_bytes) and bitmap_bytes > 0.0):
        raise ValueError("dense_bytes and bitmap_bytes must be finite and positive")

    per_layer, enabled_mask = [], []
    tot_dense = tot_sparse = 0.0
    for lid, seg_sp in validated_layers:
        sparse_bytes = _norm_zero(dense_bytes - seg_sp * dense_bytes + bitmap_bytes)
        if not math.isfinite(sparse_bytes) or sparse_bytes <= 0.0:
            raise ValueError(f"sparse_bytes must be finite and positive, got {sparse_bytes!r}")
        seg_ok, be_ok = seg_sp >= min_sp, sparse_bytes < dense_bytes
        enabled = bool(gate_pass and seg_ok and be_ok)
        enabled_mask.append(1 if enabled else 0)
        speedup = _norm_zero(dense_bytes / sparse_bytes) if enabled else 1.0
        if enabled and (not math.isfinite(speedup) or speedup < 1.0):
            raise ValueError(f"predicted_ffn_speedup must be finite and >= 1.0, got {speedup!r}")
        per_layer.append({
            "layer": lid, "segment_sparsity": seg_sp, "segment_eligible": seg_ok, "breakeven_ok": be_ok,
            "dense_bytes_per_token": dense_bytes, "sparse_bytes_per_token": sparse_bytes,
            "bitmap_overhead_bytes": bitmap_bytes,
            "bytes_saved_per_token": _norm_zero(dense_bytes - sparse_bytes) if enabled else 0.0,
            "predicted_ffn_speedup": speedup, "enabled": enabled,
        })
        tot_dense += dense_bytes
        tot_sparse += sparse_bytes if enabled else dense_bytes

    tot_dense, tot_sparse = _norm_zero(tot_dense), _norm_zero(tot_sparse)
    if not (math.isfinite(tot_dense) and tot_dense > 0.0 and math.isfinite(tot_sparse) and tot_sparse > 0.0):
        raise ValueError("total dense/sparse bytes must be finite and positive")
    en_cnt = sum(enabled_mask)
    agg_speedup = 1.0 if en_cnt == 0 else _norm_zero(tot_dense / tot_sparse)
    if en_cnt and (not math.isfinite(agg_speedup) or agg_speedup < 1.0):
        raise ValueError(f"predicted_decode_ffn_speedup must be finite and >= 1.0, got {agg_speedup!r}")
    return {
        "schema": SCHEMA, "gate_status": gate_status, "gate_pass": gate_pass, "kld_measured": kmeas,
        "kld_max": kmax, "min_segment_sparsity": min_sp, "hidden_dim": hd, "ffn_dim": fd, "quant_bpw": bpw,
        "dense_bytes_per_token_total": tot_dense, "sparse_bytes_per_token_total": tot_sparse,
        "predicted_decode_ffn_speedup": agg_speedup, "enabled_layers": en_cnt, "total_layers": len(enabled_mask),
        "enable_bitmask": enabled_mask, "per_layer": per_layer,
    }


def _detect_activation_kind(arch: str, meta: Mapping[str, Any], model_name: str) -> str:
    if arch in RELU2_ARCHITECTURES:
        return "relu2"
    for key in (f"{arch}.feed_forward_activation", f"{arch}.ffn_activation", "general.activation"):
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
    low = model_name.lower()
    return "relu2" if any(t in low for t in ("nemotron-h", "nemotron_h", "cascade-3")) else "unknown"


def _ineligible_report(path: Path, status: str, reason: str) -> dict:
    return {
        "schema": SCHEMA, "status": status, "path": str(path), "eligible": False, "arch": "",
        "activation_kind": "unknown", "is_moe": False, "has_gate_proj": False, "n_layers": 0,
        "hidden_dim": 0, "ffn_dim": 0, "quant_bpw": 0.0, "per_layer_geometry": [], "reason": reason,
    }


def inspect_gguf_sparsity_eligibility(model_path: str | Path) -> dict:
    """Inspect a GGUF header and tensor table for MO-12 ReLU2 sparsity eligibility."""
    path = Path(model_path)
    if not path.is_file():
        return _ineligible_report(path, "MISSING_MODEL", "model file not found")
    with path.open("rb") as fh:
        if fh.read(4) != b"GGUF":
            return _ineligible_report(path, "INVALID_GGUF", "file header is not GGUF")
    meta, tensors = read_gguf_header_and_tensors(path)
    if meta.get("_version") not in (2, 3):
        return _ineligible_report(path, "INVALID_GGUF", "unsupported or truncated GGUF version")
    arch = str(meta.get("general.architecture", "")).strip().lower()
    model_name = str(meta.get("general.name", path.name))
    act_kind = _detect_activation_kind(arch, meta, model_name)

    def _mi(suffix: str) -> int:
        v = meta.get(f"{arch}.{suffix}")
        return int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0

    n_layers_meta, hd, fd, n_exp = _mi("block_count"), _mi("embedding_length"), _mi("expert_feed_forward_length") or _mi("feed_forward_length"), _mi("expert_count")
    layer_map: dict[int, dict[str, Any]] = {}
    tot_bytes = tot_elems = 0
    any_gate, any_moe = False, n_exp > 0
    for t in tensors:
        m = _FFN_TENSOR_RE.match(t.get("name", ""))
        if not m:
            continue
        il, role = int(m.group(1)), m.group(2)
        dims = [int(d) for d in t.get("dims", ())]
        elems = math.prod(dims) if dims else 1
        rec = layer_map.setdefault(il, {"layer": il, "up_dims": None, "down_dims": None, "has_gate": False, "is_moe": False, "nbytes": 0, "elems": 0})
        if "gate" in role:
            rec["has_gate"] = any_gate = True
        if role.endswith("_exps"):
            rec["is_moe"] = any_moe = True
        if role.startswith("ffn_up") and rec["up_dims"] is None:
            rec["up_dims"] = dims
        elif role.startswith("ffn_down") and rec["down_dims"] is None:
            rec["down_dims"] = dims
        rec["nbytes"] += int(t.get("nbytes", 0))
        rec["elems"] += elems
        tot_bytes += int(t.get("nbytes", 0))
        tot_elems += elems

    per_layer_geom = []
    for il in sorted(layer_map):
        rec = layer_map[il]
        if rec["up_dims"] and len(rec["up_dims"]) >= 2:
            hd = hd or rec["up_dims"][0]
            fd = fd or rec["up_dims"][1]
        per_layer_geom.append({
            "layer": il, "up_dims": rec["up_dims"], "down_dims": rec["down_dims"],
            "has_gate": rec["has_gate"], "is_moe": rec["is_moe"], "nbytes": rec["nbytes"],
            "bpw": round(rec["nbytes"] * 8.0 / rec["elems"], 4) if rec["elems"] > 0 else 0.0,
        })
    eligible = act_kind in ("relu2", "relu")
    return {
        "schema": SCHEMA, "status": "OK", "path": str(path), "eligible": eligible, "arch": arch,
        "model_name": model_name, "activation_kind": act_kind, "is_moe": any_moe, "has_gate_proj": any_gate,
        "n_layers": n_layers_meta or len(per_layer_geom), "hidden_dim": hd, "ffn_dim": fd, "n_expert": n_exp,
        "quant_bpw": round(tot_bytes * 8.0 / tot_elems, 4) if tot_elems > 0 else 0.0,
        "per_layer_geometry": per_layer_geom,
        "reason": f"detected {act_kind} architecture ({arch or 'by-name'})" if eligible else f"activation kind '{act_kind}' not eligible for ReLU/ReLU2 sparsity skipping",
    }


def calibrate_relu2_layer_sparsity(layer_pre_activations: List[List[float]], *, threshold: float = 0.0, segment_size: int = 32) -> dict:
    """Apply ReLU^2 (max(0, x)^2) and emit active ratios + segment-skip bitmaps."""
    rows = _validate_magnitude_rows(layer_pre_activations)
    relu2_rows: List[List[float]] = []
    for li, row in enumerate(rows):
        out_row = []
        for vi, x in enumerate(row):
            if x <= 0.0:
                out_row.append(0.0)
            else:
                y = x * x
                if not math.isfinite(y):
                    raise ValueError(f"layer {li} value {vi} overflowed relu2")
                out_row.append(_norm_zero(y))
        relu2_rows.append(out_row)
    prof = profile_activation_sparsity(relu2_rows, threshold=threshold, segment_size=segment_size)
    thr, seg = prof["threshold"], prof["segment_size"]
    skip_schedule = []
    for li, row in enumerate(relu2_rows):
        nb = (len(row) + seg - 1) // seg
        bitmap = [1 if max(abs(v) for v in row[bi * seg : (bi + 1) * seg]) <= thr else 0 for bi in range(nb)]
        le = prof["per_layer"][li]
        le["active_channel_ratio"] = _norm_zero(1.0 - le["scalar_sparsity"])
        le["active_segment_ratio"] = _norm_zero(1.0 - le["segment_sparsity"])
        skip_schedule.append({
            "layer": li, "segments": nb, "dead_segment_count": le["dead_segment_count"],
            "active_segment_count": nb - le["dead_segment_count"], "active_channel_ratio": le["active_channel_ratio"],
            "active_segment_ratio": le["active_segment_ratio"], "skip_ratio": le["segment_sparsity"], "dead_segment_bitmap": bitmap,
        })
    prof.update({
        "activation_kind": "relu2",
        "active_channel_ratio": _norm_zero(1.0 - prof["scalar_sparsity"]),
        "active_segment_ratio": _norm_zero(1.0 - prof["segment_sparsity"]),
        "segment_skip_schedule": skip_schedule,
    })
    return prof


def _default_bench_runner(argv: list[str], env: Mapping[str, str], timeout_s: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, env=dict(env), capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"executable not found: {argv[0]}"
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), f"TIMEOUT: {exc.stderr or ''}"


def _parse_llama_bench_json(stdout: str) -> tuple[float | None, float | None]:
    if not stdout.strip():
        return None, None
    data = loads_strict(stdout.strip())
    if not isinstance(data, list):
        return None, None
    pp_tps = tg_tps = None
    for row in data:
        if not isinstance(row, dict):
            continue
        avg_ts = row.get("avg_ts")
        if isinstance(avg_ts, bool) or not isinstance(avg_ts, (int, float)) or not math.isfinite(float(avg_ts)) or float(avg_ts) <= 0.0:
            continue
        if isinstance(row.get("n_prompt", 0), int) and row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            pp_tps = float(avg_ts)
        elif isinstance(row.get("n_gen", 0), int) and row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            tg_tps = float(avg_ts)
    return pp_tps, tg_tps


def run_sparsity_bench_abba(
    model_path: str | Path, *, bench_bin: str = "llama-bench", pp: int = 512, tg: int = 128, reps: int = 2,
    env_dense: Mapping[str, str] | None = None, env_sparse: Mapping[str, str] | None = None,
    timeout_s: float = 300.0, base_env: Mapping[str, str] | None = None, runner: BenchRunner | None = None,
) -> dict:
    """Symmetric ABBA llama-bench harness for dense vs sparse FFN execution."""
    _positive_int(pp, "pp", MAX_DIM)
    _positive_int(tg, "tg", MAX_DIM)
    _positive_int(reps, "reps", 20)
    if _finite_float(timeout_s, "timeout_s") <= 0.0:
        raise ValueError("timeout_s must be positive")
    _pb.require_str(bench_bin, "bench_bin")
    path = Path(model_path)
    if not path.is_file():
        return {"schema": SCHEMA, "status": "MISSING_MODEL", "path": str(path), "pp": pp, "tg": tg, "reps": reps, "dense_pp_tps": None, "sparse_pp_tps": None, "pp_speedup": None, "dense_tg_tps": None, "sparse_tg_tps": None, "tg_speedup": None, "runs": []}
    argv = [bench_bin, "-m", str(path), "-p", str(pp), "-n", str(tg), "-r", "1", "-o", "json"]
    exec_fn = runner or _default_bench_runner
    parent_env = dict(os.environ if base_env is None else base_env)
    overs = {"dense": dict(env_dense or {}), "sparse": dict(env_sparse or {})}
    buckets: dict[str, dict[str, List[float]]] = {"dense": {"pp": [], "tg": []}, "sparse": {"pp": [], "tg": []}}
    runs, failed = [], False
    for idx, label in enumerate(["dense", "sparse", "sparse", "dense"] * reps):
        run_env = {**parent_env, **{str(k): str(v) for k, v in overs[label].items()}}
        rc, stdout, stderr = exec_fn(list(argv), run_env, timeout_s)
        pp_tps = tg_tps = parse_err = None
        if rc == 0:
            try:
                pp_tps, tg_tps = _parse_llama_bench_json(stdout)
            except ValueError as exc:
                parse_err, failed = str(exc), True
        else:
            failed = True
        runs.append({"index": idx, "label": label, "rc": rc, "pp_tps": pp_tps, "tg_tps": tg_tps, "parse_error": parse_err, "stderr_tail": (stderr or "")[-300:]})
        if pp_tps is not None:
            buckets[label]["pp"].append(pp_tps)
        if tg_tps is not None:
            buckets[label]["tg"].append(tg_tps)
    med = lambda xs: statistics.median(xs) if xs else None
    d_pp, s_pp, d_tg, s_tg = med(buckets["dense"]["pp"]), med(buckets["sparse"]["pp"]), med(buckets["dense"]["tg"]), med(buckets["sparse"]["tg"])
    return {
        "schema": SCHEMA, "status": "RUN_FAILED" if failed else "OK", "path": str(path), "bench_bin": bench_bin,
        "pp": pp, "tg": tg, "reps": reps,
        "dense_pp_tps": round(d_pp, 4) if d_pp is not None else None, "sparse_pp_tps": round(s_pp, 4) if s_pp is not None else None,
        "pp_speedup": round(s_pp / d_pp, 6) if (d_pp and s_pp) else None,
        "dense_tg_tps": round(d_tg, 4) if d_tg is not None else None, "sparse_tg_tps": round(s_tg, 4) if s_tg is not None else None,
        "tg_speedup": round(s_tg / d_tg, 6) if (d_tg and s_tg) else None, "runs": runs,
    }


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
    _pb.check_json_nesting_depth(text)
    try:
        return json.loads(text, object_pairs_hook=_pb.reject_duplicate_json_keys, parse_float=_strict_parse_float, parse_constant=_pb.reject_json_constant)
    except RecursionError as exc:
        raise ValueError("JSON payload nesting too deep") from exc


def dumps_strict(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True)


def _read_stdin_payload() -> Any:
    raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError("empty JSON payload on stdin")
    return loads_strict(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="act_sparsity", description="MO-12 activation sparsity planner (payload on stdin, JSON)")
    sub = parser.add_subparsers(dest="command", required=True)
    specs = {
        "profile": ("profile activation sparsity", (("--threshold", {"type": float, "default": 0.0}), ("--segment-size", {"type": int, "default": 32}), ("--json", {"action": "store_true"}))),
        "plan": ("plan sparse FFN dispatch", (("--hidden-dim", {"type": int, "required": True}), ("--ffn-dim", {"type": int, "required": True}), ("--quant-bpw", {"type": float, "required": True}), ("--min-segment-sparsity", {"type": float, "default": 0.40}), ("--kld-measured", {"type": float, "default": None}), ("--kld-max", {"type": float, "default": 0.02}), ("--json", {"action": "store_true"}))),
        "inspect": ("inspect GGUF for ReLU2 sparsity eligibility", (("--model", {"required": True}), ("--json", {"action": "store_true"}))),
        "calibrate": ("calibrate ReLU2 pre-activations on stdin", (("--threshold", {"type": float, "default": 0.0}), ("--segment-size", {"type": int, "default": 32}), ("--json", {"action": "store_true"}))),
        "bench": ("run ABBA llama-bench harness", (("--model", {"required": True}), ("--bench-bin", {"default": "llama-bench"}), ("--pp", {"type": int, "default": 512}), ("--tg", {"type": int, "default": 128}), ("--reps", {"type": int, "default": 2}), ("--timeout-s", {"type": float, "default": 300.0}), ("--json", {"action": "store_true"}))),
    }
    for name, (hlp, flags) in specs.items():
        p = sub.add_parser(name, help=hlp)
        for flag, kw in flags:
            p.add_argument(flag, **kw)
    return parser


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "profile":
        res = profile_activation_sparsity(_read_stdin_payload(), threshold=args.threshold, segment_size=args.segment_size)
    elif args.command == "plan":
        res = plan_sparse_ffn_dispatch(_read_stdin_payload(), hidden_dim=args.hidden_dim, ffn_dim=args.ffn_dim, quant_bpw=args.quant_bpw, min_segment_sparsity=args.min_segment_sparsity, kld_measured=args.kld_measured, kld_max=args.kld_max)
    elif args.command == "inspect":
        res = inspect_gguf_sparsity_eligibility(args.model)
    elif args.command == "calibrate":
        res = calibrate_relu2_layer_sparsity(_read_stdin_payload(), threshold=args.threshold, segment_size=args.segment_size)
    else:
        res = run_sparsity_bench_abba(args.model, bench_bin=args.bench_bin, pp=args.pp, tg=args.tg, reps=args.reps, timeout_s=args.timeout_s)
    if args.json:
        return dumps_strict(res)
    if res.get("gate_status") is not None:
        return f"gate={res['gate_status']} enabled={res['enabled_layers']}/{res['total_layers']} speedup={res['predicted_decode_ffn_speedup']:.3f}"
    if "eligible" in res:
        return f"status={res['status']} eligible={res['eligible']} arch={res['arch']} act={res['activation_kind']} layers={res['n_layers']} bpw={res['quant_bpw']}"
    if "pp_speedup" in res:
        return f"status={res['status']} pp_speedup={res['pp_speedup']} tg_speedup={res['tg_speedup']}"
    return f"layers={res['layers']} scalar={res['scalar_sparsity']:.4f} segment={res['segment_sparsity']:.4f} saved={res['bandwidth_saved_fraction']:.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        print(_dispatch(args))
    except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, OSError, UnicodeDecodeError, RecursionError) as exc:
        print(f"ERROR: {' '.join(str(exc).splitlines())}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
