#!/usr/bin/env python3
"""QT-12: Quantization-Aware Training (QAT) helper for 1-2 bit GGUF formats."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any, NoReturn, Sequence

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.qat_lowbit_qt12.v1"
GIB_BYTES = 1024 * 1024 * 1024
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_SIM_WEIGHTS = 1_000_000
MAX_INT_STR_DIGITS = 4300
MAX_JSON_DEPTH = 64
Q1_0_SB8_BLOCKS = 8
Q1_0_SB8_BYTES = 144
PROTECTED_TOKEN_EMBD_SHARE = 0.04
PROTECTED_OUTPUT_SHARE = 0.04
PROTECTED_NORM_SHARE = 0.002
Q6_K_BPW = 210.0 * 8.0 / 256.0
F16_BPW = 16.0
MIN_MODEL_PARAMS_B = 1e-6
MAX_MODEL_PARAMS_B = 10_000.0
MAX_VRAM_GIB = 1_048_576.0
MAX_CALIBRATION_TOKENS_M = 10_000_000.0
MAX_KLD = 1_000.0
MIN_PPL_DELTA_PCT = -100.0
MAX_PPL_DELTA_PCT = 10_000.0
EFFECTIVE_BATCH_TOKENS = 262_144
STATUS_READY = "READY"
STATUS_INFEASIBLE_QAT_VRAM = "INFEASIBLE_QAT_VRAM"
VERDICT_PASS_PROMOTE = "PASS_PROMOTE"
VERDICT_FAIL_NO_IMPROVEMENT = "FAIL_NO_IMPROVEMENT"
VERDICT_FAIL_QUALITY_FLOOR = "FAIL_QUALITY_FLOOR"
UTF8_BOM_BYTES = b"\xef\xbb\xbf"
UTF8_BOM_STR = "\ufeff"


@dataclass(frozen=True)
class FormatSpec:
    name: str
    ggml_type: str
    native_block_size: int
    block_bytes: int
    bpw: float
    sb8_blocks: int | None
    sb8_bytes: int | None
    sb8_aligned_16: bool
    kernel_family: str
    quant_mode: str
    palette: tuple[float, ...]
    clip_bound: float
    bit_width: float
    min_lr: float
    max_lr: float
    ste_warmup_ratio: float
    anneal_ratio: float


FORMAT_SPECS: dict[str, FormatSpec] = {
    k: FormatSpec(**{**v, "palette": tuple(v["palette"])})
    for k, v in _pb.load_planner_catalog("qat_lowbit.format_specs").items()
}
SUPPORTED_FORMATS: tuple[str, ...] = ("q1_0", "tq1_0", "tq2_0", "iq2_xs")


def _single_line(text: object) -> str:
    cleaned = [
        " " if ord(ch) in (0x0A, 0x0D, 0x09) else (ch if 0x20 <= ord(ch) <= 0x7E else "?")
        for ch in str(text)
    ]
    return " ".join("".join(cleaned).split())


def _require_bool(value: object, name: str) -> bool:
    return _pb.require_bool(value, name)


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value)


def _require_finite_float(
    value: object, name: str, *, min_value: float | None = None, max_value: float | None = None,
    strict_min: bool = False, strict_max: bool = False,
) -> float:
    try:
        res = _pb.require_finite_float(value, name, min_value=min_value, max_value=max_value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float64") from exc
    if min_value is not None and strict_min and res <= min_value:
        raise ValueError(f"{name} must be > {min_value} (got {res!r})")
    if max_value is not None and strict_max and res >= max_value:
        raise ValueError(f"{name} must be < {max_value} (got {res!r})")
    return res


def _require_format(fmt: object) -> FormatSpec:
    _pb.require_str(fmt, "format")
    if fmt not in FORMAT_SPECS:
        raise ValueError(f"unsupported format {fmt!r}; expected one of {', '.join(SUPPORTED_FORMATS)}")
    return FORMAT_SPECS[str(fmt)]


def _check_no_control_and_depth(obj: Any, ctx: str = "json") -> None:
    stack: list[tuple[Any, str, int]] = [(obj, ctx, 0)]
    while stack:
        cur, cur_ctx, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"JSON nesting depth exceeded limit ({MAX_JSON_DEPTH})")
        if isinstance(cur, str):
            _pb.reject_control_chars(cur, cur_ctx)
        elif isinstance(cur, list):
            stack.extend((item, f"{cur_ctx}[{i}]", depth + 1) for i, item in enumerate(cur))
        elif isinstance(cur, dict):
            for key, val in cur.items():
                if not isinstance(key, str) or _pb.has_control_chars(key):
                    raise ValueError(f"{cur_ctx} key contains disallowed control characters")
                stack.append((val, f"{cur_ctx}.{key}", depth + 1))


def _parse_strict_float(token: str) -> float:
    try:
        val = float(token)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid or overflowing float literal {token!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float literal {token!r}")
    return val


def _parse_strict_int(token: str) -> int:
    if len(token.lstrip("+-")) > MAX_INT_STR_DIGITS:
        raise ValueError("integer literal exceeds maximum digit length")
    try:
        return int(token, 10)
    except ValueError as exc:
        raise ValueError(f"invalid integer literal {token!r}") from exc


def strict_json_loads(raw: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError(f"JSON input must be str (got {type(raw).__name__})")
    if raw.startswith(UTF8_BOM_STR) or "\x00" in raw:
        raise ValueError("JSON input must not start with UTF-8 BOM or contain NUL bytes")
    _pb.reject_control_chars(raw, "JSON input", allow_newline=True)
    try:
        data = json.loads(
            raw, object_pairs_hook=_pb.reject_duplicate_json_keys,
            parse_float=_parse_strict_float, parse_int=_parse_strict_int,
            parse_constant=_pb.reject_json_constant,
        )
        _check_no_control_and_depth(data)
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded recursion limit") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON: {exc.msg}") from exc
    except OverflowError as exc:
        raise ValueError("JSON numeric value overflow") from exc
    return data


def strict_json_dumps(obj: Any, *, indent: int | None = 2) -> str:
    try:
        return _pb.dumps_strict_json(obj, indent=indent, sort_keys=True, ensure_ascii=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"failed to serialize strict JSON: {exc}") from exc


def _validate_path(path_value: object, name: str) -> str:
    s = _pb.require_str(path_value, name)
    if s.startswith("-"):
        raise ValueError(f"{name} must not start with '-' (option injection guard)")
    parts = s.replace("\\", "/").split("/") if "\\" in s else list(PurePosixPath(s).parts)
    if ".." in parts:
        raise ValueError(f"{name} must not contain path traversal '..'")
    if os.path.islink(s):
        raise ValueError(f"{name} must not be a symlink")
    cand = Path(s)
    probe = cand if cand.is_absolute() else (Path.cwd() / cand)
    current = Path(probe.anchor) if probe.anchor else Path(".")
    for part in (probe.parts[1:] if probe.anchor else probe.parts):
        current = current / part
        if os.path.islink(current) and not _pb.is_macos_os_root_symlink(current):
            raise ValueError(f"{name} must not traverse symlink component")
    return s


def _paths_refer_to_same_file(path_a: str, path_b: str) -> bool:
    if os.path.normpath(path_a) == os.path.normpath(path_b) or os.path.realpath(path_a) == os.path.realpath(path_b):
        return True
    if os.path.exists(path_a) and os.path.exists(path_b):
        try:
            return os.path.samefile(path_a, path_b)
        except OSError:
            return False
    return False


def _validate_weights(weights: object, block_size: int) -> list[float]:
    if not isinstance(weights, list) or not weights:
        raise ValueError("weights must be a non-empty list of numbers")
    if len(weights) > MAX_SIM_WEIGHTS:
        raise ValueError(f"weights length {len(weights)} exceeds limit {MAX_SIM_WEIGHTS}")
    if len(weights) % block_size != 0:
        raise ValueError(f"weights length ({len(weights)}) must be a multiple of block_size ({block_size})")
    return [_require_finite_float(val, f"weights[{i}]") for i, val in enumerate(weights)]


def _compute_mse_metrics(mse_u: float, unit: float) -> tuple[float | None, bool, float | None]:
    if mse_u == 0.0 or unit == 0.0:
        return 0.0, False, None
    mse_log10 = math.log10(mse_u) + 2.0 * math.log10(unit)
    step1 = mse_u * unit
    raw = step1 * unit if math.isfinite(step1) else math.inf
    return (raw, False, mse_log10) if math.isfinite(raw) else (None, True, mse_log10)


def simulate_lowbit_quant_block(weights: list[float], fmt: str, *, block_size: int = 128) -> dict[str, Any]:
    spec = _require_format(fmt)
    bsz = _require_int(block_size, "block_size", min_value=1, max_value=MAX_SIM_WEIGHTS)
    vals = _validate_weights(weights, bsz)
    num_weights, num_blocks = len(vals), len(vals) // bsz
    global_unit = max(abs(w) for w in vals)
    all_zero_global = global_unit == 0.0

    scales: list[float] = []
    codes: list[float] = []
    reconstructed: list[float] = []
    ste_mask: list[bool] = []
    block_summaries: list[dict[str, Any]] = []
    global_sig_sq = global_err_sq = 0.0
    ste_pass_total = zero_count_total = 0

    for b_idx in range(num_blocks):
        blk = vals[b_idx * bsz : (b_idx + 1) * bsz]
        unit = max(abs(w) for w in blk)
        if unit == 0.0:
            scales.append(0.0)
            codes.extend([0.0] * bsz)
            reconstructed.extend([0.0] * bsz)
            ste_mask.extend([True] * bsz)
            ste_pass_total += bsz
            zero_count_total += bsz
            block_summaries.append({
                "index": b_idx, "scale": 0.0, "zero_fraction": 1.0, "ste_pass_fraction": 1.0,
                "mse": 0.0, "mse_overflow": False, "mse_log10": None, "normalized_mse": 0.0,
                "rel_l2": 0.0, "snr_db": None, "all_zero": True,
            })
            continue
        u = [w / unit for w in blk]
        if spec.quant_mode == "binary_absmean":
            d_unit = math.fsum(abs(x) for x in u) / bsz
            scale = d_unit * unit
            blk_codes = [1.0 if x >= 0.0 else -1.0 for x in u]
            blk_mask = [abs(x / d_unit) <= spec.clip_bound for x in u]
            blk_rec_u = [q * d_unit for q in blk_codes]
        elif spec.quant_mode == "ternary_absmean":
            d_unit = math.fsum(abs(x) for x in u) / bsz
            scale = d_unit * unit
            blk_codes, blk_mask = [], []
            for x in u:
                ratio = x / d_unit
                blk_mask.append(abs(ratio) <= spec.clip_bound)
                q = float(round(-1.0 if ratio < -1.0 else (1.0 if ratio > 1.0 else ratio)))
                blk_codes.append(0.0 if q == 0.0 else q)
            blk_rec_u = [q * d_unit for q in blk_codes]
        elif spec.quant_mode == "palette_absmax":
            scale = unit
            blk_codes = [min(spec.palette, key=lambda p: (abs(x - p), p)) for x in u]
            blk_mask = [abs(x) <= spec.clip_bound for x in u]
            blk_rec_u = list(blk_codes)
        else:
            raise ValueError(f"unsupported quant_mode {spec.quant_mode!r}")
        blk_diff_u = [x - ru for x, ru in zip(u, blk_rec_u)]
        blk_mse_u = math.fsum(e * e for e in blk_diff_u) / bsz
        sig_rms_u = math.sqrt(math.fsum(x * x for x in u) / bsz)
        err_rms_u = math.sqrt(blk_mse_u)
        blk_mse, blk_ovf, blk_log10 = _compute_mse_metrics(blk_mse_u, unit)
        blk_zero = sum(1 for q in blk_codes if q == 0.0)
        blk_ste = sum(1 for m in blk_mask if m)
        ur = unit / global_unit
        global_sig_sq += math.fsum((x * ur) ** 2 for x in u)
        global_err_sq += math.fsum((e * ur) ** 2 for e in blk_diff_u)
        scales.append(scale)
        codes.extend(blk_codes)
        reconstructed.extend(ru * unit for ru in blk_rec_u)
        ste_mask.extend(blk_mask)
        ste_pass_total += blk_ste
        zero_count_total += blk_zero
        block_summaries.append({
            "index": b_idx, "scale": scale, "zero_fraction": blk_zero / bsz,
            "ste_pass_fraction": blk_ste / bsz, "mse": blk_mse, "mse_overflow": blk_ovf,
            "mse_log10": blk_log10, "normalized_mse": blk_mse_u,
            "rel_l2": (err_rms_u / sig_rms_u) if sig_rms_u > 0.0 else 0.0,
            "snr_db": None if err_rms_u == 0.0 else 20.0 * math.log10(sig_rms_u / err_rms_u),
            "all_zero": False,
        })

    if all_zero_global:
        global_mse_u, global_mse, global_ovf, global_log10, global_rel_l2, global_snr = 0.0, 0.0, False, None, 0.0, None
    else:
        global_mse_u = global_err_sq / num_weights
        g_sig, g_err = math.sqrt(global_sig_sq / num_weights), math.sqrt(global_mse_u)
        global_rel_l2 = g_err / g_sig if g_sig > 0.0 else 0.0
        global_snr = None if g_err == 0.0 else 20.0 * math.log10(g_sig / g_err)
        global_mse, global_ovf, global_log10 = _compute_mse_metrics(global_mse_u, global_unit)

    return {
        "schema": SCHEMA, "format": spec.name, "ggml_type": spec.ggml_type,
        "quant_mode": spec.quant_mode, "kernel_family": spec.kernel_family,
        "palette": list(spec.palette), "block_size": bsz, "native_block_size": spec.native_block_size,
        "block_bytes": spec.block_bytes, "sb8_bytes": spec.sb8_bytes, "sb8_aligned_16": spec.sb8_aligned_16,
        "bpw": spec.bpw, "num_blocks": num_blocks, "num_weights": num_weights,
        "scales": scales, "codes": codes, "reconstructed": reconstructed, "ste_mask": ste_mask,
        "ste_pass_fraction": ste_pass_total / num_weights, "zero_fraction": zero_count_total / num_weights,
        "mse": global_mse, "mse_overflow": global_ovf, "mse_log10": global_log10,
        "normalized_mse": global_mse_u, "rel_l2": global_rel_l2, "snr_db": global_snr,
        "all_zero": all_zero_global, "blocks": block_summaries,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, min_lr: float, max_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * ((step + 1) / warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_qat_recipe(
    fmt: str, *, model_params_b: float, vram_gib: float, calibration_tokens_m: float = 100.0,
    protect_embed_output: bool = True, base_gguf: str, out_gguf: str,
) -> dict[str, Any]:
    spec = _require_format(fmt)
    params_b = _require_finite_float(model_params_b, "model_params_b", min_value=MIN_MODEL_PARAMS_B, max_value=MAX_MODEL_PARAMS_B)
    vram = _require_finite_float(vram_gib, "vram_gib", min_value=0.0, max_value=MAX_VRAM_GIB, strict_min=True)
    cal_tokens_m = _require_finite_float(calibration_tokens_m, "calibration_tokens_m", min_value=0.0, max_value=MAX_CALIBRATION_TOKENS_M, strict_min=True)
    protect = _require_bool(protect_embed_output, "protect_embed_output")
    safe_base, safe_out = _validate_path(base_gguf, "base_gguf"), _validate_path(out_gguf, "out_gguf")
    if _paths_refer_to_same_file(safe_base, safe_out):
        raise ValueError("out_gguf must not overwrite base_gguf")

    total_params = params_b * 1e9
    fp16_gib = (total_params * 2.0) / GIB_BYTES
    if protect:
        protected_tensors = [
            {"pattern": "token_embd", "dtype": "q6_k", "bpw": Q6_K_BPW, "param_share": PROTECTED_TOKEN_EMBD_SHARE},
            {"pattern": "output", "dtype": "q6_k", "bpw": Q6_K_BPW, "param_share": PROTECTED_OUTPUT_SHARE},
            {"pattern": "*norm", "dtype": "f16", "bpw": F16_BPW, "param_share": PROTECTED_NORM_SHARE},
        ]
        body_share = 1.0 - (PROTECTED_TOKEN_EMBD_SHARE + PROTECTED_OUTPUT_SHARE + PROTECTED_NORM_SHARE)
        expected_bpw = body_share * spec.bpw + PROTECTED_TOKEN_EMBD_SHARE * Q6_K_BPW + PROTECTED_OUTPUT_SHARE * Q6_K_BPW + PROTECTED_NORM_SHARE * F16_BPW
    else:
        protected_tensors, body_share, expected_bpw = [], 1.0, spec.bpw

    gguf_size_gib = (total_params * (expected_bpw / 8.0)) / GIB_BYTES
    body_only_gib = (total_params * (spec.bpw / 8.0)) / GIB_BYTES
    if gguf_size_gib <= 0.0:
        raise ValueError("gguf_size_gib must be > 0.0 (model_params_b underflowed)")
    activations_gib = max(1.0, 0.25 * fp16_gib)
    est_vram = fp16_gib * 3.0 + activations_gib
    feasible = est_vram <= vram

    total_steps = max(100, int(math.ceil((cal_tokens_m * 1e6) / EFFECTIVE_BATCH_TOKENS)))
    warmup_steps = max(1, int(round(total_steps * spec.ste_warmup_ratio)))
    if warmup_steps >= total_steps:
        warmup_steps = max(1, total_steps // 10)
    anneal_steps = min(total_steps - warmup_steps, max(1, int(round(total_steps * spec.anneal_ratio))))
    mid_step = warmup_steps + anneal_steps
    mid_lr = _cosine_lr(mid_step, total_steps, warmup_steps, spec.min_lr, spec.max_lr)
    stages = [
        {"name": "ste_warmup", "start_step": 0, "end_step": warmup_steps, "bit_width_start": 16.0, "bit_width_end": 8.0, "lr_start": _cosine_lr(0, total_steps, warmup_steps, spec.min_lr, spec.max_lr), "lr_end": spec.max_lr},
        {"name": "bitwidth_anneal", "start_step": warmup_steps, "end_step": mid_step, "bit_width_start": 8.0, "bit_width_end": spec.bit_width, "lr_start": spec.max_lr, "lr_end": mid_lr},
        {"name": "palette_refine", "start_step": mid_step, "end_step": total_steps, "bit_width_start": spec.bit_width, "bit_width_end": spec.bit_width, "lr_start": mid_lr, "lr_end": spec.min_lr},
    ]

    if feasible:
        protect_argv = ["--tensor-type", "token_embd=q6_k", "--tensor-type", "output=q6_k", "--tensor-type", "norm=f16"] if protect else []
        conversion_steps = [{"name": "quantize_gguf", "argv": ["llama-quantize", *protect_argv, safe_base, safe_out, spec.ggml_type]}]
        if spec.name == "q1_0":
            conversion_steps.append({"name": "verify_sb8_kernel", "argv": ["test-backend-ops", "test", "-b", "Vulkan0", "-o", "MUL_MAT"]})
        conversion_steps.append({"name": "eval_kld", "argv": ["llama-perplexity", "-m", safe_out, "--kl-divergence"]})
        status, error_code = STATUS_READY, None
    else:
        conversion_steps, status, error_code = [], STATUS_INFEASIBLE_QAT_VRAM, STATUS_INFEASIBLE_QAT_VRAM

    return {
        "schema": SCHEMA, "status": status, "feasible": feasible, "error_code": error_code,
        "format": spec.name, "ggml_type": spec.ggml_type, "native_block_size": spec.native_block_size,
        "block_bytes": spec.block_bytes, "format_bpw": spec.bpw, "sb8_blocks": spec.sb8_blocks,
        "sb8_bytes": spec.sb8_bytes, "sb8_aligned_16": spec.sb8_aligned_16, "kernel_family": spec.kernel_family,
        "model_params_b": params_b, "calibration_tokens_m": cal_tokens_m, "protect_embed_output": protect,
        "protected_tensors": protected_tensors, "body_param_share": body_share, "expected_bpw": expected_bpw,
        "fp16_size_gib": fp16_gib, "body_only_size_gib": body_only_gib, "gguf_size_gib": gguf_size_gib,
        "compression_ratio": fp16_gib / gguf_size_gib, "vram_gib": vram, "estimated_qat_vram_gib": est_vram,
        "vram_shortfall_gib": 0.0 if feasible else (est_vram - vram),
        "vram_breakdown_gib": {"weights_fp16": fp16_gib, "grads_fp16": fp16_gib, "optimizer_8bit_adamw": fp16_gib, "activations_checkpointed": activations_gib},
        "training_schedule": {
            "lr_schedule": "cosine_with_ste_warmup", "progressive_bitwidth_annealing": True,
            "effective_batch_tokens": EFFECTIVE_BATCH_TOKENS, "total_steps": total_steps,
            "warmup_steps": warmup_steps, "anneal_steps": anneal_steps, "refine_steps": total_steps - mid_step,
            "min_lr": spec.min_lr, "max_lr": spec.max_lr, "stages": stages,
        },
        "paths": {"base_gguf": safe_base, "out_gguf": safe_out}, "conversion_steps": conversion_steps,
    }


def evaluate_qat_vs_ptq(
    *, ptq_kld: float, qat_kld: float, ptq_ppl_delta_pct: float, qat_ppl_delta_pct: float,
    max_kld: float = 0.08, max_ppl_delta_pct: float = 5.0,
) -> dict[str, Any]:
    ptq_k = _require_finite_float(ptq_kld, "ptq_kld", min_value=0.0, max_value=MAX_KLD)
    qat_k = _require_finite_float(qat_kld, "qat_kld", min_value=0.0, max_value=MAX_KLD)
    ptq_p = _require_finite_float(ptq_ppl_delta_pct, "ptq_ppl_delta_pct", min_value=MIN_PPL_DELTA_PCT, max_value=MAX_PPL_DELTA_PCT)
    qat_p = _require_finite_float(qat_ppl_delta_pct, "qat_ppl_delta_pct", min_value=MIN_PPL_DELTA_PCT, max_value=MAX_PPL_DELTA_PCT)
    floor_k = _require_finite_float(max_kld, "max_kld", min_value=0.0, max_value=MAX_KLD)
    floor_p = _require_finite_float(max_ppl_delta_pct, "max_ppl_delta_pct", min_value=MIN_PPL_DELTA_PCT, max_value=MAX_PPL_DELTA_PCT)
    beats_ptq, meets_kld, meets_ppl = qat_k < ptq_k, qat_k <= floor_k, qat_p <= floor_p
    reasons = [
        *([f"qat_kld ({qat_k}) did not strictly improve over ptq_kld ({ptq_k})"] if not beats_ptq else []),
        *([f"qat_kld ({qat_k}) exceeds max_kld ({floor_k})"] if not meets_kld else []),
        *([f"qat_ppl_delta_pct ({qat_p}) exceeds max_ppl_delta_pct ({floor_p})"] if not meets_ppl else []),
    ]
    verdict = VERDICT_FAIL_NO_IMPROVEMENT if not beats_ptq else (VERDICT_PASS_PROMOTE if (meets_kld and meets_ppl) else VERDICT_FAIL_QUALITY_FLOOR)
    kld_gain = ptq_k - qat_k
    return {
        "schema": SCHEMA, "verdict": verdict, "promote": verdict == VERDICT_PASS_PROMOTE,
        "beats_ptq": beats_ptq, "meets_kld_floor": meets_kld, "meets_ppl_floor": meets_ppl,
        "meets_quality_floor": meets_kld and meets_ppl,
        "metrics": {
            "ptq_kld": ptq_k, "qat_kld": qat_k, "ptq_ppl_delta_pct": ptq_p, "qat_ppl_delta_pct": qat_p,
            "max_kld": floor_k, "max_ppl_delta_pct": floor_p, "kld_improvement": kld_gain,
            "kld_improvement_pct": (kld_gain / ptq_k * 100.0) if ptq_k > 0.0 else None,
            "ppl_delta_improvement_pct": ptq_p - qat_p,
        },
        "reasons": reasons,
    }


def _parse_arg(raw: str, name: str, parser_fn: Any) -> Any:
    _pb.require_str(raw, name)
    return parser_fn(raw.strip())


def _load_weights_from_file(path_str: str) -> list[Any]:
    p = Path(_validate_path(path_str, "weights_file"))
    if not p.is_file():
        raise ValueError("weights_file does not exist or is not a regular file")
    if p.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError(f"weights_file exceeds max size {MAX_INPUT_BYTES} bytes")
    data = p.read_bytes()
    if data.startswith(UTF8_BOM_BYTES):
        raise ValueError("weights_file must not contain UTF-8 BOM")
    parsed = strict_json_loads(data.decode("utf-8", errors="strict"))
    if not isinstance(parsed, list):
        raise ValueError("weights_file JSON must be an array of numbers")
    return parsed


class _CLIParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _build_parser() -> _CLIParser:
    parser = _CLIParser(prog="qat_lowbit", description="QT-12 1-2 bit QAT simulator, recipe planner, and promotion gate")
    sub = parser.add_subparsers(dest="command", required=True)
    p_sim = sub.add_parser("sim", help="Simulate block-wise 1-2 bit quantization")
    p_sim.add_argument("--format", dest="fmt", required=True)
    src = p_sim.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights-json")
    src.add_argument("--weights-file")
    p_sim.add_argument("--block-size", default="128")
    p_sim.add_argument("--json", action="store_true")
    p_rec = sub.add_parser("recipe", help="Build a fail-closed QAT & GGUF export recipe")
    for flag in ("--format", "--model-params-b", "--vram-gib", "--base-gguf", "--out-gguf"):
        p_rec.add_argument(flag, dest="fmt" if flag == "--format" else None, required=True)
    p_rec.add_argument("--calibration-tokens-m", default="100.0")
    p_rec.add_argument("--no-protect-embed-output", action="store_true")
    p_rec.add_argument("--json", action="store_true")
    p_eval = sub.add_parser("eval", help="Evaluate QAT vs PTQ promotion gate")
    for flag in ("--ptq-kld", "--qat-kld", "--ptq-ppl-delta-pct", "--qat-ppl-delta-pct"):
        p_eval.add_argument(flag, required=True)
    p_eval.add_argument("--max-kld", default="0.08")
    p_eval.add_argument("--max-ppl-delta-pct", default="5.0")
    p_eval.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None, *, out_stream: Any = None, err_stream: Any = None) -> int:
    out_fp = sys.stdout if out_stream is None else out_stream
    err_fp = sys.stderr if err_stream is None else err_stream
    try:
        args = _build_parser().parse_args(list(argv) if argv is not None else None)
        if args.command == "sim":
            weights = strict_json_loads(args.weights_json) if args.weights_json is not None else _load_weights_from_file(args.weights_file)
            res = simulate_lowbit_quant_block(weights, args.fmt, block_size=_parse_arg(args.block_size, "block_size", _parse_strict_int))
            snr_t = "exact" if res["snr_db"] is None else f"{res['snr_db']:.3f} dB"
            line = f"format={res['format']} blocks={res['num_blocks']} bpw={res['bpw']:.4f} rel_l2={res['rel_l2']:.6f} snr={snr_t} zero_frac={res['zero_fraction']:.4f} ste_pass={res['ste_pass_fraction']:.4f}"
        elif args.command == "recipe":
            res = build_qat_recipe(
                args.fmt,
                model_params_b=_parse_arg(args.model_params_b, "model_params_b", _parse_strict_float),
                vram_gib=_parse_arg(args.vram_gib, "vram_gib", _parse_strict_float),
                calibration_tokens_m=_parse_arg(args.calibration_tokens_m, "calibration_tokens_m", _parse_strict_float),
                protect_embed_output=not args.no_protect_embed_output,
                base_gguf=args.base_gguf, out_gguf=args.out_gguf,
            )
            line = f"status={res['status']} format={res['format']} bpw={res['expected_bpw']:.4f} gguf_gib={res['gguf_size_gib']:.3f} compression={res['compression_ratio']:.2f}x est_vram_gib={res['estimated_qat_vram_gib']:.2f} steps={res['training_schedule']['total_steps']}"
        elif args.command == "eval":
            res = evaluate_qat_vs_ptq(
                ptq_kld=_parse_arg(args.ptq_kld, "ptq_kld", _parse_strict_float),
                qat_kld=_parse_arg(args.qat_kld, "qat_kld", _parse_strict_float),
                ptq_ppl_delta_pct=_parse_arg(args.ptq_ppl_delta_pct, "ptq_ppl_delta_pct", _parse_strict_float),
                qat_ppl_delta_pct=_parse_arg(args.qat_ppl_delta_pct, "qat_ppl_delta_pct", _parse_strict_float),
                max_kld=_parse_arg(args.max_kld, "max_kld", _parse_strict_float),
                max_ppl_delta_pct=_parse_arg(args.max_ppl_delta_pct, "max_ppl_delta_pct", _parse_strict_float),
            )
            line = f"verdict={res['verdict']} promote={res['promote']} kld_gain={res['metrics']['kld_improvement']:.6f} ppl_gain={res['metrics']['ppl_delta_improvement_pct']:.4f}%"
        else:
            raise ValueError(f"unknown command: {args.command!r}")
        print(strict_json_dumps(res) if args.json else line, file=out_fp)
        return 0
    except (ValueError, OSError, UnicodeDecodeError, RecursionError, OverflowError, ZeroDivisionError) as exc:
        print(f"ERROR: {_single_line(exc)}", file=err_fp)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
