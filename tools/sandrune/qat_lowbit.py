#!/usr/bin/env python3
"""
QT-12: Quantization-Aware Training (QAT) helper for 1-2 bit GGUF formats.

Supports the four SandRunes ultra-low-bit formats grounded in ggml-common.h:
  - q1_0   (1-bit signed {-1, +1}, block=128, 18 B/block = 1.125 bpw,
            SB8 superblock = 144 B, 16-byte aligned, Zero-pcw Popcount)
  - tq1_0  (1.58-bit ternary {-1, 0, +1}, block=256, 54 B/block = 1.6875 bpw)
  - tq2_0  (2-bit ternary-packed {-1, 0, +1}, block=256, 66 B/block = 2.0625 bpw)
  - iq2_xs (2-bit non-uniform palette {-1.0, -0.33, +0.33, +1.0},
            block=256, 74 B/block = 2.3125 bpw)

Provides:
  1. simulate_lowbit_quant_block(): block-wise absmean/absmax scale computation,
     palette-aware rounding, STE gradient mask, and ratio-first error metrics.
  2. build_qat_recipe(): size/bpw projection, fail-closed VRAM budget check,
     cosine LR schedule with STE warmup and progressive bit-width annealing,
     and plain-argv conversion steps with strict path safety.
  3. evaluate_qat_vs_ptq(): fail-closed promotion gate requiring strict KLD
     improvement over PTQ and compliance with quality floors.

Pure Python 3 stdlib only, strictly ASCII, zero subprocess execution,
zero bare assert statements. All malformed inputs fail closed with ValueError.

CLI usage:
  python3 -m tools.sandrune.qat_lowbit sim --format q1_0 --weights-json '[...]' [--json]
  python3 -m tools.sandrune.qat_lowbit recipe --format tq1_0 --model-params-b 7 \\
      --vram-gib 64 --base-gguf base.gguf --out-gguf out.gguf [--json]
  python3 -m tools.sandrune.qat_lowbit eval --ptq-kld 0.10 --qat-kld 0.05 \\
      --ptq-ppl-delta-pct 8.0 --qat-ppl-delta-pct 3.2 [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any, NoReturn, Sequence

SCHEMA = "sandrune.qat_lowbit_qt12.v1"

GIB_BYTES = 1024 * 1024 * 1024
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_SIM_WEIGHTS = 1_000_000
MAX_INT_STR_DIGITS = 4300
MAX_JSON_DEPTH = 64

# Grounded in ggml/src/ggml-common.h and SandRunes SB8 invariant.
Q1_0_SB8_BLOCKS = 8
Q1_0_SB8_BYTES = 144  # 8 * 16 B qs + 8 * 2 B fp16 d = 144 B (144 mod 16 == 0)

# Protected tensor shares for default embed/output/norm preservation.
PROTECTED_TOKEN_EMBD_SHARE = 0.04
PROTECTED_OUTPUT_SHARE = 0.04
PROTECTED_NORM_SHARE = 0.002
Q6_K_BPW = 210.0 * 8.0 / 256.0  # 6.5625 bpw (ggml block_q6_K)
F16_BPW = 16.0

# Domain bounds to reject unbounded or subnormal floats cleanly.
MIN_MODEL_PARAMS_B = 1e-6  # 1,000 parameters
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
    "q1_0": FormatSpec(
        name="q1_0",
        ggml_type="Q1_0",
        native_block_size=128,
        block_bytes=18,  # sizeof(ggml_half) + 128 / 8
        bpw=18.0 * 8.0 / 128.0,  # 1.125 bpw
        sb8_blocks=Q1_0_SB8_BLOCKS,
        sb8_bytes=Q1_0_SB8_BYTES,
        sb8_aligned_16=(Q1_0_SB8_BYTES % 16 == 0),
        kernel_family="zero_pcw_popcount",
        quant_mode="binary_absmean",
        palette=(-1.0, 1.0),
        clip_bound=1.0,
        bit_width=1.0,
        min_lr=1.5e-5,
        max_lr=2.0e-4,
        ste_warmup_ratio=0.10,
        anneal_ratio=0.25,
    ),
    "tq1_0": FormatSpec(
        name="tq1_0",
        ggml_type="TQ1_0",
        native_block_size=256,
        block_bytes=54,  # sizeof(ggml_half) + 256/64 + (256 - 16)/5
        bpw=54.0 * 8.0 / 256.0,  # 1.6875 bpw
        sb8_blocks=None,
        sb8_bytes=None,
        sb8_aligned_16=False,
        kernel_family="bitnet_tq1_0_matvec",
        quant_mode="ternary_absmean",
        palette=(-1.0, 0.0, 1.0),
        clip_bound=1.0,
        bit_width=math.log2(3.0),
        min_lr=1.0e-5,
        max_lr=1.5e-4,
        ste_warmup_ratio=0.10,
        anneal_ratio=0.20,
    ),
    "tq2_0": FormatSpec(
        name="tq2_0",
        ggml_type="TQ2_0",
        native_block_size=256,
        block_bytes=66,  # sizeof(ggml_half) + 256/4
        bpw=66.0 * 8.0 / 256.0,  # 2.0625 bpw
        sb8_blocks=None,
        sb8_bytes=None,
        sb8_aligned_16=False,
        kernel_family="bitnet_tq2_0_matvec",
        quant_mode="ternary_absmean",
        palette=(-1.0, 0.0, 1.0),
        clip_bound=1.0,
        bit_width=2.0,
        min_lr=1.0e-5,
        max_lr=1.5e-4,
        ste_warmup_ratio=0.08,
        anneal_ratio=0.20,
    ),
    "iq2_xs": FormatSpec(
        name="iq2_xs",
        ggml_type="IQ2_XS",
        native_block_size=256,
        block_bytes=74,  # sizeof(ggml_half) + (256/8)*2 + 256/32
        bpw=74.0 * 8.0 / 256.0,  # 2.3125 bpw
        sb8_blocks=None,
        sb8_bytes=None,
        sb8_aligned_16=False,
        kernel_family="iq2_xs_palette_codebook",
        quant_mode="palette_absmax",
        palette=(-1.0, -0.33, 0.33, 1.0),
        clip_bound=1.0,
        bit_width=2.0,
        min_lr=8.0e-6,
        max_lr=1.2e-4,
        ste_warmup_ratio=0.08,
        anneal_ratio=0.15,
    ),
}

SUPPORTED_FORMATS: tuple[str, ...] = tuple(FORMAT_SPECS.keys())


def _single_line(text: object) -> str:
    """Sanitize a message to a single printable ASCII line."""
    raw = str(text)
    cleaned = []
    for ch in raw:
        code = ord(ch)
        if code == 0x0A or code == 0x0D or code == 0x09:
            cleaned.append(" ")
        elif 0x20 <= code <= 0x7E:
            cleaned.append(ch)
        else:
            cleaned.append("?")
    return " ".join("".join(cleaned).split())


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {type(value).__name__})")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__})")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 float64") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {result!r})")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value} (got {result!r})")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value} (got {result!r})")
    if max_value is not None:
        if strict_max and result >= max_value:
            raise ValueError(f"{name} must be < {max_value} (got {result!r})")
        if not strict_max and result > max_value:
            raise ValueError(f"{name} must be <= {max_value} (got {result!r})")
    return result


def _require_format(fmt: object) -> FormatSpec:
    if not isinstance(fmt, str):
        raise ValueError(f"format must be a string (got {type(fmt).__name__})")
    if _has_control_chars(fmt):
        raise ValueError("format must not contain control characters")
    if fmt not in FORMAT_SPECS:
        raise ValueError(
            f"unsupported format {fmt!r}; expected one of {', '.join(SUPPORTED_FORMATS)}"
        )
    return FORMAT_SPECS[fmt]


def _check_no_control_and_depth(obj: Any, ctx: str = "json") -> None:
    stack: list[tuple[Any, str, int]] = [(obj, ctx, 0)]
    while stack:
        cur, cur_ctx, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"JSON nesting depth exceeded limit ({MAX_JSON_DEPTH})")
        if isinstance(cur, str):
            if _has_control_chars(cur):
                raise ValueError(f"{cur_ctx} contains disallowed control characters")
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                stack.append((item, f"{cur_ctx}[{idx}]", depth + 1))
        elif isinstance(cur, dict):
            for key, val in cur.items():
                if not isinstance(key, str) or _has_control_chars(key):
                    raise ValueError(f"{cur_ctx} key contains disallowed control characters")
                stack.append((val, f"{cur_ctx}.{key}", depth + 1))


def _no_duplicate_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _parse_strict_float(token: str) -> float:
    try:
        val = float(token)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid or overflowing float literal {token!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite float literal {token!r}")
    return val


def _parse_strict_int(token: str) -> int:
    digits = token.lstrip("+-")
    if len(digits) > MAX_INT_STR_DIGITS:
        raise ValueError("integer literal exceeds maximum digit length")
    try:
        return int(token, 10)
    except ValueError as exc:
        raise ValueError(f"invalid integer literal {token!r}") from exc


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"disallowed JSON constant: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting BOM, dup keys, non-finite floats, and recursion."""
    if not isinstance(raw, str):
        raise ValueError(f"JSON input must be str (got {type(raw).__name__})")
    if raw.startswith(UTF8_BOM_STR):
        raise ValueError("JSON input must not start with UTF-8 BOM")
    if "\x00" in raw:
        raise ValueError("JSON input must not contain NUL bytes")
    for ch in raw:
        code = ord(ch)
        if code == 0x7F or (code < 0x20 and ch not in ("\t", "\n", "\r")):
            raise ValueError("JSON input contains disallowed control characters")
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_pairs_hook,
            parse_float=_parse_strict_float,
            parse_int=_parse_strict_int,
            parse_constant=_reject_json_constant,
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
    """Serialize strictly ASCII JSON with allow_nan=False."""
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
            indent=indent,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"failed to serialize strict JSON: {exc}") from exc


def _validate_path(path_value: object, name: str) -> str:
    if not isinstance(path_value, str):
        raise ValueError(f"{name} must be a string (got {type(path_value).__name__})")
    if not path_value or not path_value.strip():
        raise ValueError(f"{name} must be a non-empty path")
    if _has_control_chars(path_value):
        raise ValueError(f"{name} must not contain control characters")
    if path_value.startswith("-"):
        raise ValueError(f"{name} must not start with '-' (option injection guard)")
    if "\\" in path_value:
        parts = path_value.replace("\\", "/").split("/")
    else:
        parts = list(PurePosixPath(path_value).parts)
    if ".." in parts:
        raise ValueError(f"{name} must not contain path traversal '..'")

    # Reject symlinks on the target path itself (including dangling links) and
    # on any existing ancestor directory component.
    if os.path.islink(path_value):
        raise ValueError(f"{name} must not be a symlink")
    candidate = Path(path_value)
    probe = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
    current = Path(probe.anchor) if probe.anchor else Path(".")
    for part in probe.parts[1:] if probe.anchor else probe.parts:
        current = current / part
        if os.path.islink(current):
            raise ValueError(f"{name} must not traverse symlink component")
    return path_value


def _paths_refer_to_same_file(path_a: str, path_b: str) -> bool:
    if os.path.normpath(path_a) == os.path.normpath(path_b):
        return True
    if os.path.realpath(path_a) == os.path.realpath(path_b):
        return True
    if os.path.exists(path_a) and os.path.exists(path_b):
        try:
            if os.path.samefile(path_a, path_b):
                return True
        except OSError:
            pass
    return False


def _validate_weights(weights: object, block_size: int) -> list[float]:
    if not isinstance(weights, list):
        raise ValueError(f"weights must be a list of numbers (got {type(weights).__name__})")
    if len(weights) == 0:
        raise ValueError("weights must be non-empty")
    if len(weights) > MAX_SIM_WEIGHTS:
        raise ValueError(f"weights length {len(weights)} exceeds limit {MAX_SIM_WEIGHTS}")
    if len(weights) % block_size != 0:
        raise ValueError(
            f"weights length ({len(weights)}) must be a multiple of block_size ({block_size})"
        )
    validated: list[float] = []
    for idx, val in enumerate(weights):
        validated.append(_require_finite_float(val, f"weights[{idx}]"))
    return validated


def _nearest_palette_value(x: float, palette: tuple[float, ...]) -> float:
    return min(palette, key=lambda p: (abs(x - p), p))


def _compute_mse_metrics(
    mse_u: float,
    unit: float,
) -> tuple[float | None, bool, float | None]:
    """Convert normalized MSE (in unit=max|w| space) back to raw scale safely."""
    if mse_u == 0.0 or unit == 0.0:
        return 0.0, False, None
    mse_log10 = math.log10(mse_u) + 2.0 * math.log10(unit)
    # Multiply step-by-step so huge finite values never raise OverflowError.
    step1 = mse_u * unit
    if not math.isfinite(step1):
        return None, True, mse_log10
    raw = step1 * unit
    if not math.isfinite(raw):
        return None, True, mse_log10
    return raw, False, mse_log10


def _rms(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    n = len(values)
    # Values are already normalized to [-1, 1] or [-2, 2], so sum of squares is safe.
    sq_sum = 0.0
    for v in values:
        sq_sum += v * v
    return math.sqrt(sq_sum / n)


def simulate_lowbit_quant_block(
    weights: list[float],
    fmt: str,
    *,
    block_size: int = 128,
) -> dict[str, Any]:
    """Simulate block-wise quantization and STE mask for a 1-2 bit format.

    Uses ratio-first normalization by max(|w|) inside each block and globally so
    subnormals (e.g. 5e-324), all-zero blocks, and huge finite floats (e.g. 1e200)
    are handled without division-by-zero or OverflowError.
    """
    spec = _require_format(fmt)
    bsz = _require_int(block_size, "block_size", min_value=1, max_value=MAX_SIM_WEIGHTS)
    vals = _validate_weights(weights, bsz)

    num_weights = len(vals)
    num_blocks = num_weights // bsz
    global_unit = max(abs(w) for w in vals)
    all_zero_global = global_unit == 0.0

    scales: list[float] = []
    codes: list[float] = []
    reconstructed: list[float] = []
    ste_mask: list[bool] = []
    block_summaries: list[dict[str, Any]] = []

    global_sig_sq = 0.0
    global_err_sq = 0.0
    ste_pass_total = 0
    zero_count_total = 0

    for b_idx in range(num_blocks):
        start = b_idx * bsz
        blk = vals[start : start + bsz]
        unit = max(abs(w) for w in blk)

        if unit == 0.0:
            blk_codes = [0.0] * bsz
            blk_rec = [0.0] * bsz
            blk_mask = [True] * bsz
            scales.append(0.0)
            codes.extend(blk_codes)
            reconstructed.extend(blk_rec)
            ste_mask.extend(blk_mask)
            ste_pass_total += bsz
            zero_count_total += bsz
            block_summaries.append(
                {
                    "index": b_idx,
                    "scale": 0.0,
                    "zero_fraction": 1.0,
                    "ste_pass_fraction": 1.0,
                    "mse": 0.0,
                    "mse_overflow": False,
                    "mse_log10": None,
                    "normalized_mse": 0.0,
                    "rel_l2": 0.0,
                    "snr_db": None,
                    "all_zero": True,
                }
            )
            continue

        # Ratio-first normalization keeps u in [-1.0, 1.0] for any finite float.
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
            blk_codes = []
            blk_mask = []
            for x in u:
                ratio = x / d_unit
                blk_mask.append(abs(ratio) <= spec.clip_bound)
                clipped = -1.0 if ratio < -1.0 else (1.0 if ratio > 1.0 else ratio)
                q = float(round(clipped))
                if q == 0.0:
                    q = 0.0  # avoid -0.0
                blk_codes.append(q)
            blk_rec_u = [q * d_unit for q in blk_codes]
        elif spec.quant_mode == "palette_absmax":
            scale = unit
            blk_codes = [_nearest_palette_value(x, spec.palette) for x in u]
            blk_mask = [abs(x) <= spec.clip_bound for x in u]
            blk_rec_u = list(blk_codes)
        else:
            raise ValueError(f"unsupported quant_mode {spec.quant_mode!r}")

        blk_rec = [ru * unit for ru in blk_rec_u]
        blk_diff_u = [x - ru for x, ru in zip(u, blk_rec_u)]
        blk_mse_u = math.fsum(e * e for e in blk_diff_u) / bsz
        blk_sig_rms_u = _rms(u)
        blk_err_rms_u = math.sqrt(blk_mse_u)
        blk_rel_l2 = (blk_err_rms_u / blk_sig_rms_u) if blk_sig_rms_u > 0.0 else 0.0
        blk_snr_db = (
            None
            if blk_err_rms_u == 0.0
            else 20.0 * math.log10(blk_sig_rms_u / blk_err_rms_u)
        )
        blk_mse, blk_mse_overflow, blk_mse_log10 = _compute_mse_metrics(blk_mse_u, unit)

        blk_zero_count = sum(1 for q in blk_codes if q == 0.0)
        blk_ste_pass = sum(1 for m in blk_mask if m)

        # Accumulate global metrics in global_unit space to prevent overflow.
        unit_ratio = unit / global_unit
        for x, e in zip(u, blk_diff_u):
            gx = x * unit_ratio
            ge = e * unit_ratio
            global_sig_sq += gx * gx
            global_err_sq += ge * ge

        scales.append(scale)
        codes.extend(blk_codes)
        reconstructed.extend(blk_rec)
        ste_mask.extend(blk_mask)
        ste_pass_total += blk_ste_pass
        zero_count_total += blk_zero_count

        block_summaries.append(
            {
                "index": b_idx,
                "scale": scale,
                "zero_fraction": blk_zero_count / bsz,
                "ste_pass_fraction": blk_ste_pass / bsz,
                "mse": blk_mse,
                "mse_overflow": blk_mse_overflow,
                "mse_log10": blk_mse_log10,
                "normalized_mse": blk_mse_u,
                "rel_l2": blk_rel_l2,
                "snr_db": blk_snr_db,
                "all_zero": False,
            }
        )

    if all_zero_global:
        global_mse_u = 0.0
        global_mse: float | None = 0.0
        global_mse_overflow = False
        global_mse_log10: float | None = None
        global_rel_l2 = 0.0
        global_snr_db: float | None = None
    else:
        global_mse_u = global_err_sq / num_weights
        global_sig_rms_u = math.sqrt(global_sig_sq / num_weights)
        global_err_rms_u = math.sqrt(global_mse_u)
        global_rel_l2 = (
            global_err_rms_u / global_sig_rms_u if global_sig_rms_u > 0.0 else 0.0
        )
        global_snr_db = (
            None
            if global_err_rms_u == 0.0
            else 20.0 * math.log10(global_sig_rms_u / global_err_rms_u)
        )
        global_mse, global_mse_overflow, global_mse_log10 = _compute_mse_metrics(
            global_mse_u, global_unit
        )

    return {
        "schema": SCHEMA,
        "format": spec.name,
        "ggml_type": spec.ggml_type,
        "quant_mode": spec.quant_mode,
        "kernel_family": spec.kernel_family,
        "palette": list(spec.palette),
        "block_size": bsz,
        "native_block_size": spec.native_block_size,
        "block_bytes": spec.block_bytes,
        "sb8_bytes": spec.sb8_bytes,
        "sb8_aligned_16": spec.sb8_aligned_16,
        "bpw": spec.bpw,
        "num_blocks": num_blocks,
        "num_weights": num_weights,
        "scales": scales,
        "codes": codes,
        "reconstructed": reconstructed,
        "ste_mask": ste_mask,
        "ste_pass_fraction": ste_pass_total / num_weights,
        "zero_fraction": zero_count_total / num_weights,
        "mse": global_mse,
        "mse_overflow": global_mse_overflow,
        "mse_log10": global_mse_log10,
        "normalized_mse": global_mse_u,
        "rel_l2": global_rel_l2,
        "snr_db": global_snr_db,
        "all_zero": all_zero_global,
        "blocks": block_summaries,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, min_lr: float, max_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * ((step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_qat_recipe(
    fmt: str,
    *,
    model_params_b: float,
    vram_gib: float,
    calibration_tokens_m: float = 100.0,
    protect_embed_output: bool = True,
    base_gguf: str,
    out_gguf: str,
) -> dict[str, Any]:
    """Build a fail-closed QAT training schedule and GGUF export recipe."""
    spec = _require_format(fmt)
    params_b = _require_finite_float(
        model_params_b,
        "model_params_b",
        min_value=MIN_MODEL_PARAMS_B,
        max_value=MAX_MODEL_PARAMS_B,
    )
    vram = _require_finite_float(
        vram_gib,
        "vram_gib",
        min_value=0.0,
        max_value=MAX_VRAM_GIB,
        strict_min=True,
    )
    cal_tokens_m = _require_finite_float(
        calibration_tokens_m,
        "calibration_tokens_m",
        min_value=0.0,
        max_value=MAX_CALIBRATION_TOKENS_M,
        strict_min=True,
    )
    protect = _require_bool(protect_embed_output, "protect_embed_output")

    safe_base = _validate_path(base_gguf, "base_gguf")
    safe_out = _validate_path(out_gguf, "out_gguf")
    if _paths_refer_to_same_file(safe_base, safe_out):
        raise ValueError("out_gguf must not overwrite base_gguf")

    total_params = params_b * 1e9
    fp16_gib = (total_params * 2.0) / GIB_BYTES

    if protect:
        protected_tensors = [
            {
                "pattern": "token_embd",
                "dtype": "q6_k",
                "bpw": Q6_K_BPW,
                "param_share": PROTECTED_TOKEN_EMBD_SHARE,
            },
            {
                "pattern": "output",
                "dtype": "q6_k",
                "bpw": Q6_K_BPW,
                "param_share": PROTECTED_OUTPUT_SHARE,
            },
            {
                "pattern": "*norm",
                "dtype": "f16",
                "bpw": F16_BPW,
                "param_share": PROTECTED_NORM_SHARE,
            },
        ]
        protected_share = (
            PROTECTED_TOKEN_EMBD_SHARE + PROTECTED_OUTPUT_SHARE + PROTECTED_NORM_SHARE
        )
        body_share = 1.0 - protected_share
        expected_bpw = (
            body_share * spec.bpw
            + PROTECTED_TOKEN_EMBD_SHARE * Q6_K_BPW
            + PROTECTED_OUTPUT_SHARE * Q6_K_BPW
            + PROTECTED_NORM_SHARE * F16_BPW
        )
    else:
        protected_tensors = []
        body_share = 1.0
        expected_bpw = spec.bpw

    gguf_size_gib = (total_params * (expected_bpw / 8.0)) / GIB_BYTES
    body_only_gib = (total_params * (spec.bpw / 8.0)) / GIB_BYTES
    if gguf_size_gib <= 0.0:
        raise ValueError("gguf_size_gib must be > 0.0 (model_params_b underflowed)")
    compression_ratio = fp16_gib / gguf_size_gib

    # Conservative full-weight QAT VRAM budget (FP16 weights + grads + 8-bit AdamW + activations).
    weights_gib = fp16_gib
    grads_gib = fp16_gib
    optimizer_gib = fp16_gib
    activations_gib = max(1.0, 0.25 * fp16_gib)
    estimated_vram_gib = weights_gib + grads_gib + optimizer_gib + activations_gib
    feasible = estimated_vram_gib <= vram
    shortfall_gib = 0.0 if feasible else (estimated_vram_gib - vram)

    # Training schedule: cosine LR with STE warmup + progressive bit-width annealing.
    total_steps = max(
        100,
        int(math.ceil((cal_tokens_m * 1e6) / EFFECTIVE_BATCH_TOKENS)),
    )
    warmup_steps = max(1, int(round(total_steps * spec.ste_warmup_ratio)))
    if warmup_steps >= total_steps:
        warmup_steps = max(1, total_steps // 10)
    remaining_steps = total_steps - warmup_steps
    anneal_steps = min(remaining_steps, max(1, int(round(total_steps * spec.anneal_ratio))))
    refine_steps = remaining_steps - anneal_steps

    schedule_stages = [
        {
            "name": "ste_warmup",
            "start_step": 0,
            "end_step": warmup_steps,
            "bit_width_start": 16.0,
            "bit_width_end": 8.0,
            "lr_start": _cosine_lr(0, total_steps, warmup_steps, spec.min_lr, spec.max_lr),
            "lr_end": spec.max_lr,
        },
        {
            "name": "bitwidth_anneal",
            "start_step": warmup_steps,
            "end_step": warmup_steps + anneal_steps,
            "bit_width_start": 8.0,
            "bit_width_end": spec.bit_width,
            "lr_start": spec.max_lr,
            "lr_end": _cosine_lr(
                warmup_steps + anneal_steps, total_steps, warmup_steps, spec.min_lr, spec.max_lr
            ),
        },
        {
            "name": "palette_refine",
            "start_step": warmup_steps + anneal_steps,
            "end_step": total_steps,
            "bit_width_start": spec.bit_width,
            "bit_width_end": spec.bit_width,
            "lr_start": _cosine_lr(
                warmup_steps + anneal_steps, total_steps, warmup_steps, spec.min_lr, spec.max_lr
            ),
            "lr_end": spec.min_lr,
        },
    ]

    protect_argv: list[str] = []
    if protect:
        protect_argv = [
            "--tensor-type", "token_embd=q6_k",
            "--tensor-type", "output=q6_k",
            "--tensor-type", "norm=f16",
        ]

    if feasible:
        conversion_steps: list[dict[str, Any]] = [
            {
                "name": "quantize_gguf",
                "argv": [
                    "llama-quantize",
                    *protect_argv,
                    safe_base,
                    safe_out,
                    spec.ggml_type,
                ],
            },
        ]
        if spec.name == "q1_0":
            conversion_steps.append(
                {
                    "name": "verify_sb8_kernel",
                    "argv": [
                        "test-backend-ops",
                        "test",
                        "-b",
                        "Vulkan0",
                        "-o",
                        "MUL_MAT",
                    ],
                }
            )
        conversion_steps.append(
            {
                "name": "eval_kld",
                "argv": [
                    "llama-perplexity",
                    "-m",
                    safe_out,
                    "--kl-divergence",
                ],
            }
        )
        status = STATUS_READY
        error_code: str | None = None
    else:
        conversion_steps = []
        status = STATUS_INFEASIBLE_QAT_VRAM
        error_code = STATUS_INFEASIBLE_QAT_VRAM

    return {
        "schema": SCHEMA,
        "status": status,
        "feasible": feasible,
        "error_code": error_code,
        "format": spec.name,
        "ggml_type": spec.ggml_type,
        "native_block_size": spec.native_block_size,
        "block_bytes": spec.block_bytes,
        "format_bpw": spec.bpw,
        "sb8_blocks": spec.sb8_blocks,
        "sb8_bytes": spec.sb8_bytes,
        "sb8_aligned_16": spec.sb8_aligned_16,
        "kernel_family": spec.kernel_family,
        "model_params_b": params_b,
        "calibration_tokens_m": cal_tokens_m,
        "protect_embed_output": protect,
        "protected_tensors": protected_tensors,
        "body_param_share": body_share,
        "expected_bpw": expected_bpw,
        "fp16_size_gib": fp16_gib,
        "body_only_size_gib": body_only_gib,
        "gguf_size_gib": gguf_size_gib,
        "compression_ratio": compression_ratio,
        "vram_gib": vram,
        "estimated_qat_vram_gib": estimated_vram_gib,
        "vram_shortfall_gib": shortfall_gib,
        "vram_breakdown_gib": {
            "weights_fp16": weights_gib,
            "grads_fp16": grads_gib,
            "optimizer_8bit_adamw": optimizer_gib,
            "activations_checkpointed": activations_gib,
        },
        "training_schedule": {
            "lr_schedule": "cosine_with_ste_warmup",
            "progressive_bitwidth_annealing": True,
            "effective_batch_tokens": EFFECTIVE_BATCH_TOKENS,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "anneal_steps": anneal_steps,
            "refine_steps": refine_steps,
            "min_lr": spec.min_lr,
            "max_lr": spec.max_lr,
            "stages": schedule_stages,
        },
        "paths": {
            "base_gguf": safe_base,
            "out_gguf": safe_out,
        },
        "conversion_steps": conversion_steps,
    }


def evaluate_qat_vs_ptq(
    *,
    ptq_kld: float,
    qat_kld: float,
    ptq_ppl_delta_pct: float,
    qat_ppl_delta_pct: float,
    max_kld: float = 0.08,
    max_ppl_delta_pct: float = 5.0,
) -> dict[str, Any]:
    """Fail-closed promotion gate verifying QAT strictly beats PTQ and meets floors."""
    ptq_k = _require_finite_float(ptq_kld, "ptq_kld", min_value=0.0, max_value=MAX_KLD)
    qat_k = _require_finite_float(qat_kld, "qat_kld", min_value=0.0, max_value=MAX_KLD)
    ptq_p = _require_finite_float(
        ptq_ppl_delta_pct,
        "ptq_ppl_delta_pct",
        min_value=MIN_PPL_DELTA_PCT,
        max_value=MAX_PPL_DELTA_PCT,
    )
    qat_p = _require_finite_float(
        qat_ppl_delta_pct,
        "qat_ppl_delta_pct",
        min_value=MIN_PPL_DELTA_PCT,
        max_value=MAX_PPL_DELTA_PCT,
    )
    floor_k = _require_finite_float(max_kld, "max_kld", min_value=0.0, max_value=MAX_KLD)
    floor_p = _require_finite_float(
        max_ppl_delta_pct,
        "max_ppl_delta_pct",
        min_value=MIN_PPL_DELTA_PCT,
        max_value=MAX_PPL_DELTA_PCT,
    )

    beats_ptq = qat_k < ptq_k
    meets_kld_floor = qat_k <= floor_k
    meets_ppl_floor = qat_p <= floor_p
    meets_quality_floor = meets_kld_floor and meets_ppl_floor

    reasons: list[str] = []
    if not beats_ptq:
        reasons.append(f"qat_kld ({qat_k}) did not strictly improve over ptq_kld ({ptq_k})")
    if not meets_kld_floor:
        reasons.append(f"qat_kld ({qat_k}) exceeds max_kld ({floor_k})")
    if not meets_ppl_floor:
        reasons.append(
            f"qat_ppl_delta_pct ({qat_p}) exceeds max_ppl_delta_pct ({floor_p})"
        )

    if not beats_ptq:
        verdict = VERDICT_FAIL_NO_IMPROVEMENT
        promote = False
    elif not meets_quality_floor:
        verdict = VERDICT_FAIL_QUALITY_FLOOR
        promote = False
    else:
        verdict = VERDICT_PASS_PROMOTE
        promote = True

    kld_improvement = ptq_k - qat_k
    kld_improvement_pct = (kld_improvement / ptq_k * 100.0) if ptq_k > 0.0 else None
    ppl_delta_improvement_pct = ptq_p - qat_p

    return {
        "schema": SCHEMA,
        "verdict": verdict,
        "promote": promote,
        "beats_ptq": beats_ptq,
        "meets_kld_floor": meets_kld_floor,
        "meets_ppl_floor": meets_ppl_floor,
        "meets_quality_floor": meets_quality_floor,
        "metrics": {
            "ptq_kld": ptq_k,
            "qat_kld": qat_k,
            "ptq_ppl_delta_pct": ptq_p,
            "qat_ppl_delta_pct": qat_p,
            "max_kld": floor_k,
            "max_ppl_delta_pct": floor_p,
            "kld_improvement": kld_improvement,
            "kld_improvement_pct": kld_improvement_pct,
            "ppl_delta_improvement_pct": ppl_delta_improvement_pct,
        },
        "reasons": reasons,
    }


def _parse_float_arg(raw: str, name: str) -> float:
    if not isinstance(raw, str) or not raw.strip() or _has_control_chars(raw):
        raise ValueError(f"{name} must be a finite numeric string")
    return _parse_strict_float(raw.strip())


def _parse_int_arg(raw: str, name: str) -> int:
    if not isinstance(raw, str) or not raw.strip() or _has_control_chars(raw):
        raise ValueError(f"{name} must be an integer string")
    return _parse_strict_int(raw.strip())


def _load_weights_from_file(path_str: str) -> list[Any]:
    safe_path = _validate_path(path_str, "weights_file")
    p = Path(safe_path)
    if not p.is_file():
        raise ValueError("weights_file does not exist or is not a regular file")
    size = p.stat().st_size
    if size > MAX_INPUT_BYTES:
        raise ValueError(f"weights_file exceeds max size {MAX_INPUT_BYTES} bytes")
    data = p.read_bytes()
    if data.startswith(UTF8_BOM_BYTES):
        raise ValueError("weights_file must not contain UTF-8 BOM")
    text = data.decode("utf-8", errors="strict")
    parsed = strict_json_loads(text)
    if not isinstance(parsed, list):
        raise ValueError("weights_file JSON must be an array of numbers")
    return parsed


class _CLIParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _build_parser() -> _CLIParser:
    parser = _CLIParser(
        prog="qat_lowbit",
        description="QT-12 1-2 bit QAT simulator, recipe planner, and promotion gate",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("sim", help="Simulate block-wise 1-2 bit quantization")
    p_sim.add_argument("--format", dest="fmt", required=True)
    src = p_sim.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights-json")
    src.add_argument("--weights-file")
    p_sim.add_argument("--block-size", default="128")
    p_sim.add_argument("--json", action="store_true")

    p_rec = sub.add_parser("recipe", help="Build a fail-closed QAT & GGUF export recipe")
    p_rec.add_argument("--format", dest="fmt", required=True)
    p_rec.add_argument("--model-params-b", required=True)
    p_rec.add_argument("--vram-gib", required=True)
    p_rec.add_argument("--calibration-tokens-m", default="100.0")
    p_rec.add_argument("--no-protect-embed-output", action="store_true")
    p_rec.add_argument("--base-gguf", required=True)
    p_rec.add_argument("--out-gguf", required=True)
    p_rec.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="Evaluate QAT vs PTQ promotion gate")
    p_eval.add_argument("--ptq-kld", required=True)
    p_eval.add_argument("--qat-kld", required=True)
    p_eval.add_argument("--ptq-ppl-delta-pct", required=True)
    p_eval.add_argument("--qat-ppl-delta-pct", required=True)
    p_eval.add_argument("--max-kld", default="0.08")
    p_eval.add_argument("--max-ppl-delta-pct", default="5.0")
    p_eval.add_argument("--json", action="store_true")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out_stream: Any = None,
    err_stream: Any = None,
) -> int:
    out_fp = sys.stdout if out_stream is None else out_stream
    err_fp = sys.stderr if err_stream is None else err_stream
    try:
        parser = _build_parser()
        args = parser.parse_args(list(argv) if argv is not None else None)

        if args.command == "sim":
            if args.weights_json is not None:
                weights = strict_json_loads(args.weights_json)
            else:
                weights = _load_weights_from_file(args.weights_file)
            block_size = _parse_int_arg(args.block_size, "block_size")
            result = simulate_lowbit_quant_block(weights, args.fmt, block_size=block_size)
            if args.json:
                print(strict_json_dumps(result), file=out_fp)
            else:
                snr_text = "exact" if result["snr_db"] is None else f"{result['snr_db']:.3f} dB"
                print(
                    f"format={result['format']} blocks={result['num_blocks']} "
                    f"bpw={result['bpw']:.4f} rel_l2={result['rel_l2']:.6f} "
                    f"snr={snr_text} zero_frac={result['zero_fraction']:.4f} "
                    f"ste_pass={result['ste_pass_fraction']:.4f}",
                    file=out_fp,
                )
            return 0

        if args.command == "recipe":
            result = build_qat_recipe(
                args.fmt,
                model_params_b=_parse_float_arg(args.model_params_b, "model_params_b"),
                vram_gib=_parse_float_arg(args.vram_gib, "vram_gib"),
                calibration_tokens_m=_parse_float_arg(
                    args.calibration_tokens_m, "calibration_tokens_m"
                ),
                protect_embed_output=not args.no_protect_embed_output,
                base_gguf=args.base_gguf,
                out_gguf=args.out_gguf,
            )
            if args.json:
                print(strict_json_dumps(result), file=out_fp)
            else:
                print(
                    f"status={result['status']} format={result['format']} "
                    f"bpw={result['expected_bpw']:.4f} gguf_gib={result['gguf_size_gib']:.3f} "
                    f"compression={result['compression_ratio']:.2f}x "
                    f"est_vram_gib={result['estimated_qat_vram_gib']:.2f} "
                    f"steps={result['training_schedule']['total_steps']}",
                    file=out_fp,
                )
            return 0

        if args.command == "eval":
            result = evaluate_qat_vs_ptq(
                ptq_kld=_parse_float_arg(args.ptq_kld, "ptq_kld"),
                qat_kld=_parse_float_arg(args.qat_kld, "qat_kld"),
                ptq_ppl_delta_pct=_parse_float_arg(
                    args.ptq_ppl_delta_pct, "ptq_ppl_delta_pct"
                ),
                qat_ppl_delta_pct=_parse_float_arg(
                    args.qat_ppl_delta_pct, "qat_ppl_delta_pct"
                ),
                max_kld=_parse_float_arg(args.max_kld, "max_kld"),
                max_ppl_delta_pct=_parse_float_arg(
                    args.max_ppl_delta_pct, "max_ppl_delta_pct"
                ),
            )
            if args.json:
                print(strict_json_dumps(result), file=out_fp)
            else:
                print(
                    f"verdict={result['verdict']} promote={result['promote']} "
                    f"kld_gain={result['metrics']['kld_improvement']:.6f} "
                    f"ppl_gain={result['metrics']['ppl_delta_improvement_pct']:.4f}%",
                    file=out_fp,
                )
            return 0

        raise ValueError(f"unknown command: {args.command!r}")
    except (
        ValueError,
        OSError,
        UnicodeDecodeError,
        RecursionError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        print(f"ERROR: {_single_line(exc)}", file=err_fp)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
