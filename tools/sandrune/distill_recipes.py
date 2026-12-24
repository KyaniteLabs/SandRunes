#!/usr/bin/env python3
"""
QT-11 Distillation & Adapter Training Recipe Planner for SandRunes.

Pure Python standard-library planner covering:
  * Teacher-student logit distillation ("logit_kd")
  * Speculative drafter recipes ("drafter_mtp", "drafter_eagle3",
    "drafter_dflash2", "drafter_dspark", "drafter_lilicorr")
  * Recurrent loop adapter recipe ("kloop_adapter")
  * LoRA merge & GGUF export planner ("lora_merge_export")

All numeric, path, and JSON parsers fail closed with DistillRecipeError
(a ValueError subclass carrying a stable error code). CLI commands emit
strict RFC 8259 JSON (allow_nan=False) when --json is set and exit 2 with
a single-line "ERROR: ..." message on stderr for any invalid input.

Usage:
  python3 -m tools.sandrune.distill_recipes recipe --family logit_kd ... [--json]
  python3 -m tools.sandrune.distill_recipes eval --input checkpoint.json [--json]
  python3 -m tools.sandrune.distill_recipes merge --base-gguf a.gguf --lora-path b.gguf --out-gguf c.gguf [--json]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import os
import posixpath
import re
import sys
from typing import Any

SCHEMA = "sandrune.distill_recipes_qt11.v1"
LOOP_LOCK_SCHEMA = "sandrune.loop_weight_lock.v1"
LOOP_LOCK_MODES: tuple[str, ...] = ("lock_and_entangle", "lock_and_reinforce")
_LOOP_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_LOOP_ROLE_MULTIPLIERS: dict[str, float] = {
    "ffn_gate": 1.35,
    "ffn_up": 1.35,
    "ffn_down": 1.20,
    "attn_o": 1.20,
    "attn_q": 1.10,
    "attn_k": 1.10,
    "attn_v": 1.10,
    "norm": 1.05,
    "other": 1.00,
}

ERROR_INVALID_INPUT = "INVALID_INPUT"
ERROR_INVALID_JSON = "INVALID_JSON"
ERROR_INVALID_PATH = "INVALID_PATH"
ERROR_INFEASIBLE_TRAINING_VRAM = "INFEASIBLE_TRAINING_VRAM"

RECIPE_FAMILIES: tuple[str, ...] = (
    "logit_kd",
    "drafter_mtp",
    "drafter_eagle3",
    "drafter_dflash2",
    "drafter_dspark",
    "drafter_lilicorr",
    "kloop_adapter",
    "depth_ladder_opd",
    "lora_merge_export",
)

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "logit_kd": {
        "mode": "student_kd",
        "description": "Teacher-student forward KL + cross-entropy logit distillation for local models.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 2e-4,
        "default_batch_tokens": 32768,
        "target_modules": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "teacher_signal": "top_k_logits",
    },
    "drafter_mtp": {
        "mode": "speculative_drafter",
        "description": "Multi-token prediction (MTP) auxiliary head distillation anchored to frozen target trunk.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 3e-4,
        "default_batch_tokens": 32768,
        "target_modules": ("mtp_proj", "q_proj", "k_proj", "v_proj", "o_proj", "lm_head"),
        "teacher_signal": "hidden_and_logits",
    },
    "drafter_eagle3": {
        "mode": "speculative_drafter",
        "description": "EAGLE-3 multi-layer fused hidden-state speculative drafter distillation.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 3e-4,
        "default_batch_tokens": 32768,
        "target_modules": ("fc_fusion", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "teacher_signal": "multilayer_hidden_and_logits",
    },
    "drafter_dflash2": {
        "mode": "speculative_drafter",
        "description": "DFlash-2 block-parallel speculative drafter distilled from target logits and features.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 2.5e-4,
        "default_batch_tokens": 65536,
        "target_modules": ("block_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "teacher_signal": "block_hidden_and_logits",
    },
    "drafter_dspark": {
        "mode": "speculative_drafter",
        "description": "DSpark lightweight sparse-attention speculative drafter distillation recipe.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 4e-4,
        "default_batch_tokens": 32768,
        "target_modules": ("spark_router", "q_proj", "k_proj", "v_proj", "o_proj"),
        "teacher_signal": "top_k_logits",
    },
    "drafter_lilicorr": {
        "mode": "speculative_drafter",
        "description": "LiliCorr corrective draft-head distillation focused on target-drafter mismatch tokens.",
        "requires_teacher_logits": True,
        "export_format": "gguf",
        "default_lr": 3e-4,
        "default_batch_tokens": 32768,
        "target_modules": ("corr_proj", "q_proj", "k_proj", "v_proj", "o_proj"),
        "teacher_signal": "mismatch_logits",
    },
    "kloop_adapter": {
        "mode": "recurrent_adapter",
        "description": "SandRunes .kloop recurrent depth adapter distillation with per-pass logit matching.",
        "requires_teacher_logits": True,
        "export_format": "kloop",
        "default_lr": 1.5e-4,
        "default_batch_tokens": 16384,
        "target_modules": ("loop_gate", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "teacher_signal": "final_and_step_logits",
    },
    "depth_ladder_opd": {
        "mode": "self_teaching_opd",
        "description": "Anchored self-teaching depth-ladder on-policy distillation (k -> k+1) with frozen top-k anchor.",
        "requires_teacher_logits": False,
        "export_format": "kloop",
        "default_lr": 1e-4,
        "default_batch_tokens": 16384,
        "target_modules": ("loop_gate", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "teacher_signal": "self_depth_token_logprob_delta",
    },
    "lora_merge_export": {
        "mode": "merge_export",
        "description": "Deterministic LoRA adapter merge into base GGUF and follow-up quantization plan.",
        "requires_teacher_logits": False,
        "export_format": "gguf",
        "default_lr": 0.0,
        "default_batch_tokens": 0,
        "target_modules": (),
        "teacher_signal": "none",
    },
}

GIB_BYTES = float(1024 * 1024 * 1024)
MIN_PARAMS_B = 1e-6  # 1,000 parameters
MAX_PARAMS_B = 1e6
MAX_VRAM_GIB = 1e6
MAX_TEMPERATURE = 1e6
MAX_DATASET_TOKENS_M = 1e6
MAX_PPL = 1e6
MAX_KL_THRESH = 1e6
MAX_PPL_DELTA_PCT = 1e6
MAX_LORA_SCALE = 1e6
MAX_SEQ_LEN = 1_048_576
MAX_LORA_RANK = 1024
MAX_JSON_DEPTH = 64
MAX_JSON_FILE_BYTES = 16 * 1024 * 1024

BYTES_PER_PARAM_FP16 = 2.0
BYTES_PER_PARAM_Q4 = 0.5625
BYTES_PER_PARAM_GRAD_FP16 = 2.0
BYTES_PER_PARAM_ADAMW_FP32 = 12.0
WORKSPACE_OVERHEAD_GIB = 0.5
MERGE_WORKSPACE_OVERHEAD_GIB = 0.25
GRAD_CKPT_ACT_FACTOR = 0.28
ACT_COEFF_GIB = 0.85
OFFLINE_CACHE_TOPK = 64
OFFLINE_CACHE_BYTES_PER_ENTRY = 6
PROB_SUM_TOL = 1e-6
KL_SMOOTH_EPS = 1e-12
UTF8_BOM_BYTES = b"\xef\xbb\xbf"
UTF8_BOM_STR = "\ufeff"

LR_SCHEDULES: tuple[str, ...] = ("cosine", "wsd", "wsd_1sqrt")
PREFERENCE_LOSSES: tuple[str, ...] = ("none", "dpo", "apo_zero", "apo_down")
DEFAULT_WSD_WARMUP_RATIO = 0.05
DEFAULT_WSD_DECAY_RATIO = 0.15
DEFAULT_Z_LOSS_WEIGHT = 1e-4

DEFAULT_DEPTH_LADDER_K_MAX = 4
MIN_DEPTH_LADDER_K_MAX = 2
MAX_DEPTH_LADDER_K_MAX = 16
DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO = 0.80
DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO = 0.20
MIN_DEPTH_LADDER_IF_TOOL_RATIO = 0.15
DEFAULT_K1_RANK_OVERRIDE_RATIO = 0.10
RECOMMENDED_K1_RANK_OVERRIDE_RANGE: tuple[float, float] = (0.10, 0.15)
DEPTH_LADDER_RATIO_SUM_TOL = 1e-6


class DistillRecipeError(ValueError):
    """Fail-closed exception carrying a stable error code."""

    def __init__(self, code: str, message: str) -> None:
        clean_code = str(code).strip() or ERROR_INVALID_INPUT
        clean_msg = _single_line(str(message))
        self.code = clean_code
        self.message = clean_msg
        super().__init__(f"{clean_code}: {clean_msg}")


def _single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _require_bool_free_number(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be a finite real number (got {type(value).__name__})",
        )
    try:
        result = float(value)
    except OverflowError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} overflows float range",
        ) from exc
    if not math.isfinite(result):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be finite (got {result!r})",
        )
    if exclusive_min is not None and result <= exclusive_min:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be > {exclusive_min} (got {result!r})",
        )
    if min_value is not None and result < min_value:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be >= {min_value} (got {result!r})",
        )
    if max_value is not None and result > max_value:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be <= {max_value} (got {result!r})",
        )
    return result


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be an integer (got {type(value).__name__})",
        )
    if min_value is not None and value < min_value:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be >= {min_value} (got {value})",
        )
    if max_value is not None and value > max_value:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be <= {max_value} (got {value})",
        )
    return value


def _validate_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must be a non-empty string",
        )
    if not value or not value.strip():
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must not be empty or whitespace",
        )
    if _has_control_chars(value):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must not contain control characters",
        )
    if value.startswith("-"):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must not start with '-'",
        )
    parts = value.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must not contain path traversal '..'",
        )
    return value


def _check_no_symlink_components(path_str: str, name: str) -> None:
    is_abs = os.path.isabs(path_str)
    normalized = os.path.normpath(path_str)
    parts = normalized.split(os.sep)
    if is_abs:
        current = os.sep
        start_parts = [p for p in parts if p]
    else:
        current = ""
        start_parts = [p for p in parts if p and p != "."]
    for part in start_parts:
        current = os.path.join(current, part) if current else part
        if os.path.islink(current):
            raise DistillRecipeError(
                ERROR_INVALID_PATH,
                f"{name} must not traverse or target a symlink ({current})",
            )


def _validate_safe_path(
    value: Any,
    name: str,
    *,
    reject_symlink: bool = True,
) -> str:
    if not isinstance(value, str):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must be a non-empty path string",
        )
    if not value or not value.strip():
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must not be empty or whitespace",
        )
    if _has_control_chars(value):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must not contain control characters",
        )
    if value.startswith("-"):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must not start with '-'",
        )
    raw_parts = value.replace("\\", "/").split("/")
    if any(part == ".." for part in raw_parts):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must not contain path traversal '..'",
        )
    non_empty_parts = [part for part in raw_parts if part]
    if not non_empty_parts or non_empty_parts[-1] in (".", ".."):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must not end with '.' or '..'",
        )
    stripped_parts = [part for part in non_empty_parts if part != "."]
    if not stripped_parts:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} must resolve to a concrete path",
        )
    if stripped_parts[-1].startswith("-"):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"{name} basename must not start with '-'",
        )
    if reject_symlink:
        _check_no_symlink_components(value, name)
    return value


def _canonical_path_key(path_str: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path_str)))


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise DistillRecipeError(
                ERROR_INVALID_JSON,
                f"duplicate JSON key {key!r}",
            )
        obj[key] = val
    return obj


def _strict_parse_float(raw: str) -> float:
    try:
        value = float(raw)
    except OverflowError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"JSON float overflows range: {raw!r}",
        ) from exc
    if not math.isfinite(value):
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"non-finite JSON float rejected: {raw!r}",
        )
    return value


def _strict_parse_constant(token: str) -> Any:
    raise DistillRecipeError(
        ERROR_INVALID_JSON,
        f"non-standard JSON constant rejected: {token!r}",
    )


def _check_json_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > max_depth:
                raise DistillRecipeError(
                    ERROR_INVALID_JSON,
                    f"JSON nesting exceeds max depth {max_depth}",
                )
        elif ch == "}" or ch == "]":
            if depth > 0:
                depth -= 1


def loads_strict_json(raw: str | bytes | bytearray) -> Any:
    """Parse JSON strictly: reject UTF-8 BOM, duplicate keys, NaN/Inf, 1e400, deep recursion."""
    if isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(UTF8_BOM_BYTES):
            raise DistillRecipeError(ERROR_INVALID_JSON, "UTF-8 BOM is not allowed")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DistillRecipeError(ERROR_INVALID_JSON, f"invalid UTF-8: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
        if text.startswith(UTF8_BOM_STR):
            raise DistillRecipeError(ERROR_INVALID_JSON, "UTF-8 BOM is not allowed")
    else:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"JSON input must be str or bytes (got {type(raw).__name__})",
        )
    if not text.strip():
        raise DistillRecipeError(ERROR_INVALID_JSON, "empty JSON input")
    _check_json_depth(text)
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys_hook,
            parse_float=_strict_parse_float,
            parse_constant=_strict_parse_constant,
        )
    except DistillRecipeError:
        raise
    except RecursionError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            "JSON nesting exceeds recursion limit",
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"malformed JSON: {exc}",
        ) from exc


def load_strict_json_file(path: str) -> Any:
    """Read and strictly parse a JSON file while rejecting symlinks, BOM, and oversized files."""
    safe_path = _validate_safe_path(path, "input_path", reject_symlink=True)
    open_flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    try:
        fd = os.open(safe_path, open_flags)
    except OSError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"cannot open input file {safe_path}: {exc}",
        ) from exc
    try:
        stat_info = os.fstat(fd)
        if stat_info.st_size > MAX_JSON_FILE_BYTES:
            raise DistillRecipeError(
                ERROR_INVALID_JSON,
                f"input file exceeds {MAX_JSON_FILE_BYTES} byte limit",
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read(MAX_JSON_FILE_BYTES + 1)
    except DistillRecipeError:
        raise
    except OSError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            f"cannot read input file {safe_path}: {exc}",
        ) from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw_bytes) > MAX_JSON_FILE_BYTES:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"input file exceeds {MAX_JSON_FILE_BYTES} byte limit",
        )
    return loads_strict_json(raw_bytes)


def dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    """Serialize payload as strict ASCII RFC 8259 JSON with allow_nan=False."""
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            indent=indent,
            sort_keys=True,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"cannot serialize strict JSON: {exc}",
        ) from exc


def _params_b_to_gib(params_b: float, bytes_per_param: float) -> float:
    return (params_b * 1e9 * bytes_per_param) / GIB_BYTES


def _estimate_trainable_params_b(student_params_b: float, lora_rank: int) -> tuple[float, float]:
    d_model_est = max(512.0, min(16384.0, 1024.0 * math.sqrt(student_params_b * 2.0)))
    lora_fraction = min(0.25, max(0.001, (2.0 * lora_rank) / d_model_est))
    return student_params_b * lora_fraction, lora_fraction


def _estimate_activation_gib(
    student_params_b: float,
    seq_len: int,
    gradient_checkpointing: bool,
) -> float:
    base_act = ACT_COEFF_GIB * (seq_len / 1024.0) * math.sqrt(max(student_params_b, 0.05))
    if gradient_checkpointing:
        return base_act * GRAD_CKPT_ACT_FACTOR
    return base_act


def _estimate_depth_ladder_rollout_act_gib(
    student_params_b: float,
    seq_len: int,
    k_max: int,
    gradient_checkpointing: bool,
) -> tuple[float, float]:
    base_act = _estimate_activation_gib(student_params_b, seq_len, gradient_checkpointing)
    # On-policy rollouts at k in {1..K_max-1} and stop-grad teacher scoring at k+1.
    rollout_overhead = (
        ACT_COEFF_GIB
        * 0.25
        * (seq_len / 1024.0)
        * math.sqrt(max(student_params_b, 0.05))
        * (k_max / 4.0)
    )
    return base_act + rollout_overhead, rollout_overhead


def _estimate_offline_cache_disk_gib(dataset_tokens_m: float) -> float:
    total_bytes = dataset_tokens_m * 1e6 * OFFLINE_CACHE_TOPK * OFFLINE_CACHE_BYTES_PER_ENTRY
    return total_bytes / GIB_BYTES


def _build_vram_candidate(
    *,
    strategy: str,
    teacher_mode: str,
    teacher_params_b: float,
    student_params_b: float,
    student_precision: str,
    lora_rank: int,
    seq_len: int,
    gradient_checkpointing: bool,
    dataset_tokens_m: float,
) -> dict[str, Any]:
    if teacher_mode == "online_fp16":
        teacher_vram_gib = _params_b_to_gib(teacher_params_b, BYTES_PER_PARAM_FP16)
    elif teacher_mode == "online_q4":
        teacher_vram_gib = _params_b_to_gib(teacher_params_b, BYTES_PER_PARAM_Q4)
    else:
        teacher_vram_gib = 0.0

    student_bpp = BYTES_PER_PARAM_FP16 if student_precision == "fp16" else BYTES_PER_PARAM_Q4
    student_vram_gib = _params_b_to_gib(student_params_b, student_bpp)

    trainable_params_b, lora_fraction = _estimate_trainable_params_b(student_params_b, lora_rank)
    lora_weights_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_FP16)
    gradients_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_GRAD_FP16)
    optimizer_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_ADAMW_FP32)
    activations_gib = _estimate_activation_gib(student_params_b, seq_len, gradient_checkpointing)
    workspace_gib = WORKSPACE_OVERHEAD_GIB

    total_gib = (
        teacher_vram_gib
        + student_vram_gib
        + lora_weights_gib
        + gradients_gib
        + optimizer_gib
        + activations_gib
        + workspace_gib
    )
    uses_offline_cache = teacher_mode == "offline_logit_cache"
    return {
        "strategy": strategy,
        "teacher_mode": teacher_mode,
        "student_precision": student_precision,
        "gradient_checkpointing": gradient_checkpointing,
        "offline_teacher_logit_cache": uses_offline_cache,
        "offline_cache_topk": OFFLINE_CACHE_TOPK if uses_offline_cache else 0,
        "offline_cache_disk_gib": round(_estimate_offline_cache_disk_gib(dataset_tokens_m), 4) if uses_offline_cache else 0.0,
        "trainable_params_b": round(trainable_params_b, 6),
        "lora_trainable_fraction": round(lora_fraction, 6),
        "teacher_vram_gib": round(teacher_vram_gib, 4),
        "student_vram_gib": round(student_vram_gib, 4),
        "lora_weights_gib": round(lora_weights_gib, 4),
        "gradients_gib": round(gradients_gib, 4),
        "optimizer_gib": round(optimizer_gib, 4),
        "activations_gib": round(activations_gib, 4),
        "workspace_gib": round(workspace_gib, 4),
        "total_vram_gib": round(total_gib, 4),
        "_raw_total_gib": total_gib,
    }


def _build_depth_ladder_vram_candidate(
    *,
    strategy: str,
    student_params_b: float,
    student_precision: str,
    lora_rank: int,
    seq_len: int,
    gradient_checkpointing: bool,
    k_max: int,
    full_param: bool,
    freeze_top_k_anchor: bool,
) -> dict[str, Any]:
    student_bpp = BYTES_PER_PARAM_FP16 if student_precision == "fp16" else BYTES_PER_PARAM_Q4
    student_vram_gib = _params_b_to_gib(student_params_b, student_bpp)
    anchor_shares_base = not full_param

    # LoRA/adapter training shares base weights with the frozen top-k anchor;
    # full-parameter training requires a separate frozen anchor copy.
    if anchor_shares_base or not freeze_top_k_anchor:
        anchor_vram_gib = 0.0
    else:
        anchor_vram_gib = _params_b_to_gib(student_params_b, BYTES_PER_PARAM_FP16)

    if full_param:
        trainable_params_b = student_params_b
        lora_fraction = 1.0
        lora_weights_gib = 0.0
    else:
        trainable_params_b, lora_fraction = _estimate_trainable_params_b(student_params_b, lora_rank)
        lora_weights_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_FP16)

    gradients_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_GRAD_FP16)
    optimizer_gib = _params_b_to_gib(trainable_params_b, BYTES_PER_PARAM_ADAMW_FP32)
    total_act_gib, rollout_act_gib = _estimate_depth_ladder_rollout_act_gib(
        student_params_b, seq_len, k_max, gradient_checkpointing
    )
    workspace_gib = WORKSPACE_OVERHEAD_GIB

    total_gib = (
        anchor_vram_gib
        + student_vram_gib
        + lora_weights_gib
        + gradients_gib
        + optimizer_gib
        + total_act_gib
        + workspace_gib
    )
    return {
        "strategy": strategy,
        "teacher_mode": "self_depth_ladder_anchored" if freeze_top_k_anchor else "self_depth_ladder_unfrozen",
        "student_precision": student_precision,
        "gradient_checkpointing": gradient_checkpointing,
        "offline_teacher_logit_cache": False,
        "offline_cache_topk": 0,
        "offline_cache_disk_gib": 0.0,
        "trainable_params_b": round(trainable_params_b, 6),
        "lora_trainable_fraction": round(lora_fraction, 6),
        "teacher_vram_gib": round(anchor_vram_gib, 4),
        "anchor_vram_gib": round(anchor_vram_gib, 4),
        "anchor_shares_base_weights": anchor_shares_base,
        "student_vram_gib": round(student_vram_gib, 4),
        "lora_weights_gib": round(lora_weights_gib, 4),
        "gradients_gib": round(gradients_gib, 4),
        "optimizer_gib": round(optimizer_gib, 4),
        "activations_gib": round(total_act_gib, 4),
        "rollout_activations_gib": round(rollout_act_gib, 4),
        "workspace_gib": round(workspace_gib, 4),
        "total_vram_gib": round(total_gib, 4),
        "_raw_total_gib": total_gib,
    }


def _select_training_vram_plan(
    *,
    family: str,
    teacher_params_b: float,
    student_params_b: float,
    vram_gib: float,
    seq_len: int,
    lora_rank: int,
    dataset_tokens_m: float,
    depth_ladder_k_max: int = DEFAULT_DEPTH_LADDER_K_MAX,
    depth_ladder_full_param: bool = False,
    depth_ladder_freeze_top_k: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    if family == "depth_ladder_opd":
        if depth_ladder_full_param:
            dl_ladder = (
                ("depth_ladder_full_fp16", "fp16", False),
                ("depth_ladder_full_fp16_ckpt", "fp16", True),
            )
        else:
            dl_ladder = (
                ("depth_ladder_lora_fp16", "fp16", False),
                ("depth_ladder_lora_fp16_ckpt", "fp16", True),
                ("depth_ladder_qlora_ckpt", "q4", True),
            )
        dl_candidates: list[dict[str, Any]] = []
        dl_selected: dict[str, Any] | None = None
        for strategy, student_precision, grad_ckpt in dl_ladder:
            cand = _build_depth_ladder_vram_candidate(
                strategy=strategy,
                student_params_b=student_params_b,
                student_precision=student_precision,
                lora_rank=lora_rank,
                seq_len=seq_len,
                gradient_checkpointing=grad_ckpt,
                k_max=depth_ladder_k_max,
                full_param=depth_ladder_full_param,
                freeze_top_k_anchor=depth_ladder_freeze_top_k,
            )
            raw_total = cand.pop("_raw_total_gib")
            cand["budget_vram_gib"] = round(vram_gib, 4)
            cand["headroom_gib"] = round(vram_gib - raw_total, 4)
            cand["fits_vram"] = raw_total <= vram_gib
            dl_candidates.append(cand)
            if dl_selected is None and raw_total <= vram_gib:
                dl_selected = dict(cand)
        if dl_selected is None:
            min_req = dl_candidates[-1]["total_vram_gib"]
            raise DistillRecipeError(
                ERROR_INFEASIBLE_TRAINING_VRAM,
                f"depth_ladder_opd requires at least {min_req:.2f} GiB, "
                f"exceeding budget {vram_gib:.2f} GiB; reduce seq_len/lora_rank/k_max, "
                f"switch to LoRA base-weight sharing, or increase VRAM",
            )
        dl_recs: list[str] = []
        if depth_ladder_full_param and depth_ladder_freeze_top_k:
            dl_recs.append(
                f"Full-parameter depth-ladder OPD reserves a separate frozen top-k (k={depth_ladder_k_max}) "
                f"anchor copy ({dl_selected['anchor_vram_gib']:.2f} GiB)."
            )
        elif depth_ladder_freeze_top_k:
            dl_recs.append(
                f"LoRA/adapter depth-ladder OPD shares base weights with the frozen top-k (k={depth_ladder_k_max}) "
                "anchor checkpoint (0.0 GiB extra base weight copy)."
            )
        if dl_selected["gradient_checkpointing"]:
            dl_recs.append("Enabled gradient checkpointing to stay inside the VRAM budget.")
        if dl_selected["student_precision"] == "q4":
            dl_recs.append("Selected 4-bit QLoRA student base weights to minimize training memory footprint.")
        return dl_selected, dl_candidates, dl_recs

    if family == "lora_merge_export":
        student_vram_gib = _params_b_to_gib(student_params_b, BYTES_PER_PARAM_FP16)
        workspace_gib = MERGE_WORKSPACE_OVERHEAD_GIB
        total_gib = student_vram_gib + workspace_gib
        plan = {
            "strategy": "fp16_lora_merge",
            "teacher_mode": "none",
            "student_precision": "fp16",
            "gradient_checkpointing": False,
            "offline_teacher_logit_cache": False,
            "offline_cache_topk": 0,
            "offline_cache_disk_gib": 0.0,
            "trainable_params_b": 0.0,
            "lora_trainable_fraction": 0.0,
            "teacher_vram_gib": 0.0,
            "student_vram_gib": round(student_vram_gib, 4),
            "lora_weights_gib": 0.0,
            "gradients_gib": 0.0,
            "optimizer_gib": 0.0,
            "activations_gib": 0.0,
            "workspace_gib": round(workspace_gib, 4),
            "total_vram_gib": round(total_gib, 4),
            "budget_vram_gib": round(vram_gib, 4),
            "headroom_gib": round(vram_gib - total_gib, 4),
            "fits_vram": total_gib <= vram_gib,
        }
        if total_gib > vram_gib:
            raise DistillRecipeError(
                ERROR_INFEASIBLE_TRAINING_VRAM,
                f"LoRA merge requires {total_gib:.2f} GiB but budget is {vram_gib:.2f} GiB",
            )
        return plan, [], ["FP16 merge fits within available VRAM budget."]

    ladder = (
        ("online_fp16_teacher_lora", "online_fp16", "fp16", False),
        ("online_fp16_teacher_lora_ckpt", "online_fp16", "fp16", True),
        ("online_q4_teacher_qlora_ckpt", "online_q4", "q4", True),
        ("offline_cache_fp16_lora_ckpt", "offline_logit_cache", "fp16", True),
        ("offline_cache_qlora_ckpt", "offline_logit_cache", "q4", True),
    )

    candidates: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for strategy, teacher_mode, student_precision, grad_ckpt in ladder:
        cand = _build_vram_candidate(
            strategy=strategy,
            teacher_mode=teacher_mode,
            teacher_params_b=teacher_params_b,
            student_params_b=student_params_b,
            student_precision=student_precision,
            lora_rank=lora_rank,
            seq_len=seq_len,
            gradient_checkpointing=grad_ckpt,
            dataset_tokens_m=dataset_tokens_m,
        )
        raw_total = cand.pop("_raw_total_gib")
        cand["budget_vram_gib"] = round(vram_gib, 4)
        cand["headroom_gib"] = round(vram_gib - raw_total, 4)
        cand["fits_vram"] = raw_total <= vram_gib
        candidates.append(cand)
        if selected is None and raw_total <= vram_gib:
            selected = dict(cand)

    if selected is None:
        min_req = candidates[-1]["total_vram_gib"]
        raise DistillRecipeError(
            ERROR_INFEASIBLE_TRAINING_VRAM,
            f"even gradient-checkpointed QLoRA with offline teacher-logit cache requires "
            f"{min_req:.2f} GiB, exceeding budget {vram_gib:.2f} GiB; "
            f"reduce seq_len/lora_rank, choose a smaller student, or increase VRAM",
        )

    recommendations: list[str] = []
    if selected["offline_teacher_logit_cache"]:
        recommendations.append(
            f"Online teacher distillation exceeds {vram_gib:.2f} GiB; "
            f"use offline teacher-logit caching (top-{OFFLINE_CACHE_TOPK}, "
            f"est. {selected['offline_cache_disk_gib']:.2f} GiB disk) to remove teacher VRAM during training."
        )
    elif selected["gradient_checkpointing"]:
        recommendations.append(
            "Enabled gradient checkpointing to stay inside the VRAM budget."
        )
    if selected["student_precision"] == "q4":
        recommendations.append(
            "Selected 4-bit QLoRA student base weights to minimize training memory footprint."
        )
    if not recommendations:
        recommendations.append(
            "Online FP16 teacher and FP16 LoRA student fit without gradient checkpointing."
        )
    return selected, candidates, recommendations


def _join_safe_output(output_dir: str, filename: str) -> str:
    clean_dir = output_dir.replace("\\", "/")
    joined = posixpath.join(clean_dir, filename)
    if joined.startswith("./"):
        return joined
    return os.path.normpath(joined)


def _build_export_commands(
    *,
    family: str,
    output_dir: str,
    uses_offline_cache: bool,
) -> list[dict[str, Any]]:
    base_gguf = _join_safe_output(output_dir, "student-base-f16.gguf")
    lora_gguf = _join_safe_output(output_dir, "adapter.gguf")
    merged_gguf = _join_safe_output(output_dir, "merged-f16.gguf")
    quant_gguf = _join_safe_output(output_dir, "merged-Q4_K_M.gguf")
    cache_file = _join_safe_output(output_dir, "teacher-logits-top64.bin")

    commands: list[dict[str, Any]] = []
    if uses_offline_cache and family != "lora_merge_export":
        commands.append({
            "step": "verify_offline_teacher_cache",
            "shell": False,
            "argv": ["sandrune", "doctor", "--coopmat"],
            "artifact_path": cache_file,
        })

    if family in ("kloop_adapter", "depth_ladder_opd"):
        kloop_path = _join_safe_output(output_dir, "adapter.kloop")
        commands.append({
            "step": "pack_kloop_adapter",
            "shell": False,
            "argv": ["llama-export-lora", "-m", base_gguf, "--lora", lora_gguf, "-o", merged_gguf],
            "artifact_path": kloop_path,
        })
        commands.append({
            "step": "quantize_merged",
            "shell": False,
            "argv": ["llama-quantize", merged_gguf, quant_gguf, "Q4_K_M"],
            "artifact_path": quant_gguf,
        })
    else:
        commands.append({
            "step": "merge_lora",
            "shell": False,
            "argv": ["llama-export-lora", "-m", base_gguf, "--lora", lora_gguf, "-o", merged_gguf],
            "artifact_path": merged_gguf,
        })
        commands.append({
            "step": "quantize_merged",
            "shell": False,
            "argv": ["llama-quantize", merged_gguf, quant_gguf, "Q4_K_M"],
            "artifact_path": quant_gguf,
        })

    commands.append({
        "step": "verify_perplexity",
        "shell": False,
        "argv": ["llama-perplexity", "-m", quant_gguf],
        "artifact_path": quant_gguf,
    })
    return commands


def build_distillation_recipe(
    family: str,
    *,
    teacher_id: str,
    student_id: str,
    teacher_params_b: float,
    student_params_b: float,
    vram_gib: float,
    seq_len: int = 4096,
    temperature: float = 2.0,
    alpha_kl: float = 0.7,
    lora_rank: int = 16,
    dataset_tokens_m: float = 50.0,
    output_dir: str = "./out",
    lr_schedule: str = "cosine",
    on_policy_ratio: float = 0.0,
    think_mix_ratio: float | None = None,
    preference_loss: str = "none",
    z_loss_weight: float = 0.0,
    exclude_embed_weight_decay: bool = True,
    k_max: int = DEFAULT_DEPTH_LADDER_K_MAX,
    freeze_top_k_anchor: bool = True,
    allow_unfrozen_top_k_anchor: bool = False,
    math_code_ratio: float = DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO,
    if_tool_schema_ratio: float = DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO,
    k1_rank_override_ratio: float = DEFAULT_K1_RANK_OVERRIDE_RATIO,
    depth_ladder_full_param: bool = False,
) -> dict[str, Any]:
    """Build a deterministic distillation, drafter, kloop, or LoRA merge recipe."""
    if not isinstance(family, str) or family not in FAMILY_SPECS:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"unknown recipe family {family!r}; expected one of {', '.join(RECIPE_FAMILIES)}",
        )
    if not isinstance(lr_schedule, str) or lr_schedule not in LR_SCHEDULES:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"unknown lr_schedule {lr_schedule!r}; expected one of {', '.join(LR_SCHEDULES)}",
        )
    if not isinstance(preference_loss, str) or preference_loss not in PREFERENCE_LOSSES:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"unknown preference_loss {preference_loss!r}; expected one of {', '.join(PREFERENCE_LOSSES)}",
        )
    if not isinstance(exclude_embed_weight_decay, bool):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"exclude_embed_weight_decay must be a bool (got {type(exclude_embed_weight_decay).__name__})",
        )
    valid_on_policy = _require_bool_free_number(
        on_policy_ratio, "on_policy_ratio", min_value=0.0, max_value=1.0
    )
    valid_think_mix: float | None = None
    if think_mix_ratio is not None:
        valid_think_mix = _require_bool_free_number(
            think_mix_ratio, "think_mix_ratio", min_value=0.0, max_value=1.0
        )
    valid_z_loss = _require_bool_free_number(
        z_loss_weight, "z_loss_weight", min_value=0.0, max_value=1.0
    )
    safe_teacher = _validate_identifier(teacher_id, "teacher_id")
    safe_student = _validate_identifier(student_id, "student_id")
    t_params = _require_bool_free_number(
        teacher_params_b, "teacher_params_b", exclusive_min=0.0, max_value=MAX_PARAMS_B
    )
    s_params = _require_bool_free_number(
        student_params_b, "student_params_b", min_value=MIN_PARAMS_B, max_value=MAX_PARAMS_B
    )
    vram_budget = _require_bool_free_number(
        vram_gib, "vram_gib", exclusive_min=0.0, max_value=MAX_VRAM_GIB
    )
    valid_seq_len = _require_int(seq_len, "seq_len", min_value=1, max_value=MAX_SEQ_LEN)
    temp = _require_bool_free_number(
        temperature, "temperature", exclusive_min=0.0, max_value=MAX_TEMPERATURE
    )
    alpha = _require_bool_free_number(
        alpha_kl, "alpha_kl", min_value=0.0, max_value=1.0
    )
    rank = _require_int(lora_rank, "lora_rank", min_value=1, max_value=MAX_LORA_RANK)
    tokens_m = _require_bool_free_number(
        dataset_tokens_m, "dataset_tokens_m", exclusive_min=0.0, max_value=MAX_DATASET_TOKENS_M
    )
    safe_out_dir = _validate_safe_path(output_dir, "output_dir", reject_symlink=True)

    spec = FAMILY_SPECS[family]
    is_depth_ladder = family == "depth_ladder_opd"
    is_kloop_adapter = family == "kloop_adapter"
    depth_ladder_obj: dict[str, Any] | None = None
    loop_training_obj: dict[str, Any] | None = None
    valid_k_max = DEFAULT_DEPTH_LADDER_K_MAX
    if is_kloop_adapter:
        valid_k_max = _require_int(
            k_max,
            "k_max",
            min_value=MIN_DEPTH_LADDER_K_MAX,
            max_value=MAX_DEPTH_LADDER_K_MAX,
        )
        valid_k1_override = _require_bool_free_number(
            k1_rank_override_ratio, "k1_rank_override_ratio", min_value=0.0, max_value=1.0
        )
        loop_training_obj = {
            "k_max": valid_k_max,
            "k1_rank_override_ratio": round(valid_k1_override, 6),
            "recommended_k1_rank_override_range": list(RECOMMENDED_K1_RANK_OVERRIDE_RANGE),
            "within_step_k1_mixing": {
                "enabled": valid_k1_override > 0.0,
                "mode": "rotating_dp_rank_subset",
                "synchronized_step_time_multiplier": 1.0,
            },
        }
    if is_depth_ladder:
        valid_k_max = _require_int(
            k_max,
            "k_max",
            min_value=MIN_DEPTH_LADDER_K_MAX,
            max_value=MAX_DEPTH_LADDER_K_MAX,
        )
        if not isinstance(freeze_top_k_anchor, bool):
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                f"freeze_top_k_anchor must be a bool (got {type(freeze_top_k_anchor).__name__})",
            )
        if not isinstance(allow_unfrozen_top_k_anchor, bool):
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                f"allow_unfrozen_top_k_anchor must be a bool (got {type(allow_unfrozen_top_k_anchor).__name__})",
            )
        if not isinstance(depth_ladder_full_param, bool):
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                f"depth_ladder_full_param must be a bool (got {type(depth_ladder_full_param).__name__})",
            )
        if not freeze_top_k_anchor and not allow_unfrozen_top_k_anchor:
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                "depth_ladder_opd requires freeze_top_k_anchor=True unless allow_unfrozen_top_k_anchor=True",
            )
        valid_math_code = _require_bool_free_number(
            math_code_ratio, "math_code_ratio", min_value=0.0, max_value=1.0
        )
        valid_if_tool = _require_bool_free_number(
            if_tool_schema_ratio, "if_tool_schema_ratio", min_value=0.0, max_value=1.0
        )
        if valid_if_tool < MIN_DEPTH_LADDER_IF_TOOL_RATIO:
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                f"if_tool_schema_ratio must be >= {MIN_DEPTH_LADDER_IF_TOOL_RATIO} "
                f"to prevent IFBench regression (got {valid_if_tool!r})",
            )
        ratio_sum = valid_math_code + valid_if_tool
        if abs(ratio_sum - 1.0) > DEPTH_LADDER_RATIO_SUM_TOL:
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                f"math_code_ratio + if_tool_schema_ratio must equal 1.0 (got {ratio_sum:.8f})",
            )
        valid_k1_override = _require_bool_free_number(
            k1_rank_override_ratio, "k1_rank_override_ratio", min_value=0.0, max_value=1.0
        )
        depth_ladder_obj = {
            "k_max": valid_k_max,
            "student_loop_counts": list(range(1, valid_k_max)),
            "teacher_loop_counts": list(range(2, valid_k_max + 1)),
            "pairs": [
                {
                    "student_k": k,
                    "teacher_k": k + 1,
                    "teacher_weights": (
                        "frozen_top_k_anchor"
                        if (k + 1 == valid_k_max and freeze_top_k_anchor)
                        else "live_student"
                    ),
                    "stop_gradient": True,
                }
                for k in range(1, valid_k_max)
            ],
            "advantage_formula": "delta_t^(k) = log p^(k+1)(y_t | q, y_<t) - log p^(k)(y_t | q, y_<t)",
            "external_teacher_required": False,
            "reward_model_required": False,
            "tokenizer_alignment_required": False,
            "freeze_top_k_anchor": freeze_top_k_anchor,
            "allow_unfrozen_top_k_anchor": allow_unfrozen_top_k_anchor,
            "prompt_mix": {
                "math_code_ratio": round(valid_math_code, 6),
                "if_tool_schema_ratio": round(valid_if_tool, 6),
                "min_if_tool_schema_ratio": MIN_DEPTH_LADDER_IF_TOOL_RATIO,
            },
            "k1_rank_override_ratio": round(valid_k1_override, 6),
            "recommended_k1_rank_override_range": list(RECOMMENDED_K1_RANK_OVERRIDE_RANGE),
            "full_parameter_training": depth_ladder_full_param,
            "anchor_shares_base_weights": not depth_ladder_full_param,
        }

    vram_plan, candidates, recommendations = _select_training_vram_plan(
        family=family,
        teacher_params_b=t_params,
        student_params_b=s_params,
        vram_gib=vram_budget,
        seq_len=valid_seq_len,
        lora_rank=rank,
        dataset_tokens_m=tokens_m,
        depth_ladder_k_max=valid_k_max,
        depth_ladder_full_param=depth_ladder_full_param,
        depth_ladder_freeze_top_k=freeze_top_k_anchor,
    )

    kl_weight = alpha * (temp * temp)
    ce_weight = 1.0 - alpha
    loss_formula = "alpha_kl * T^2 * KL(p_T || q_T) + (1 - alpha_kl) * CE"
    if family == "lora_merge_export":
        loss_obj = {
            "formula": "none (weights-only merge and export)",
            "temperature": temp,
            "temperature_squared": round(temp * temp, 6),
            "alpha_kl": alpha,
            "alpha_ce": round(ce_weight, 6),
            "kl_scale_factor": 0.0,
            "ce_scale_factor": 0.0,
            "teacher_signal": "none",
        }
    elif is_depth_ladder:
        loss_obj = {
            "formula": (
                "self-teaching OPD: delta_t^(k) = "
                "sg(log p^(k+1)(y_t | q, y_<t)) - log p^(k)(y_t | q, y_<t)"
            ),
            "temperature": temp,
            "temperature_squared": round(temp * temp, 6),
            "alpha_kl": 1.0,
            "alpha_ce": 0.0,
            "kl_scale_factor": 1.0,
            "ce_scale_factor": 0.0,
            "teacher_signal": spec["teacher_signal"],
        }
    else:
        loss_obj = {
            "formula": loss_formula,
            "temperature": temp,
            "temperature_squared": round(temp * temp, 6),
            "alpha_kl": alpha,
            "alpha_ce": round(ce_weight, 6),
            "kl_scale_factor": round(kl_weight, 6),
            "ce_scale_factor": round(ce_weight, 6),
            "teacher_signal": spec["teacher_signal"],
        }

    batch_tokens = spec["default_batch_tokens"]
    total_steps = 0 if batch_tokens <= 0 else max(1, int(math.ceil((tokens_m * 1e6) / batch_tokens)))

    is_merge = family == "lora_merge_export"
    warmup_ratio = 0.0 if is_merge else DEFAULT_WSD_WARMUP_RATIO
    if is_merge:
        schedule_obj: dict[str, Any] = {
            "name": lr_schedule,
            "warmup_ratio": 0.0,
            "stable_ratio": 0.0,
            "decay_ratio": 0.0,
            "cooldown_shape": "none",
            "branchable_checkpoints": False,
        }
    elif lr_schedule in ("wsd", "wsd_1sqrt"):
        decay_ratio = DEFAULT_WSD_DECAY_RATIO
        stable_ratio = round(1.0 - warmup_ratio - decay_ratio, 6)
        schedule_obj = {
            "name": lr_schedule,
            "warmup_ratio": warmup_ratio,
            "stable_ratio": stable_ratio,
            "decay_ratio": decay_ratio,
            "cooldown_shape": "1-sqrt" if lr_schedule == "wsd_1sqrt" else "linear",
            "branchable_checkpoints": True,
        }
    else:
        schedule_obj = {
            "name": "cosine",
            "warmup_ratio": warmup_ratio,
            "stable_ratio": 0.0,
            "decay_ratio": round(1.0 - warmup_ratio, 6),
            "cooldown_shape": "cosine",
            "branchable_checkpoints": False,
        }

    if valid_on_policy > 0.0 and not is_merge:
        recommendations.append(
            f"On-policy KD ratio={valid_on_policy:.2f}: sample student rollouts and score with teacher logits "
            "to reduce exposure bias and catastrophic forgetting (SmolLM3 / Qwen3 / Thinking Machines recipe)."
        )
    if valid_think_mix is not None and not is_merge:
        recommendations.append(
            f"Dual-mode calibration mix: {valid_think_mix:.2%} /think traces paired with "
            f"{(1.0 - valid_think_mix):.2%} /no_think anchor samples to protect base perplexity."
        )
    if preference_loss in ("apo_zero", "apo_down") and not is_merge:
        recommendations.append(
            f"Anchored preference loss ({preference_loss}): scan LR 5x-20x below SFT LR and beta in [0.1, 0.5] "
            "for 1 epoch to anchor chosen likelihoods and reduce <think> degeneration loops."
        )
    if lr_schedule in ("wsd", "wsd_1sqrt") and not is_merge:
        recommendations.append(
            f"WSD schedule ({lr_schedule}): branchable checkpoints with {DEFAULT_WSD_DECAY_RATIO:.0%} "
            "final cooldown decay safe for hard-capped cloud/Kaggle runs."
        )

    export_commands = _build_export_commands(
        family=family,
        output_dir=safe_out_dir,
        uses_offline_cache=bool(vram_plan["offline_teacher_logit_cache"]),
    )

    try:
        raw_compression_ratio = t_params / s_params
    except (OverflowError, ZeroDivisionError) as exc:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "compression_ratio must be finite",
        ) from exc
    if not math.isfinite(raw_compression_ratio):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "compression_ratio must be finite",
        )

    if is_kloop_adapter and loop_training_obj is not None:
        lo_rec, hi_rec = RECOMMENDED_K1_RANK_OVERRIDE_RANGE
        k1_ov = loop_training_obj["k1_rank_override_ratio"]
        if not (lo_rec <= k1_ov <= hi_rec):
            recommendations.append(
                f"k1_rank_override_ratio={k1_ov:.2f} is outside recommended "
                f"[{lo_rec:.2f}, {hi_rec:.2f}] window."
            )
    if is_depth_ladder and depth_ladder_obj is not None:
        lo_rec, hi_rec = RECOMMENDED_K1_RANK_OVERRIDE_RANGE
        k1_ov = depth_ladder_obj["k1_rank_override_ratio"]
        if not (lo_rec <= k1_ov <= hi_rec):
            recommendations.append(
                f"k1_rank_override_ratio={k1_ov:.2f} is outside recommended "
                f"[{lo_rec:.2f}, {hi_rec:.2f}] window."
            )
        if not freeze_top_k_anchor:
            recommendations.append(
                "WARNING: top-k anchor is unfrozen by explicit override; "
                "monitor for depth collapse / reward drift."
            )

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "family": family,
        "mode": spec["mode"],
        "description": spec["description"],
        "teacher_id": safe_teacher,
        "student_id": safe_student,
        "teacher_params_b": t_params,
        "student_params_b": s_params,
        "compression_ratio": round(raw_compression_ratio, 4),
        "output_dir": safe_out_dir,
        "export_format": spec["export_format"],
        "vram_budget": vram_plan,
        "vram_candidates": candidates,
        "loss": {
            **loss_obj,
            "on_policy_ratio": 1.0 if is_depth_ladder else (round(valid_on_policy, 6) if not is_merge else 0.0),
            "preference_loss": "none" if is_merge else preference_loss,
            "z_loss_weight": round(valid_z_loss, 8) if not is_merge else 0.0,
        },
        "hyperparameters": {
            "seq_len": valid_seq_len,
            "lora_rank": rank,
            "lora_alpha": rank * 2,
            "lora_dropout": 0.05,
            "target_modules": list(spec["target_modules"]),
            "learning_rate": spec["default_lr"],
            "weight_decay": 0.01 if family != "lora_merge_export" else 0.0,
            "exclude_embed_weight_decay": exclude_embed_weight_decay,
            "warmup_ratio": warmup_ratio,
            "lr_schedule": schedule_obj,
            "think_mix_ratio": round(valid_think_mix, 6) if valid_think_mix is not None else None,
            "micro_batch_size": 1,
            "global_batch_tokens": batch_tokens,
            "dataset_tokens_m": tokens_m,
            "estimated_optimizer_steps": total_steps,
            "gradient_checkpointing": bool(vram_plan["gradient_checkpointing"]),
            "optimizer": "adamw_8bit" if vram_plan["student_precision"] == "q4" else "adamw_torch_fused",
        },
        "recommendations": recommendations,
        "export_commands": export_commands,
    }
    if depth_ladder_obj is not None:
        result["depth_ladder"] = depth_ladder_obj
    if loop_training_obj is not None:
        result["loop_training"] = loop_training_obj
    return result


def plan_grpo_loop_routing(
    prompts: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (1, 2, 3, 4),
    target_ratios: Sequence[int] = (4, 1, 1, 1),
    q_weight: float = 0.3,
    u_weight: float = 0.7,
) -> dict[str, Any]:
    """Difficulty-quantile async GRPO loop router (Dory 2.0 arXiv:2610.12582)."""
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence) or len(prompts) == 0:
        raise DistillRecipeError(ERROR_INVALID_INPUT, "prompts must be a non-empty list")
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence) or len(k_values) == 0:
        raise DistillRecipeError(ERROR_INVALID_INPUT, "k_values must be a non-empty sequence of positive ints")
    if isinstance(target_ratios, (str, bytes)) or not isinstance(target_ratios, Sequence) or len(target_ratios) != len(k_values):
        raise DistillRecipeError(ERROR_INVALID_INPUT, "target_ratios must match k_values length")
    ks = [_require_int(k, f"k_values[{i}]", min_value=1, max_value=MAX_DEPTH_LADDER_K_MAX) for i, k in enumerate(k_values)]
    if len(set(ks)) != len(ks):
        raise DistillRecipeError(ERROR_INVALID_INPUT, "k_values must contain unique loop counts")
    ratios = [_require_int(r, f"target_ratios[{i}]", min_value=1, max_value=1000) for i, r in enumerate(target_ratios)]
    qw = _require_bool_free_number(q_weight, "q_weight", min_value=0.0, max_value=1.0)
    uw = _require_bool_free_number(u_weight, "u_weight", min_value=0.0, max_value=1.0)
    if abs((qw + uw) - 1.0) > DEPTH_LADDER_RATIO_SUM_TOL:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"q_weight + u_weight must equal 1.0 (got {qw + uw:.8f})",
        )

    seen_ids: set[str] = set()
    zero_ids: list[str] = []
    perfect_ids: list[str] = []
    retained: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        if not isinstance(item, Mapping):
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"prompts[{idx}] must be an object")
        pid = _validate_identifier(item.get("id"), f"prompts[{idx}].id")
        if pid in seen_ids:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"duplicate prompt id {pid!r}")
        seen_ids.add(pid)
        mean_r = _require_bool_free_number(
            item.get("mean_k1_reward"), f"prompts[{idx}].mean_k1_reward", min_value=0.0, max_value=1.0
        )
        if mean_r <= 0.0:
            zero_ids.append(pid)
            continue
        if mean_r >= 1.0:
            perfect_ids.append(pid)
            continue
        u_raw = item.get("reward_uncertainty")
        rollouts = item.get("rollout_rewards")
        if u_raw is not None:
            u_val = _require_bool_free_number(
                u_raw, f"prompts[{idx}].reward_uncertainty", min_value=0.0, max_value=1.0
            )
        elif rollouts is not None:
            if isinstance(rollouts, (str, bytes)) or not isinstance(rollouts, Sequence) or len(rollouts) == 0:
                raise DistillRecipeError(ERROR_INVALID_INPUT, f"prompts[{idx}].rollout_rewards must be a non-empty list")
            rvals = [
                _require_bool_free_number(v, f"prompts[{idx}].rollout_rewards[{j}]", min_value=0.0, max_value=1.0)
                for j, v in enumerate(rollouts)
            ]
            mu = sum(rvals) / float(len(rvals))
            var = sum((v - mu) ** 2 for v in rvals) / float(len(rvals))
            u_val = min(1.0, max(0.0, 4.0 * var))
        else:
            u_val = min(1.0, max(0.0, 4.0 * mean_r * (1.0 - mean_r)))
        retained.append({"id": pid, "mean_k1_reward": mean_r, "difficulty": 1.0 - mean_r, "u_j": u_val})

    n_ret = len(retained)
    ratio_sum = sum(ratios)
    if n_ret == 0:
        return {
            "schema": "sandrune.grpo_loop_routing.v1",
            "total_prompts": len(prompts),
            "retained_count": 0,
            "filtered_zero_reward_ids": sorted(zero_ids),
            "filtered_perfect_reward_ids": sorted(perfect_ids),
            "k_values": ks,
            "target_ratios": ratios,
            "q_weight": round(qw, 6),
            "u_weight": round(uw, 6),
            "bucket_counts": {str(k): 0 for k in ks},
            "assignments": [],
            "rlvr_hyperparameters": {
                "tis_clip_range": [0.2, 5.0],
                "max_prob_divergence_ratio": 2.0,
                "kl_penalty": 0.0,
            },
        }

    # Rank retained prompts by ascending difficulty (1 - mean_k1_reward) for quantile q_j in [0, 1].
    retained.sort(key=lambda d: (d["difficulty"], d["id"]))
    for rank_i, row in enumerate(retained):
        q_j = 0.0 if n_ret == 1 else float(rank_i) / float(n_ret - 1)
        row["q_j"] = q_j
        row["rho_j"] = qw * q_j + uw * row["u_j"]

    # Allocate exact bucket sizes matching target_ratios using largest-remainder rounding.
    exact = [float(n_ret * r) / float(ratio_sum) for r in ratios]
    counts = [int(math.floor(x)) for x in exact]
    rem = n_ret - sum(counts)
    order = sorted(range(len(ratios)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[:rem]:
        counts[i] += 1

    # Route ascending rho_j across ascending k_values buckets.
    retained.sort(key=lambda d: (d["rho_j"], d["id"]))
    k_order = sorted(range(len(ks)), key=lambda i: ks[i])
    assignments: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {str(k): 0 for k in ks}
    cursor = 0
    for bi in k_order:
        k_val = ks[bi]
        sz = counts[bi]
        for row in retained[cursor : cursor + sz]:
            assignments.append({
                "id": row["id"],
                "assigned_k": k_val,
                "mean_k1_reward": round(row["mean_k1_reward"], 6),
                "q_j": round(row["q_j"], 6),
                "u_j": round(row["u_j"], 6),
                "rho_j": round(row["rho_j"], 6),
            })
            bucket_counts[str(k_val)] += 1
        cursor += sz

    return {
        "schema": "sandrune.grpo_loop_routing.v1",
        "total_prompts": len(prompts),
        "retained_count": n_ret,
        "filtered_zero_reward_ids": sorted(zero_ids),
        "filtered_perfect_reward_ids": sorted(perfect_ids),
        "k_values": ks,
        "target_ratios": ratios,
        "q_weight": round(qw, 6),
        "u_weight": round(uw, 6),
        "bucket_counts": bucket_counts,
        "assignments": assignments,
        "rlvr_hyperparameters": {
            "tis_clip_range": [0.2, 5.0],
            "max_prob_divergence_ratio": 2.0,
            "kl_penalty": 0.0,
        },
    }


def _validate_prob_vector(values: Sequence[Any], name: str) -> list[float]:
    probs: list[float] = []
    for idx, item in enumerate(values):
        p = _require_bool_free_number(item, f"{name}[{idx}]", min_value=0.0, max_value=1.0)
        probs.append(p)
    total = math.fsum(probs)
    if total > 1.0 + PROB_SUM_TOL:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} probabilities sum to {total:.6f} (> 1.0)",
        )
    if total <= 0.0:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{name} must have positive total probability mass",
        )
    return probs


def _align_top_probs(
    teacher_top_probs: Any,
    student_top_probs: Any,
) -> tuple[list[float], list[float], int]:
    if isinstance(teacher_top_probs, Mapping) and isinstance(student_top_probs, Mapping):
        if not teacher_top_probs or not student_top_probs:
            raise DistillRecipeError(
                ERROR_INVALID_INPUT,
                "teacher_top_probs and student_top_probs must not be empty",
            )
        all_keys: list[str] = []
        seen: set[str] = set()
        for src_name, mapping in (
            ("teacher_top_probs", teacher_top_probs),
            ("student_top_probs", student_top_probs),
        ):
            for key in mapping:
                if not isinstance(key, str) or not key or _has_control_chars(key):
                    raise DistillRecipeError(
                        ERROR_INVALID_INPUT,
                        f"{src_name} keys must be non-empty strings without control characters",
                    )
                if key not in seen:
                    seen.add(key)
                    all_keys.append(key)
        all_keys.sort()
        t_raw = [teacher_top_probs.get(k, 0.0) for k in all_keys]
        s_raw = [student_top_probs.get(k, 0.0) for k in all_keys]
        return _validate_prob_vector(t_raw, "teacher_top_probs"), _validate_prob_vector(s_raw, "student_top_probs"), len(all_keys)

    if isinstance(teacher_top_probs, (str, bytes, bytearray)) or not isinstance(teacher_top_probs, Sequence):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "teacher_top_probs must be a sequence or mapping of probabilities",
        )
    if isinstance(student_top_probs, (str, bytes, bytearray)) or not isinstance(student_top_probs, Sequence):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "student_top_probs must be a sequence or mapping of probabilities",
        )
    if not teacher_top_probs or not student_top_probs:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "teacher_top_probs and student_top_probs must not be empty",
        )
    if len(teacher_top_probs) != len(student_top_probs):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"teacher_top_probs length ({len(teacher_top_probs)}) must match student_top_probs length ({len(student_top_probs)})",
        )
    return (
        _validate_prob_vector(teacher_top_probs, "teacher_top_probs"),
        _validate_prob_vector(student_top_probs, "student_top_probs"),
        len(teacher_top_probs),
    )


def evaluate_distillation_checkpoint(
    *,
    teacher_top_probs: Sequence[float] | Mapping[str, float],
    student_top_probs: Sequence[float] | Mapping[str, float],
    teacher_ppl: float,
    student_ppl: float,
    max_kl: float = 0.15,
    max_ppl_delta_pct: float = 3.0,
) -> dict[str, Any]:
    """Evaluate a distilled checkpoint using residual-tail-aware KL and relative PPL delta."""
    t_probs, s_probs, support_k = _align_top_probs(teacher_top_probs, student_top_probs)
    t_ppl = _require_bool_free_number(teacher_ppl, "teacher_ppl", exclusive_min=0.0, max_value=MAX_PPL)
    s_ppl = _require_bool_free_number(student_ppl, "student_ppl", exclusive_min=0.0, max_value=MAX_PPL)
    kl_limit = _require_bool_free_number(max_kl, "max_kl", min_value=0.0, max_value=MAX_KL_THRESH)
    ppl_limit = _require_bool_free_number(
        max_ppl_delta_pct, "max_ppl_delta_pct", min_value=0.0, max_value=MAX_PPL_DELTA_PCT
    )

    t_sum = math.fsum(t_probs)
    s_sum = math.fsum(s_probs)
    t_tail = max(0.0, 1.0 - t_sum)
    s_tail = max(0.0, 1.0 - s_sum)

    # Augment with residual tail bucket whenever either distribution has omitted mass
    # so partial top-k slices can never fake KL=0 via naive renormalization.
    has_tail = (t_tail > 0.0) or (s_tail > 0.0)
    full_p = list(t_probs) + ([t_tail] if has_tail else [])
    full_q = list(s_probs) + ([s_tail] if has_tail else [])

    # Normalize tiny floating-point rounding drift around 1.0 without collapsing genuine tails.
    p_norm = math.fsum(full_p)
    q_norm = math.fsum(full_q)
    full_p = [p / p_norm for p in full_p]
    full_q = [q / q_norm for q in full_q]

    needs_smoothing = any(p > 0.0 and q <= 0.0 for p, q in zip(full_p, full_q))
    if needs_smoothing:
        m = len(full_q)
        uniform_share = KL_SMOOTH_EPS / m
        keep_scale = 1.0 - KL_SMOOTH_EPS
        eval_q = [keep_scale * q + uniform_share for q in full_q]
    else:
        eval_q = full_q

    kl_terms: list[float] = []
    for p, q in zip(full_p, eval_q):
        if p > 0.0:
            kl_terms.append(p * math.log(p / q))
    kl_raw = math.fsum(kl_terms)
    kl_divergence = 0.0 if kl_raw <= 0.0 else kl_raw

    try:
        ppl_delta_pct = ((s_ppl - t_ppl) / t_ppl) * 100.0
    except OverflowError as exc:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "perplexity delta overflows float range",
        ) from exc
    if not math.isfinite(ppl_delta_pct):
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            "perplexity delta must be finite",
        )
    kl_pass = kl_divergence <= kl_limit
    ppl_pass = ppl_delta_pct <= ppl_limit

    failed_gates: list[str] = []
    if not kl_pass:
        failed_gates.append("kl")
    if not ppl_pass:
        failed_gates.append("ppl")

    if not kl_pass:
        verdict = "FAIL_KL"
    elif not ppl_pass:
        verdict = "FAIL_PPL"
    else:
        verdict = "PASS"

    return {
        "schema": SCHEMA,
        "verdict": verdict,
        "passed": verdict == "PASS",
        "failed_gates": failed_gates,
        "kl_divergence": kl_divergence,
        "kl_raw": kl_raw,
        "max_kl": kl_limit,
        "kl_pass": kl_pass,
        "support_k": support_k,
        "teacher_top_mass": t_sum,
        "student_top_mass": s_sum,
        "teacher_residual_tail": t_tail,
        "student_residual_tail": s_tail,
        "tail_mass_delta": abs(t_tail - s_tail),
        "tail_bucket_included": has_tail,
        "smoothed": needs_smoothing,
        "teacher_ppl": t_ppl,
        "student_ppl": s_ppl,
        "ppl_delta_pct": ppl_delta_pct,
        "max_ppl_delta_pct": ppl_limit,
        "ppl_pass": ppl_pass,
    }


def _derive_quantized_path(out_gguf: str, quant_type: str = "Q4_K_M") -> str:
    base, ext = posixpath.splitext(out_gguf.replace("\\", "/"))
    if ext.lower() == ".gguf":
        return f"{base}.{quant_type}.gguf"
    return f"{out_gguf}.{quant_type}.gguf"


def plan_lora_merge_export(
    *,
    base_gguf: str,
    lora_path: str,
    out_gguf: str,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Validate paths strictly and return deterministic plain-argv LoRA merge+quantize steps."""
    safe_base = _validate_safe_path(base_gguf, "base_gguf", reject_symlink=True)
    safe_lora = _validate_safe_path(lora_path, "lora_path", reject_symlink=True)
    safe_out = _validate_safe_path(out_gguf, "out_gguf", reject_symlink=True)
    valid_scale = _require_bool_free_number(
        scale, "scale", exclusive_min=0.0, max_value=MAX_LORA_SCALE
    )

    if valid_scale != 1.0 and (":" in safe_lora or "," in safe_lora):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            "lora_path must not contain ':' or ',' when used with --lora-scaled",
        )

    base_key = _canonical_path_key(safe_base)
    lora_key = _canonical_path_key(safe_lora)
    out_key = _canonical_path_key(safe_out)

    base_real = os.path.realpath(safe_base)
    lora_real = os.path.realpath(safe_lora)
    out_real = os.path.realpath(safe_out)

    if out_key == base_key or out_real == base_real:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            "out_gguf must not overwrite base_gguf",
        )
    if out_key == lora_key or out_real == lora_real:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            "out_gguf must not overwrite lora_path",
        )
    if base_key == lora_key or base_real == lora_real:
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            "base_gguf and lora_path must be distinct files",
        )

    if valid_scale == 1.0:
        merge_argv = ["llama-export-lora", "-m", safe_base, "--lora", safe_lora, "-o", safe_out]
    else:
        merge_argv = [
            "llama-export-lora",
            "-m",
            safe_base,
            "--lora-scaled",
            f"{safe_lora}:{valid_scale:.6g}",
            "-o",
            safe_out,
        ]

    quant_type = "Q4_K_M"
    quant_out = _derive_quantized_path(safe_out, quant_type)
    safe_quant = _validate_safe_path(quant_out, "quantized_out_gguf", reject_symlink=True)
    quant_key = _canonical_path_key(safe_quant)
    quant_real = os.path.realpath(safe_quant)
    if quant_key in (base_key, lora_key) or quant_real in (base_real, lora_real):
        raise DistillRecipeError(
            ERROR_INVALID_PATH,
            "quantized_out_gguf must not overwrite base_gguf or lora_path",
        )
    quant_argv = ["llama-quantize", safe_out, safe_quant, quant_type]

    return {
        "schema": SCHEMA,
        "base_gguf": safe_base,
        "lora_path": safe_lora,
        "out_gguf": safe_out,
        "quantized_out_gguf": safe_quant,
        "quant_type": quant_type,
        "scale": valid_scale,
        "steps": [
            {
                "step": "merge_lora",
                "shell": False,
                "argv": merge_argv,
            },
            {
                "step": "quantize_merged",
                "shell": False,
                "argv": quant_argv,
            },
        ],
    }


def _infer_loop_layer_and_role(name: str, entry: Mapping[str, Any]) -> tuple[int, str]:
    layer = entry.get("layer")
    if layer is None:
        m = _LOOP_LAYER_RE.match(name)
        layer = int(m.group(1)) if m else 0
    elif isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"invalid layer for tensor {name!r}: {layer!r}")
    role = entry.get("role")
    if role is not None:
        if not isinstance(role, str) or role not in _LOOP_ROLE_MULTIPLIERS:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"invalid role for tensor {name!r}: {role!r}")
        return int(layer), role
    if "ffn_gate" in name:
        return int(layer), "ffn_gate"
    if "ffn_up" in name:
        return int(layer), "ffn_up"
    if "ffn_down" in name:
        return int(layer), "ffn_down"
    if "attn_output" in name or "attn_o" in name:
        return int(layer), "attn_o"
    if "attn_q" in name:
        return int(layer), "attn_q"
    if "attn_k" in name:
        return int(layer), "attn_k"
    if "attn_v" in name:
        return int(layer), "attn_v"
    if "norm" in name:
        return int(layer), "norm"
    return int(layer), "other"


def plan_loop_weight_lock(
    tensors: Sequence[Mapping[str, Any]],
    *,
    loop_passes: int = 3,
    spectral_gain: float = 1.15,
    lock_fraction: float = 0.05,
    mode: str = "lock_and_entangle",
) -> dict[str, Any]:
    """Plan deterministic zero-LLM weight locks for recurrent looped Transformers (arXiv:2612.35476)."""
    if isinstance(loop_passes, bool) or not isinstance(loop_passes, int) or not (2 <= loop_passes <= 32):
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"loop_passes must be an integer in [2, 32] (got {loop_passes!r})")
    if isinstance(spectral_gain, bool) or not isinstance(spectral_gain, (int, float)) or not math.isfinite(float(spectral_gain)) or float(spectral_gain) <= 0.0:
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"spectral_gain must be finite and > 0 (got {spectral_gain!r})")
    if isinstance(lock_fraction, bool) or not isinstance(lock_fraction, (int, float)) or not math.isfinite(float(lock_fraction)) or not (0.0 < float(lock_fraction) <= 0.50):
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"lock_fraction must be in (0.0, 0.50] (got {lock_fraction!r})")
    if mode not in LOOP_LOCK_MODES:
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"mode must be one of {LOOP_LOCK_MODES} (got {mode!r})")
    if not isinstance(tensors, Sequence) or isinstance(tensors, (str, bytes)) or not tensors:
        raise DistillRecipeError(ERROR_INVALID_INPUT, "tensors must be a non-empty list of objects")

    rho = float(spectral_gain)
    amplification = sum(rho ** t for t in range(loop_passes))
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    total_params = 0

    for idx, raw in enumerate(tensors):
        if not isinstance(raw, Mapping):
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"tensors[{idx}] must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"tensors[{idx}].name must be a non-empty string")
        if name in seen_names:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"duplicate tensor name {name!r}")
        seen_names.add(name)
        n_params = raw.get("n_params")
        if isinstance(n_params, bool) or not isinstance(n_params, int) or n_params <= 0:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"tensors[{idx}].n_params must be a positive integer")
        readability = raw.get("readability", 1.0)
        if isinstance(readability, bool) or not isinstance(readability, (int, float)) or not math.isfinite(float(readability)) or float(readability) < 0.0:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"tensors[{idx}].readability must be finite and >= 0")
        layer, role = _infer_loop_layer_and_role(name, raw)
        mult = _LOOP_ROLE_MULTIPLIERS[role]
        score = float(readability) * amplification * mult
        total_params += n_params
        items.append({
            "name": name,
            "layer": layer,
            "role": role,
            "n_params": n_params,
            "readability": float(readability),
            "role_multiplier": mult,
            "score": score,
        })

    budget_params = max(1, int(math.floor(total_params * float(lock_fraction))))
    by_layer_role: dict[tuple[int, str], dict[str, Any]] = {}
    for it in items:
        if it["role"] in ("ffn_gate", "ffn_up"):
            by_layer_role[(it["layer"], it["role"])] = it

    ranked = sorted(items, key=lambda x: (-x["score"], x["name"]))
    allocated: dict[str, int] = {}
    entangled_reason: dict[str, bool] = {}
    remaining = budget_params
    coupled_swiglu_pairs: list[list[str]] = []

    if mode == "lock_and_entangle":
        visited: set[str] = set()
        for it in ranked:
            if remaining <= 0:
                break
            name = it["name"]
            if name in visited:
                continue
            partner_role = "ffn_up" if it["role"] == "ffn_gate" else ("ffn_gate" if it["role"] == "ffn_up" else None)
            partner = by_layer_role.get((it["layer"], partner_role)) if partner_role else None
            if partner is not None and partner["name"] not in visited and remaining >= 2:
                pair_share = min(remaining, max(2, min(it["n_params"] + partner["n_params"], max(2, int(round(budget_params * 0.5))))))
                half = max(1, pair_share // 2)
                alloc_a = min(it["n_params"], half)
                alloc_b = min(partner["n_params"], min(remaining - alloc_a, pair_share - alloc_a))
                if alloc_b == 0 and alloc_a >= 2:
                    alloc_a -= 1
                    alloc_b = 1
                if alloc_a > 0 and alloc_b > 0:
                    allocated[name] = alloc_a
                    allocated[partner["name"]] = alloc_b
                    entangled_reason[name] = True
                    entangled_reason[partner["name"]] = True
                    remaining -= alloc_a + alloc_b
                    visited.add(name)
                    visited.add(partner["name"])
                    coupled_swiglu_pairs.append(sorted([name, partner["name"]]))
                    continue
            take = min(remaining, it["n_params"])
            if take > 0:
                allocated[name] = take
                entangled_reason[name] = False
                remaining -= take
                visited.add(name)
    else:
        for it in ranked:
            if remaining <= 0:
                break
            take = min(remaining, it["n_params"])
            if take > 0:
                allocated[it["name"]] = take
                entangled_reason[it["name"]] = False
                remaining -= take

    locked_entries: list[dict[str, Any]] = []
    locked_params = 0
    for it in ranked:
        cnt = allocated.get(it["name"], 0)
        if cnt <= 0:
            continue
        locked_params += cnt
        entry: dict[str, Any] = {
            "name": it["name"],
            "layer": it["layer"],
            "role": it["role"],
            "locked_params": cnt,
            "tensor_params": it["n_params"],
            "tensor_lock_fraction": round(cnt / float(it["n_params"]), 6),
            "score": round(it["score"], 6),
            "entangled_pair": bool(entangled_reason.get(it["name"], False)),
        }
        if mode == "lock_and_reinforce":
            entry["reinforcement_weight"] = round(amplification, 6)
        locked_entries.append(entry)

    body: dict[str, Any] = {
        "schema": LOOP_LOCK_SCHEMA,
        "loop_passes": loop_passes,
        "spectral_gain": round(rho, 6),
        "amplification_factor": round(amplification, 6),
        "mode": mode,
        "target_lock_fraction": round(float(lock_fraction), 6),
        "actual_lock_fraction": round(locked_params / float(total_params), 6),
        "total_params": total_params,
        "locked_params": locked_params,
        "coupled_swiglu_pairs": coupled_swiglu_pairs,
        "locked_entries": locked_entries,
    }
    digest = hashlib.sha256(dumps_strict_json(body, indent=None).encode("utf-8")).hexdigest()
    body["sha256"] = digest
    return body


def _require_mapping_payload(data: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise DistillRecipeError(
            ERROR_INVALID_JSON,
            f"{ctx} JSON must be an object (got {type(data).__name__})",
        )
    return data


def _require_key(obj: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in obj:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"{ctx} missing required field {key!r}",
        )
    return obj[key]


def _parse_cli_number(raw: str, name: str) -> float:
    try:
        val = float(raw)
    except (ValueError, OverflowError) as exc:
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"invalid {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"{name} must be finite (got {raw!r})")
    return val


def _parse_cli_int(raw: str, name: str) -> int:
    try:
        val = int(raw, 10)
    except ValueError as exc:
        raise DistillRecipeError(ERROR_INVALID_INPUT, f"invalid integer for {name}: {raw!r}") from exc
    return val


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise DistillRecipeError(ERROR_INVALID_INPUT, message)


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="distill_recipes",
        description="QT-11 distillation, drafter, kloop, and LoRA merge recipe planner",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_recipe = sub.add_parser("recipe", help="Build a distillation/adapter/merge recipe")
    p_recipe.add_argument("--input", dest="input_path", default=None)
    p_recipe.add_argument("--family", default=None)
    p_recipe.add_argument("--teacher-id", default=None)
    p_recipe.add_argument("--student-id", default=None)
    p_recipe.add_argument("--teacher-params-b", default=None)
    p_recipe.add_argument("--student-params-b", default=None)
    p_recipe.add_argument("--vram-gib", default=None)
    p_recipe.add_argument("--seq-len", default="4096")
    p_recipe.add_argument("--temperature", default="2.0")
    p_recipe.add_argument("--alpha-kl", default="0.7")
    p_recipe.add_argument("--lora-rank", default="16")
    p_recipe.add_argument("--dataset-tokens-m", default="50.0")
    p_recipe.add_argument("--output-dir", default="./out")
    p_recipe.add_argument("--lr-schedule", default="cosine")
    p_recipe.add_argument("--on-policy-ratio", default="0.0")
    p_recipe.add_argument("--think-mix-ratio", default=None)
    p_recipe.add_argument("--preference-loss", default="none")
    p_recipe.add_argument("--z-loss-weight", default="0.0")
    p_recipe.add_argument("--allow-embed-weight-decay", action="store_true")
    p_recipe.add_argument("--k-max", default=str(DEFAULT_DEPTH_LADDER_K_MAX))
    p_recipe.add_argument("--unfreeze-top-k-anchor", action="store_true")
    p_recipe.add_argument("--allow-unfrozen-top-k-anchor", action="store_true")
    p_recipe.add_argument("--math-code-ratio", default=str(DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO))
    p_recipe.add_argument("--if-tool-schema-ratio", default=str(DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO))
    p_recipe.add_argument("--k1-rank-override-ratio", default=str(DEFAULT_K1_RANK_OVERRIDE_RATIO))
    p_recipe.add_argument("--depth-ladder-full-param", action="store_true")
    p_recipe.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="Evaluate a distillation checkpoint")
    p_eval.add_argument("--input", dest="input_path", required=True)
    p_eval.add_argument("--json", action="store_true")

    p_merge = sub.add_parser("merge", help="Plan a LoRA merge and GGUF export")
    p_merge.add_argument("--input", dest="input_path", default=None)
    p_merge.add_argument("--base-gguf", default=None)
    p_merge.add_argument("--lora-path", default=None)
    p_merge.add_argument("--out-gguf", default=None)
    p_merge.add_argument("--scale", default="1.0")
    p_merge.add_argument("--json", action="store_true")

    p_lock = sub.add_parser("lock", help="Plan deterministic loop Transformer weight locks (arXiv:2612.35476)")
    p_lock.add_argument("--in-json", dest="in_json", required=True)
    p_lock.add_argument("--loop-passes", default="3")
    p_lock.add_argument("--spectral-gain", default="1.15")
    p_lock.add_argument("--lock-fraction", default="0.05")
    p_lock.add_argument("--mode", default="lock_and_entangle")
    p_lock.add_argument("--json", action="store_true")

    p_grpo = sub.add_parser("grpo-route", help="Route prompts across k=1..K for async GRPO RLVR using rho_j = q_weight*q_j + u_weight*u_j")
    p_grpo.add_argument("--input", dest="input_path", required=True)
    p_grpo.add_argument("--json", action="store_true")

    return parser


def _run_recipe_cmd(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_path is not None:
        obj = _require_mapping_payload(load_strict_json_file(args.input_path), "recipe")
        return build_distillation_recipe(
            _require_key(obj, "family", "recipe"),
            teacher_id=_require_key(obj, "teacher_id", "recipe"),
            student_id=_require_key(obj, "student_id", "recipe"),
            teacher_params_b=_require_key(obj, "teacher_params_b", "recipe"),
            student_params_b=_require_key(obj, "student_params_b", "recipe"),
            vram_gib=_require_key(obj, "vram_gib", "recipe"),
            seq_len=obj.get("seq_len", 4096),
            temperature=obj.get("temperature", 2.0),
            alpha_kl=obj.get("alpha_kl", 0.7),
            lora_rank=obj.get("lora_rank", 16),
            dataset_tokens_m=obj.get("dataset_tokens_m", 50.0),
            output_dir=obj.get("output_dir", "./out"),
            lr_schedule=obj.get("lr_schedule", "cosine"),
            on_policy_ratio=obj.get("on_policy_ratio", 0.0),
            think_mix_ratio=obj.get("think_mix_ratio", None),
            preference_loss=obj.get("preference_loss", "none"),
            z_loss_weight=obj.get("z_loss_weight", 0.0),
            exclude_embed_weight_decay=obj.get("exclude_embed_weight_decay", True),
            k_max=obj.get("k_max", DEFAULT_DEPTH_LADDER_K_MAX),
            freeze_top_k_anchor=obj.get("freeze_top_k_anchor", True),
            allow_unfrozen_top_k_anchor=obj.get("allow_unfrozen_top_k_anchor", False),
            math_code_ratio=obj.get("math_code_ratio", DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO),
            if_tool_schema_ratio=obj.get("if_tool_schema_ratio", DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO),
            k1_rank_override_ratio=obj.get("k1_rank_override_ratio", DEFAULT_K1_RANK_OVERRIDE_RATIO),
            depth_ladder_full_param=obj.get("depth_ladder_full_param", False),
        )
    missing = [
        flag for flag, val in (
            ("--family", args.family),
            ("--teacher-id", args.teacher_id),
            ("--student-id", args.student_id),
            ("--teacher-params-b", args.teacher_params_b),
            ("--student-params-b", args.student_params_b),
            ("--vram-gib", args.vram_gib),
        )
        if val is None
    ]
    if missing:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"missing required argument(s): {', '.join(missing)}",
        )
    return build_distillation_recipe(
        args.family,
        teacher_id=args.teacher_id,
        student_id=args.student_id,
        teacher_params_b=_parse_cli_number(args.teacher_params_b, "teacher_params_b"),
        student_params_b=_parse_cli_number(args.student_params_b, "student_params_b"),
        vram_gib=_parse_cli_number(args.vram_gib, "vram_gib"),
        seq_len=_parse_cli_int(args.seq_len, "seq_len"),
        temperature=_parse_cli_number(args.temperature, "temperature"),
        alpha_kl=_parse_cli_number(args.alpha_kl, "alpha_kl"),
        lora_rank=_parse_cli_int(args.lora_rank, "lora_rank"),
        dataset_tokens_m=_parse_cli_number(args.dataset_tokens_m, "dataset_tokens_m"),
        output_dir=args.output_dir,
        lr_schedule=args.lr_schedule,
        on_policy_ratio=_parse_cli_number(args.on_policy_ratio, "on_policy_ratio"),
        think_mix_ratio=(
            _parse_cli_number(args.think_mix_ratio, "think_mix_ratio")
            if args.think_mix_ratio is not None
            else None
        ),
        preference_loss=args.preference_loss,
        z_loss_weight=_parse_cli_number(args.z_loss_weight, "z_loss_weight"),
        exclude_embed_weight_decay=not bool(args.allow_embed_weight_decay),
        k_max=_parse_cli_int(args.k_max, "k_max"),
        freeze_top_k_anchor=not bool(args.unfreeze_top_k_anchor),
        allow_unfrozen_top_k_anchor=bool(args.allow_unfrozen_top_k_anchor),
        math_code_ratio=_parse_cli_number(args.math_code_ratio, "math_code_ratio"),
        if_tool_schema_ratio=_parse_cli_number(args.if_tool_schema_ratio, "if_tool_schema_ratio"),
        k1_rank_override_ratio=_parse_cli_number(args.k1_rank_override_ratio, "k1_rank_override_ratio"),
        depth_ladder_full_param=bool(args.depth_ladder_full_param),
    )


def _run_eval_cmd(args: argparse.Namespace) -> dict[str, Any]:
    obj = _require_mapping_payload(load_strict_json_file(args.input_path), "eval")
    return evaluate_distillation_checkpoint(
        teacher_top_probs=_require_key(obj, "teacher_top_probs", "eval"),
        student_top_probs=_require_key(obj, "student_top_probs", "eval"),
        teacher_ppl=_require_key(obj, "teacher_ppl", "eval"),
        student_ppl=_require_key(obj, "student_ppl", "eval"),
        max_kl=obj.get("max_kl", 0.15),
        max_ppl_delta_pct=obj.get("max_ppl_delta_pct", 3.0),
    )


def _run_merge_cmd(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_path is not None:
        obj = _require_mapping_payload(load_strict_json_file(args.input_path), "merge")
        return plan_lora_merge_export(
            base_gguf=_require_key(obj, "base_gguf", "merge"),
            lora_path=_require_key(obj, "lora_path", "merge"),
            out_gguf=_require_key(obj, "out_gguf", "merge"),
            scale=obj.get("scale", 1.0),
        )
    missing = [
        flag for flag, val in (
            ("--base-gguf", args.base_gguf),
            ("--lora-path", args.lora_path),
            ("--out-gguf", args.out_gguf),
        )
        if val is None
    ]
    if missing:
        raise DistillRecipeError(
            ERROR_INVALID_INPUT,
            f"missing required argument(s): {', '.join(missing)}",
        )
    return plan_lora_merge_export(
        base_gguf=args.base_gguf,
        lora_path=args.lora_path,
        out_gguf=args.out_gguf,
        scale=_parse_cli_number(args.scale, "scale"),
    )


def _run_lock_cmd(args: argparse.Namespace) -> dict[str, Any]:
    raw = load_strict_json_file(args.in_json)
    if isinstance(raw, list):
        tensors: Any = raw
    elif isinstance(raw, Mapping) and "tensors" in raw:
        tensors = raw["tensors"]
    else:
        raise DistillRecipeError(ERROR_INVALID_INPUT, "lock input JSON must be a list or an object with 'tensors'")
    return plan_loop_weight_lock(
        tensors,
        loop_passes=_parse_cli_int(args.loop_passes, "loop_passes"),
        spectral_gain=_parse_cli_number(args.spectral_gain, "spectral_gain"),
        lock_fraction=_parse_cli_number(args.lock_fraction, "lock_fraction"),
        mode=args.mode,
    )


def _run_grpo_route_cmd(args: argparse.Namespace) -> dict[str, Any]:
    raw = load_strict_json_file(args.input_path)
    if isinstance(raw, list):
        return plan_grpo_loop_routing(raw)
    if not isinstance(raw, Mapping) or "prompts" not in raw:
        raise DistillRecipeError(ERROR_INVALID_INPUT, "grpo-route input JSON must be a list or an object with 'prompts'")
    return plan_grpo_loop_routing(
        raw["prompts"],
        k_values=raw.get("k_values", (1, 2, 3, 4)),
        target_ratios=raw.get("target_ratios", (4, 1, 1, 1)),
        q_weight=raw.get("q_weight", 0.3),
        u_weight=raw.get("u_weight", 0.7),
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        parser = _build_parser()
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "recipe":
            result = _run_recipe_cmd(args)
        elif args.command == "eval":
            result = _run_eval_cmd(args)
        elif args.command == "merge":
            result = _run_merge_cmd(args)
        elif args.command == "lock":
            result = _run_lock_cmd(args)
        elif args.command == "grpo-route":
            result = _run_grpo_route_cmd(args)
        else:
            raise DistillRecipeError(ERROR_INVALID_INPUT, f"unknown command {args.command!r}")

        if args.json:
            print(dumps_strict_json(result))
        elif args.command == "recipe":
            vb = result["vram_budget"]
            print(
                f"schema={result['schema']} family={result['family']} "
                f"strategy={vb['strategy']} total_vram_gib={vb['total_vram_gib']} "
                f"budget_gib={vb['budget_vram_gib']} offline_cache={vb['offline_teacher_logit_cache']}"
            )
        elif args.command == "eval":
            print(
                f"schema={result['schema']} verdict={result['verdict']} "
                f"kl={result['kl_divergence']:.6f} ppl_delta_pct={result['ppl_delta_pct']:.4f}"
            )
        elif args.command == "lock":
            print(
                f"schema={result['schema']} mode={result['mode']} "
                f"loop_passes={result['loop_passes']} locked={result['locked_params']}/{result['total_params']} "
                f"({result['actual_lock_fraction']:.4f}) pairs={len(result['coupled_swiglu_pairs'])}"
            )
        elif args.command == "grpo-route":
            print(
                f"schema={result['schema']} retained={result['retained_count']}/{result['total_prompts']} "
                f"buckets={json.dumps(result['bucket_counts'], sort_keys=True)}"
            )
        else:
            print(
                f"schema={result['schema']} scale={result['scale']} "
                f"out_gguf={result['out_gguf']} steps={len(result['steps'])}"
            )
        return 0
    except DistillRecipeError as exc:
        print(f"ERROR: {_single_line(str(exc))}", file=sys.stderr)
        return 2
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, RecursionError) as exc:
        print(f"ERROR: {_single_line(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
