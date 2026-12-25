#!/usr/bin/env python3
"""QT-11 Distillation & Adapter Training Recipe Planner for SandRunes."""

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

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.distill_recipes_qt11.v1"
LOOP_LOCK_SCHEMA = "sandrune.loop_weight_lock.v1"
LOOP_LOCK_MODES: tuple[str, ...] = ("lock_and_entangle", "lock_and_reinforce")
_LOOP_LAYER_RE = re.compile(r"^blk\.(\d+)\.")
_LOOP_ROLE_MULTIPLIERS: dict[str, float] = dict(_pb.load_planner_catalog("distill_recipes.loop_role_multipliers"))

ERROR_INVALID_INPUT = "INVALID_INPUT"
ERROR_INVALID_JSON = "INVALID_JSON"
ERROR_INVALID_PATH = "INVALID_PATH"
ERROR_INFEASIBLE_TRAINING_VRAM = "INFEASIBLE_TRAINING_VRAM"

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    k: {**v, "target_modules": tuple(v["target_modules"])}
    for k, v in _pb.load_planner_catalog("distill_recipes.family_specs").items()
}
RECIPE_FAMILIES: tuple[str, ...] = tuple(FAMILY_SPECS)

GIB_BYTES = float(1024 * 1024 * 1024)
MIN_PARAMS_B, MAX_PARAMS_B = 1e-6, 1e6
MAX_VRAM_GIB = MAX_TEMPERATURE = MAX_DATASET_TOKENS_M = 1e6
MAX_PPL = MAX_KL_THRESH = MAX_PPL_DELTA_PCT = MAX_LORA_SCALE = 1e6
MAX_SEQ_LEN, MAX_LORA_RANK, MAX_JSON_DEPTH = 1_048_576, 1024, 64
MAX_JSON_FILE_BYTES = 16 * 1024 * 1024
BYTES_PER_PARAM_FP16, BYTES_PER_PARAM_Q4 = 2.0, 0.5625
BYTES_PER_PARAM_GRAD_FP16, BYTES_PER_PARAM_ADAMW_FP32 = 2.0, 12.0
WORKSPACE_OVERHEAD_GIB, MERGE_WORKSPACE_OVERHEAD_GIB = 0.5, 0.25
GRAD_CKPT_ACT_FACTOR, ACT_COEFF_GIB = 0.28, 0.85
OFFLINE_CACHE_TOPK, OFFLINE_CACHE_BYTES_PER_ENTRY = 64, 6
PROB_SUM_TOL, KL_SMOOTH_EPS = 1e-6, 1e-12
UTF8_BOM_BYTES, UTF8_BOM_STR = b"\xef\xbb\xbf", "\ufeff"
LR_SCHEDULES: tuple[str, ...] = ("cosine", "wsd", "wsd_1sqrt")
PREFERENCE_LOSSES: tuple[str, ...] = ("none", "dpo", "apo_zero", "apo_down")
DEFAULT_WSD_WARMUP_RATIO, DEFAULT_WSD_DECAY_RATIO, DEFAULT_Z_LOSS_WEIGHT = 0.05, 0.15, 1e-4
DEFAULT_DEPTH_LADDER_K_MAX, MIN_DEPTH_LADDER_K_MAX, MAX_DEPTH_LADDER_K_MAX = 4, 2, 16
DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO, DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO = 0.80, 0.20
MIN_DEPTH_LADDER_IF_TOOL_RATIO, DEFAULT_K1_RANK_OVERRIDE_RATIO = 0.15, 0.10
RECOMMENDED_K1_RANK_OVERRIDE_RANGE: tuple[float, float] = (0.10, 0.15)
DEPTH_LADDER_RATIO_SUM_TOL = 1e-6


def _single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


class DistillRecipeError(ValueError):
    """Fail-closed exception carrying a stable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code).strip() or ERROR_INVALID_INPUT
        self.message = _single_line(str(message))
        super().__init__(f"{self.code}: {self.message}")


def _err(code: str, msg: str) -> DistillRecipeError:
    return DistillRecipeError(code, msg)


def _require_bool_free_number(
    value: Any, name: str, *, min_value: float | None = None,
    exclusive_min: float | None = None, max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _err(ERROR_INVALID_INPUT, f"{name} must be a finite real number (got {type(value).__name__})")
    try:
        result = float(value)
    except OverflowError as exc:
        raise _err(ERROR_INVALID_INPUT, f"{name} overflows float range") from exc
    if not math.isfinite(result):
        raise _err(ERROR_INVALID_INPUT, f"{name} must be finite (got {result!r})")
    if exclusive_min is not None and result <= exclusive_min:
        raise _err(ERROR_INVALID_INPUT, f"{name} must be > {exclusive_min} (got {result!r})")
    if min_value is not None and result < min_value:
        raise _err(ERROR_INVALID_INPUT, f"{name} must be >= {min_value} (got {result!r})")
    if max_value is not None and result > max_value:
        raise _err(ERROR_INVALID_INPUT, f"{name} must be <= {max_value} (got {result!r})")
    return result


def _require_int(value: Any, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _err(ERROR_INVALID_INPUT, f"{name} must be an integer (got {type(value).__name__})")
    if min_value is not None and value < min_value:
        raise _err(ERROR_INVALID_INPUT, f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise _err(ERROR_INVALID_INPUT, f"{name} must be <= {max_value} (got {value})")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise _err(ERROR_INVALID_INPUT, f"{name} must be a bool (got {type(value).__name__})")
    return value


def _validate_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _err(ERROR_INVALID_INPUT, f"{name} must be a non-empty string")
    if _pb.has_control_chars(value) or value.startswith("-") or any(p == ".." for p in value.replace("\\", "/").split("/")):
        raise _err(ERROR_INVALID_INPUT, f"{name} contains forbidden chars, leading '-', or '..'")
    return value


def _check_no_symlink_components(path_str: str, name: str) -> None:
    is_abs = os.path.isabs(path_str)
    parts = os.path.normpath(path_str).split(os.sep)
    current = os.sep if is_abs else ""
    for part in [p for p in parts if p and (is_abs or p != ".")]:
        current = os.path.join(current, part) if current else part
        if os.path.islink(current):
            raise _err(ERROR_INVALID_PATH, f"{name} must not traverse or target a symlink ({current})")


def _validate_safe_path(value: Any, name: str, *, reject_symlink: bool = True) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _err(ERROR_INVALID_PATH, f"{name} must be a non-empty path string")
    if _pb.has_control_chars(value) or value.startswith("-"):
        raise _err(ERROR_INVALID_PATH, f"{name} contains control characters or leading '-'")
    raw_parts = value.replace("\\", "/").split("/")
    if any(p == ".." for p in raw_parts):
        raise _err(ERROR_INVALID_PATH, f"{name} must not contain path traversal '..'")
    non_empty = [p for p in raw_parts if p]
    if not non_empty or non_empty[-1] in (".", ".."):
        raise _err(ERROR_INVALID_PATH, f"{name} must not end with '.' or '..'")
    stripped = [p for p in non_empty if p != "."]
    if not stripped or stripped[-1].startswith("-"):
        raise _err(ERROR_INVALID_PATH, f"{name} must resolve to a concrete path not starting with '-'")
    if reject_symlink:
        _check_no_symlink_components(value, name)
    return value


def _canonical_path_key(path_str: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path_str)))


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise _err(ERROR_INVALID_JSON, f"duplicate JSON key {key!r}")
        obj[key] = val
    return obj


def _strict_parse_float(raw: str) -> float:
    try:
        value = float(raw)
    except OverflowError as exc:
        raise _err(ERROR_INVALID_JSON, f"JSON float overflows range: {raw!r}") from exc
    if not math.isfinite(value):
        raise _err(ERROR_INVALID_JSON, f"non-finite JSON float rejected: {raw!r}")
    return value


def _strict_parse_constant(token: str) -> Any:
    raise _err(ERROR_INVALID_JSON, f"non-standard JSON constant rejected: {token!r}")


def _check_json_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    depth, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            in_str, esc = (False, False) if (not esc and ch == '"') else (True, not esc and ch == "\\")
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise _err(ERROR_INVALID_JSON, f"JSON nesting exceeds max depth {max_depth}")
        elif ch in "}]" and depth > 0:
            depth -= 1


def loads_strict_json(raw: str | bytes | bytearray) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(UTF8_BOM_BYTES):
            raise _err(ERROR_INVALID_JSON, "UTF-8 BOM is not allowed")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _err(ERROR_INVALID_JSON, f"invalid UTF-8: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
        if text.startswith(UTF8_BOM_STR):
            raise _err(ERROR_INVALID_JSON, "UTF-8 BOM is not allowed")
    else:
        raise _err(ERROR_INVALID_JSON, f"JSON input must be str or bytes (got {type(raw).__name__})")
    if not text.strip():
        raise _err(ERROR_INVALID_JSON, "empty JSON input")
    _check_json_depth(text)
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys_hook, parse_float=_strict_parse_float, parse_constant=_strict_parse_constant)
    except DistillRecipeError:
        raise
    except RecursionError as exc:
        raise _err(ERROR_INVALID_JSON, "JSON nesting exceeds recursion limit") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise _err(ERROR_INVALID_JSON, f"malformed JSON: {exc}") from exc


def load_strict_json_file(path: str) -> Any:
    safe_path = _validate_safe_path(path, "input_path", reject_symlink=True)
    flags = os.O_RDONLY | (os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0)
    try:
        fd = os.open(safe_path, flags)
    except OSError as exc:
        raise _err(ERROR_INVALID_PATH, f"cannot open input file {safe_path}: {exc}") from exc
    try:
        if os.fstat(fd).st_size > MAX_JSON_FILE_BYTES:
            raise _err(ERROR_INVALID_JSON, f"input file exceeds {MAX_JSON_FILE_BYTES} byte limit")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read(MAX_JSON_FILE_BYTES + 1)
    except DistillRecipeError:
        raise
    except OSError as exc:
        raise _err(ERROR_INVALID_PATH, f"cannot read input file {safe_path}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw_bytes) > MAX_JSON_FILE_BYTES:
        raise _err(ERROR_INVALID_JSON, f"input file exceeds {MAX_JSON_FILE_BYTES} byte limit")
    return loads_strict_json(raw_bytes)


def dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    try:
        return _pb.dumps_strict_json(payload, indent=indent, sort_keys=True, ensure_ascii=True)
    except (TypeError, ValueError, RecursionError) as exc:
        raise _err(ERROR_INVALID_JSON, f"cannot serialize strict JSON: {exc}") from exc


def _params_b_to_gib(params_b: float, bytes_per_param: float) -> float:
    return (params_b * 1e9 * bytes_per_param) / GIB_BYTES


def _estimate_trainable_params_b(student_params_b: float, lora_rank: int) -> tuple[float, float]:
    d_model = max(512.0, min(16384.0, 1024.0 * math.sqrt(student_params_b * 2.0)))
    frac = min(0.25, max(0.001, (2.0 * lora_rank) / d_model))
    return student_params_b * frac, frac


def _estimate_activation_gib(student_params_b: float, seq_len: int, grad_ckpt: bool) -> float:
    base = ACT_COEFF_GIB * (seq_len / 1024.0) * math.sqrt(max(student_params_b, 0.05))
    return base * GRAD_CKPT_ACT_FACTOR if grad_ckpt else base


def _finalize_candidate(cand: dict[str, Any], vram_gib: float) -> dict[str, Any]:
    raw_total = cand.pop("_raw_total_gib")
    cand.update({"budget_vram_gib": round(vram_gib, 4), "headroom_gib": round(vram_gib - raw_total, 4), "fits_vram": raw_total <= vram_gib})
    return cand


def _build_vram_candidate(
    *, strategy: str, teacher_mode: str, teacher_params_b: float, student_params_b: float,
    student_precision: str, lora_rank: int, seq_len: int, gradient_checkpointing: bool,
    dataset_tokens_m: float, k_max: int = 0, full_param: bool = False, freeze_top_k_anchor: bool = True,
) -> dict[str, Any]:
    student_vram = _params_b_to_gib(student_params_b, BYTES_PER_PARAM_FP16 if student_precision == "fp16" else BYTES_PER_PARAM_Q4)
    is_dl = k_max > 0
    if is_dl:
        teacher_vram = _params_b_to_gib(student_params_b, BYTES_PER_PARAM_FP16) if (full_param and freeze_top_k_anchor) else 0.0
        trainable_b, lora_frac = (student_params_b, 1.0) if full_param else _estimate_trainable_params_b(student_params_b, lora_rank)
        lora_w = 0.0 if full_param else _params_b_to_gib(trainable_b, BYTES_PER_PARAM_FP16)
        rollout_act = ACT_COEFF_GIB * 0.25 * (seq_len / 1024.0) * math.sqrt(max(student_params_b, 0.05)) * (k_max / 4.0)
        act_vram = _estimate_activation_gib(student_params_b, seq_len, gradient_checkpointing) + rollout_act
        uses_cache = False
    else:
        teacher_vram = _params_b_to_gib(teacher_params_b, BYTES_PER_PARAM_FP16 if teacher_mode == "online_fp16" else BYTES_PER_PARAM_Q4) if teacher_mode.startswith("online_") else 0.0
        trainable_b, lora_frac = _estimate_trainable_params_b(student_params_b, lora_rank)
        lora_w = _params_b_to_gib(trainable_b, BYTES_PER_PARAM_FP16)
        rollout_act = 0.0
        act_vram = _estimate_activation_gib(student_params_b, seq_len, gradient_checkpointing)
        uses_cache = teacher_mode == "offline_logit_cache"
    grad_vram = _params_b_to_gib(trainable_b, BYTES_PER_PARAM_GRAD_FP16)
    opt_vram = _params_b_to_gib(trainable_b, BYTES_PER_PARAM_ADAMW_FP32)
    total = teacher_vram + student_vram + lora_w + grad_vram + opt_vram + act_vram + WORKSPACE_OVERHEAD_GIB
    out = {
        "strategy": strategy, "teacher_mode": teacher_mode, "student_precision": student_precision,
        "gradient_checkpointing": gradient_checkpointing, "offline_teacher_logit_cache": uses_cache,
        "offline_cache_topk": OFFLINE_CACHE_TOPK if uses_cache else 0,
        "offline_cache_disk_gib": round((dataset_tokens_m * 1e6 * OFFLINE_CACHE_TOPK * OFFLINE_CACHE_BYTES_PER_ENTRY) / GIB_BYTES, 4) if uses_cache else 0.0,
        "trainable_params_b": round(trainable_b, 6), "lora_trainable_fraction": round(lora_frac, 6),
        "teacher_vram_gib": round(teacher_vram, 4), "student_vram_gib": round(student_vram, 4),
        "lora_weights_gib": round(lora_w, 4), "gradients_gib": round(grad_vram, 4),
        "optimizer_gib": round(opt_vram, 4), "activations_gib": round(act_vram, 4),
        "workspace_gib": round(WORKSPACE_OVERHEAD_GIB, 4), "total_vram_gib": round(total, 4),
        "_raw_total_gib": total,
    }
    if is_dl:
        out.update({"anchor_vram_gib": round(teacher_vram, 4), "anchor_shares_base_weights": not full_param, "rollout_activations_gib": round(rollout_act, 4)})
    return out


def _select_training_vram_plan(
    *, family: str, teacher_params_b: float, student_params_b: float, vram_gib: float,
    seq_len: int, lora_rank: int, dataset_tokens_m: float,
    depth_ladder_k_max: int = DEFAULT_DEPTH_LADDER_K_MAX,
    depth_ladder_full_param: bool = False, depth_ladder_freeze_top_k: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    if family == "lora_merge_export":
        student_vram = _params_b_to_gib(student_params_b, BYTES_PER_PARAM_FP16)
        total = student_vram + MERGE_WORKSPACE_OVERHEAD_GIB
        if total > vram_gib:
            raise _err(ERROR_INFEASIBLE_TRAINING_VRAM, f"LoRA merge requires {total:.2f} GiB but budget is {vram_gib:.2f} GiB")
        return {
            "strategy": "fp16_lora_merge", "teacher_mode": "none", "student_precision": "fp16",
            "gradient_checkpointing": False, "offline_teacher_logit_cache": False, "offline_cache_topk": 0,
            "offline_cache_disk_gib": 0.0, "trainable_params_b": 0.0, "lora_trainable_fraction": 0.0,
            "teacher_vram_gib": 0.0, "student_vram_gib": round(student_vram, 4), "lora_weights_gib": 0.0,
            "gradients_gib": 0.0, "optimizer_gib": 0.0, "activations_gib": 0.0,
            "workspace_gib": round(MERGE_WORKSPACE_OVERHEAD_GIB, 4), "total_vram_gib": round(total, 4),
            "budget_vram_gib": round(vram_gib, 4), "headroom_gib": round(vram_gib - total, 4), "fits_vram": True,
        }, [], ["FP16 merge fits within available VRAM budget."]

    if family == "depth_ladder_opd":
        t_mode = "self_depth_ladder_anchored" if depth_ladder_freeze_top_k else "self_depth_ladder_unfrozen"
        ladder = (
            (("depth_ladder_full_fp16", t_mode, "fp16", False), ("depth_ladder_full_fp16_ckpt", t_mode, "fp16", True))
            if depth_ladder_full_param
            else (("depth_ladder_lora_fp16", t_mode, "fp16", False), ("depth_ladder_lora_fp16_ckpt", t_mode, "fp16", True), ("depth_ladder_qlora_ckpt", t_mode, "q4", True))
        )
        k_max_arg = depth_ladder_k_max
    else:
        ladder = (
            ("online_fp16_teacher_lora", "online_fp16", "fp16", False),
            ("online_fp16_teacher_lora_ckpt", "online_fp16", "fp16", True),
            ("online_q4_teacher_qlora_ckpt", "online_q4", "q4", True),
            ("offline_cache_fp16_lora_ckpt", "offline_logit_cache", "fp16", True),
            ("offline_cache_qlora_ckpt", "offline_logit_cache", "q4", True),
        )
        k_max_arg = 0

    candidates: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for strategy, teacher_mode, student_precision, grad_ckpt in ladder:
        cand = _finalize_candidate(_build_vram_candidate(
            strategy=strategy, teacher_mode=teacher_mode, teacher_params_b=teacher_params_b,
            student_params_b=student_params_b, student_precision=student_precision, lora_rank=lora_rank,
            seq_len=seq_len, gradient_checkpointing=grad_ckpt, dataset_tokens_m=dataset_tokens_m,
            k_max=k_max_arg, full_param=depth_ladder_full_param, freeze_top_k_anchor=depth_ladder_freeze_top_k,
        ), vram_gib)
        candidates.append(cand)
        if selected is None and cand["fits_vram"]:
            selected = dict(cand)

    if selected is None:
        min_req = candidates[-1]["total_vram_gib"]
        raise _err(ERROR_INFEASIBLE_TRAINING_VRAM, f"{family} requires at least {min_req:.2f} GiB, exceeding budget {vram_gib:.2f} GiB; reduce seq_len/lora_rank or increase VRAM")

    recs: list[str] = []
    if family == "depth_ladder_opd" and depth_ladder_freeze_top_k:
        recs.append(
            f"Full-parameter depth-ladder OPD reserves a separate frozen top-k (k={depth_ladder_k_max}) anchor copy ({selected['anchor_vram_gib']:.2f} GiB)."
            if depth_ladder_full_param
            else f"LoRA/adapter depth-ladder OPD shares base weights with the frozen top-k (k={depth_ladder_k_max}) anchor checkpoint (0.0 GiB extra base weight copy)."
        )
    elif selected["offline_teacher_logit_cache"]:
        recs.append(f"Online teacher distillation exceeds {vram_gib:.2f} GiB; use offline teacher-logit caching (top-{OFFLINE_CACHE_TOPK}, est. {selected['offline_cache_disk_gib']:.2f} GiB disk) to remove teacher VRAM during training.")
    if selected["gradient_checkpointing"]:
        recs.append("Enabled gradient checkpointing to stay inside the VRAM budget.")
    if selected["student_precision"] == "q4":
        recs.append("Selected 4-bit QLoRA student base weights to minimize training memory footprint.")
    if not recs:
        recs.append("Online FP16 teacher and FP16 LoRA student fit without gradient checkpointing.")
    return selected, candidates, recs


def _join_safe_output(output_dir: str, filename: str) -> str:
    joined = posixpath.join(output_dir.replace("\\", "/"), filename)
    return joined if joined.startswith("./") else os.path.normpath(joined)


def _build_export_commands(*, family: str, output_dir: str, uses_offline_cache: bool) -> list[dict[str, Any]]:
    base_gguf = _join_safe_output(output_dir, "student-base-f16.gguf")
    lora_gguf = _join_safe_output(output_dir, "adapter.gguf")
    merged_gguf = _join_safe_output(output_dir, "merged-f16.gguf")
    quant_gguf = _join_safe_output(output_dir, "merged-Q4_K_M.gguf")
    commands: list[dict[str, Any]] = []
    if uses_offline_cache and family != "lora_merge_export":
        commands.append({"step": "verify_offline_teacher_cache", "shell": False, "argv": ["sandrune", "doctor", "--coopmat"], "artifact_path": _join_safe_output(output_dir, "teacher-logits-top64.bin")})
    is_kloop = family in ("kloop_adapter", "depth_ladder_opd")
    commands.extend([
        {"step": "pack_kloop_adapter" if is_kloop else "merge_lora", "shell": False, "argv": ["llama-export-lora", "-m", base_gguf, "--lora", lora_gguf, "-o", merged_gguf], "artifact_path": _join_safe_output(output_dir, "adapter.kloop") if is_kloop else merged_gguf},
        {"step": "quantize_merged", "shell": False, "argv": ["llama-quantize", merged_gguf, quant_gguf, "Q4_K_M"], "artifact_path": quant_gguf},
        {"step": "verify_perplexity", "shell": False, "argv": ["llama-perplexity", "-m", quant_gguf], "artifact_path": quant_gguf},
    ])
    return commands


def build_distillation_recipe(
    family: str, *, teacher_id: str, student_id: str, teacher_params_b: float, student_params_b: float,
    vram_gib: float, seq_len: int = 4096, temperature: float = 2.0, alpha_kl: float = 0.7,
    lora_rank: int = 16, dataset_tokens_m: float = 50.0, output_dir: str = "./out",
    lr_schedule: str = "cosine", on_policy_ratio: float = 0.0, think_mix_ratio: float | None = None,
    preference_loss: str = "none", z_loss_weight: float = 0.0, exclude_embed_weight_decay: bool = True,
    k_max: int = DEFAULT_DEPTH_LADDER_K_MAX, freeze_top_k_anchor: bool = True,
    allow_unfrozen_top_k_anchor: bool = False, math_code_ratio: float = DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO,
    if_tool_schema_ratio: float = DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO,
    k1_rank_override_ratio: float = DEFAULT_K1_RANK_OVERRIDE_RATIO, depth_ladder_full_param: bool = False,
) -> dict[str, Any]:
    if not isinstance(family, str) or family not in FAMILY_SPECS:
        raise _err(ERROR_INVALID_INPUT, f"unknown recipe family {family!r}; expected one of {', '.join(RECIPE_FAMILIES)}")
    if not isinstance(lr_schedule, str) or lr_schedule not in LR_SCHEDULES:
        raise _err(ERROR_INVALID_INPUT, f"unknown lr_schedule {lr_schedule!r}; expected one of {', '.join(LR_SCHEDULES)}")
    if not isinstance(preference_loss, str) or preference_loss not in PREFERENCE_LOSSES:
        raise _err(ERROR_INVALID_INPUT, f"unknown preference_loss {preference_loss!r}; expected one of {', '.join(PREFERENCE_LOSSES)}")
    _require_bool(exclude_embed_weight_decay, "exclude_embed_weight_decay")
    valid_on_policy = _require_bool_free_number(on_policy_ratio, "on_policy_ratio", min_value=0.0, max_value=1.0)
    valid_think_mix = _require_bool_free_number(think_mix_ratio, "think_mix_ratio", min_value=0.0, max_value=1.0) if think_mix_ratio is not None else None
    valid_z_loss = _require_bool_free_number(z_loss_weight, "z_loss_weight", min_value=0.0, max_value=1.0)
    safe_teacher = _validate_identifier(teacher_id, "teacher_id")
    safe_student = _validate_identifier(student_id, "student_id")
    t_params = _require_bool_free_number(teacher_params_b, "teacher_params_b", exclusive_min=0.0, max_value=MAX_PARAMS_B)
    s_params = _require_bool_free_number(student_params_b, "student_params_b", min_value=MIN_PARAMS_B, max_value=MAX_PARAMS_B)
    vram_budget = _require_bool_free_number(vram_gib, "vram_gib", exclusive_min=0.0, max_value=MAX_VRAM_GIB)
    valid_seq_len = _require_int(seq_len, "seq_len", min_value=1, max_value=MAX_SEQ_LEN)
    temp = _require_bool_free_number(temperature, "temperature", exclusive_min=0.0, max_value=MAX_TEMPERATURE)
    alpha = _require_bool_free_number(alpha_kl, "alpha_kl", min_value=0.0, max_value=1.0)
    rank = _require_int(lora_rank, "lora_rank", min_value=1, max_value=MAX_LORA_RANK)
    tokens_m = _require_bool_free_number(dataset_tokens_m, "dataset_tokens_m", exclusive_min=0.0, max_value=MAX_DATASET_TOKENS_M)
    safe_out_dir = _validate_safe_path(output_dir, "output_dir", reject_symlink=True)

    spec = FAMILY_SPECS[family]
    is_dl, is_kloop, is_merge = family == "depth_ladder_opd", family == "kloop_adapter", family == "lora_merge_export"
    depth_ladder_obj: dict[str, Any] | None = None
    loop_training_obj: dict[str, Any] | None = None
    valid_k_max = DEFAULT_DEPTH_LADDER_K_MAX
    if is_kloop or is_dl:
        valid_k_max = _require_int(k_max, "k_max", min_value=MIN_DEPTH_LADDER_K_MAX, max_value=MAX_DEPTH_LADDER_K_MAX)
        valid_k1_ov = _require_bool_free_number(k1_rank_override_ratio, "k1_rank_override_ratio", min_value=0.0, max_value=1.0)
    if is_kloop:
        loop_training_obj = {
            "k_max": valid_k_max, "k1_rank_override_ratio": round(valid_k1_ov, 6),
            "recommended_k1_rank_override_range": list(RECOMMENDED_K1_RANK_OVERRIDE_RANGE),
            "within_step_k1_mixing": {"enabled": valid_k1_ov > 0.0, "mode": "rotating_dp_rank_subset", "synchronized_step_time_multiplier": 1.0},
        }
    if is_dl:
        for nm, val in (("freeze_top_k_anchor", freeze_top_k_anchor), ("allow_unfrozen_top_k_anchor", allow_unfrozen_top_k_anchor), ("depth_ladder_full_param", depth_ladder_full_param)):
            _require_bool(val, nm)
        if not freeze_top_k_anchor and not allow_unfrozen_top_k_anchor:
            raise _err(ERROR_INVALID_INPUT, "depth_ladder_opd requires freeze_top_k_anchor=True unless allow_unfrozen_top_k_anchor=True")
        valid_mc = _require_bool_free_number(math_code_ratio, "math_code_ratio", min_value=0.0, max_value=1.0)
        valid_it = _require_bool_free_number(if_tool_schema_ratio, "if_tool_schema_ratio", min_value=0.0, max_value=1.0)
        if valid_it < MIN_DEPTH_LADDER_IF_TOOL_RATIO:
            raise _err(ERROR_INVALID_INPUT, f"if_tool_schema_ratio must be >= {MIN_DEPTH_LADDER_IF_TOOL_RATIO} to prevent IFBench regression (got {valid_it!r})")
        if abs((valid_mc + valid_it) - 1.0) > DEPTH_LADDER_RATIO_SUM_TOL:
            raise _err(ERROR_INVALID_INPUT, f"math_code_ratio + if_tool_schema_ratio must equal 1.0 (got {valid_mc + valid_it:.8f})")
        depth_ladder_obj = {
            "k_max": valid_k_max, "student_loop_counts": list(range(1, valid_k_max)), "teacher_loop_counts": list(range(2, valid_k_max + 1)),
            "pairs": [{"student_k": k, "teacher_k": k + 1, "teacher_weights": "frozen_top_k_anchor" if (k + 1 == valid_k_max and freeze_top_k_anchor) else "live_student", "stop_gradient": True} for k in range(1, valid_k_max)],
            "advantage_formula": "delta_t^(k) = log p^(k+1)(y_t | q, y_<t) - log p^(k)(y_t | q, y_<t)",
            "external_teacher_required": False, "reward_model_required": False, "tokenizer_alignment_required": False,
            "freeze_top_k_anchor": freeze_top_k_anchor, "allow_unfrozen_top_k_anchor": allow_unfrozen_top_k_anchor,
            "prompt_mix": {"math_code_ratio": round(valid_mc, 6), "if_tool_schema_ratio": round(valid_it, 6), "min_if_tool_schema_ratio": MIN_DEPTH_LADDER_IF_TOOL_RATIO},
            "k1_rank_override_ratio": round(valid_k1_ov, 6), "recommended_k1_rank_override_range": list(RECOMMENDED_K1_RANK_OVERRIDE_RANGE),
            "full_parameter_training": depth_ladder_full_param, "anchor_shares_base_weights": not depth_ladder_full_param,
        }

    vram_plan, candidates, recs = _select_training_vram_plan(
        family=family, teacher_params_b=t_params, student_params_b=s_params, vram_gib=vram_budget,
        seq_len=valid_seq_len, lora_rank=rank, dataset_tokens_m=tokens_m,
        depth_ladder_k_max=valid_k_max, depth_ladder_full_param=depth_ladder_full_param, depth_ladder_freeze_top_k=freeze_top_k_anchor,
    )
    if is_merge:
        loss_obj = {"formula": "none (weights-only merge and export)", "temperature": temp, "temperature_squared": round(temp * temp, 6), "alpha_kl": alpha, "alpha_ce": round(1.0 - alpha, 6), "kl_scale_factor": 0.0, "ce_scale_factor": 0.0, "teacher_signal": "none"}
    elif is_dl:
        loss_obj = {"formula": "self-teaching OPD: delta_t^(k) = sg(log p^(k+1)(y_t | q, y_<t)) - log p^(k)(y_t | q, y_<t)", "temperature": temp, "temperature_squared": round(temp * temp, 6), "alpha_kl": 1.0, "alpha_ce": 0.0, "kl_scale_factor": 1.0, "ce_scale_factor": 0.0, "teacher_signal": spec["teacher_signal"]}
    else:
        loss_obj = {"formula": "alpha_kl * T^2 * KL(p_T || q_T) + (1 - alpha_kl) * CE", "temperature": temp, "temperature_squared": round(temp * temp, 6), "alpha_kl": alpha, "alpha_ce": round(1.0 - alpha, 6), "kl_scale_factor": round(alpha * temp * temp, 6), "ce_scale_factor": round(1.0 - alpha, 6), "teacher_signal": spec["teacher_signal"]}

    batch_tokens = spec["default_batch_tokens"]
    warmup_ratio = 0.0 if is_merge else DEFAULT_WSD_WARMUP_RATIO
    if is_merge:
        sched_obj = {"name": lr_schedule, "warmup_ratio": 0.0, "stable_ratio": 0.0, "decay_ratio": 0.0, "cooldown_shape": "none", "branchable_checkpoints": False}
    elif lr_schedule in ("wsd", "wsd_1sqrt"):
        sched_obj = {"name": lr_schedule, "warmup_ratio": warmup_ratio, "stable_ratio": round(1.0 - warmup_ratio - DEFAULT_WSD_DECAY_RATIO, 6), "decay_ratio": DEFAULT_WSD_DECAY_RATIO, "cooldown_shape": "1-sqrt" if lr_schedule == "wsd_1sqrt" else "linear", "branchable_checkpoints": True}
    else:
        sched_obj = {"name": "cosine", "warmup_ratio": warmup_ratio, "stable_ratio": 0.0, "decay_ratio": round(1.0 - warmup_ratio, 6), "cooldown_shape": "cosine", "branchable_checkpoints": False}

    if not is_merge:
        if valid_on_policy > 0.0:
            recs.append(f"On-policy KD ratio={valid_on_policy:.2f}: sample student rollouts and score with teacher logits to reduce exposure bias.")
        if valid_think_mix is not None:
            recs.append(f"Dual-mode calibration mix: {valid_think_mix:.2%} /think traces paired with {(1.0 - valid_think_mix):.2%} /no_think anchor samples.")
        if preference_loss in ("apo_zero", "apo_down"):
            recs.append(f"Anchored preference loss ({preference_loss}): scan LR 5x-20x below SFT LR and beta in [0.1, 0.5] for 1 epoch.")
        if lr_schedule in ("wsd", "wsd_1sqrt"):
            recs.append(f"WSD schedule ({lr_schedule}): branchable checkpoints with {DEFAULT_WSD_DECAY_RATIO:.0%} final cooldown decay.")
    if (is_kloop or is_dl) and not (RECOMMENDED_K1_RANK_OVERRIDE_RANGE[0] <= valid_k1_ov <= RECOMMENDED_K1_RANK_OVERRIDE_RANGE[1]):
        recs.append(f"k1_rank_override_ratio={valid_k1_ov:.2f} is outside recommended [{RECOMMENDED_K1_RANK_OVERRIDE_RANGE[0]:.2f}, {RECOMMENDED_K1_RANK_OVERRIDE_RANGE[1]:.2f}] window.")
    if is_dl and not freeze_top_k_anchor:
        recs.append("WARNING: top-k anchor is unfrozen by explicit override; monitor for depth collapse / reward drift.")

    try:
        comp_ratio = t_params / s_params
    except (OverflowError, ZeroDivisionError) as exc:
        raise _err(ERROR_INVALID_INPUT, "compression_ratio must be finite") from exc
    if not math.isfinite(comp_ratio):
        raise _err(ERROR_INVALID_INPUT, "compression_ratio must be finite")

    result: dict[str, Any] = {
        "schema": SCHEMA, "family": family, "mode": spec["mode"], "description": spec["description"],
        "teacher_id": safe_teacher, "student_id": safe_student, "teacher_params_b": t_params,
        "student_params_b": s_params, "compression_ratio": round(comp_ratio, 4),
        "output_dir": safe_out_dir, "export_format": spec["export_format"],
        "vram_budget": vram_plan, "vram_candidates": candidates,
        "loss": {**loss_obj, "on_policy_ratio": 1.0 if is_dl else (round(valid_on_policy, 6) if not is_merge else 0.0), "preference_loss": "none" if is_merge else preference_loss, "z_loss_weight": round(valid_z_loss, 8) if not is_merge else 0.0},
        "hyperparameters": {
            "seq_len": valid_seq_len, "lora_rank": rank, "lora_alpha": rank * 2, "lora_dropout": 0.05,
            "target_modules": list(spec["target_modules"]), "learning_rate": spec["default_lr"],
            "weight_decay": 0.0 if is_merge else 0.01, "exclude_embed_weight_decay": exclude_embed_weight_decay,
            "warmup_ratio": warmup_ratio, "lr_schedule": sched_obj,
            "think_mix_ratio": round(valid_think_mix, 6) if valid_think_mix is not None else None,
            "micro_batch_size": 1, "global_batch_tokens": batch_tokens, "dataset_tokens_m": tokens_m,
            "estimated_optimizer_steps": 0 if batch_tokens <= 0 else max(1, int(math.ceil((tokens_m * 1e6) / batch_tokens))),
            "gradient_checkpointing": bool(vram_plan["gradient_checkpointing"]),
            "optimizer": "adamw_8bit" if vram_plan["student_precision"] == "q4" else "adamw_torch_fused",
        },
        "recommendations": recs,
        "export_commands": _build_export_commands(family=family, output_dir=safe_out_dir, uses_offline_cache=bool(vram_plan["offline_teacher_logit_cache"])),
    }
    if depth_ladder_obj is not None:
        result["depth_ladder"] = depth_ladder_obj
    if loop_training_obj is not None:
        result["loop_training"] = loop_training_obj
    return result


def plan_grpo_loop_routing(
    prompts: Sequence[Mapping[str, Any]], *, k_values: Sequence[int] = (1, 2, 3, 4),
    target_ratios: Sequence[int] = (4, 1, 1, 1), q_weight: float = 0.3, u_weight: float = 0.7,
) -> dict[str, Any]:
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence) or not prompts:
        raise _err(ERROR_INVALID_INPUT, "prompts must be a non-empty list")
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence) or not k_values:
        raise _err(ERROR_INVALID_INPUT, "k_values must be a non-empty sequence of positive ints")
    if isinstance(target_ratios, (str, bytes)) or not isinstance(target_ratios, Sequence) or len(target_ratios) != len(k_values):
        raise _err(ERROR_INVALID_INPUT, "target_ratios must match k_values length")
    ks = [_require_int(k, f"k_values[{i}]", min_value=1, max_value=MAX_DEPTH_LADDER_K_MAX) for i, k in enumerate(k_values)]
    if len(set(ks)) != len(ks):
        raise _err(ERROR_INVALID_INPUT, "k_values must contain unique loop counts")
    ratios = [_require_int(r, f"target_ratios[{i}]", min_value=1, max_value=1000) for i, r in enumerate(target_ratios)]
    qw = _require_bool_free_number(q_weight, "q_weight", min_value=0.0, max_value=1.0)
    uw = _require_bool_free_number(u_weight, "u_weight", min_value=0.0, max_value=1.0)
    if abs((qw + uw) - 1.0) > DEPTH_LADDER_RATIO_SUM_TOL:
        raise _err(ERROR_INVALID_INPUT, f"q_weight + u_weight must equal 1.0 (got {qw + uw:.8f})")

    seen_ids: set[str] = set()
    zero_ids: list[str] = []
    perfect_ids: list[str] = []
    retained: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        if not isinstance(item, Mapping):
            raise _err(ERROR_INVALID_INPUT, f"prompts[{idx}] must be an object")
        pid = _validate_identifier(item.get("id"), f"prompts[{idx}].id")
        if pid in seen_ids:
            raise _err(ERROR_INVALID_INPUT, f"duplicate prompt id {pid!r}")
        seen_ids.add(pid)
        mean_r = _require_bool_free_number(item.get("mean_k1_reward"), f"prompts[{idx}].mean_k1_reward", min_value=0.0, max_value=1.0)
        if mean_r <= 0.0:
            zero_ids.append(pid)
            continue
        if mean_r >= 1.0:
            perfect_ids.append(pid)
            continue
        if item.get("reward_uncertainty") is not None:
            u_val = _require_bool_free_number(item["reward_uncertainty"], f"prompts[{idx}].reward_uncertainty", min_value=0.0, max_value=1.0)
        elif item.get("rollout_rewards") is not None:
            rollouts = item["rollout_rewards"]
            if isinstance(rollouts, (str, bytes)) or not isinstance(rollouts, Sequence) or not rollouts:
                raise _err(ERROR_INVALID_INPUT, f"prompts[{idx}].rollout_rewards must be a non-empty list")
            rvals = [_require_bool_free_number(v, f"prompts[{idx}].rollout_rewards[{j}]", min_value=0.0, max_value=1.0) for j, v in enumerate(rollouts)]
            mu = sum(rvals) / len(rvals)
            u_val = min(1.0, max(0.0, 4.0 * sum((v - mu) ** 2 for v in rvals) / len(rvals)))
        else:
            u_val = min(1.0, max(0.0, 4.0 * mean_r * (1.0 - mean_r)))
        retained.append({"id": pid, "mean_k1_reward": mean_r, "difficulty": 1.0 - mean_r, "u_j": u_val})

    base = {
        "schema": "sandrune.grpo_loop_routing.v1", "total_prompts": len(prompts), "retained_count": len(retained),
        "filtered_zero_reward_ids": sorted(zero_ids), "filtered_perfect_reward_ids": sorted(perfect_ids),
        "k_values": ks, "target_ratios": ratios, "q_weight": round(qw, 6), "u_weight": round(uw, 6),
        "rlvr_hyperparameters": {"tis_clip_range": [0.2, 5.0], "max_prob_divergence_ratio": 2.0, "kl_penalty": 0.0},
    }
    if not retained:
        return {**base, "bucket_counts": {str(k): 0 for k in ks}, "assignments": []}

    retained.sort(key=lambda d: (d["difficulty"], d["id"]))
    for rank_i, row in enumerate(retained):
        q_j = 0.0 if len(retained) == 1 else float(rank_i) / float(len(retained) - 1)
        row["q_j"], row["rho_j"] = q_j, qw * q_j + uw * row["u_j"]

    exact = [float(len(retained) * r) / float(sum(ratios)) for r in ratios]
    counts = [int(math.floor(x)) for x in exact]
    for i in sorted(range(len(ratios)), key=lambda idx: (-(exact[idx] - counts[idx]), idx))[: len(retained) - sum(counts)]:
        counts[i] += 1

    retained.sort(key=lambda d: (d["rho_j"], d["id"]))
    assignments: list[dict[str, Any]] = []
    bucket_counts = {str(k): 0 for k in ks}
    cursor = 0
    for bi in sorted(range(len(ks)), key=lambda idx: ks[idx]):
        k_val, sz = ks[bi], counts[bi]
        for row in retained[cursor : cursor + sz]:
            assignments.append({"id": row["id"], "assigned_k": k_val, "mean_k1_reward": round(row["mean_k1_reward"], 6), "q_j": round(row["q_j"], 6), "u_j": round(row["u_j"], 6), "rho_j": round(row["rho_j"], 6)})
            bucket_counts[str(k_val)] += 1
        cursor += sz
    return {**base, "bucket_counts": bucket_counts, "assignments": assignments}


def _validate_prob_vector(values: Sequence[Any], name: str) -> list[float]:
    probs = [_require_bool_free_number(item, f"{name}[{i}]", min_value=0.0, max_value=1.0) for i, item in enumerate(values)]
    total = math.fsum(probs)
    if total > 1.0 + PROB_SUM_TOL:
        raise _err(ERROR_INVALID_INPUT, f"{name} probabilities sum to {total:.6f} (> 1.0)")
    if total <= 0.0:
        raise _err(ERROR_INVALID_INPUT, f"{name} must have positive total probability mass")
    return probs


def _align_top_probs(teacher_top_probs: Any, student_top_probs: Any) -> tuple[list[float], list[float], int]:
    if isinstance(teacher_top_probs, Mapping) and isinstance(student_top_probs, Mapping):
        if not teacher_top_probs or not student_top_probs:
            raise _err(ERROR_INVALID_INPUT, "teacher_top_probs and student_top_probs must not be empty")
        keys_set: set[str] = set()
        for src_name, mp in (("teacher_top_probs", teacher_top_probs), ("student_top_probs", student_top_probs)):
            for k in mp:
                if not isinstance(k, str) or not k or _pb.has_control_chars(k):
                    raise _err(ERROR_INVALID_INPUT, f"{src_name} keys must be non-empty strings without control characters")
                keys_set.add(k)
        keys = sorted(keys_set)
        return _validate_prob_vector([teacher_top_probs.get(k, 0.0) for k in keys], "teacher_top_probs"), _validate_prob_vector([student_top_probs.get(k, 0.0) for k in keys], "student_top_probs"), len(keys)
    for name, vec in (("teacher_top_probs", teacher_top_probs), ("student_top_probs", student_top_probs)):
        if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence) or not vec:
            raise _err(ERROR_INVALID_INPUT, f"{name} must be a non-empty sequence or mapping of probabilities")
    if len(teacher_top_probs) != len(student_top_probs):
        raise _err(ERROR_INVALID_INPUT, f"teacher_top_probs length ({len(teacher_top_probs)}) must match student_top_probs length ({len(student_top_probs)})")
    return _validate_prob_vector(teacher_top_probs, "teacher_top_probs"), _validate_prob_vector(student_top_probs, "student_top_probs"), len(teacher_top_probs)


def evaluate_distillation_checkpoint(
    teacher_top_probs: Sequence[float] | Mapping[str, float],
    student_top_probs: Sequence[float] | Mapping[str, float],
    teacher_ppl: float, student_ppl: float, *, max_kl: float = 0.15, max_ppl_delta_pct: float = 3.0,
) -> dict[str, Any]:
    t_probs, s_probs, support_k = _align_top_probs(teacher_top_probs, student_top_probs)
    t_ppl = _require_bool_free_number(teacher_ppl, "teacher_ppl", exclusive_min=0.0, max_value=MAX_PPL)
    s_ppl = _require_bool_free_number(student_ppl, "student_ppl", exclusive_min=0.0, max_value=MAX_PPL)
    kl_limit = _require_bool_free_number(max_kl, "max_kl", min_value=0.0, max_value=MAX_KL_THRESH)
    ppl_limit = _require_bool_free_number(max_ppl_delta_pct, "max_ppl_delta_pct", min_value=0.0, max_value=MAX_PPL_DELTA_PCT)
    t_sum, s_sum = math.fsum(t_probs), math.fsum(s_probs)
    t_tail, s_tail = max(0.0, 1.0 - t_sum), max(0.0, 1.0 - s_sum)
    has_tail = (t_tail > 0.0) or (s_tail > 0.0)
    full_p = list(t_probs) + ([t_tail] if has_tail else [])
    full_q = list(s_probs) + ([s_tail] if has_tail else [])
    p_norm, q_norm = math.fsum(full_p), math.fsum(full_q)
    full_p, full_q = [p / p_norm for p in full_p], [q / q_norm for q in full_q]
    needs_smoothing = any(p > 0.0 and q <= 0.0 for p, q in zip(full_p, full_q))
    eval_q = [(1.0 - KL_SMOOTH_EPS) * q + (KL_SMOOTH_EPS / len(full_q)) for q in full_q] if needs_smoothing else full_q
    kl_raw = math.fsum(p * math.log(p / q) for p, q in zip(full_p, eval_q) if p > 0.0)
    kl_div = 0.0 if kl_raw <= 0.0 else kl_raw
    try:
        ppl_delta_pct = ((s_ppl - t_ppl) / t_ppl) * 100.0
    except OverflowError as exc:
        raise _err(ERROR_INVALID_INPUT, "perplexity delta overflows float range") from exc
    if not math.isfinite(ppl_delta_pct):
        raise _err(ERROR_INVALID_INPUT, "perplexity delta must be finite")
    kl_pass, ppl_pass = kl_div <= kl_limit, ppl_delta_pct <= ppl_limit
    failed = [*(() if kl_pass else ("kl",)), *(() if ppl_pass else ("ppl",))]
    verdict = "FAIL_KL" if not kl_pass else ("FAIL_PPL" if not ppl_pass else "PASS")
    return {
        "schema": SCHEMA, "verdict": verdict, "passed": verdict == "PASS", "failed_gates": failed,
        "kl_divergence": kl_div, "kl_raw": kl_raw, "max_kl": kl_limit, "kl_pass": kl_pass,
        "support_k": support_k, "teacher_top_mass": t_sum, "student_top_mass": s_sum,
        "teacher_residual_tail": t_tail, "student_residual_tail": s_tail,
        "tail_mass_delta": abs(t_tail - s_tail), "tail_bucket_included": has_tail,
        "smoothed": needs_smoothing, "teacher_ppl": t_ppl, "student_ppl": s_ppl,
        "ppl_delta_pct": ppl_delta_pct, "max_ppl_delta_pct": ppl_limit, "ppl_pass": ppl_pass,
    }


def _derive_quantized_path(out_gguf: str, quant_type: str = "Q4_K_M") -> str:
    base, ext = posixpath.splitext(out_gguf.replace("\\", "/"))
    return f"{base}.{quant_type}.gguf" if ext.lower() == ".gguf" else f"{out_gguf}.{quant_type}.gguf"


def plan_lora_merge_export(base_gguf: str, lora_path: str, out_gguf: str, *, scale: float = 1.0) -> dict[str, Any]:
    safe_base = _validate_safe_path(base_gguf, "base_gguf", reject_symlink=True)
    safe_lora = _validate_safe_path(lora_path, "lora_path", reject_symlink=True)
    safe_out = _validate_safe_path(out_gguf, "out_gguf", reject_symlink=True)
    valid_scale = _require_bool_free_number(scale, "scale", exclusive_min=0.0, max_value=MAX_LORA_SCALE)
    if valid_scale != 1.0 and (":" in safe_lora or "," in safe_lora):
        raise _err(ERROR_INVALID_PATH, "lora_path must not contain ':' or ',' when used with --lora-scaled")
    keys = (_canonical_path_key(safe_base), _canonical_path_key(safe_lora), _canonical_path_key(safe_out))
    reals = (os.path.realpath(safe_base), os.path.realpath(safe_lora), os.path.realpath(safe_out))
    if keys[2] == keys[0] or reals[2] == reals[0]:
        raise _err(ERROR_INVALID_PATH, "out_gguf must not overwrite base_gguf")
    if keys[2] == keys[1] or reals[2] == reals[1]:
        raise _err(ERROR_INVALID_PATH, "out_gguf must not overwrite lora_path")
    if keys[0] == keys[1] or reals[0] == reals[1]:
        raise _err(ERROR_INVALID_PATH, "base_gguf and lora_path must be distinct files")
    merge_argv = (
        ["llama-export-lora", "-m", safe_base, "--lora", safe_lora, "-o", safe_out]
        if valid_scale == 1.0
        else ["llama-export-lora", "-m", safe_base, "--lora-scaled", f"{safe_lora}:{valid_scale:.6g}", "-o", safe_out]
    )
    quant_type = "Q4_K_M"
    safe_quant = _validate_safe_path(_derive_quantized_path(safe_out, quant_type), "quantized_out_gguf", reject_symlink=True)
    if _canonical_path_key(safe_quant) in keys[:2] or os.path.realpath(safe_quant) in reals[:2]:
        raise _err(ERROR_INVALID_PATH, "quantized_out_gguf must not overwrite base_gguf or lora_path")
    return {
        "schema": SCHEMA, "base_gguf": safe_base, "lora_path": safe_lora, "out_gguf": safe_out,
        "quantized_out_gguf": safe_quant, "quant_type": quant_type, "scale": valid_scale,
        "steps": [
            {"step": "merge_lora", "shell": False, "argv": merge_argv},
            {"step": "quantize_merged", "shell": False, "argv": ["llama-quantize", safe_out, safe_quant, quant_type]},
        ],
    }


_ROLE_PATTERNS = (
    ("ffn_gate", ("ffn_gate",)), ("ffn_up", ("ffn_up",)), ("ffn_down", ("ffn_down",)),
    ("attn_o", ("attn_output", "attn_o")), ("attn_q", ("attn_q",)), ("attn_k", ("attn_k",)),
    ("attn_v", ("attn_v",)), ("norm", ("norm",)),
)


def _infer_loop_layer_and_role(name: str, entry: Mapping[str, Any]) -> tuple[int, str]:
    layer = entry.get("layer")
    if layer is None:
        m = _LOOP_LAYER_RE.match(name)
        layer = int(m.group(1)) if m else 0
    elif isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise _err(ERROR_INVALID_INPUT, f"invalid layer for tensor {name!r}: {layer!r}")
    role = entry.get("role")
    if role is not None:
        if not isinstance(role, str) or role not in _LOOP_ROLE_MULTIPLIERS:
            raise _err(ERROR_INVALID_INPUT, f"invalid role for tensor {name!r}: {role!r}")
        return int(layer), role
    return int(layer), next((r for r, pats in _ROLE_PATTERNS if any(p in name for p in pats)), "other")


def plan_loop_weight_lock(
    tensors: Sequence[Mapping[str, Any]], *, loop_passes: int = 3,
    spectral_gain: float = 1.15, lock_fraction: float = 0.05, mode: str = "lock_and_entangle",
) -> dict[str, Any]:
    _require_int(loop_passes, "loop_passes", min_value=2, max_value=32)
    rho = _require_bool_free_number(spectral_gain, "spectral_gain", exclusive_min=0.0)
    lf = _require_bool_free_number(lock_fraction, "lock_fraction", exclusive_min=0.0, max_value=0.50)
    if mode not in LOOP_LOCK_MODES:
        raise _err(ERROR_INVALID_INPUT, f"mode must be one of {LOOP_LOCK_MODES} (got {mode!r})")
    if not isinstance(tensors, Sequence) or isinstance(tensors, (str, bytes)) or not tensors:
        raise _err(ERROR_INVALID_INPUT, "tensors must be a non-empty list of objects")

    amp = sum(rho ** t for t in range(loop_passes))
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    total_params = 0
    for idx, raw in enumerate(tensors):
        if not isinstance(raw, Mapping):
            raise _err(ERROR_INVALID_INPUT, f"tensors[{idx}] must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise _err(ERROR_INVALID_INPUT, f"tensors[{idx}].name invalid or duplicate: {name!r}")
        seen.add(name)
        n_params = _require_int(raw.get("n_params"), f"tensors[{idx}].n_params", min_value=1)
        readability = _require_bool_free_number(raw.get("readability", 1.0), f"tensors[{idx}].readability", min_value=0.0)
        layer, role = _infer_loop_layer_and_role(name, raw)
        total_params += n_params
        items.append({"name": name, "layer": layer, "role": role, "n_params": n_params, "score": readability * amp * _LOOP_ROLE_MULTIPLIERS[role]})

    budget = max(1, int(math.floor(total_params * lf)))
    by_lr = {(it["layer"], it["role"]): it for it in items if it["role"] in ("ffn_gate", "ffn_up")}
    ranked = sorted(items, key=lambda x: (-x["score"], x["name"]))
    allocated: dict[str, int] = {}
    entangled: dict[str, bool] = {}
    coupled_pairs: list[list[str]] = []
    visited: set[str] = set()
    remaining = budget
    for it in ranked:
        if remaining <= 0:
            break
        name = it["name"]
        if name in visited:
            continue
        if mode == "lock_and_entangle":
            p_role = "ffn_up" if it["role"] == "ffn_gate" else ("ffn_gate" if it["role"] == "ffn_up" else None)
            partner = by_lr.get((it["layer"], p_role)) if p_role else None
            if partner is not None and partner["name"] not in visited and remaining >= 2:
                pair_share = min(remaining, max(2, min(it["n_params"] + partner["n_params"], max(2, int(round(budget * 0.5))))))
                alloc_a = min(it["n_params"], max(1, pair_share // 2))
                alloc_b = min(partner["n_params"], min(remaining - alloc_a, pair_share - alloc_a))
                if alloc_b == 0 and alloc_a >= 2:
                    alloc_a, alloc_b = alloc_a - 1, 1
                if alloc_a > 0 and alloc_b > 0:
                    allocated[name], allocated[partner["name"]] = alloc_a, alloc_b
                    entangled[name] = entangled[partner["name"]] = True
                    remaining -= alloc_a + alloc_b
                    visited.update((name, partner["name"]))
                    coupled_pairs.append(sorted([name, partner["name"]]))
                    continue
        take = min(remaining, it["n_params"])
        if take > 0:
            allocated[name], entangled[name] = take, False
            remaining -= take
            visited.add(name)

    locked_entries, locked_params = [], 0
    for it in ranked:
        cnt = allocated.get(it["name"], 0)
        if cnt <= 0:
            continue
        locked_params += cnt
        entry: dict[str, Any] = {
            "name": it["name"], "layer": it["layer"], "role": it["role"], "locked_params": cnt,
            "tensor_params": it["n_params"], "tensor_lock_fraction": round(cnt / float(it["n_params"]), 6),
            "score": round(it["score"], 6), "entangled_pair": bool(entangled.get(it["name"], False)),
        }
        if mode == "lock_and_reinforce":
            entry["reinforcement_weight"] = round(amp, 6)
        locked_entries.append(entry)

    body: dict[str, Any] = {
        "schema": LOOP_LOCK_SCHEMA, "loop_passes": loop_passes, "spectral_gain": round(rho, 6),
        "amplification_factor": round(amp, 6), "mode": mode, "target_lock_fraction": round(lf, 6),
        "actual_lock_fraction": round(locked_params / float(total_params), 6), "total_params": total_params,
        "locked_params": locked_params, "coupled_swiglu_pairs": coupled_pairs, "locked_entries": locked_entries,
    }
    body["sha256"] = hashlib.sha256(dumps_strict_json(body, indent=None).encode("utf-8")).hexdigest()
    return body


def _require_mapping_payload(data: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise _err(ERROR_INVALID_JSON, f"{ctx} JSON must be an object (got {type(data).__name__})")
    return data


def _require_key(obj: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in obj:
        raise _err(ERROR_INVALID_INPUT, f"{ctx} missing required field {key!r}")
    return obj[key]


def _parse_cli_number(raw: str, name: str) -> float:
    try:
        val = float(raw)
    except (ValueError, OverflowError) as exc:
        raise _err(ERROR_INVALID_INPUT, f"invalid {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise _err(ERROR_INVALID_INPUT, f"{name} must be finite (got {raw!r})")
    return val


def _parse_cli_int(raw: str, name: str) -> int:
    try:
        return int(raw, 10)
    except ValueError as exc:
        raise _err(ERROR_INVALID_INPUT, f"invalid integer for {name}: {raw!r}") from exc


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _err(ERROR_INVALID_INPUT, message)


def _build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(prog="distill_recipes", description="QT-11 distillation, drafter, kloop, and LoRA merge recipe planner")
    sub = parser.add_subparsers(dest="command", required=True)
    p_rec = sub.add_parser("recipe", help="Build a distillation/adapter/merge recipe")
    p_rec.add_argument("--input", dest="input_path", default=None)
    for flag, dflt in (
        ("--family", None), ("--teacher-id", None), ("--student-id", None), ("--teacher-params-b", None),
        ("--student-params-b", None), ("--vram-gib", None), ("--seq-len", "4096"), ("--temperature", "2.0"),
        ("--alpha-kl", "0.7"), ("--lora-rank", "16"), ("--dataset-tokens-m", "50.0"), ("--output-dir", "./out"),
        ("--lr-schedule", "cosine"), ("--on-policy-ratio", "0.0"), ("--think-mix-ratio", None),
        ("--preference-loss", "none"), ("--z-loss-weight", "0.0"), ("--k-max", str(DEFAULT_DEPTH_LADDER_K_MAX)),
        ("--math-code-ratio", str(DEFAULT_DEPTH_LADDER_MATH_CODE_RATIO)),
        ("--if-tool-schema-ratio", str(DEFAULT_DEPTH_LADDER_IF_TOOL_RATIO)),
        ("--k1-rank-override-ratio", str(DEFAULT_K1_RANK_OVERRIDE_RATIO)),
    ):
        p_rec.add_argument(flag, default=dflt)
    for flag in ("--allow-embed-weight-decay", "--unfreeze-top-k-anchor", "--allow-unfrozen-top-k-anchor", "--depth-ladder-full-param", "--json"):
        p_rec.add_argument(flag, action="store_true")
    p_eval = sub.add_parser("eval", help="Evaluate a distillation checkpoint")
    p_eval.add_argument("--input", dest="input_path", required=True)
    p_eval.add_argument("--json", action="store_true")
    p_merge = sub.add_parser("merge", help="Plan a LoRA merge and GGUF export")
    p_merge.add_argument("--input", dest="input_path", default=None)
    for flag, dflt in (("--base-gguf", None), ("--lora-path", None), ("--out-gguf", None), ("--scale", "1.0")):
        p_merge.add_argument(flag, default=dflt)
    p_merge.add_argument("--json", action="store_true")
    p_lock = sub.add_parser("lock", help="Plan deterministic loop Transformer weight locks")
    p_lock.add_argument("--in-json", dest="in_json", required=True)
    for flag, dflt in (("--loop-passes", "3"), ("--spectral-gain", "1.15"), ("--lock-fraction", "0.05"), ("--mode", "lock_and_entangle")):
        p_lock.add_argument(flag, default=dflt)
    p_lock.add_argument("--json", action="store_true")
    p_grpo = sub.add_parser("grpo-route", help="Route prompts across k=1..K for async GRPO RLVR")
    p_grpo.add_argument("--input", dest="input_path", required=True)
    p_grpo.add_argument("--json", action="store_true")
    return parser


def _dispatch_recipe(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_path is not None:
        obj = _require_mapping_payload(load_strict_json_file(args.input_path), "recipe")
        req = {k: _require_key(obj, k, "recipe") for k in ("family", "teacher_id", "student_id", "teacher_params_b", "student_params_b", "vram_gib")}
        opt = {k: obj[k] for k in obj if k not in req}
        return build_distillation_recipe(req.pop("family"), **req, **opt)
    missing = [f"--{k.replace('_', '-')}" for k in ("family", "teacher_id", "student_id", "teacher_params_b", "student_params_b", "vram_gib") if getattr(args, k) is None]
    if missing:
        raise _err(ERROR_INVALID_INPUT, f"missing required argument(s): {', '.join(missing)}")
    return build_distillation_recipe(
        args.family, teacher_id=args.teacher_id, student_id=args.student_id,
        teacher_params_b=_parse_cli_number(args.teacher_params_b, "teacher_params_b"),
        student_params_b=_parse_cli_number(args.student_params_b, "student_params_b"),
        vram_gib=_parse_cli_number(args.vram_gib, "vram_gib"),
        seq_len=_parse_cli_int(args.seq_len, "seq_len"),
        temperature=_parse_cli_number(args.temperature, "temperature"),
        alpha_kl=_parse_cli_number(args.alpha_kl, "alpha_kl"),
        lora_rank=_parse_cli_int(args.lora_rank, "lora_rank"),
        dataset_tokens_m=_parse_cli_number(args.dataset_tokens_m, "dataset_tokens_m"),
        output_dir=args.output_dir, lr_schedule=args.lr_schedule,
        on_policy_ratio=_parse_cli_number(args.on_policy_ratio, "on_policy_ratio"),
        think_mix_ratio=_parse_cli_number(args.think_mix_ratio, "think_mix_ratio") if args.think_mix_ratio is not None else None,
        preference_loss=args.preference_loss, z_loss_weight=_parse_cli_number(args.z_loss_weight, "z_loss_weight"),
        exclude_embed_weight_decay=not bool(args.allow_embed_weight_decay),
        k_max=_parse_cli_int(args.k_max, "k_max"),
        freeze_top_k_anchor=not bool(args.unfreeze_top_k_anchor),
        allow_unfrozen_top_k_anchor=bool(args.allow_unfrozen_top_k_anchor),
        math_code_ratio=_parse_cli_number(args.math_code_ratio, "math_code_ratio"),
        if_tool_schema_ratio=_parse_cli_number(args.if_tool_schema_ratio, "if_tool_schema_ratio"),
        k1_rank_override_ratio=_parse_cli_number(args.k1_rank_override_ratio, "k1_rank_override_ratio"),
        depth_ladder_full_param=bool(args.depth_ladder_full_param),
    )


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "recipe":
        res = _dispatch_recipe(args)
        vb = res["vram_budget"]
        txt = f"schema={res['schema']} family={res['family']} strategy={vb['strategy']} total_vram_gib={vb['total_vram_gib']} budget_gib={vb['budget_vram_gib']} offline_cache={vb['offline_teacher_logit_cache']}"
    elif args.command == "eval":
        obj = _require_mapping_payload(load_strict_json_file(args.input_path), "eval")
        res = evaluate_distillation_checkpoint(
            teacher_top_probs=_require_key(obj, "teacher_top_probs", "eval"),
            student_top_probs=_require_key(obj, "student_top_probs", "eval"),
            teacher_ppl=_require_key(obj, "teacher_ppl", "eval"),
            student_ppl=_require_key(obj, "student_ppl", "eval"),
            max_kl=obj.get("max_kl", 0.15), max_ppl_delta_pct=obj.get("max_ppl_delta_pct", 3.0),
        )
        txt = f"schema={res['schema']} verdict={res['verdict']} kl={res['kl_divergence']:.6f} ppl_delta_pct={res['ppl_delta_pct']:.4f}"
    elif args.command == "merge":
        if args.input_path is not None:
            obj = _require_mapping_payload(load_strict_json_file(args.input_path), "merge")
            res = plan_lora_merge_export(base_gguf=_require_key(obj, "base_gguf", "merge"), lora_path=_require_key(obj, "lora_path", "merge"), out_gguf=_require_key(obj, "out_gguf", "merge"), scale=obj.get("scale", 1.0))
        else:
            missing = [f"--{k.replace('_', '-')}" for k in ("base_gguf", "lora_path", "out_gguf") if getattr(args, k) is None]
            if missing:
                raise _err(ERROR_INVALID_INPUT, f"missing required argument(s): {', '.join(missing)}")
            res = plan_lora_merge_export(base_gguf=args.base_gguf, lora_path=args.lora_path, out_gguf=args.out_gguf, scale=_parse_cli_number(args.scale, "scale"))
        txt = f"schema={res['schema']} scale={res['scale']} out_gguf={res['out_gguf']} steps={len(res['steps'])}"
    elif args.command == "lock":
        raw = load_strict_json_file(args.in_json)
        tensors = raw if isinstance(raw, list) else (raw["tensors"] if (isinstance(raw, Mapping) and "tensors" in raw) else None)
        if tensors is None:
            raise _err(ERROR_INVALID_INPUT, "lock input JSON must be a list or an object with 'tensors'")
        res = plan_loop_weight_lock(tensors, loop_passes=_parse_cli_int(args.loop_passes, "loop_passes"), spectral_gain=_parse_cli_number(args.spectral_gain, "spectral_gain"), lock_fraction=_parse_cli_number(args.lock_fraction, "lock_fraction"), mode=args.mode)
        txt = f"schema={res['schema']} mode={res['mode']} loop_passes={res['loop_passes']} locked={res['locked_params']}/{res['total_params']} ({res['actual_lock_fraction']:.4f}) pairs={len(res['coupled_swiglu_pairs'])}"
    elif args.command == "grpo-route":
        raw = load_strict_json_file(args.input_path)
        if isinstance(raw, list):
            res = plan_grpo_loop_routing(raw)
        elif isinstance(raw, Mapping) and "prompts" in raw:
            res = plan_grpo_loop_routing(raw["prompts"], k_values=raw.get("k_values", (1, 2, 3, 4)), target_ratios=raw.get("target_ratios", (4, 1, 1, 1)), q_weight=raw.get("q_weight", 0.3), u_weight=raw.get("u_weight", 0.7))
        else:
            raise _err(ERROR_INVALID_INPUT, "grpo-route input JSON must be a list or an object with 'prompts'")
        txt = f"schema={res['schema']} retained={res['retained_count']}/{res['total_prompts']} buckets={json.dumps(res['bucket_counts'], sort_keys=True)}"
    else:
        raise _err(ERROR_INVALID_INPUT, f"unknown command {args.command!r}")
    print(dumps_strict_json(res) if args.json else txt)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _dispatch(_build_parser().parse_args(list(argv) if argv is not None else None))
    except (DistillRecipeError, ValueError, OSError, UnicodeDecodeError, OverflowError, RecursionError) as exc:
        print(f"ERROR: {_single_line(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
