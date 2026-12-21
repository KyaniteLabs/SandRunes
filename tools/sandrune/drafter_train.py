#!/usr/bin/env python3
"""SP-13: Drafter distillation recipe planner and acceptance-rate evaluator.

Pure Python stdlib module (zero external dependencies, zero GPU required).
Provides:
  - build_drafter_training_plan(): deterministic, VRAM-bounded training recipe
    and plain-argv (shell=False) harvest/train/export steps for all 6 SandRunes
    speculative drafter families.
  - evaluate_drafter_checkpoint(): empirical per-position acceptance rate,
    speculative speedup, optional Bernoulli KL divergence, and fail-closed
    SHIP/REJECT gate verdict.
  - CLI: python3 -m tools.sandrune.drafter_train plan|eval ... [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import sys
from typing import Any, Mapping, Sequence

SCHEMA = "sandrune.drafter_train_sp13.v1"

GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024

BYTES_PER_BF16 = 2
BYTES_PER_FP16 = 2
BYTES_PER_INT32 = 4
# Mixed-precision AdamW: BF16 weights (2) + FP32 master (4) + FP32 m (4)
# + FP32 v (4) + BF16 grads (2) = 16 bytes per trainable parameter.
BYTES_PER_TRAINABLE_PARAM_ADAMW = 16

DEFAULT_TARGET_EFFECTIVE_BATCH = 32
DEFAULT_HARVEST_SEQUENCES = 1024
DEFAULT_CACHE_TOP_K = 128
DEFAULT_DRAFT_OVERHEAD = 0.15
DEFAULT_MAX_TRACE_FILE_BYTES = 64 * MIB
KL_EPS = 1e-12

MAX_HIDDEN_SIZE = 131_072
MAX_VOCAB_SIZE = 4_194_304
MAX_DRAFT_HEADS = 64
MAX_SEQ_LEN = 1_048_576
MAX_EPOCHS = 10_000
MAX_LR = 1.0
MAX_SEED = (1 << 32) - 1
MAX_VRAM_BUDGET_GIB = 65_536.0
MAX_N_MAX = 256
MAX_TRACES = 1_000_000
MAX_TOKEN_ID = (1 << 31) - 1
MAX_KL_BOUND = 100.0
MAX_DRAFT_OVERHEAD = 10.0

_STRICT_INT_RE = re.compile(r"^[+-]?[0-9]+$")


@dataclass(frozen=True)
class DrafterFamilySpec:
    name: str
    display_name: str
    architecture: str
    head_modules: tuple[str, ...]
    default_temperature: float
    default_kl_weight: float
    default_ce_weight: float
    default_lora_rank: int
    default_lora_alpha: int
    default_draft_overhead: float
    target_layers_note: str


DRAFTER_FAMILIES: dict[str, DrafterFamilySpec] = {
    "draft-mtp": DrafterFamilySpec(
        name="draft-mtp",
        display_name="MTP",
        architecture="parallel_mtp_heads",
        head_modules=("rms_norm", "hidden_proj", "ffn_block", "lm_head_lora"),
        default_temperature=1.0,
        default_kl_weight=0.70,
        default_ce_weight=0.30,
        default_lora_rank=16,
        default_lora_alpha=32,
        default_draft_overhead=0.12,
        target_layers_note="final target hidden state + K parallel MTP prediction heads",
    ),
    "draft-eagle3": DrafterFamilySpec(
        name="draft-eagle3",
        display_name="EAGLE-3",
        architecture="fused_hidden_autoregressive_head",
        head_modules=("fc_fuse_3layer", "decoder_layer", "rms_norm", "lm_head_lora"),
        default_temperature=1.5,
        default_kl_weight=0.80,
        default_ce_weight=0.20,
        default_lora_rank=32,
        default_lora_alpha=64,
        default_draft_overhead=0.16,
        target_layers_note="low/mid/high target hidden states concatenated (3x hidden_size)",
    ),
    "draft-dflash": DrafterFamilySpec(
        name="draft-dflash",
        display_name="DFlash",
        architecture="block_diffusion_parallel",
        head_modules=("target_cond_proj", "diffusion_attn_block", "diffusion_ffn_block", "lm_head_lora"),
        default_temperature=1.0,
        default_kl_weight=0.75,
        default_ce_weight=0.25,
        default_lora_rank=32,
        default_lora_alpha=64,
        default_draft_overhead=0.10,
        target_layers_note="target context hidden conditioning for parallel block drafting",
    ),
    "draft-dflash2": DrafterFamilySpec(
        name="draft-dflash2",
        display_name="DFlash2",
        architecture="block_diffusion_conv_selector",
        head_modules=(
            "target_cond_proj",
            "local_conv",
            "diffusion_attn_block",
            "diffusion_ffn_block",
            "candidate_selector",
            "lm_head_lora",
        ),
        default_temperature=1.0,
        default_kl_weight=0.75,
        default_ce_weight=0.25,
        default_lora_rank=32,
        default_lora_alpha=64,
        default_draft_overhead=0.11,
        target_layers_note="target hidden states + local depthwise conv + candidate selector",
    ),
    "draft-dspark": DrafterFamilySpec(
        name="draft-dspark",
        display_name="DSpark",
        architecture="block_diffusion_markov_head",
        head_modules=(
            "target_cond_proj",
            "diffusion_attn_block",
            "diffusion_ffn_block",
            "markov_head",
            "lm_head_lora",
        ),
        default_temperature=1.0,
        default_kl_weight=0.80,
        default_ce_weight=0.20,
        default_lora_rank=32,
        default_lora_alpha=64,
        default_draft_overhead=0.13,
        target_layers_note="target hidden states + semi-autoregressive Markov transition head",
    ),
    "draft-lilicorr": DrafterFamilySpec(
        name="draft-lilicorr",
        display_name="LiliCorr",
        architecture="block_diffusion_candidate_scorer",
        head_modules=(
            "target_cond_proj",
            "diffusion_attn_block",
            "diffusion_ffn_block",
            "candidate_scorer",
            "lm_head_lora",
        ),
        default_temperature=1.0,
        default_kl_weight=0.70,
        default_ce_weight=0.30,
        default_lora_rank=32,
        default_lora_alpha=64,
        default_draft_overhead=0.14,
        target_layers_note="target hidden states + target-conditioned candidate scorer",
    ),
}

SUPPORTED_DRAFTER_FAMILIES: tuple[str, ...] = tuple(DRAFTER_FAMILIES.keys())


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant rejected: {token!r}")


def _dumps_strict_json(payload: Any, *, indent: int | None = 2) -> str:
    return json.dumps(
        payload,
        indent=indent,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
    )


def _loads_strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    if value < min_value or value > max_value:
        raise ValueError(f"{name} must be in [{min_value}, {max_value}], got {value}")
    return value


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float,
    max_value: float,
    min_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool), got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_exclusive:
        if fval <= min_value or fval > max_value:
            raise ValueError(f"{name} must be in ({min_value}, {max_value}], got {fval}")
    else:
        if fval < min_value or fval > max_value:
            raise ValueError(f"{name} must be in [{min_value}, {max_value}], got {fval}")
    return fval


def _validate_safe_path(value: Any, name: str) -> str:
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise ValueError(f"{name} must be a path string, got {type(value).__name__}")
    if not raw or not raw.strip():
        raise ValueError(f"{name} must be a non-empty path")
    for ch in raw:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise ValueError(f"{name} contains disallowed control character (0x{code:02x})")
    if raw.lstrip().startswith("-"):
        raise ValueError(f"{name} must not start with '-' (option injection guard)")
    normalized_sep = raw.replace("\\", "/")
    parts = normalized_sep.split("/")
    if any(part == ".." for part in parts):
        raise ValueError(f"{name} must not contain '..' path traversal")
    cleaned = posixpath.normpath(normalized_sep)
    if cleaned.startswith("-"):
        raise ValueError(f"{name} must not normalize to a leading '-'")
    if cleaned == ".." or any(part == ".." for part in cleaned.split("/")):
        raise ValueError(f"{name} must not contain '..' path traversal")
    return cleaned


def _validate_drafter_family(value: Any) -> DrafterFamilySpec:
    if not isinstance(value, str):
        raise ValueError(f"drafter_family must be a string, got {type(value).__name__}")
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise ValueError("drafter_family contains control characters")
    spec = DRAFTER_FAMILIES.get(value)
    if spec is None:
        supported = ", ".join(SUPPORTED_DRAFTER_FAMILIES)
        raise ValueError(f"unsupported drafter_family {value!r}; expected one of: {supported}")
    return spec


def _join_clean(base: str, child: str) -> str:
    if base == "/":
        return f"/{child}"
    return f"{base.rstrip('/')}/{child}"


def _compute_parameter_counts(
    spec: DrafterFamilySpec,
    *,
    hidden_size: int,
    vocab_size: int,
    n_draft_heads: int,
) -> dict[str, Any]:
    h = hidden_size
    v = vocab_size
    k = n_draft_heads
    r = spec.default_lora_rank

    lora_params = r * (h + v)
    extra_params = 0

    if spec.name == "draft-mtp":
        # Per head: rms_norm (H) + hidden_proj (H*H) + ffn_block (4*H*H)
        head_params = k * (5 * h * h + h)
        formula = "K*(5*H^2 + H) + r*(H + V)"
    elif spec.name == "draft-eagle3":
        # 3-layer fusion proj (3*H*H) + K*(attn 4*H^2 + ffn 4*H^2 + 2 norms)
        head_params = 3 * h * h + k * (8 * h * h + 2 * h)
        formula = "3*H^2 + K*(8*H^2 + 2*H) + r*(H + V)"
    else:
        # DFlash backbone: target_cond_proj (2*H^2) + K*(attn 4*H^2 + ffn 4*H^2 + 2 norms)
        head_params = 2 * h * h + k * (8 * h * h + 2 * h)
        if spec.name == "draft-dflash":
            formula = "2*H^2 + K*(8*H^2 + 2*H) + r*(H + V)"
        elif spec.name == "draft-dflash2":
            # local depthwise conv (kernel=4) + candidate selector (H^2 + H) per head
            extra_params = k * (h * h + 5 * h)
            formula = "2*H^2 + K*(8*H^2 + 2*H) + K*(H^2 + 5*H) + r*(H + V)"
        elif spec.name == "draft-dspark":
            # semi-autoregressive Markov transition head (2*H^2 + H) per head
            extra_params = k * (2 * h * h + h)
            formula = "2*H^2 + K*(8*H^2 + 2*H) + K*(2*H^2 + H) + r*(H + V)"
        else:
            # draft-lilicorr: target-conditioned candidate scorer (2*H^2 + H) per head
            extra_params = k * (2 * h * h + h)
            formula = "2*H^2 + K*(8*H^2 + 2*H) + K*(2*H^2 + H) + r*(H + V)"

    total_trainable = head_params + extra_params + lora_params
    return {
        "head_params": head_params,
        "extra_module_params": extra_params,
        "lora_params": lora_params,
        "lora_rank": r,
        "lora_alpha": spec.default_lora_alpha,
        "total_trainable_params": total_trainable,
        "exact_formula": formula,
    }


def _compute_cache_estimate(
    *,
    vocab_size: int,
    seq_len: int,
    cache_top_k: int,
    harvest_sequences: int = DEFAULT_HARVEST_SEQUENCES,
) -> dict[str, Any]:
    bytes_per_token_topk = cache_top_k * (BYTES_PER_FP16 + BYTES_PER_INT32)
    bytes_per_token_full = vocab_size * BYTES_PER_FP16
    bytes_per_seq_topk = seq_len * bytes_per_token_topk
    bytes_per_seq_full = seq_len * bytes_per_token_full
    est_bytes_topk = bytes_per_seq_topk * harvest_sequences
    est_bytes_full = bytes_per_seq_full * harvest_sequences
    compression_ratio = round(bytes_per_token_full / bytes_per_token_topk, 4)
    return {
        "cache_top_k": cache_top_k,
        "harvest_sequences_estimate": harvest_sequences,
        "bytes_per_token_topk": bytes_per_token_topk,
        "bytes_per_token_full": bytes_per_token_full,
        "bytes_per_sequence_topk": bytes_per_seq_topk,
        "bytes_per_sequence_full": bytes_per_seq_full,
        "estimated_cache_bytes_topk": est_bytes_topk,
        "estimated_cache_gib_topk": round(est_bytes_topk / GIB, 6),
        "estimated_cache_bytes_full": est_bytes_full,
        "estimated_cache_gib_full": round(est_bytes_full / GIB, 6),
        "compression_ratio": compression_ratio,
    }


def _fit_microbatch_to_vram(
    *,
    family: str,
    total_trainable_params: int,
    hidden_size: int,
    vocab_size: int,
    n_draft_heads: int,
    seq_len: int,
    cache_top_k: int,
    vram_budget_gib: float,
) -> dict[str, Any]:
    budget_bytes = int(vram_budget_gib * GIB)
    if budget_bytes <= 0:
        raise ValueError(f"vram_budget_gib={vram_budget_gib} converts to non-positive byte budget")

    runtime_reserve_bytes = min(int(0.5 * GIB), int(0.10 * budget_bytes))
    model_and_opt_bytes = total_trainable_params * BYTES_PER_TRAINABLE_PARAM_ADAMW
    static_bytes = runtime_reserve_bytes + model_and_opt_bytes

    # Per-sample activation memory (BF16, 4x factor for QKV/FFN/residuals)
    activation_bytes_per_sample = seq_len * hidden_size * n_draft_heads * BYTES_PER_BF16 * 4
    # Sparse top-k target-logit buffer + student full-vocab logit tensor (BF16)
    topk_buf_per_sample = seq_len * cache_top_k * (BYTES_PER_FP16 + BYTES_PER_INT32)
    student_logits_per_sample = seq_len * vocab_size * BYTES_PER_BF16
    per_sample_bytes = activation_bytes_per_sample + topk_buf_per_sample + student_logits_per_sample

    available_for_batch = budget_bytes - static_bytes
    if available_for_batch < per_sample_bytes:
        min_required_gib = (static_bytes + per_sample_bytes) / GIB
        raise ValueError(
            f"vram_budget_gib={vram_budget_gib:.4f} is infeasible for {family}: "
            f"minimum required is {min_required_gib:.4f} GiB "
            f"(static={static_bytes / GIB:.4f} GiB, "
            f"per_sample={per_sample_bytes / GIB:.4f} GiB)"
        )

    microbatch_size = 1
    for candidate in (64, 32, 16, 8, 4, 2, 1):
        if candidate <= DEFAULT_TARGET_EFFECTIVE_BATCH and candidate * per_sample_bytes <= available_for_batch:
            microbatch_size = candidate
            break

    grad_accum_steps = math.ceil(DEFAULT_TARGET_EFFECTIVE_BATCH / microbatch_size)
    effective_batch_size = microbatch_size * grad_accum_steps
    peak_estimated_bytes = static_bytes + microbatch_size * per_sample_bytes

    return {
        "vram_budget_gib": vram_budget_gib,
        "budget_bytes": budget_bytes,
        "runtime_reserve_bytes": runtime_reserve_bytes,
        "model_and_optimizer_bytes": model_and_opt_bytes,
        "static_bytes": static_bytes,
        "activation_bytes_per_sample": activation_bytes_per_sample,
        "logit_work_bytes_per_sample": topk_buf_per_sample + student_logits_per_sample,
        "per_sample_bytes": per_sample_bytes,
        "microbatch_size": microbatch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": effective_batch_size,
        "peak_estimated_bytes": peak_estimated_bytes,
        "peak_estimated_gib": round(peak_estimated_bytes / GIB, 6),
        "headroom_gib": round((budget_bytes - peak_estimated_bytes) / GIB, 6),
        "fits_budget": peak_estimated_bytes <= budget_bytes,
    }


def _assert_safe_argv(argv: Sequence[str], step_name: str) -> list[str]:
    clean: list[str] = []
    for idx, arg in enumerate(argv):
        if not isinstance(arg, str):
            raise ValueError(f"step {step_name} argv[{idx}] must be str")
        for ch in arg:
            code = ord(ch)
            if code < 0x20 or code == 0x7F:
                raise ValueError(f"step {step_name} argv[{idx}] contains control character")
        clean.append(arg)
    return clean


def build_drafter_training_plan(
    target_model: str,
    drafter_family: str,
    *,
    dataset_path: str,
    out_dir: str,
    hidden_size: int,
    vocab_size: int,
    n_draft_heads: int = 4,
    seq_len: int = 4096,
    lr: float = 3e-4,
    epochs: int = 2,
    seed: int = 42,
    vram_budget_gib: float = 16.0,
) -> dict[str, Any]:
    """Build a deterministic, VRAM-safe SP-13 drafter distillation recipe."""
    clean_target = _validate_safe_path(target_model, "target_model")
    spec = _validate_drafter_family(drafter_family)
    clean_dataset = _validate_safe_path(dataset_path, "dataset_path")
    clean_out_dir = _validate_safe_path(out_dir, "out_dir")

    clean_hidden = _validate_int(hidden_size, "hidden_size", min_value=1, max_value=MAX_HIDDEN_SIZE)
    clean_vocab = _validate_int(vocab_size, "vocab_size", min_value=2, max_value=MAX_VOCAB_SIZE)
    clean_heads = _validate_int(n_draft_heads, "n_draft_heads", min_value=1, max_value=MAX_DRAFT_HEADS)
    clean_seq_len = _validate_int(seq_len, "seq_len", min_value=1, max_value=MAX_SEQ_LEN)
    clean_lr = _validate_float(lr, "lr", min_value=0.0, max_value=MAX_LR, min_exclusive=True)
    clean_epochs = _validate_int(epochs, "epochs", min_value=1, max_value=MAX_EPOCHS)
    clean_seed = _validate_int(seed, "seed", min_value=0, max_value=MAX_SEED)
    clean_vram = _validate_float(
        vram_budget_gib,
        "vram_budget_gib",
        min_value=0.0,
        max_value=MAX_VRAM_BUDGET_GIB,
        min_exclusive=True,
    )

    cache_top_k = min(clean_vocab, DEFAULT_CACHE_TOP_K)
    params = _compute_parameter_counts(
        spec,
        hidden_size=clean_hidden,
        vocab_size=clean_vocab,
        n_draft_heads=clean_heads,
    )
    cache_est = _compute_cache_estimate(
        vocab_size=clean_vocab,
        seq_len=clean_seq_len,
        cache_top_k=cache_top_k,
    )
    memory = _fit_microbatch_to_vram(
        family=spec.name,
        total_trainable_params=params["total_trainable_params"],
        hidden_size=clean_hidden,
        vocab_size=clean_vocab,
        n_draft_heads=clean_heads,
        seq_len=clean_seq_len,
        cache_top_k=cache_top_k,
        vram_budget_gib=clean_vram,
    )

    cache_dir = _join_clean(clean_out_dir, "target_cache")
    ckpt_dir = _join_clean(clean_out_dir, "ckpt")
    gguf_out = _join_clean(clean_out_dir, f"{spec.name}.gguf")

    distillation = {
        "loss": "weighted_kl_plus_ce",
        "temperature": spec.default_temperature,
        "kl_weight": spec.default_kl_weight,
        "ce_weight": spec.default_ce_weight,
        "optimizer": "adamw_fused_bf16",
        "lr": clean_lr,
        "lr_schedule": "cosine",
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "epochs": clean_epochs,
        "seed": clean_seed,
        "deterministic": True,
    }

    steps = [
        {
            "name": "harvest",
            "shell": False,
            "description": "Harvest sparse top-K target logits and hidden-state anchors",
            "argv": _assert_safe_argv(
                [
                    "llama-eval-logits",
                    "--model",
                    clean_target,
                    "--file",
                    clean_dataset,
                    "--out",
                    cache_dir,
                    "--ctx-size",
                    str(clean_seq_len),
                    "--top-k",
                    str(cache_top_k),
                    "--seed",
                    str(clean_seed),
                ],
                "harvest",
            ),
        },
        {
            "name": "train",
            "shell": False,
            "description": f"Distill {spec.display_name} ({spec.name}) drafter head from target cache",
            "argv": _assert_safe_argv(
                [
                    "python3",
                    "-m",
                    "sandrune_drafter_trainer",
                    "--family",
                    spec.name,
                    "--target-model",
                    clean_target,
                    "--cache-dir",
                    cache_dir,
                    "--output-dir",
                    ckpt_dir,
                    "--hidden-size",
                    str(clean_hidden),
                    "--vocab-size",
                    str(clean_vocab),
                    "--n-draft-heads",
                    str(clean_heads),
                    "--seq-len",
                    str(clean_seq_len),
                    "--microbatch-size",
                    str(memory["microbatch_size"]),
                    "--grad-accum",
                    str(memory["grad_accum_steps"]),
                    "--lr",
                    repr(clean_lr),
                    "--epochs",
                    str(clean_epochs),
                    "--temperature",
                    repr(spec.default_temperature),
                    "--kl-weight",
                    repr(spec.default_kl_weight),
                    "--ce-weight",
                    repr(spec.default_ce_weight),
                    "--lora-rank",
                    str(spec.default_lora_rank),
                    "--lora-alpha",
                    str(spec.default_lora_alpha),
                    "--seed",
                    str(clean_seed),
                ],
                "train",
            ),
        },
        {
            "name": "export",
            "shell": False,
            "description": f"Convert distilled {spec.name} checkpoint to GGUF",
            "argv": _assert_safe_argv(
                [
                    "python3",
                    "convert_hf_to_gguf.py",
                    ckpt_dir,
                    "--outfile",
                    gguf_out,
                    "--outtype",
                    "f16",
                ],
                "export",
            ),
        },
    ]

    plan: dict[str, Any] = {
        "schema": SCHEMA,
        "kind": "drafter_training_plan",
        "target_model": clean_target,
        "drafter_family": spec.name,
        "drafter_display_name": spec.display_name,
        "architecture": spec.architecture,
        "head_modules": list(spec.head_modules),
        "target_layers_note": spec.target_layers_note,
        "dataset_path": clean_dataset,
        "out_dir": clean_out_dir,
        "export_gguf": gguf_out,
        "geometry": {
            "hidden_size": clean_hidden,
            "vocab_size": clean_vocab,
            "n_draft_heads": clean_heads,
            "seq_len": clean_seq_len,
        },
        "parameter_counts": params,
        "target_logit_cache": cache_est,
        "memory": memory,
        "distillation": distillation,
        "default_draft_overhead": spec.default_draft_overhead,
        "steps": steps,
    }
    digest = hashlib.sha256(_dumps_strict_json(plan, indent=None).encode("ascii")).hexdigest()
    plan["recipe_sha256"] = digest
    return plan


def _bernoulli_kl(p_target: float, p_draft: float) -> float:
    """Non-negative Bernoulli KL D_KL(Bern(p_target) || Bern(p_draft))."""
    q = min(1.0 - KL_EPS, max(KL_EPS, p_draft))
    kl = 0.0
    if p_target > 0.0:
        kl += p_target * math.log(p_target / q)
    if p_target < 1.0:
        one_minus_p = 1.0 - p_target
        kl += one_minus_p * math.log(one_minus_p / (1.0 - q))
    if not math.isfinite(kl):
        raise ValueError("computed KL divergence is non-finite")
    return 0.0 if kl < 0.0 else kl


def _validate_token_list(value: Any, label: str) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of ints, got {type(value).__name__}")
    if len(value) == 0:
        raise ValueError(f"{label} must not be empty")
    out: list[int] = []
    for idx, tok in enumerate(value):
        out.append(_validate_int(tok, f"{label}[{idx}]", min_value=0, max_value=MAX_TOKEN_ID))
    return out


def _validate_prob_list(value: Any, label: str, expected_len: int) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of floats, got {type(value).__name__}")
    if len(value) != expected_len:
        raise ValueError(f"{label} length {len(value)} does not match token length {expected_len}")
    out: list[float] = []
    for idx, raw_p in enumerate(value):
        out.append(_validate_float(raw_p, f"{label}[{idx}]", min_value=0.0, max_value=1.0))
    return out


def evaluate_drafter_checkpoint(
    traces: Sequence[Mapping[str, Any]],
    *,
    n_max: int = 5,
    min_accept_rate: float = 0.55,
    max_kl: float = 0.50,
    draft_overhead: float = DEFAULT_DRAFT_OVERHEAD,
) -> dict[str, Any]:
    """Evaluate empirical draft acceptance, speedup, KL divergence, and gate verdict."""
    clean_n_max = _validate_int(n_max, "n_max", min_value=1, max_value=MAX_N_MAX)
    clean_min_accept = _validate_float(min_accept_rate, "min_accept_rate", min_value=0.0, max_value=1.0)
    clean_max_kl = _validate_float(max_kl, "max_kl", min_value=0.0, max_value=MAX_KL_BOUND)
    clean_overhead = _validate_float(draft_overhead, "draft_overhead", min_value=0.0, max_value=MAX_DRAFT_OVERHEAD)

    if isinstance(traces, (str, bytes, dict)) or not isinstance(traces, (list, tuple)):
        raise ValueError(f"traces must be a non-empty list of trace dicts, got {type(traces).__name__}")
    if len(traces) == 0:
        raise ValueError("traces must not be empty")
    if len(traces) > MAX_TRACES:
        raise ValueError(f"traces length {len(traces)} exceeds max {MAX_TRACES}")

    prefix_accepted_counts = [0] * clean_n_max
    position_seen_counts = [0] * clean_n_max
    raw_match_counts = [0] * clean_n_max
    total_accepted = 0
    total_drafted = 0
    kl_sum = 0.0
    kl_count = 0
    has_probs_mode: bool | None = None

    for idx, item in enumerate(traces):
        if not isinstance(item, Mapping):
            raise ValueError(f"traces[{idx}] must be a mapping, got {type(item).__name__}")
        if "draft_tokens" not in item or "target_tokens" not in item:
            raise ValueError(f"traces[{idx}] must include both 'draft_tokens' and 'target_tokens'")

        draft_toks = _validate_token_list(item["draft_tokens"], f"traces[{idx}].draft_tokens")
        target_toks = _validate_token_list(item["target_tokens"], f"traces[{idx}].target_tokens")
        if len(draft_toks) != len(target_toks):
            raise ValueError(
                f"traces[{idx}] length mismatch: draft_tokens={len(draft_toks)} vs target_tokens={len(target_toks)}"
            )
        step_len = len(draft_toks)
        if step_len > clean_n_max:
            raise ValueError(f"traces[{idx}] length {step_len} exceeds n_max={clean_n_max}")

        dp_present = "draft_probs" in item and item["draft_probs"] is not None
        tp_present = "target_probs" in item and item["target_probs"] is not None
        if dp_present != tp_present:
            raise ValueError(
                f"traces[{idx}] must provide both 'draft_probs' and 'target_probs', or neither"
            )
        if has_probs_mode is None:
            has_probs_mode = dp_present
        elif has_probs_mode != dp_present:
            raise ValueError(
                f"traces[{idx}] probability presence is inconsistent with earlier traces"
            )

        contiguous = 0
        still_matching = True
        for pos in range(step_len):
            position_seen_counts[pos] += 1
            matched = draft_toks[pos] == target_toks[pos]
            if matched:
                raw_match_counts[pos] += 1
            if still_matching and matched:
                contiguous += 1
                prefix_accepted_counts[pos] += 1
            else:
                still_matching = False

        total_accepted += contiguous
        total_drafted += step_len

        if dp_present:
            draft_probs = _validate_prob_list(item["draft_probs"], f"traces[{idx}].draft_probs", step_len)
            target_probs = _validate_prob_list(item["target_probs"], f"traces[{idx}].target_probs", step_len)
            for pos in range(step_len):
                kl_sum += _bernoulli_kl(target_probs[pos], draft_probs[pos])
                kl_count += 1

    num_traces = len(traces)
    per_position_accept_rate: dict[str, float] = {}
    conditional_accept_rate: dict[str, float | None] = {}
    for k in range(1, clean_n_max + 1):
        alpha_k = prefix_accepted_counts[k - 1] / num_traces
        per_position_accept_rate[f"alpha_{k}"] = round(alpha_k, 8)
        if k == 1:
            denom = position_seen_counts[0]
            conditional_accept_rate[f"pos_{k}"] = round(prefix_accepted_counts[0] / denom, 8) if denom > 0 else None
        else:
            prev = prefix_accepted_counts[k - 2]
            conditional_accept_rate[f"pos_{k}"] = (
                round(prefix_accepted_counts[k - 1] / prev, 8) if prev > 0 else None
            )

    mean_accepted = total_accepted / num_traces
    mean_tokens_per_step = 1.0 + mean_accepted
    accept_rate = total_accepted / total_drafted
    estimated_speedup = mean_tokens_per_step / (1.0 + clean_overhead)

    if not all(math.isfinite(x) for x in (mean_accepted, mean_tokens_per_step, accept_rate, estimated_speedup)):
        raise ValueError("computed evaluation metrics are non-finite")

    mean_kl: float | None = None
    if kl_count > 0:
        raw_mean_kl = kl_sum / kl_count
        if not math.isfinite(raw_mean_kl):
            raise ValueError("computed mean_kl is non-finite")
        mean_kl = round(raw_mean_kl, 8)

    reasons: list[str] = []
    if accept_rate < clean_min_accept:
        reasons.append(f"accept_rate {accept_rate:.6f} < min_accept_rate {clean_min_accept:.6f}")

    if mean_kl is None:
        kl_gate_status = "skipped_no_probs"
    elif mean_kl > clean_max_kl:
        kl_gate_status = "fail"
        reasons.append(f"mean_kl {mean_kl:.6f} > max_kl {clean_max_kl:.6f}")
    else:
        kl_gate_status = "pass"

    verdict = "SHIP" if not reasons else "REJECT"

    return {
        "schema": SCHEMA,
        "kind": "drafter_checkpoint_eval",
        "num_traces": num_traces,
        "n_max": clean_n_max,
        "total_drafted_tokens": total_drafted,
        "total_accepted_tokens": total_accepted,
        "accept_rate": round(accept_rate, 8),
        "per_position_accept_rate": per_position_accept_rate,
        "conditional_accept_rate": conditional_accept_rate,
        "position_seen_counts": position_seen_counts,
        "raw_match_counts": raw_match_counts,
        "mean_accepted_tokens": round(mean_accepted, 8),
        "mean_tokens_per_step": round(mean_tokens_per_step, 8),
        "draft_overhead": clean_overhead,
        "estimated_speedup": round(estimated_speedup, 8),
        "mean_kl": mean_kl,
        "kl_samples": kl_count,
        "kl_gate_status": kl_gate_status,
        "thresholds": {
            "min_accept_rate": clean_min_accept,
            "max_kl": clean_max_kl,
        },
        "verdict": verdict,
        "gate_reasons": reasons,
    }


def _parse_cli_int(raw: str, name: str) -> int:
    if not isinstance(raw, str) or not _STRICT_INT_RE.match(raw.strip()):
        raise ValueError(f"{name} must be a strict ASCII integer, got {raw!r}")
    return int(raw.strip(), 10)


def _parse_cli_float(raw: str, name: str) -> float:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    text = raw.strip()
    try:
        val = float(text)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range: {text!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {text!r}")
    return val


def _load_traces_file(path_str: str) -> list[Mapping[str, Any]]:
    clean = _validate_safe_path(path_str, "traces_file")
    path = Path(clean)
    if path.is_symlink():
        raise ValueError(f"refusing to read symlink traces_file: {clean}")
    size = path.stat().st_size
    if size > DEFAULT_MAX_TRACE_FILE_BYTES:
        raise ValueError(
            f"traces_file exceeds max allowed size ({size} > {DEFAULT_MAX_TRACE_FILE_BYTES} bytes)"
        )
    raw = path.read_bytes().decode("utf-8")
    data = _loads_strict_json(raw)
    if isinstance(data, dict):
        if "traces" not in data:
            raise ValueError("traces_file JSON object must contain 'traces' key")
        traces = data["traces"]
    elif isinstance(data, list):
        traces = data
    else:
        raise ValueError(
            f"traces_file JSON must be a list or object with 'traces', got {type(data).__name__}"
        )
    if not isinstance(traces, list):
        raise ValueError(f"'traces' must be a list, got {type(traces).__name__}")
    return traces


def _write_json_atomic(path_str: str, payload: dict[str, Any]) -> None:
    clean = _validate_safe_path(path_str, "out")
    target = Path(clean)
    if target.is_symlink():
        raise ValueError(f"refusing to write through symlink: {clean}")
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (_dumps_strict_json(payload, indent=2) + "\n").encode("ascii")
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    if tmp.is_symlink():
        raise ValueError(f"refusing to write through temp symlink: {tmp}")
    try:
        with tmp.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _format_plan_text(plan: dict[str, Any]) -> str:
    mem = plan["memory"]
    params = plan["parameter_counts"]
    cache = plan["target_logit_cache"]
    lines = [
        f"SP-13 Drafter Training Plan ({plan['schema']})",
        f"  family:          {plan['drafter_family']} ({plan['drafter_display_name']})",
        f"  target_model:    {plan['target_model']}",
        f"  dataset_path:    {plan['dataset_path']}",
        f"  out_dir:         {plan['out_dir']}",
        f"  trainable_params:{params['total_trainable_params']}",
        f"  cache_topk_gib:  {cache['estimated_cache_gib_topk']:.4f} GiB (x{cache['compression_ratio']:.2f} vs full)",
        f"  microbatch:      {mem['microbatch_size']} x grad_accum {mem['grad_accum_steps']} (eff={mem['effective_batch_size']})",
        f"  peak_vram_gib:   {mem['peak_estimated_gib']:.4f} / {mem['vram_budget_gib']:.4f} GiB",
        f"  recipe_sha256:   {plan['recipe_sha256']}",
        "  steps:",
    ]
    for step in plan["steps"]:
        lines.append(f"    - {step['name']} (shell={step['shell']}): {' '.join(step['argv'])}")
    return "\n".join(lines)


def _format_eval_text(result: dict[str, Any]) -> str:
    kl_str = "n/a" if result["mean_kl"] is None else f"{result['mean_kl']:.6f}"
    lines = [
        f"SP-13 Drafter Checkpoint Eval ({result['schema']})",
        f"  verdict:          {result['verdict']}",
        f"  num_traces:       {result['num_traces']}",
        f"  accept_rate:      {result['accept_rate']:.6f} (min={result['thresholds']['min_accept_rate']:.6f})",
        f"  mean_tokens/step: {result['mean_tokens_per_step']:.4f}",
        f"  est_speedup:      {result['estimated_speedup']:.4f}x (overhead={result['draft_overhead']:.4f})",
        f"  mean_kl:          {kl_str} ({result['kl_gate_status']})",
    ]
    if result["gate_reasons"]:
        lines.append(f"  gate_reasons:     {'; '.join(result['gate_reasons'])}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.drafter_train",
        description="SP-13 drafter distillation recipe planner and acceptance evaluator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_p = sub.add_parser("plan", help="Build a deterministic drafter training plan")
    plan_p.add_argument("--target-model", required=True)
    plan_p.add_argument("--drafter-family", required=True)
    plan_p.add_argument("--dataset-path", required=True)
    plan_p.add_argument("--out-dir", required=True)
    plan_p.add_argument("--hidden-size", required=True)
    plan_p.add_argument("--vocab-size", required=True)
    plan_p.add_argument("--n-draft-heads", default="4")
    plan_p.add_argument("--seq-len", default="4096")
    plan_p.add_argument("--lr", default="3e-4")
    plan_p.add_argument("--epochs", default="2")
    plan_p.add_argument("--seed", default="42")
    plan_p.add_argument("--vram-budget-gib", default="16.0")
    plan_p.add_argument("--out", default=None)
    plan_p.add_argument("--json", action="store_true")

    eval_p = sub.add_parser("eval", help="Evaluate empirical acceptance rate and KL divergence")
    eval_p.add_argument("--traces-file", required=True)
    eval_p.add_argument("--n-max", default="5")
    eval_p.add_argument("--min-accept-rate", default="0.55")
    eval_p.add_argument("--max-kl", default="0.50")
    eval_p.add_argument("--draft-overhead", default=str(DEFAULT_DRAFT_OVERHEAD))
    eval_p.add_argument("--out", default=None)
    eval_p.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "plan":
            result = build_drafter_training_plan(
                args.target_model,
                args.drafter_family,
                dataset_path=args.dataset_path,
                out_dir=args.out_dir,
                hidden_size=_parse_cli_int(args.hidden_size, "hidden_size"),
                vocab_size=_parse_cli_int(args.vocab_size, "vocab_size"),
                n_draft_heads=_parse_cli_int(args.n_draft_heads, "n_draft_heads"),
                seq_len=_parse_cli_int(args.seq_len, "seq_len"),
                lr=_parse_cli_float(args.lr, "lr"),
                epochs=_parse_cli_int(args.epochs, "epochs"),
                seed=_parse_cli_int(args.seed, "seed"),
                vram_budget_gib=_parse_cli_float(args.vram_budget_gib, "vram_budget_gib"),
            )
            if args.out is not None:
                _write_json_atomic(args.out, result)
            if args.json:
                print(_dumps_strict_json(result, indent=2))
            else:
                print(_format_plan_text(result))
            return 0

        if args.command == "eval":
            traces = _load_traces_file(args.traces_file)
            result = evaluate_drafter_checkpoint(
                traces,
                n_max=_parse_cli_int(args.n_max, "n_max"),
                min_accept_rate=_parse_cli_float(args.min_accept_rate, "min_accept_rate"),
                max_kl=_parse_cli_float(args.max_kl, "max_kl"),
                draft_overhead=_parse_cli_float(args.draft_overhead, "draft_overhead"),
            )
            if args.out is not None:
                _write_json_atomic(args.out, result)
            if args.json:
                print(_dumps_strict_json(result, indent=2))
            else:
                print(_format_eval_text(result))
            return 0

        raise ValueError(f"unknown command: {args.command!r}")
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
