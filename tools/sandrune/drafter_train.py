#!/usr/bin/env python3
"""SP-13: Drafter distillation recipe planner and acceptance-rate evaluator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import posixpath
import re
from typing import Any, Mapping, Sequence

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.drafter_train_sp13.v1"
GIB, MIB = 1024 * 1024 * 1024, 1024 * 1024
BYTES_PER_BF16, BYTES_PER_FP16, BYTES_PER_INT32, BYTES_PER_TRAINABLE_PARAM_ADAMW = 2, 2, 4, 16
DEFAULT_TARGET_EFFECTIVE_BATCH, DEFAULT_HARVEST_SEQUENCES, DEFAULT_CACHE_TOP_K = 32, 1024, 128
DEFAULT_DRAFT_OVERHEAD, DEFAULT_MAX_TRACE_FILE_BYTES, KL_EPS = 0.15, 64 * MIB, 1e-12
MAX_HIDDEN_SIZE, MAX_VOCAB_SIZE, MAX_DRAFT_HEADS, MAX_SEQ_LEN = 131_072, 4_194_304, 64, 1_048_576
MAX_EPOCHS, MAX_LR, MAX_SEED, MAX_VRAM_BUDGET_GIB = 10_000, 1.0, (1 << 32) - 1, 65_536.0
MAX_N_MAX, MAX_TRACES, MAX_TOKEN_ID, MAX_KL_BOUND, MAX_DRAFT_OVERHEAD = 256, 1_000_000, (1 << 31) - 1, 100.0, 10.0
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
    k: DrafterFamilySpec(**{**v, "head_modules": tuple(v["head_modules"])})
    for k, v in _pb.load_planner_catalog("drafter_train_families").items()
}
_PARAM_FORMULAS: dict[str, list[Any]] = dict(_pb.load_planner_catalog("drafter_train_param_formulas"))
SUPPORTED_DRAFTER_FAMILIES: tuple[str, ...] = tuple(DRAFTER_FAMILIES.keys())

_dumps_strict_json = _pb.dumps_strict_json
_loads_strict_json = _pb.loads_strict_json


def _validate_int(value: Any, name: str, *, min_value: int, max_value: int) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value)


def _validate_float(value: Any, name: str, *, min_value: float, max_value: float, min_exclusive: bool = False) -> float:
    try:
        fval = _pb.require_finite_float(value, name)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float range") from exc
    if (fval <= min_value if min_exclusive else fval < min_value) or fval > max_value:
        br = "(" if min_exclusive else "["
        raise ValueError(f"{name} must be in {br}{min_value}, {max_value}], got {fval}")
    return fval


def _validate_safe_path(value: Any, name: str) -> str:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"{name} must be a path string, got {type(value).__name__}")
    raw = str(value)
    if not raw.strip():
        raise ValueError(f"{name} must be a non-empty path")
    _pb.reject_control_chars(raw, name)
    if raw.lstrip().startswith("-"):
        raise ValueError(f"{name} must not start with '-' (option injection guard)")
    norm = raw.replace("\\", "/")
    if any(part == ".." for part in norm.split("/")):
        raise ValueError(f"{name} must not contain '..' path traversal")
    cleaned = posixpath.normpath(norm)
    if cleaned.startswith("-"):
        raise ValueError(f"{name} must not normalize to a leading '-'")
    if cleaned == ".." or any(part == ".." for part in cleaned.split("/")):
        raise ValueError(f"{name} must not contain '..' path traversal")
    return cleaned


def _validate_drafter_family(value: Any) -> DrafterFamilySpec:
    _pb.require_str(value, "drafter_family")
    spec = DRAFTER_FAMILIES.get(value)
    if spec is None:
        raise ValueError(f"unsupported drafter_family {value!r}; expected one of: {', '.join(SUPPORTED_DRAFTER_FAMILIES)}")
    return spec


def _join_clean(base: str, child: str) -> str:
    return f"/{child}" if base == "/" else f"{base.rstrip('/')}/{child}"


def _compute_parameter_counts(spec: DrafterFamilySpec, *, hidden_size: int, vocab_size: int, n_draft_heads: int) -> dict[str, Any]:
    h, v, k, r = hidden_size, vocab_size, n_draft_heads, spec.default_lora_rank
    c_h2, c_kh2, c_kh, c_eh2, c_eh, formula = _PARAM_FORMULAS[spec.name]
    head_params = c_h2 * h * h + k * (c_kh2 * h * h + c_kh * h)
    extra_params = k * (c_eh2 * h * h + c_eh * h)
    lora_params = r * (h + v)
    return {
        "head_params": head_params,
        "extra_module_params": extra_params,
        "lora_params": lora_params,
        "lora_rank": r,
        "lora_alpha": spec.default_lora_alpha,
        "total_trainable_params": head_params + extra_params + lora_params,
        "exact_formula": formula,
    }


def _compute_cache_estimate(*, vocab_size: int, seq_len: int, cache_top_k: int, harvest_sequences: int = DEFAULT_HARVEST_SEQUENCES) -> dict[str, Any]:
    bpt_topk = cache_top_k * (BYTES_PER_FP16 + BYTES_PER_INT32)
    bpt_full = vocab_size * BYTES_PER_FP16
    bps_topk, bps_full = seq_len * bpt_topk, seq_len * bpt_full
    est_topk, est_full = bps_topk * harvest_sequences, bps_full * harvest_sequences
    return {
        "cache_top_k": cache_top_k,
        "harvest_sequences_estimate": harvest_sequences,
        "bytes_per_token_topk": bpt_topk,
        "bytes_per_token_full": bpt_full,
        "bytes_per_sequence_topk": bps_topk,
        "bytes_per_sequence_full": bps_full,
        "estimated_cache_bytes_topk": est_topk,
        "estimated_cache_gib_topk": round(est_topk / GIB, 6),
        "estimated_cache_bytes_full": est_full,
        "estimated_cache_gib_full": round(est_full / GIB, 6),
        "compression_ratio": round(bpt_full / bpt_topk, 4),
    }


def _fit_microbatch_to_vram(
    *, family: str, total_trainable_params: int, hidden_size: int, vocab_size: int,
    n_draft_heads: int, seq_len: int, cache_top_k: int, vram_budget_gib: float,
) -> dict[str, Any]:
    budget_bytes = int(vram_budget_gib * GIB)
    if budget_bytes <= 0:
        raise ValueError(f"vram_budget_gib={vram_budget_gib} converts to non-positive byte budget")
    runtime_reserve = min(int(0.5 * GIB), int(0.10 * budget_bytes))
    model_opt_bytes = total_trainable_params * BYTES_PER_TRAINABLE_PARAM_ADAMW
    static_bytes = runtime_reserve + model_opt_bytes
    act_bytes = seq_len * hidden_size * n_draft_heads * BYTES_PER_BF16 * 4
    logit_bytes = seq_len * (cache_top_k * (BYTES_PER_FP16 + BYTES_PER_INT32) + vocab_size * BYTES_PER_BF16)
    per_sample = act_bytes + logit_bytes
    avail = budget_bytes - static_bytes
    if avail < per_sample:
        raise ValueError(
            f"vram_budget_gib={vram_budget_gib:.4f} is infeasible for {family}: "
            f"minimum required is {(static_bytes + per_sample) / GIB:.4f} GiB "
            f"(static={static_bytes / GIB:.4f} GiB, per_sample={per_sample / GIB:.4f} GiB)"
        )
    microbatch = next((c for c in (32, 16, 8, 4, 2, 1) if c * per_sample <= avail), 1)
    grad_accum = math.ceil(DEFAULT_TARGET_EFFECTIVE_BATCH / microbatch)
    peak = static_bytes + microbatch * per_sample
    return {
        "vram_budget_gib": vram_budget_gib,
        "budget_bytes": budget_bytes,
        "runtime_reserve_bytes": runtime_reserve,
        "model_and_optimizer_bytes": model_opt_bytes,
        "static_bytes": static_bytes,
        "activation_bytes_per_sample": act_bytes,
        "logit_work_bytes_per_sample": logit_bytes,
        "per_sample_bytes": per_sample,
        "microbatch_size": microbatch,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": microbatch * grad_accum,
        "peak_estimated_bytes": peak,
        "peak_estimated_gib": round(peak / GIB, 6),
        "headroom_gib": round((budget_bytes - peak) / GIB, 6),
        "fits_budget": peak <= budget_bytes,
    }


def _assert_safe_argv(argv: Sequence[str], step_name: str) -> list[str]:
    return [_pb.reject_control_chars(arg, f"step {step_name} argv[{i}]") for i, arg in enumerate(argv)]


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
    clean_vram = _validate_float(vram_budget_gib, "vram_budget_gib", min_value=0.0, max_value=MAX_VRAM_BUDGET_GIB, min_exclusive=True)

    cache_top_k = min(clean_vocab, DEFAULT_CACHE_TOP_K)
    params = _compute_parameter_counts(spec, hidden_size=clean_hidden, vocab_size=clean_vocab, n_draft_heads=clean_heads)
    cache_est = _compute_cache_estimate(vocab_size=clean_vocab, seq_len=clean_seq_len, cache_top_k=cache_top_k)
    memory = _fit_microbatch_to_vram(
        family=spec.name, total_trainable_params=params["total_trainable_params"],
        hidden_size=clean_hidden, vocab_size=clean_vocab, n_draft_heads=clean_heads,
        seq_len=clean_seq_len, cache_top_k=cache_top_k, vram_budget_gib=clean_vram,
    )
    cache_dir, ckpt_dir = _join_clean(clean_out_dir, "target_cache"), _join_clean(clean_out_dir, "ckpt")
    gguf_out = _join_clean(clean_out_dir, f"{spec.name}.gguf")

    steps = [
        {
            "name": "harvest", "shell": False,
            "description": "Harvest sparse top-K target logits and hidden-state anchors",
            "argv": _assert_safe_argv(["llama-eval-logits", "--model", clean_target, "--file", clean_dataset, "--out", cache_dir, "--ctx-size", str(clean_seq_len), "--top-k", str(cache_top_k), "--seed", str(clean_seed)], "harvest"),
        },
        {
            "name": "train", "shell": False,
            "description": f"Distill {spec.display_name} ({spec.name}) drafter head from target cache",
            "argv": _assert_safe_argv([
                "python3", "-m", "sandrune_drafter_trainer", "--family", spec.name,
                "--target-model", clean_target, "--cache-dir", cache_dir, "--output-dir", ckpt_dir,
                "--hidden-size", str(clean_hidden), "--vocab-size", str(clean_vocab),
                "--n-draft-heads", str(clean_heads), "--seq-len", str(clean_seq_len),
                "--microbatch-size", str(memory["microbatch_size"]), "--grad-accum", str(memory["grad_accum_steps"]),
                "--lr", repr(clean_lr), "--epochs", str(clean_epochs),
                "--temperature", repr(spec.default_temperature), "--kl-weight", repr(spec.default_kl_weight),
                "--ce-weight", repr(spec.default_ce_weight), "--lora-rank", str(spec.default_lora_rank),
                "--lora-alpha", str(spec.default_lora_alpha), "--seed", str(clean_seed),
            ], "train"),
        },
        {
            "name": "export", "shell": False,
            "description": f"Convert distilled {spec.name} checkpoint to GGUF",
            "argv": _assert_safe_argv(["python3", "convert_hf_to_gguf.py", ckpt_dir, "--outfile", gguf_out, "--outtype", "f16"], "export"),
        },
    ]

    plan: dict[str, Any] = {
        "schema": SCHEMA, "kind": "drafter_training_plan",
        "target_model": clean_target, "drafter_family": spec.name, "drafter_display_name": spec.display_name,
        "architecture": spec.architecture, "head_modules": list(spec.head_modules),
        "target_layers_note": spec.target_layers_note, "dataset_path": clean_dataset,
        "out_dir": clean_out_dir, "export_gguf": gguf_out,
        "geometry": {"hidden_size": clean_hidden, "vocab_size": clean_vocab, "n_draft_heads": clean_heads, "seq_len": clean_seq_len},
        "parameter_counts": params, "target_logit_cache": cache_est, "memory": memory,
        "distillation": {
            "loss": "weighted_kl_plus_ce", "temperature": spec.default_temperature,
            "kl_weight": spec.default_kl_weight, "ce_weight": spec.default_ce_weight,
            "optimizer": "adamw_fused_bf16", "lr": clean_lr, "lr_schedule": "cosine",
            "warmup_ratio": 0.05, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "epochs": clean_epochs, "seed": clean_seed, "deterministic": True,
        },
        "default_draft_overhead": spec.default_draft_overhead, "steps": steps,
    }
    plan["recipe_sha256"] = hashlib.sha256(_dumps_strict_json(plan, indent=None).encode("ascii")).hexdigest()
    return plan


def _bernoulli_kl(p_target: float, p_draft: float) -> float:
    q = min(1.0 - KL_EPS, max(KL_EPS, p_draft))
    kl = (p_target * math.log(p_target / q) if p_target > 0.0 else 0.0) + ((1.0 - p_target) * math.log((1.0 - p_target) / (1.0 - q)) if p_target < 1.0 else 0.0)
    if not math.isfinite(kl):
        raise ValueError("computed KL divergence is non-finite")
    return 0.0 if kl < 0.0 else kl


def _validate_list(value: Any, label: str, *, expected_len: int | None = None, as_float: bool = False) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list, got {type(value).__name__}")
    if expected_len is None and len(value) == 0:
        raise ValueError(f"{label} must not be empty")
    if expected_len is not None and len(value) != expected_len:
        raise ValueError(f"{label} length {len(value)} does not match token length {expected_len}")
    if as_float:
        return [_validate_float(x, f"{label}[{i}]", min_value=0.0, max_value=1.0) for i, x in enumerate(value)]
    return [_validate_int(x, f"{label}[{i}]", min_value=0, max_value=MAX_TOKEN_ID) for i, x in enumerate(value)]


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
    if isinstance(traces, (str, bytes, dict)) or not isinstance(traces, (list, tuple)) or not traces:
        raise ValueError("traces must be a non-empty list of trace dicts")
    if len(traces) > MAX_TRACES:
        raise ValueError(f"traces length {len(traces)} exceeds max {MAX_TRACES}")

    prefix_acc, pos_seen, raw_match = [0] * clean_n_max, [0] * clean_n_max, [0] * clean_n_max
    total_acc = total_drafted = kl_count = 0
    kl_sum = 0.0
    has_probs_mode: bool | None = None

    for idx, item in enumerate(traces):
        if not isinstance(item, Mapping):
            raise ValueError(f"traces[{idx}] must be a mapping, got {type(item).__name__}")
        if "draft_tokens" not in item or "target_tokens" not in item:
            raise ValueError(f"traces[{idx}] must include both 'draft_tokens' and 'target_tokens'")
        dt = _validate_list(item["draft_tokens"], f"traces[{idx}].draft_tokens")
        tt = _validate_list(item["target_tokens"], f"traces[{idx}].target_tokens")
        if len(dt) != len(tt):
            raise ValueError(f"traces[{idx}] length mismatch: draft_tokens={len(dt)} vs target_tokens={len(tt)}")
        if len(dt) > clean_n_max:
            raise ValueError(f"traces[{idx}] length {len(dt)} exceeds n_max={clean_n_max}")
        dp_ok = item.get("draft_probs") is not None
        tp_ok = item.get("target_probs") is not None
        if dp_ok != tp_ok:
            raise ValueError(f"traces[{idx}] must provide both 'draft_probs' and 'target_probs', or neither")
        if has_probs_mode is None:
            has_probs_mode = dp_ok
        elif has_probs_mode != dp_ok:
            raise ValueError(f"traces[{idx}] probability presence is inconsistent with earlier traces")

        still = True
        for pos, (d, t) in enumerate(zip(dt, tt)):
            pos_seen[pos] += 1
            if d == t:
                raw_match[pos] += 1
            if still and d == t:
                prefix_acc[pos] += 1
                total_acc += 1
            else:
                still = False
        total_drafted += len(dt)
        if dp_ok:
            dp = _validate_list(item["draft_probs"], f"traces[{idx}].draft_probs", expected_len=len(dt), as_float=True)
            tp = _validate_list(item["target_probs"], f"traces[{idx}].target_probs", expected_len=len(dt), as_float=True)
            for t_p, d_p in zip(tp, dp):
                kl_sum += _bernoulli_kl(t_p, d_p)
                kl_count += 1

    num_traces = len(traces)
    per_pos = {f"alpha_{k}": round(prefix_acc[k - 1] / num_traces, 8) for k in range(1, clean_n_max + 1)}
    cond_pos = {
        f"pos_{k}": (round(prefix_acc[k - 1] / (pos_seen[0] if k == 1 else prefix_acc[k - 2]), 8)
                     if (pos_seen[0] if k == 1 else prefix_acc[k - 2]) > 0 else None)
        for k in range(1, clean_n_max + 1)
    }
    mean_acc = total_acc / num_traces
    mean_tok = 1.0 + mean_acc
    acc_rate = total_acc / total_drafted
    speedup = mean_tok / (1.0 + clean_overhead)
    if not all(math.isfinite(x) for x in (mean_acc, mean_tok, acc_rate, speedup)):
        raise ValueError("computed evaluation metrics are non-finite")
    mean_kl = round(kl_sum / kl_count, 8) if kl_count > 0 else None
    if mean_kl is not None and not math.isfinite(mean_kl):
        raise ValueError("computed mean_kl is non-finite")

    reasons: list[str] = []
    if acc_rate < clean_min_accept:
        reasons.append(f"accept_rate {acc_rate:.6f} < min_accept_rate {clean_min_accept:.6f}")
    if mean_kl is None:
        kl_status = "skipped_no_probs"
    elif mean_kl > clean_max_kl:
        kl_status = "fail"
        reasons.append(f"mean_kl {mean_kl:.6f} > max_kl {clean_max_kl:.6f}")
    else:
        kl_status = "pass"

    return {
        "schema": SCHEMA, "kind": "drafter_checkpoint_eval", "num_traces": num_traces, "n_max": clean_n_max,
        "total_drafted_tokens": total_drafted, "total_accepted_tokens": total_acc,
        "accept_rate": round(acc_rate, 8), "per_position_accept_rate": per_pos,
        "conditional_accept_rate": cond_pos, "position_seen_counts": pos_seen, "raw_match_counts": raw_match,
        "mean_accepted_tokens": round(mean_acc, 8), "mean_tokens_per_step": round(mean_tok, 8),
        "draft_overhead": clean_overhead, "estimated_speedup": round(speedup, 8),
        "mean_kl": mean_kl, "kl_samples": kl_count, "kl_gate_status": kl_status,
        "thresholds": {"min_accept_rate": clean_min_accept, "max_kl": clean_max_kl},
        "verdict": "SHIP" if not reasons else "REJECT", "gate_reasons": reasons,
    }


def _parse_cli_int(raw: str, name: str) -> int:
    if not isinstance(raw, str) or not _STRICT_INT_RE.match(raw.strip()):
        raise ValueError(f"{name} must be a strict ASCII integer, got {raw!r}")
    return int(raw.strip(), 10)


def _parse_cli_float(raw: str, name: str) -> float:
    try:
        return _pb.parse_cli_float(raw)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(f"{name} must be a finite number, got {raw!r}") from exc


def _load_traces_file(path_str: str) -> list[Mapping[str, Any]]:
    clean = _validate_safe_path(path_str, "traces_file")
    data = _pb.load_json_spec(clean, max_bytes=DEFAULT_MAX_TRACE_FILE_BYTES, reject_duplicates=False, require_object=False)
    if isinstance(data, dict):
        if "traces" not in data:
            raise ValueError("traces_file JSON object must contain 'traces' key")
        data = data["traces"]
    if not isinstance(data, list):
        raise ValueError(f"'traces' must be a list, got {type(data).__name__}")
    return data


def _write_json_atomic(path_str: str, payload: dict[str, Any]) -> None:
    _pb.atomic_write_json(Path(_validate_safe_path(path_str, "out")), payload, refuse_symlink=True, ensure_ascii=True, sort_keys=True)


def _format_plan_text(plan: dict[str, Any]) -> str:
    mem, params, cache = plan["memory"], plan["parameter_counts"], plan["target_logit_cache"]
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
    lines.extend(f"    - {s['name']} (shell={s['shell']}): {' '.join(s['argv'])}" for s in plan["steps"])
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
    parser = argparse.ArgumentParser(prog="python3 -m tools.sandrune.drafter_train", description="SP-13 drafter distillation recipe planner and acceptance evaluator")
    sub = parser.add_subparsers(dest="command", required=True)
    plan_p = sub.add_parser("plan", help="Build a deterministic drafter training plan")
    for flag, kw in (
        ("--target-model", {"required": True}), ("--drafter-family", {"required": True}),
        ("--dataset-path", {"required": True}), ("--out-dir", {"required": True}),
        ("--hidden-size", {"required": True}), ("--vocab-size", {"required": True}),
        ("--n-draft-heads", {"default": "4"}), ("--seq-len", {"default": "4096"}),
        ("--lr", {"default": "3e-4"}), ("--epochs", {"default": "2"}),
        ("--seed", {"default": "42"}), ("--vram-budget-gib", {"default": "16.0"}),
        ("--out", {"default": None}), ("--json", {"action": "store_true"}),
    ):
        plan_p.add_argument(flag, **kw)
    eval_p = sub.add_parser("eval", help="Evaluate empirical acceptance rate and KL divergence")
    for flag, kw in (
        ("--traces-file", {"required": True}), ("--n-max", {"default": "5"}),
        ("--min-accept-rate", {"default": "0.55"}), ("--max-kl", {"default": "0.50"}),
        ("--draft-overhead", {"default": str(DEFAULT_DRAFT_OVERHEAD)}),
        ("--out", {"default": None}), ("--json", {"action": "store_true"}),
    ):
        eval_p.add_argument(flag, **kw)
    return parser


def _dispatch(args: argparse.Namespace) -> str:
    if args.command == "plan":
        result = build_drafter_training_plan(
            args.target_model, args.drafter_family, dataset_path=args.dataset_path, out_dir=args.out_dir,
            hidden_size=_parse_cli_int(args.hidden_size, "hidden_size"), vocab_size=_parse_cli_int(args.vocab_size, "vocab_size"),
            n_draft_heads=_parse_cli_int(args.n_draft_heads, "n_draft_heads"), seq_len=_parse_cli_int(args.seq_len, "seq_len"),
            lr=_parse_cli_float(args.lr, "lr"), epochs=_parse_cli_int(args.epochs, "epochs"),
            seed=_parse_cli_int(args.seed, "seed"), vram_budget_gib=_parse_cli_float(args.vram_budget_gib, "vram_budget_gib"),
        )
        fmt = _format_plan_text
    elif args.command == "eval":
        result = evaluate_drafter_checkpoint(
            _load_traces_file(args.traces_file), n_max=_parse_cli_int(args.n_max, "n_max"),
            min_accept_rate=_parse_cli_float(args.min_accept_rate, "min_accept_rate"),
            max_kl=_parse_cli_float(args.max_kl, "max_kl"), draft_overhead=_parse_cli_float(args.draft_overhead, "draft_overhead"),
        )
        fmt = _format_eval_text
    else:
        raise ValueError(f"unknown command: {args.command!r}")
    if args.out is not None:
        _write_json_atomic(args.out, result)
    return result if args.json else fmt(result)


def main(argv: Sequence[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(ValueError, OSError, UnicodeDecodeError, OverflowError), argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
