#!/usr/bin/env python3
"""MO-13 Diffusion LM adaptive unmask + KV-reuse decode scheduler.

Plans per-step parallel token unmasking for diffusion LMs: positions whose
confidence clears ``confidence_threshold`` are selected together (ranked by
descending confidence, ties broken by lower index first, capped by
``max_unmask``) and returned in ascending index order as ``unmask_indices``.
``min_unmask`` guarantees forward progress even when no token clears the
threshold, and KV blocks whose positions were fully unmasked before the
current step are flagged as reusable (no recompute).

Pure Python stdlib only. Zero external dependencies, zero GPU usage.

CLI:
  python3 -m tools.sandrune.diffusion_sched --in <json> [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

SCHEMA = "sandrune.diffusion_sched_mo13.v1"

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_KV_BLOCK_SIZE = 16
MAX_INT64 = (1 << 63) - 1


def _check_finite_float(value: Any, name: str) -> float:
    """Return ``value`` as a finite float; reject bool/NaN/Inf/overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from None
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _check_probability(value: Any, name: str) -> float:
    val = _check_finite_float(value, name)
    if val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
    return val


def _check_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    if value > MAX_INT64:
        raise ValueError(f"{name} must be <= {MAX_INT64}, got {value!r}")
    return value


def _validated_inputs(
    mask_state: Any,
    confidences: Any,
) -> tuple[list[bool], list[float]]:
    if not isinstance(mask_state, (list, tuple)) or not isinstance(confidences, (list, tuple)):
        raise ValueError("mask_state and confidences must be lists")
    if len(mask_state) == 0:
        raise ValueError("mask_state must not be empty")
    if len(confidences) == 0:
        raise ValueError("confidences must not be empty")
    if len(mask_state) != len(confidences):
        raise ValueError(
            f"length mismatch: mask_state has {len(mask_state)} entries, "
            f"confidences has {len(confidences)}"
        )
    for idx, entry in enumerate(mask_state):
        if not isinstance(entry, bool):
            raise ValueError(
                f"mask_state[{idx}] must be a bool, got {type(entry).__name__}"
            )
    checked: list[float] = []
    for idx, entry in enumerate(confidences):
        checked.append(_check_probability(entry, f"confidences[{idx}]"))
    return list(mask_state), checked


def plan_denoise_step(
    mask_state: Sequence[bool],
    confidences: Sequence[float],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_unmask: int = 1,
    max_unmask: int | None = None,
    kv_block_size: int = DEFAULT_KV_BLOCK_SIZE,
) -> dict[str, Any]:
    """Plan one diffusion decode step: parallel unmask + KV-reuse tracking.

    Returns a dict with ``unmask_indices``, ``remaining_masked``,
    ``early_exit``, ``reusable_kv_blocks``, ``total_blocks``, and
    ``kv_reuse_ratio``.
    """
    mask, conf = _validated_inputs(mask_state, confidences)
    threshold = _check_probability(confidence_threshold, "confidence_threshold")
    min_unmask = _check_positive_int(min_unmask, "min_unmask")
    if max_unmask is not None:
        max_unmask = _check_positive_int(max_unmask, "max_unmask")
        if min_unmask > max_unmask:
            raise ValueError("min_unmask must be <= max_unmask")
    kv_block_size = _check_positive_int(kv_block_size, "kv_block_size")

    masked_indices = [i for i, is_masked in enumerate(mask) if is_masked]
    total = len(mask)

    # Parallel unmask: all masked positions clearing the threshold, ranked by
    # descending confidence (ties -> lower index first).
    passing = [i for i in masked_indices if conf[i] >= threshold]
    passing.sort(key=lambda i: (-conf[i], i))
    if max_unmask is not None:
        passing = passing[:max_unmask]

    # Progress guarantee: if too few tokens clear the threshold and masked
    # positions remain, force-unmask the top min_unmask masked positions
    # (highest confidence first, deterministic).
    if len(passing) < min_unmask and masked_indices:
        ranked = sorted(masked_indices, key=lambda i: (-conf[i], i))
        passing = ranked[:min_unmask]

    unmask_indices = sorted(passing)
    remaining_masked = len(masked_indices) - len(unmask_indices)

    # KV reuse: a block is reusable iff every position was already unmasked
    # before this step (mask_state all False across the whole block).
    total_blocks = (total + kv_block_size - 1) // kv_block_size
    reusable = 0
    for start in range(0, total, kv_block_size):
        block = mask[start:start + kv_block_size]
        if not any(block):
            reusable += 1

    return {
        "unmask_indices": unmask_indices,
        "remaining_masked": remaining_masked,
        "early_exit": remaining_masked == 0,
        "reusable_kv_blocks": reusable,
        "total_blocks": total_blocks,
        "kv_reuse_ratio": reusable / total_blocks,
    }


def simulate_diffusion_decode(
    seq_len: int,
    step_confidences: Sequence[Sequence[float]],
    *,
    max_steps: int,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    kv_block_size: int = DEFAULT_KV_BLOCK_SIZE,
) -> dict[str, Any]:
    """Simulate a diffusion decode run and return a receipt dict.

    ``step_confidences[k]`` is the per-position confidence vector for step k
    (length ``seq_len``). Runs until ``early_exit`` or ``max_steps``.
    """
    seq_len = _check_positive_int(seq_len, "seq_len")
    max_steps = _check_positive_int(max_steps, "max_steps")
    threshold = _check_probability(confidence_threshold, "confidence_threshold")
    kv_block_size = _check_positive_int(kv_block_size, "kv_block_size")
    if not isinstance(step_confidences, (list, tuple)) or len(step_confidences) == 0:
        raise ValueError("step_confidences must be a non-empty list of confidence vectors")

    mask: list[bool] = [True] * seq_len
    ratios: list[float] = []
    steps_run = 0
    early_exit = False
    for step in step_confidences[:max_steps]:
        if not isinstance(step, (list, tuple)):
            raise ValueError("each step_confidences entry must be a list of floats")
        if len(step) != seq_len:
            raise ValueError(
                f"step {steps_run} confidence vector length {len(step)} != seq_len {seq_len}"
            )
        plan = plan_denoise_step(
            mask,
            step,
            confidence_threshold=threshold,
            kv_block_size=kv_block_size,
        )
        for idx in plan["unmask_indices"]:
            mask[idx] = False
        steps_run += 1
        ratios.append(plan["kv_reuse_ratio"])
        if plan["early_exit"]:
            early_exit = True
            break

    return {
        "schema": SCHEMA,
        "steps_run": steps_run,
        "max_steps": max_steps,
        "step_speedup": (max_steps / steps_run) if early_exit else 1.0,
        "mean_kv_reuse_ratio": sum(ratios) / len(ratios),
        "all_unmasked": early_exit,
    }


def _plan_from_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("input JSON must be an object")
    if "mask_state" not in payload or "confidences" not in payload:
        raise ValueError("input JSON must contain 'mask_state' and 'confidences'")
    kwargs: dict[str, Any] = {}
    if "confidence_threshold" in payload:
        kwargs["confidence_threshold"] = payload["confidence_threshold"]
    if "min_unmask" in payload:
        kwargs["min_unmask"] = payload["min_unmask"]
    if "max_unmask" in payload:
        kwargs["max_unmask"] = payload["max_unmask"]
    if "kv_block_size" in payload:
        kwargs["kv_block_size"] = payload["kv_block_size"]
    return plan_denoise_step(payload["mask_state"], payload["confidences"], **kwargs)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token} is not allowed")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r} is not allowed")
        obj[key] = val
    return obj


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float {token!r} is not allowed")
    return val


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="diffusion_sched",
        description="MO-13 diffusion LM adaptive unmask + KV-reuse scheduler",
    )
    ap.add_argument("--in", dest="in_path", required=True, help="path to input JSON")
    ap.add_argument("--json", action="store_true", help="emit the plan as JSON")
    args = ap.parse_args(argv)

    try:
        with open(args.in_path, encoding="utf-8") as fh:
            raw = fh.read()
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_parse_finite_float,
            parse_constant=_reject_json_constant,
        )
        plan = _plan_from_payload(payload)
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"schema: {SCHEMA}")
            print(f"unmask_indices: {plan['unmask_indices']}")
            print(f"remaining_masked: {plan['remaining_masked']}")
            print(f"early_exit: {plan['early_exit']}")
            print(
                f"reusable_kv_blocks: {plan['reusable_kv_blocks']}"
                f"/{plan['total_blocks']} (ratio {plan['kv_reuse_ratio']:.4f})"
            )
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())