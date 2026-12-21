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
  python3 -m tools.sandrune.diffusion_sched --build-cli-args --model <gguf> [options] [--json]
  python3 -m tools.sandrune.diffusion_sched --build-serve-args --model <gguf> [options] [--json]
  python3 -m tools.sandrune.diffusion_sched --bench --target <url_or_cli> [options] [--json]
  python3 -m tools.sandrune.diffusion_sched --check-env [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "sandrune.diffusion_sched_mo13.v1"

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_KV_BLOCK_SIZE = 16
MAX_INT64 = (1 << 63) - 1

ENV_CONF_THRESH = "SANDRUNE_DIFFUSION_CONF_THRESH"
ENV_MIN_UNMASK = "SANDRUNE_DIFFUSION_MIN_UNMASK"
ENV_MAX_UNMASK = "SANDRUNE_DIFFUSION_MAX_UNMASK"

DIFFUSION_ALGORITHM_IDS: dict[str, int] = {
    "origin": 0,
    "entropy": 1,
    "margin": 2,
    "random": 3,
    "confidence": 4,
}

_CONTROL_CHARS = frozenset(chr(c) for c in range(0, 32)) | frozenset({chr(127)})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_CLI_TIMING_RE = re.compile(
    r"total time:\s*([0-9]+(?:\.[0-9]+)?)ms,\s*"
    r"time per step:\s*([0-9]+(?:\.[0-9]+)?)ms,\s*"
    r"sampling time per step:\s*([0-9]+(?:\.[0-9]+)?)ms"
)
_CLI_STEP_RE = re.compile(r"diffusion step:\s*(\d+)/(\d+)")
_INT_STR_RE = re.compile(r"^[+-]?\d+$")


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


def _check_no_control(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if any(ch in _CONTROL_CHARS for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    if value > MAX_INT64:
        raise ValueError(f"{name} must be <= {MAX_INT64}, got {value!r}")
    return value


def _check_nonneg_float(value: Any, name: str) -> float:
    val = _check_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {val!r}")
    return val


def _parse_strict_env_int(raw: str, name: str) -> int:
    if any(ch in _CONTROL_CHARS for ch in raw):
        raise ValueError(f"{name} must not contain control characters")
    s = raw.strip()
    if not s or not _INT_STR_RE.match(s):
        raise ValueError(f"{name} must be an integer string, got {raw!r}")
    try:
        val = int(s, 10)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} must be a valid int64, got {raw!r}") from None
    return _check_positive_int(val, name)


def _parse_strict_env_prob(raw: str, name: str) -> float:
    if any(ch in _CONTROL_CHARS for ch in raw):
        raise ValueError(f"{name} must not contain control characters")
    s = raw.strip()
    if not s:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {raw!r}")
    try:
        val = float(s)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {raw!r}") from None
    return _check_probability(val, name)


def resolve_runtime_config_from_env(
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse opt-in SANDRUNE_DIFFUSION_* env vars fail-closed.

    When unset, adaptive overrides are marked disabled (enabled=False).
    """
    src = os.environ if env is None else env
    conf_thresh: float | None = None
    min_unmask: int | None = None
    max_unmask: int | None = None

    raw_conf = src.get(ENV_CONF_THRESH)
    if raw_conf is not None:
        conf_thresh = _parse_strict_env_prob(raw_conf, ENV_CONF_THRESH)

    raw_min = src.get(ENV_MIN_UNMASK)
    if raw_min is not None:
        min_unmask = _parse_strict_env_int(raw_min, ENV_MIN_UNMASK)

    raw_max = src.get(ENV_MAX_UNMASK)
    if raw_max is not None:
        max_unmask = _parse_strict_env_int(raw_max, ENV_MAX_UNMASK)

    effective_min = 1 if min_unmask is None else min_unmask
    if max_unmask is not None and effective_min > max_unmask:
        raise ValueError(
            f"{ENV_MIN_UNMASK} ({effective_min}) must be <= {ENV_MAX_UNMASK} ({max_unmask})"
        )

    enabled = (conf_thresh is not None) or (min_unmask is not None) or (max_unmask is not None)
    return {
        "enabled": enabled,
        "confidence_threshold": conf_thresh,
        "min_unmask": effective_min if enabled else None,
        "max_unmask": max_unmask,
    }


def _resolve_algorithm_id(algorithm: str | int) -> tuple[str, int]:
    if isinstance(algorithm, bool):
        raise ValueError("algorithm must be a name or int 0..4, got bool")
    if isinstance(algorithm, int):
        for name, aid in DIFFUSION_ALGORITHM_IDS.items():
            if aid == algorithm:
                return name, aid
        raise ValueError(f"algorithm id must be in 0..4, got {algorithm!r}")
    if isinstance(algorithm, str):
        key = _check_no_control(algorithm, "algorithm").strip().lower()
        if key in DIFFUSION_ALGORITHM_IDS:
            return key, DIFFUSION_ALGORITHM_IDS[key]
        raise ValueError(
            f"unknown diffusion algorithm {algorithm!r}; expected one of {sorted(DIFFUSION_ALGORITHM_IDS)}"
        )
    raise ValueError(f"algorithm must be str or int, got {type(algorithm).__name__}")


def _validate_schedule(eps: float, block_length: int) -> tuple[str, float, int]:
    eps_f = _check_nonneg_float(eps, "eps")
    block_i = _check_nonneg_int(block_length, "block_length")
    if eps_f > 0.0 and block_i > 0:
        raise ValueError(
            "eps and block_length are mutually exclusive (examples/diffusion/diffusion-cli.cpp)"
        )
    if eps_f == 0.0 and block_i == 0:
        eps_f = 1e-3
    if eps_f > 0.0:
        if eps_f >= 1.0:
            raise ValueError(f"eps must be in (0.0, 1.0), got {eps_f!r}")
        return "timestep", eps_f, 0
    return "block", 0.0, block_i


def _build_diffusion_env(
    confidence_threshold: float | None,
    min_unmask: int | None,
    max_unmask: int | None,
) -> dict[str, str]:
    env_out: dict[str, str] = {}
    eff_min: int | None = None
    eff_max: int | None = None
    if confidence_threshold is not None:
        thresh = _check_probability(confidence_threshold, "confidence_threshold")
        env_out[ENV_CONF_THRESH] = f"{thresh:.6g}"
    if min_unmask is not None:
        eff_min = _check_positive_int(min_unmask, "min_unmask")
        env_out[ENV_MIN_UNMASK] = str(eff_min)
    if max_unmask is not None:
        eff_max = _check_positive_int(max_unmask, "max_unmask")
        env_out[ENV_MAX_UNMASK] = str(eff_max)
    if eff_min is not None and eff_max is not None and eff_min > eff_max:
        raise ValueError("min_unmask must be <= max_unmask")
    return env_out


def build_diffusion_cli_args(
    model_path: str,
    *,
    prompt: str = "",
    steps: int = 64,
    max_length: int = 256,
    algorithm: str | int = "confidence",
    block_length: int = 0,
    eps: float = 0.0,
    alg_temp: float = 0.0,
    cfg_scale: float = 0.0,
    n_ctx: int = 0,
    n_gpu_layers: int = -1,
    threads: int = 0,
    temp: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    binary: str = "llama-diffusion-cli",
    visual: bool = False,
    confidence_threshold: float | None = None,
    min_unmask: int | None = None,
    max_unmask: int | None = None,
) -> dict[str, Any]:
    """Build runnable llama-diffusion-cli argv matching examples/diffusion/diffusion-cli.cpp."""
    model_s = _check_no_control(model_path, "model_path").strip()
    if not model_s:
        raise ValueError("model_path must not be empty")
    binary_s = _check_no_control(binary, "binary").strip()
    if not binary_s:
        raise ValueError("binary must not be empty")
    prompt_s = _check_no_control(prompt, "prompt")
    steps_i = _check_positive_int(steps, "steps")
    max_len_i = _check_positive_int(max_length, "max_length")
    alg_name, alg_id = _resolve_algorithm_id(algorithm)
    sched_name, eps_f, block_i = _validate_schedule(eps, block_length)
    alg_temp_f = _check_nonneg_float(alg_temp, "alg_temp")
    cfg_scale_f = _check_nonneg_float(cfg_scale, "cfg_scale")
    n_ctx_i = _check_nonneg_int(n_ctx, "n_ctx")
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or n_gpu_layers < -1:
        raise ValueError("n_gpu_layers must be an int >= -1")
    threads_i = _check_nonneg_int(threads, "threads")
    temp_f = _check_nonneg_float(temp, "temp")
    top_k_i = _check_nonneg_int(top_k, "top_k")
    top_p_f = _check_probability(top_p, "top_p")
    seed_i = _check_nonneg_int(seed, "seed")
    if not isinstance(visual, bool):
        raise ValueError("visual must be a bool")

    if sched_name == "block":
        if max_len_i % block_i != 0:
            raise ValueError(
                f"max_length ({max_len_i}) must be divisible by block_length ({block_i})"
            )
        num_blocks = max_len_i // block_i
        if steps_i % num_blocks != 0:
            raise ValueError(
                f"steps ({steps_i}) must be divisible by max_length/block_length ({num_blocks})"
            )

    argv: list[str] = [
        binary_s,
        "-m", model_s,
        "-ub", str(max_len_i),
        "--diffusion-steps", str(steps_i),
        "--diffusion-algorithm", str(alg_id),
    ]
    if sched_name == "timestep":
        argv.extend(["--diffusion-eps", f"{eps_f:.6g}"])
    else:
        argv.extend(["--diffusion-block-length", str(block_i)])
    if alg_temp_f > 0.0:
        argv.extend(["--diffusion-alg-temp", f"{alg_temp_f:.6g}"])
    if cfg_scale_f > 0.0:
        argv.extend(["--diffusion-cfg-scale", f"{cfg_scale_f:.6g}"])
    if visual:
        argv.append("--diffusion-visual")
    if n_ctx_i > 0:
        argv.extend(["-c", str(n_ctx_i)])
    if n_gpu_layers >= 0:
        argv.extend(["-ngl", str(n_gpu_layers)])
    if threads_i > 0:
        argv.extend(["-t", str(threads_i)])
    if temp_f > 0.0:
        argv.extend(["--temp", f"{temp_f:.6g}"])
    if top_k_i > 0:
        argv.extend(["--top-k", str(top_k_i)])
    if top_p_f < 1.0:
        argv.extend(["--top-p", f"{top_p_f:.6g}"])
    if seed_i > 0:
        argv.extend(["-s", str(seed_i)])
    if prompt_s:
        argv.extend(["-p", prompt_s])

    env_out = _build_diffusion_env(confidence_threshold, min_unmask, max_unmask)
    return {
        "schema": SCHEMA,
        "mode": "cli",
        "binary": binary_s,
        "argv": argv,
        "env": env_out,
        "schedule": sched_name,
        "algorithm": alg_name,
        "algorithm_id": alg_id,
        "steps": steps_i,
        "max_length": max_len_i,
        "eps": eps_f,
        "block_length": block_i,
    }


def build_diffusion_serve_args(
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    steps: int = 64,
    max_length: int = 256,
    algorithm: str | int = "confidence",
    block_length: int = 0,
    eps: float = 0.0,
    n_ctx: int = 2048,
    n_gpu_layers: int = -1,
    threads: int = 0,
    binary: str = "llama-server",
    cli_binary: str = "llama-diffusion-cli",
    confidence_threshold: float | None = None,
    min_unmask: int | None = None,
    max_unmask: int | None = None,
) -> dict[str, Any]:
    """Build runnable llama-server argv and matching llama-diffusion-cli companion args.

    Note: common/arg.cpp registers --diffusion-* flags only on LLAMA_EXAMPLE_DIFFUSION,
    so llama-server argv contains only server-valid flags (keeping --cors-origins localhost
    for loopback binds).
    """
    model_s = _check_no_control(model_path, "model_path").strip()
    if not model_s:
        raise ValueError("model_path must not be empty")
    host_s = _check_no_control(host, "host").strip()
    if not host_s or any(ch.isspace() for ch in host_s):
        raise ValueError(f"invalid host {host!r}")
    port_i = _check_positive_int(port, "port")
    if port_i > 65535:
        raise ValueError(f"port must be in 1..65535, got {port_i}")
    binary_s = _check_no_control(binary, "binary").strip()
    if not binary_s:
        raise ValueError("binary must not be empty")
    n_ctx_i = _check_positive_int(n_ctx, "n_ctx")
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or n_gpu_layers < -1:
        raise ValueError("n_gpu_layers must be an int >= -1")
    threads_i = _check_nonneg_int(threads, "threads")

    cli_plan = build_diffusion_cli_args(
        model_s,
        steps=steps,
        max_length=max_length,
        algorithm=algorithm,
        block_length=block_length,
        eps=eps,
        n_ctx=n_ctx_i,
        n_gpu_layers=n_gpu_layers,
        threads=threads_i,
        binary=cli_binary,
        confidence_threshold=confidence_threshold,
        min_unmask=min_unmask,
        max_unmask=max_unmask,
    )

    serve_argv: list[str] = [
        binary_s,
        "-m", model_s,
        "--host", host_s,
        "--port", str(port_i),
        "-c", str(n_ctx_i),
    ]
    if n_gpu_layers >= 0:
        serve_argv.extend(["-ngl", str(n_gpu_layers)])
    if threads_i > 0:
        serve_argv.extend(["-t", str(threads_i)])
    if host_s.lower() in _LOOPBACK_HOSTS:
        serve_argv.extend(["--cors-origins", "localhost"])

    return {
        "schema": SCHEMA,
        "mode": "serve",
        "argv": serve_argv,
        "env": cli_plan["env"],
        "cli_argv": cli_plan["argv"],
        "server_supports_diffusion_flags": False,
        "endpoint_url": f"http://{host_s}:{port_i}/v1/chat/completions",
        "schedule": cli_plan["schedule"],
        "algorithm": cli_plan["algorithm"],
        "algorithm_id": cli_plan["algorithm_id"],
        "steps": cli_plan["steps"],
        "max_length": cli_plan["max_length"],
    }


def parse_diffusion_cli_metrics(output: str) -> dict[str, Any]:
    """Parse timing metrics printed by examples/diffusion/diffusion.cpp."""
    if not isinstance(output, str):
        raise ValueError("output must be a string")
    m = _CLI_TIMING_RE.search(output)
    if m is None:
        raise ValueError("diffusion CLI timing line not found in output")
    total_ms = _check_finite_float(float(m.group(1)), "total_time_ms")
    ms_per_step = _check_finite_float(float(m.group(2)), "time_per_step_ms")
    sample_ms_per_step = _check_finite_float(float(m.group(3)), "sampling_time_per_step_ms")
    steps_seen = 0
    total_steps = 0
    for sm in _CLI_STEP_RE.finditer(output):
        steps_seen = max(steps_seen, int(sm.group(1)))
        total_steps = max(total_steps, int(sm.group(2)))
    return {
        "total_time_ms": total_ms,
        "time_per_step_ms": ms_per_step,
        "sampling_time_per_step_ms": sample_ms_per_step,
        "steps_seen": steps_seen,
        "total_steps": total_steps,
    }


def _validate_http_url(url: str) -> str:
    clean = _check_no_control(url, "target").strip()
    if any(ch.isspace() for ch in clean):
        raise ValueError(f"target URL must not contain whitespace: {url!r}")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {parsed.scheme!r}")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"target URL missing host: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("target URL must not embed credentials")
    return clean


def _is_http_target(target: str) -> bool:
    return target.startswith("http://") or target.startswith("https://")


def _extract_completion_metrics(payload: dict[str, Any], wall_ms: float) -> dict[str, Any]:
    tokens = 0
    usage = payload.get("usage")
    if isinstance(usage, dict):
        ct = usage.get("completion_tokens")
        if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
            tokens = ct
    tps = 0.0
    timings = payload.get("timings")
    if isinstance(timings, dict):
        pn = timings.get("predicted_n")
        if tokens == 0 and isinstance(pn, int) and not isinstance(pn, bool) and pn >= 0:
            tokens = pn
        pps = timings.get("predicted_per_second")
        if isinstance(pps, (int, float)) and not isinstance(pps, bool) and math.isfinite(float(pps)):
            tps = float(pps)
    if tps == 0.0 and tokens > 0 and wall_ms > 0.0:
        tps = tokens / (wall_ms / 1000.0)
    return {
        "wall_time_ms": wall_ms,
        "completion_tokens": tokens,
        "tokens_per_second": tps,
    }


def _http_post_json(
    url: str,
    body: dict[str, Any],
    timeout_s: float,
    opener: Callable[..., Any] | None,
) -> tuple[dict[str, Any], float]:
    data = json.dumps(body, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    open_fn = urllib.request.urlopen if opener is None else opener
    t0 = time.monotonic()
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP error {exc.code} from {url}") from None
    except urllib.error.URLError as exc:
        raise ValueError(f"request failed for {url}: {exc.reason}") from None
    wall_ms = (time.monotonic() - t0) * 1000.0
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON response from {url}: {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"expected JSON object response from {url}")
    return parsed, wall_ms


def run_diffusion_benchmark(
    target: str,
    *,
    model_path: str | None = None,
    prompt: str = "Hello world",
    baseline_steps: int = 64,
    adaptive_steps: int = 32,
    max_length: int = 256,
    algorithm: str | int = "confidence",
    block_length: int = 0,
    eps: float = 1e-3,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_unmask: int = 1,
    max_unmask: int | None = None,
    reps: int = 1,
    timeout_s: float = 120.0,
    dry_run: bool = False,
    endpoint_path: str = "/v1/chat/completions",
    max_tokens: int = 64,
    runner: Callable[..., Any] | None = None,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run or plan a diffusion step-reduction A/B benchmark against CLI or HTTP endpoint."""
    target_s = _check_no_control(target, "target").strip()
    if not target_s:
        raise ValueError("target must not be empty")
    prompt_s = _check_no_control(prompt, "prompt")
    if not prompt_s:
        raise ValueError("prompt must not be empty")
    base_steps = _check_positive_int(baseline_steps, "baseline_steps")
    adap_steps = _check_positive_int(adaptive_steps, "adaptive_steps")
    reps_i = _check_positive_int(reps, "reps")
    timeout_f = _check_finite_float(timeout_s, "timeout_s")
    if timeout_f <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_f!r}")
    max_tok_i = _check_positive_int(max_tokens, "max_tokens")
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a bool")

    thresh = _check_probability(confidence_threshold, "confidence_threshold")
    min_u = _check_positive_int(min_unmask, "min_unmask")
    if max_unmask is not None:
        max_u = _check_positive_int(max_unmask, "max_unmask")
        if min_u > max_u:
            raise ValueError("min_unmask must be <= max_unmask")
    else:
        max_u = None

    step_reduction_ratio = 1.0 - (adap_steps / base_steps)
    step_speedup = base_steps / adap_steps

    if _is_http_target(target_s):
        base_url = _validate_http_url(target_s)
        ep = _check_no_control(endpoint_path, "endpoint_path").strip()
        if not ep.startswith("/"):
            raise ValueError("endpoint_path must start with '/'")
        parsed_base = urllib.parse.urlparse(base_url)
        full_url = base_url if parsed_base.path not in ("", "/") else base_url.rstrip("/") + ep
        alg_name, alg_id = _resolve_algorithm_id(algorithm)

        baseline_body: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt_s}],
            "max_tokens": max_tok_i,
            "temperature": 0.0,
            "diffusion_steps": base_steps,
            "diffusion_algorithm": alg_id,
        }
        adaptive_body: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt_s}],
            "max_tokens": max_tok_i,
            "temperature": 0.0,
            "diffusion_steps": adap_steps,
            "diffusion_algorithm": alg_id,
            "diffusion_conf_thresh": thresh,
            "diffusion_min_unmask": min_u,
        }
        if max_u is not None:
            adaptive_body["diffusion_max_unmask"] = max_u

        if dry_run:
            return {
                "schema": SCHEMA,
                "mode": "http",
                "dry_run": True,
                "url": full_url,
                "algorithm": alg_name,
                "baseline_steps": base_steps,
                "adaptive_steps": adap_steps,
                "step_reduction_ratio": step_reduction_ratio,
                "step_speedup": step_speedup,
                "baseline_request": baseline_body,
                "adaptive_request": adaptive_body,
            }

        base_runs: list[dict[str, Any]] = []
        adap_runs: list[dict[str, Any]] = []
        for _ in range(reps_i):
            bp, bw = _http_post_json(full_url, baseline_body, timeout_f, opener)
            base_runs.append(_extract_completion_metrics(bp, bw))
            ap_resp, aw = _http_post_json(full_url, adaptive_body, timeout_f, opener)
            adap_runs.append(_extract_completion_metrics(ap_resp, aw))

        base_ms = sum(r["wall_time_ms"] for r in base_runs) / len(base_runs)
        adap_ms = sum(r["wall_time_ms"] for r in adap_runs) / len(adap_runs)
        wall_speedup = (base_ms / adap_ms) if adap_ms > 0.0 else 0.0
        return {
            "schema": SCHEMA,
            "mode": "http",
            "dry_run": False,
            "url": full_url,
            "algorithm": alg_name,
            "reps": reps_i,
            "baseline_steps": base_steps,
            "adaptive_steps": adap_steps,
            "step_reduction_ratio": step_reduction_ratio,
            "step_speedup": step_speedup,
            "baseline_mean_ms": base_ms,
            "adaptive_mean_ms": adap_ms,
            "wall_speedup": wall_speedup,
            "baseline_runs": base_runs,
            "adaptive_runs": adap_runs,
        }

    # CLI mode (llama-diffusion-cli).
    if model_path is None:
        raise ValueError("model_path is required when target is a CLI binary")
    base_plan = build_diffusion_cli_args(
        model_path,
        prompt=prompt_s,
        steps=base_steps,
        max_length=max_length,
        algorithm=algorithm,
        block_length=block_length,
        eps=eps,
        binary=target_s,
    )
    adap_plan = build_diffusion_cli_args(
        model_path,
        prompt=prompt_s,
        steps=adap_steps,
        max_length=max_length,
        algorithm=algorithm,
        block_length=block_length,
        eps=eps,
        binary=target_s,
        confidence_threshold=thresh,
        min_unmask=min_u,
        max_unmask=max_u,
    )

    if dry_run:
        return {
            "schema": SCHEMA,
            "mode": "cli",
            "dry_run": True,
            "algorithm": base_plan["algorithm"],
            "schedule": base_plan["schedule"],
            "baseline_steps": base_steps,
            "adaptive_steps": adap_steps,
            "step_reduction_ratio": step_reduction_ratio,
            "step_speedup": step_speedup,
            "baseline_argv": base_plan["argv"],
            "baseline_env": base_plan["env"],
            "adaptive_argv": adap_plan["argv"],
            "adaptive_env": adap_plan["env"],
        }

    run_fn = subprocess.run if runner is None else runner
    base_runs_cli: list[dict[str, Any]] = []
    adap_runs_cli: list[dict[str, Any]] = []
    for _ in range(reps_i):
        for plan, bucket in ((base_plan, base_runs_cli), (adap_plan, adap_runs_cli)):
            merged_env = dict(os.environ)
            merged_env.update(plan["env"])
            proc = run_fn(
                plan["argv"],
                env=merged_env,
                capture_output=True,
                text=True,
                timeout=timeout_f,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()[:300]
                raise ValueError(f"diffusion CLI failed (rc={proc.returncode}): {detail}")
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            bucket.append(parse_diffusion_cli_metrics(combined))

    base_ms = sum(r["total_time_ms"] for r in base_runs_cli) / len(base_runs_cli)
    adap_ms = sum(r["total_time_ms"] for r in adap_runs_cli) / len(adap_runs_cli)
    wall_speedup = (base_ms / adap_ms) if adap_ms > 0.0 else 0.0
    return {
        "schema": SCHEMA,
        "mode": "cli",
        "dry_run": False,
        "algorithm": base_plan["algorithm"],
        "schedule": base_plan["schedule"],
        "reps": reps_i,
        "baseline_steps": base_steps,
        "adaptive_steps": adap_steps,
        "step_reduction_ratio": step_reduction_ratio,
        "step_speedup": step_speedup,
        "baseline_mean_ms": base_ms,
        "adaptive_mean_ms": adap_ms,
        "wall_speedup": wall_speedup,
        "baseline_runs": base_runs_cli,
        "adaptive_runs": adap_runs_cli,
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
    ap.add_argument("--in", dest="in_path", default=None, help="path to input JSON")
    ap.add_argument("--build-cli-args", action="store_true", help="emit runnable llama-diffusion-cli args")
    ap.add_argument("--build-serve-args", action="store_true", help="emit runnable llama-server + CLI companion args")
    ap.add_argument("--bench", action="store_true", help="run or plan step-reduction A/B benchmark")
    ap.add_argument("--check-env", action="store_true", help="validate SANDRUNE_DIFFUSION_* environment vars")
    ap.add_argument("--target", default=None, help="CLI binary path or HTTP endpoint URL for --bench")
    ap.add_argument("--model", dest="model_path", default=None, help="path to diffusion GGUF model")
    ap.add_argument("--prompt", default="Hello world", help="prompt text for CLI/bench modes")
    ap.add_argument("--host", default="127.0.0.1", help="bind host for --build-serve-args")
    ap.add_argument("--port", type=int, default=8080, help="bind port for --build-serve-args")
    ap.add_argument("--steps", type=int, default=64, help="diffusion steps")
    ap.add_argument("--baseline-steps", type=int, default=64, help="baseline steps for --bench")
    ap.add_argument("--adaptive-steps", type=int, default=32, help="adaptive steps for --bench")
    ap.add_argument("--max-length", type=int, default=256, help="max generation length (-ub)")
    ap.add_argument("--max-tokens", type=int, default=64, help="max_tokens for HTTP --bench")
    ap.add_argument("--algorithm", default="confidence", help="origin|entropy|margin|random|confidence or 0..4")
    ap.add_argument("--eps", type=float, default=0.0, help="timestep schedule epsilon")
    ap.add_argument("--block-length", type=int, default=0, help="block schedule length")
    ap.add_argument("--confidence-threshold", type=float, default=None, help="opt-in confidence threshold [0,1]")
    ap.add_argument("--min-unmask", type=int, default=None, help="opt-in min tokens unmasked per step")
    ap.add_argument("--max-unmask", type=int, default=None, help="opt-in max tokens unmasked per step")
    ap.add_argument("--n-ctx", type=int, default=2048, help="context length (-c)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers (-ngl)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (-t)")
    ap.add_argument("--reps", type=int, default=1, help="A/B repetitions for --bench")
    ap.add_argument("--timeout", type=float, default=120.0, help="timeout seconds for --bench")
    ap.add_argument("--dry-run", action="store_true", help="emit A/B plan without executing")
    ap.add_argument("--binary", default="llama-diffusion-cli", help="llama-diffusion-cli binary path")
    ap.add_argument("--serve-binary", default="llama-server", help="llama-server binary path")
    ap.add_argument("--json", action="store_true", help="emit JSON output")
    args = ap.parse_args(argv)

    modes = sum((
        bool(args.in_path),
        bool(args.build_cli_args),
        bool(args.build_serve_args),
        bool(args.bench),
        bool(args.check_env),
    ))
    if modes != 1:
        print(
            "ERROR: specify exactly one of --in, --build-cli-args, --build-serve-args, --bench, or --check-env",
            file=sys.stderr,
        )
        return 2

    try:
        if args.check_env:
            res = resolve_runtime_config_from_env()
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            else:
                print(
                    f"enabled: {res['enabled']} "
                    f"conf_thresh={res['confidence_threshold']} "
                    f"min_unmask={res['min_unmask']} "
                    f"max_unmask={res['max_unmask']}"
                )
            return 0

        if args.build_cli_args:
            if not args.model_path:
                raise ValueError("--model is required with --build-cli-args")
            res = build_diffusion_cli_args(
                args.model_path,
                prompt=args.prompt,
                steps=args.steps,
                max_length=args.max_length,
                algorithm=args.algorithm,
                block_length=args.block_length,
                eps=args.eps,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
                threads=args.threads,
                binary=args.binary,
                confidence_threshold=args.confidence_threshold,
                min_unmask=args.min_unmask,
                max_unmask=args.max_unmask,
            )
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            else:
                print(" ".join(res["argv"]))
            return 0

        if args.build_serve_args:
            if not args.model_path:
                raise ValueError("--model is required with --build-serve-args")
            res = build_diffusion_serve_args(
                args.model_path,
                host=args.host,
                port=args.port,
                steps=args.steps,
                max_length=args.max_length,
                algorithm=args.algorithm,
                block_length=args.block_length,
                eps=args.eps,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
                threads=args.threads,
                binary=args.serve_binary,
                cli_binary=args.binary,
                confidence_threshold=args.confidence_threshold,
                min_unmask=args.min_unmask,
                max_unmask=args.max_unmask,
            )
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            else:
                print(" ".join(res["argv"]))
            return 0

        if args.bench:
            if not args.target:
                raise ValueError("--target is required with --bench")
            thresh = DEFAULT_CONFIDENCE_THRESHOLD if args.confidence_threshold is None else args.confidence_threshold
            min_u = 1 if args.min_unmask is None else args.min_unmask
            eps_val = args.eps if (args.eps > 0.0 or args.block_length > 0) else 1e-3
            res = run_diffusion_benchmark(
                args.target,
                model_path=args.model_path,
                prompt=args.prompt,
                baseline_steps=args.baseline_steps,
                adaptive_steps=args.adaptive_steps,
                max_length=args.max_length,
                algorithm=args.algorithm,
                block_length=args.block_length,
                eps=eps_val,
                confidence_threshold=thresh,
                min_unmask=min_u,
                max_unmask=args.max_unmask,
                reps=args.reps,
                timeout_s=args.timeout,
                dry_run=args.dry_run,
                max_tokens=args.max_tokens,
            )
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
            else:
                print(f"mode: {res['mode']} dry_run={res['dry_run']}")
                print(f"steps: baseline={res['baseline_steps']} adaptive={res['adaptive_steps']} speedup={res['step_speedup']:.2f}x")
                if not res["dry_run"]:
                    print(f"wall_ms: baseline={res['baseline_mean_ms']:.2f} adaptive={res['adaptive_mean_ms']:.2f} speedup={res['wall_speedup']:.2f}x")
            return 0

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
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())