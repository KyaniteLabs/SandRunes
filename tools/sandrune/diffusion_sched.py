#!/usr/bin/env python3
"""MO-13 Diffusion LM adaptive unmask + KV-reuse decode scheduler.

Plans per-step parallel token unmasking and KV-reuse tracking, builds runnable
``llama-diffusion-cli`` / ``llama-server`` invocations, and runs step-reduction
A/B benchmarks. Pure Python stdlib only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.diffusion_sched_mo13.v1"
DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_KV_BLOCK_SIZE = 16
MAX_INT64 = (1 << 63) - 1

ENV_CONF_THRESH = "SANDRUNE_DIFFUSION_CONF_THRESH"
ENV_MIN_UNMASK = "SANDRUNE_DIFFUSION_MIN_UNMASK"
ENV_MAX_UNMASK = "SANDRUNE_DIFFUSION_MAX_UNMASK"
DIFFUSION_ALGORITHM_IDS: dict[str, int] = {"origin": 0, "entropy": 1, "margin": 2, "random": 3, "confidence": 4}

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_CLI_TIMING_RE = re.compile(
    r"total time:\s*([0-9]+(?:\.[0-9]+)?)ms,\s*"
    r"time per step:\s*([0-9]+(?:\.[0-9]+)?)ms,\s*"
    r"sampling time per step:\s*([0-9]+(?:\.[0-9]+)?)ms"
)
_CLI_STEP_RE = re.compile(r"diffusion step:\s*(\d+)/(\d+)")
_INT_STR_RE = re.compile(r"^[+-]?\d+$")


def _check_finite_float(value: Any, name: str) -> float:
    try:
        return _pb.require_finite_float(value, name, error_cls=ValueError)
    except OverflowError:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from None


def _check_probability(value: Any, name: str) -> float:
    val = _check_finite_float(value, name)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
    return val


def _check_int(value: Any, name: str, *, min_value: int = 1, max_value: int = MAX_INT64) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=ValueError)


def _check_positive_int(value: Any, name: str) -> int:
    return _check_int(value, name, min_value=1)


def _check_nonneg_int(value: Any, name: str) -> int:
    return _check_int(value, name, min_value=0)


def _check_nonneg_float(value: Any, name: str) -> float:
    val = _check_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {val!r}")
    return val


def _check_no_control(value: Any, name: str) -> str:
    return _pb.reject_control_chars(value, name, error_cls=ValueError)


def _validated_inputs(mask_state: Any, confidences: Any) -> tuple[list[bool], list[float]]:
    if not isinstance(mask_state, (list, tuple)) or not isinstance(confidences, (list, tuple)):
        raise ValueError("mask_state and confidences must be lists")
    if not mask_state or not confidences:
        raise ValueError("mask_state and confidences must not be empty")
    if len(mask_state) != len(confidences):
        raise ValueError(f"length mismatch: mask_state has {len(mask_state)} entries, confidences has {len(confidences)}")
    for idx, entry in enumerate(mask_state):
        if not isinstance(entry, bool):
            raise ValueError(f"mask_state[{idx}] must be a bool, got {type(entry).__name__}")
    return list(mask_state), [_check_probability(e, f"confidences[{i}]") for i, e in enumerate(confidences)]


def _check_unmask_bounds(min_unmask: int, max_unmask: int | None) -> tuple[int, int | None]:
    lo = _check_positive_int(min_unmask, "min_unmask")
    hi = None if max_unmask is None else _check_positive_int(max_unmask, "max_unmask")
    if hi is not None and lo > hi:
        raise ValueError("min_unmask must be <= max_unmask")
    return lo, hi


def plan_denoise_step(
    mask_state: Sequence[bool], confidences: Sequence[float], *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_unmask: int = 1, max_unmask: int | None = None, kv_block_size: int = DEFAULT_KV_BLOCK_SIZE,
) -> dict[str, Any]:
    """Plan one diffusion decode step: parallel unmask + KV-reuse tracking."""
    mask, conf = _validated_inputs(mask_state, confidences)
    threshold = _check_probability(confidence_threshold, "confidence_threshold")
    min_u, max_u = _check_unmask_bounds(min_unmask, max_unmask)
    blk = _check_positive_int(kv_block_size, "kv_block_size")

    masked_indices = [i for i, m in enumerate(mask) if m]
    passing = sorted((i for i in masked_indices if conf[i] >= threshold), key=lambda i: (-conf[i], i))
    if max_u is not None:
        passing = passing[:max_u]
    if len(passing) < min_u and masked_indices:
        passing = sorted(masked_indices, key=lambda i: (-conf[i], i))[:min_u]

    unmask_indices = sorted(passing)
    remaining = len(masked_indices) - len(unmask_indices)
    total_blocks = (len(mask) + blk - 1) // blk
    reusable = sum(1 for s in range(0, len(mask), blk) if not any(mask[s:s + blk]))
    return {
        "unmask_indices": unmask_indices, "remaining_masked": remaining, "early_exit": remaining == 0,
        "reusable_kv_blocks": reusable, "total_blocks": total_blocks, "kv_reuse_ratio": reusable / total_blocks,
    }


def simulate_diffusion_decode(
    seq_len: int, step_confidences: Sequence[Sequence[float]], *,
    max_steps: int, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD, kv_block_size: int = DEFAULT_KV_BLOCK_SIZE,
) -> dict[str, Any]:
    seq_len = _check_positive_int(seq_len, "seq_len")
    max_steps = _check_positive_int(max_steps, "max_steps")
    threshold = _check_probability(confidence_threshold, "confidence_threshold")
    kv_block_size = _check_positive_int(kv_block_size, "kv_block_size")
    if not isinstance(step_confidences, (list, tuple)) or not step_confidences:
        raise ValueError("step_confidences must be a non-empty list of confidence vectors")
    mask = [True] * seq_len
    ratios: list[float] = []
    steps_run, early_exit = 0, False
    for step in step_confidences[:max_steps]:
        if not isinstance(step, (list, tuple)) or len(step) != seq_len:
            raise ValueError(f"step {steps_run} confidence vector must be a list of length {seq_len}")
        plan = plan_denoise_step(mask, step, confidence_threshold=threshold, kv_block_size=kv_block_size)
        for idx in plan["unmask_indices"]:
            mask[idx] = False
        steps_run += 1
        ratios.append(plan["kv_reuse_ratio"])
        if plan["early_exit"]:
            early_exit = True
            break
    return {
        "schema": SCHEMA, "steps_run": steps_run, "max_steps": max_steps,
        "step_speedup": (max_steps / steps_run) if early_exit else 1.0,
        "mean_kv_reuse_ratio": sum(ratios) / len(ratios), "all_unmasked": early_exit,
    }


def _parse_strict_env_int(raw: str, name: str) -> int:
    s = _check_no_control(raw, name).strip()
    if not s or not _INT_STR_RE.match(s):
        raise ValueError(f"{name} must be an integer string, got {raw!r}")
    try:
        return _check_positive_int(int(s, 10), name)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a valid int64, got {raw!r}: {exc}") from None


def _parse_strict_env_prob(raw: str, name: str) -> float:
    s = _check_no_control(raw, name).strip()
    if not s:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {raw!r}")
    try:
        return _check_probability(float(s), name)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {raw!r}: {exc}") from None


def resolve_runtime_config_from_env(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    src = os.environ if env is None else env
    conf = _parse_strict_env_prob(src[ENV_CONF_THRESH], ENV_CONF_THRESH) if ENV_CONF_THRESH in src else None
    min_u = _parse_strict_env_int(src[ENV_MIN_UNMASK], ENV_MIN_UNMASK) if ENV_MIN_UNMASK in src else None
    max_u = _parse_strict_env_int(src[ENV_MAX_UNMASK], ENV_MAX_UNMASK) if ENV_MAX_UNMASK in src else None
    eff_min = 1 if min_u is None else min_u
    if max_u is not None and eff_min > max_u:
        raise ValueError(f"{ENV_MIN_UNMASK} ({eff_min}) must be <= {ENV_MAX_UNMASK} ({max_u})")
    enabled = (conf is not None) or (min_u is not None) or (max_u is not None)
    return {"enabled": enabled, "confidence_threshold": conf, "min_unmask": eff_min if enabled else None, "max_unmask": max_u}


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
        raise ValueError(f"unknown diffusion algorithm {algorithm!r}; expected one of {sorted(DIFFUSION_ALGORITHM_IDS)}")
    raise ValueError(f"algorithm must be str or int, got {type(algorithm).__name__}")


def _validate_schedule(eps: float, block_length: int) -> tuple[str, float, int]:
    eps_f, block_i = _check_nonneg_float(eps, "eps"), _check_nonneg_int(block_length, "block_length")
    if eps_f > 0.0 and block_i > 0:
        raise ValueError("eps and block_length are mutually exclusive (examples/diffusion/diffusion-cli.cpp)")
    if eps_f == 0.0 and block_i == 0:
        eps_f = 1e-3
    if eps_f > 0.0:
        if eps_f >= 1.0:
            raise ValueError(f"eps must be in (0.0, 1.0), got {eps_f!r}")
        return "timestep", eps_f, 0
    return "block", 0.0, block_i


def _build_diffusion_env(
    confidence_threshold: float | None, min_unmask: int | None, max_unmask: int | None,
) -> dict[str, str]:
    env_out: dict[str, str] = {}
    if confidence_threshold is not None:
        env_out[ENV_CONF_THRESH] = f"{_check_probability(confidence_threshold, 'confidence_threshold'):.6g}"
    lo = _check_positive_int(min_unmask, "min_unmask") if min_unmask is not None else None
    hi = _check_positive_int(max_unmask, "max_unmask") if max_unmask is not None else None
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("min_unmask must be <= max_unmask")
    if lo is not None:
        env_out[ENV_MIN_UNMASK] = str(lo)
    if hi is not None:
        env_out[ENV_MAX_UNMASK] = str(hi)
    return env_out


def build_diffusion_cli_args(
    model_path: str, *, prompt: str = "", steps: int = 64, max_length: int = 256,
    algorithm: str | int = "confidence", block_length: int = 0, eps: float = 0.0,
    alg_temp: float = 0.0, cfg_scale: float = 0.0, n_ctx: int = 0, n_gpu_layers: int = -1,
    threads: int = 0, temp: float = 0.0, top_k: int = 0, top_p: float = 1.0, seed: int = 0,
    binary: str = "llama-diffusion-cli", visual: bool = False,
    confidence_threshold: float | None = None, min_unmask: int | None = None, max_unmask: int | None = None,
) -> dict[str, Any]:
    model_s = _check_no_control(model_path, "model_path").strip()
    binary_s = _check_no_control(binary, "binary").strip()
    if not model_s or not binary_s:
        raise ValueError("model_path and binary must not be empty")
    prompt_s = _check_no_control(prompt, "prompt")
    steps_i, max_len_i = _check_positive_int(steps, "steps"), _check_positive_int(max_length, "max_length")
    alg_name, alg_id = _resolve_algorithm_id(algorithm)
    sched_name, eps_f, block_i = _validate_schedule(eps, block_length)
    ngl = _check_int(n_gpu_layers, "n_gpu_layers", min_value=-1)
    if not isinstance(visual, bool):
        raise ValueError("visual must be a bool")
    if sched_name == "block":
        if max_len_i % block_i != 0:
            raise ValueError(f"max_length ({max_len_i}) must be divisible by block_length ({block_i})")
        num_blocks = max_len_i // block_i
        if steps_i % num_blocks != 0:
            raise ValueError(f"steps ({steps_i}) must be divisible by max_length/block_length ({num_blocks})")

    argv = [binary_s, "-m", model_s, "-ub", str(max_len_i), "--diffusion-steps", str(steps_i), "--diffusion-algorithm", str(alg_id)]
    argv.extend(["--diffusion-eps", f"{eps_f:.6g}"] if sched_name == "timestep" else ["--diffusion-block-length", str(block_i)])
    for flag, val in (
        ("--diffusion-alg-temp", _check_nonneg_float(alg_temp, "alg_temp")),
        ("--diffusion-cfg-scale", _check_nonneg_float(cfg_scale, "cfg_scale")),
        ("--temp", _check_nonneg_float(temp, "temp")),
    ):
        if val > 0.0:
            argv.extend([flag, f"{val:.6g}"])
    if visual:
        argv.append("--diffusion-visual")
    for flag, iv in (
        ("-c", _check_nonneg_int(n_ctx, "n_ctx")),
        ("-t", _check_nonneg_int(threads, "threads")),
        ("--top-k", _check_nonneg_int(top_k, "top_k")),
        ("-s", _check_nonneg_int(seed, "seed")),
    ):
        if iv > 0:
            argv.extend([flag, str(iv)])
    if ngl >= 0:
        argv.extend(["-ngl", str(ngl)])
    if (top_p_f := _check_probability(top_p, "top_p")) < 1.0:
        argv.extend(["--top-p", f"{top_p_f:.6g}"])
    if prompt_s:
        argv.extend(["-p", prompt_s])
    return {
        "schema": SCHEMA, "mode": "cli", "binary": binary_s, "argv": argv,
        "env": _build_diffusion_env(confidence_threshold, min_unmask, max_unmask),
        "schedule": sched_name, "algorithm": alg_name, "algorithm_id": alg_id,
        "steps": steps_i, "max_length": max_len_i, "eps": eps_f, "block_length": block_i,
    }


def build_diffusion_serve_args(
    model_path: str, *, host: str = "127.0.0.1", port: int = 8080, steps: int = 64,
    max_length: int = 256, algorithm: str | int = "confidence", block_length: int = 0, eps: float = 0.0,
    n_ctx: int = 2048, n_gpu_layers: int = -1, threads: int = 0,
    binary: str = "llama-server", cli_binary: str = "llama-diffusion-cli",
    confidence_threshold: float | None = None, min_unmask: int | None = None, max_unmask: int | None = None,
) -> dict[str, Any]:
    model_s, binary_s = _check_no_control(model_path, "model_path").strip(), _check_no_control(binary, "binary").strip()
    if not model_s or not binary_s:
        raise ValueError("model_path and binary must not be empty")
    host_s = _check_no_control(host, "host").strip()
    if not host_s or any(ch.isspace() for ch in host_s):
        raise ValueError(f"invalid host {host!r}")
    port_i = _check_int(port, "port", min_value=1, max_value=65535)
    n_ctx_i = _check_positive_int(n_ctx, "n_ctx")
    ngl = _check_int(n_gpu_layers, "n_gpu_layers", min_value=-1)
    threads_i = _check_nonneg_int(threads, "threads")
    cli_plan = build_diffusion_cli_args(
        model_s, steps=steps, max_length=max_length, algorithm=algorithm, block_length=block_length,
        eps=eps, n_ctx=n_ctx_i, n_gpu_layers=ngl, threads=threads_i, binary=cli_binary,
        confidence_threshold=confidence_threshold, min_unmask=min_unmask, max_unmask=max_unmask,
    )
    serve_argv = [binary_s, "-m", model_s, "--host", host_s, "--port", str(port_i), "-c", str(n_ctx_i)]
    if ngl >= 0:
        serve_argv.extend(["-ngl", str(ngl)])
    if threads_i > 0:
        serve_argv.extend(["-t", str(threads_i)])
    if host_s.lower() in _LOOPBACK_HOSTS:
        serve_argv.extend(["--cors-origins", "localhost"])
    return {
        "schema": SCHEMA, "mode": "serve", "argv": serve_argv, "env": cli_plan["env"],
        "cli_argv": cli_plan["argv"], "server_supports_diffusion_flags": False,
        "endpoint_url": f"http://{host_s}:{port_i}/v1/chat/completions",
        "schedule": cli_plan["schedule"], "algorithm": cli_plan["algorithm"],
        "algorithm_id": cli_plan["algorithm_id"], "steps": cli_plan["steps"], "max_length": cli_plan["max_length"],
    }


def parse_diffusion_cli_metrics(output: str) -> dict[str, Any]:
    if not isinstance(output, str):
        raise ValueError("output must be a string")
    m = _CLI_TIMING_RE.search(output)
    if m is None:
        raise ValueError("diffusion CLI timing line not found in output")
    steps_seen = total_steps = 0
    for sm in _CLI_STEP_RE.finditer(output):
        steps_seen, total_steps = max(steps_seen, int(sm.group(1))), max(total_steps, int(sm.group(2)))
    return {
        "total_time_ms": _check_finite_float(float(m.group(1)), "total_time_ms"),
        "time_per_step_ms": _check_finite_float(float(m.group(2)), "time_per_step_ms"),
        "sampling_time_per_step_ms": _check_finite_float(float(m.group(3)), "sampling_time_per_step_ms"),
        "steps_seen": steps_seen, "total_steps": total_steps,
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


def _extract_completion_metrics(payload: dict[str, Any], wall_ms: float) -> dict[str, Any]:
    usage, timings = payload.get("usage"), payload.get("timings")
    tokens = usage["completion_tokens"] if (isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int) and not isinstance(usage.get("completion_tokens"), bool) and usage["completion_tokens"] >= 0) else 0
    tps = 0.0
    if isinstance(timings, dict):
        if tokens == 0 and isinstance(pn := timings.get("predicted_n"), int) and not isinstance(pn, bool) and pn >= 0:
            tokens = pn
        if isinstance(pps := timings.get("predicted_per_second"), (int, float)) and not isinstance(pps, bool) and math.isfinite(float(pps)):
            tps = float(pps)
    if tps == 0.0 and tokens > 0 and wall_ms > 0.0:
        tps = tokens / (wall_ms / 1000.0)
    return {"wall_time_ms": wall_ms, "completion_tokens": tokens, "tokens_per_second": tps}


def _http_post_json(url: str, body: dict[str, Any], timeout_s: float, opener: Callable[..., Any] | None) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        url, data=_pb.dumps_strict_json(body, indent=None, sort_keys=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST",
    )
    t0 = time.monotonic()
    try:
        with (urllib.request.urlopen if opener is None else opener)(req, timeout=timeout_s) as resp:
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
    target: str, *, model_path: str | None = None, prompt: str = "Hello world",
    baseline_steps: int = 64, adaptive_steps: int = 32, max_length: int = 256,
    algorithm: str | int = "confidence", block_length: int = 0, eps: float = 1e-3,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD, min_unmask: int = 1,
    max_unmask: int | None = None, reps: int = 1, timeout_s: float = 120.0,
    dry_run: bool = False, endpoint_path: str = "/v1/chat/completions", max_tokens: int = 64,
    runner: Callable[..., Any] | None = None, opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    target_s = _check_no_control(target, "target").strip()
    prompt_s = _check_no_control(prompt, "prompt")
    if not target_s or not prompt_s:
        raise ValueError("target and prompt must not be empty")
    base_steps, adap_steps = _check_positive_int(baseline_steps, "baseline_steps"), _check_positive_int(adaptive_steps, "adaptive_steps")
    reps_i, max_tok_i = _check_positive_int(reps, "reps"), _check_positive_int(max_tokens, "max_tokens")
    timeout_f = _check_finite_float(timeout_s, "timeout_s")
    if timeout_f <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_f!r}")
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a bool")
    thresh = _check_probability(confidence_threshold, "confidence_threshold")
    min_u, max_u = _check_unmask_bounds(min_unmask, max_unmask)
    common = {
        "schema": SCHEMA, "baseline_steps": base_steps, "adaptive_steps": adap_steps,
        "step_reduction_ratio": 1.0 - (adap_steps / base_steps), "step_speedup": base_steps / adap_steps,
    }

    if target_s.startswith(("http://", "https://")):
        base_url = _validate_http_url(target_s)
        ep = _check_no_control(endpoint_path, "endpoint_path").strip()
        if not ep.startswith("/"):
            raise ValueError("endpoint_path must start with '/'")
        full_url = base_url if urllib.parse.urlparse(base_url).path not in ("", "/") else base_url.rstrip("/") + ep
        alg_name, alg_id = _resolve_algorithm_id(algorithm)
        base_body = {"messages": [{"role": "user", "content": prompt_s}], "max_tokens": max_tok_i, "temperature": 0.0, "diffusion_steps": base_steps, "diffusion_algorithm": alg_id}
        adap_body = {**base_body, "diffusion_steps": adap_steps, "diffusion_conf_thresh": thresh, "diffusion_min_unmask": min_u, **({"diffusion_max_unmask": max_u} if max_u is not None else {})}
        if dry_run:
            return {**common, "mode": "http", "dry_run": True, "url": full_url, "algorithm": alg_name, "baseline_request": base_body, "adaptive_request": adap_body}
        base_runs, adap_runs = [], []
        for _ in range(reps_i):
            base_runs.append(_extract_completion_metrics(*_http_post_json(full_url, base_body, timeout_f, opener)))
            adap_runs.append(_extract_completion_metrics(*_http_post_json(full_url, adap_body, timeout_f, opener)))
        bms = sum(r["wall_time_ms"] for r in base_runs) / len(base_runs)
        ams = sum(r["wall_time_ms"] for r in adap_runs) / len(adap_runs)
        return {**common, "mode": "http", "dry_run": False, "url": full_url, "algorithm": alg_name, "reps": reps_i, "baseline_mean_ms": bms, "adaptive_mean_ms": ams, "wall_speedup": (bms / ams) if ams > 0 else 0.0, "baseline_runs": base_runs, "adaptive_runs": adap_runs}

    if model_path is None:
        raise ValueError("model_path is required when target is a CLI binary")
    base_plan = build_diffusion_cli_args(model_path, prompt=prompt_s, steps=base_steps, max_length=max_length, algorithm=algorithm, block_length=block_length, eps=eps, binary=target_s)
    adap_plan = build_diffusion_cli_args(model_path, prompt=prompt_s, steps=adap_steps, max_length=max_length, algorithm=algorithm, block_length=block_length, eps=eps, binary=target_s, confidence_threshold=thresh, min_unmask=min_u, max_unmask=max_u)
    if dry_run:
        return {**common, "mode": "cli", "dry_run": True, "algorithm": base_plan["algorithm"], "schedule": base_plan["schedule"], "baseline_argv": base_plan["argv"], "baseline_env": base_plan["env"], "adaptive_argv": adap_plan["argv"], "adaptive_env": adap_plan["env"]}
    run_fn = subprocess.run if runner is None else runner
    base_runs_c, adap_runs_c = [], []
    for _ in range(reps_i):
        for plan, bucket in ((base_plan, base_runs_c), (adap_plan, adap_runs_c)):
            proc = run_fn(plan["argv"], env={**os.environ, **plan["env"]}, capture_output=True, text=True, timeout=timeout_f)
            if proc.returncode != 0:
                raise ValueError(f"diffusion CLI failed (rc={proc.returncode}): {(proc.stderr or proc.stdout or '').strip()[:300]}")
            bucket.append(parse_diffusion_cli_metrics(f"{proc.stdout or ''}\n{proc.stderr or ''}"))
    bms = sum(r["total_time_ms"] for r in base_runs_c) / len(base_runs_c)
    ams = sum(r["total_time_ms"] for r in adap_runs_c) / len(adap_runs_c)
    return {**common, "mode": "cli", "dry_run": False, "algorithm": base_plan["algorithm"], "schedule": base_plan["schedule"], "reps": reps_i, "baseline_mean_ms": bms, "adaptive_mean_ms": ams, "wall_speedup": (bms / ams) if ams > 0 else 0.0, "baseline_runs": base_runs_c, "adaptive_runs": adap_runs_c}


def _plan_from_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or "mask_state" not in payload or "confidences" not in payload:
        raise ValueError("input JSON must be an object containing 'mask_state' and 'confidences'")
    return plan_denoise_step(payload["mask_state"], payload["confidences"], **{k: payload[k] for k in ("confidence_threshold", "min_unmask", "max_unmask", "kv_block_size") if k in payload})


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float {token!r} is not allowed")
    return val


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diffusion_sched", description="MO-13 diffusion LM adaptive unmask + KV-reuse scheduler")
    ap.add_argument("--in", dest="in_path", default=None)
    for flag in ("--build-cli-args", "--build-serve-args", "--bench", "--check-env", "--dry-run", "--json"):
        ap.add_argument(flag, action="store_true")
    for flag, default in (("--target", None), ("--model", None), ("--prompt", "Hello world"), ("--host", "127.0.0.1"), ("--algorithm", "confidence"), ("--binary", "llama-diffusion-cli"), ("--serve-binary", "llama-server")):
        ap.add_argument(flag, default=default, **({"dest": "model_path"} if flag == "--model" else {}))
    for flag, typ, default in (
        ("--port", int, 8080), ("--steps", int, 64), ("--baseline-steps", int, 64), ("--adaptive-steps", int, 32),
        ("--max-length", int, 256), ("--max-tokens", int, 64), ("--eps", float, 0.0), ("--block-length", int, 0),
        ("--confidence-threshold", float, None), ("--min-unmask", int, None), ("--max-unmask", int, None),
        ("--n-ctx", int, 2048), ("--n-gpu-layers", int, -1), ("--threads", int, 0), ("--reps", int, 1), ("--timeout", float, 120.0),
    ):
        ap.add_argument(flag, type=typ, default=default)
    args = ap.parse_args(argv)
    if sum(bool(x) for x in (args.in_path, args.build_cli_args, args.build_serve_args, args.bench, args.check_env)) != 1:
        print("ERROR: specify exactly one of --in, --build-cli-args, --build-serve-args, --bench, or --check-env", file=sys.stderr)
        return 2
    try:
        if args.check_env:
            res = resolve_runtime_config_from_env()
            text = f"enabled: {res['enabled']} conf_thresh={res['confidence_threshold']} min_unmask={res['min_unmask']} max_unmask={res['max_unmask']}"
        elif args.build_cli_args:
            if not args.model_path:
                raise ValueError("--model is required with --build-cli-args")
            res = build_diffusion_cli_args(args.model_path, prompt=args.prompt, steps=args.steps, max_length=args.max_length, algorithm=args.algorithm, block_length=args.block_length, eps=args.eps, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers, threads=args.threads, binary=args.binary, confidence_threshold=args.confidence_threshold, min_unmask=args.min_unmask, max_unmask=args.max_unmask)
            text = " ".join(res["argv"])
        elif args.build_serve_args:
            if not args.model_path:
                raise ValueError("--model is required with --build-serve-args")
            res = build_diffusion_serve_args(args.model_path, host=args.host, port=args.port, steps=args.steps, max_length=args.max_length, algorithm=args.algorithm, block_length=args.block_length, eps=args.eps, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers, threads=args.threads, binary=args.serve_binary, cli_binary=args.binary, confidence_threshold=args.confidence_threshold, min_unmask=args.min_unmask, max_unmask=args.max_unmask)
            text = " ".join(res["argv"])
        elif args.bench:
            if not args.target:
                raise ValueError("--target is required with --bench")
            res = run_diffusion_benchmark(
                args.target, model_path=args.model_path, prompt=args.prompt,
                baseline_steps=args.baseline_steps, adaptive_steps=args.adaptive_steps, max_length=args.max_length,
                algorithm=args.algorithm, block_length=args.block_length,
                eps=args.eps if (args.eps > 0.0 or args.block_length > 0) else 1e-3,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD if args.confidence_threshold is None else args.confidence_threshold,
                min_unmask=1 if args.min_unmask is None else args.min_unmask, max_unmask=args.max_unmask,
                reps=args.reps, timeout_s=args.timeout, dry_run=args.dry_run, max_tokens=args.max_tokens,
            )
            text = f"mode: {res['mode']} dry_run={res['dry_run']}\nsteps: baseline={res['baseline_steps']} adaptive={res['adaptive_steps']} speedup={res['step_speedup']:.2f}x"
            if not res["dry_run"]:
                text += f"\nwall_ms: baseline={res['baseline_mean_ms']:.2f} adaptive={res['adaptive_mean_ms']:.2f} speedup={res['wall_speedup']:.2f}x"
        else:
            payload = json.loads(
                Path(args.in_path).read_text(encoding="utf-8"),
                object_pairs_hook=_pb.reject_duplicate_json_keys,
                parse_float=_parse_finite_float,
                parse_constant=_pb.reject_json_constant,
            )
            res = _plan_from_payload(payload)
            text = (
                f"schema: {SCHEMA}\nunmask_indices: {res['unmask_indices']}\n"
                f"remaining_masked: {res['remaining_masked']}\nearly_exit: {res['early_exit']}\n"
                f"reusable_kv_blocks: {res['reusable_kv_blocks']}/{res['total_blocks']} (ratio {res['kv_reuse_ratio']:.4f})"
            )
        print(_pb.dumps_strict_json(res, indent=2, sort_keys=True, ensure_ascii=True) if args.json else text)
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
