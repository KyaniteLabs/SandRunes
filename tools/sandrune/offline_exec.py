#!/usr/bin/env python3
"""
Unified fail-closed offline execution runner for SandRunes tooling planners.

Wires 8 existing planner modules into real subprocess execution (`shell=False`,
plain argv lists) with strict receipt generation (SHA-256 of produced artifacts,
exit code, wall time, and KLD / quality gates):

  qt03-awq-fwht      -> rotation_quant.py + llama-quantize (--hadamard / --imatrix)
  qt10-prune         -> model_pruner.py + pruning executor + KLD gate
  qt11-distill       -> distill_recipes.py + VRAM preflight + training executor
  qt12-qat           -> qat_lowbit.py + VRAM preflight + low-bit quant executor
  mo02-moe-prune     -> moe_pruner.py + expert prune/merge executor + KLD gate
  sp13-drafter-train -> drafter_train.py + harvest/train/export subprocess chain
  kv14-lowrank-merge -> kv_lowrank_merge.py subprocess + strict bounds + quality gate
  tp06-hk-cts        -> hk_coopmat_readiness.py live ICD & dEQP-VK CTS probe

Pure Python 3 stdlib, strictly ASCII, zero bare assert statements. Never
fabricates PASS receipts when a tool/binary is absent or an output is missing.

Usage:
  python3 -m tools.sandrune.offline_exec <subcommand> --execute|--dry-run [options]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tools.sandrune import distill_recipes
from tools.sandrune import drafter_train
from tools.sandrune import hk_coopmat_readiness
from tools.sandrune import kv_lowrank_merge
from tools.sandrune import model_pruner
from tools.sandrune import moe_pruner
from tools.sandrune import qat_lowbit
from tools.sandrune import rotation_quant

SCHEMA = "sandrune.offline_exec.v1"

_SHELL_META_RE = re.compile(r"[;&|`$<>\\!\r\n\x00]")
_QUANT_TYPE_RE = re.compile(r"^[A-Z0-9_]+$")
_CHUNK_BYTES = 1024 * 1024
_DEFAULT_TIMEOUT_SEC = 3600.0
_MAX_TIMEOUT_SEC = 86400.0
_TAIL_CHARS = 2000


def _one_line(text: object) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _reject_control_chars(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    for idx, ch in enumerate(value):
        code = ord(ch)
        if code < 32 or code == 127:
            raise ValueError(f"{name} contains disallowed control char (0x{code:02x}) at {idx}")
    return value


def validate_safe_arg(value: Any, name: str) -> str:
    """Validate a single CLI argument against control chars and shell metacharacters."""
    text = _reject_control_chars(value, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    if _SHELL_META_RE.search(text):
        raise ValueError(f"{name} contains disallowed shell metacharacter")
    return text


def validate_safe_path(value: Any, name: str) -> str:
    """Validate a POSIX file/dir path against traversal, control chars, and shell metachars."""
    text = validate_safe_arg(value, name)
    if ".." in text.split("/"):
        raise ValueError(f"{name} contains disallowed '..' traversal")
    if text.startswith("-"):
        raise ValueError(f"{name} must not start with '-'")
    return text


def validate_argv(argv: Sequence[str], label: str) -> list[str]:
    """Validate a plain argv list suitable for subprocess.run(..., shell=False)."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence):
        raise ValueError(f"{label} argv must be a sequence of strings")
    out: list[str] = []
    for idx, item in enumerate(argv):
        out.append(validate_safe_arg(item, f"{label}.argv[{idx}]"))
    if not out:
        raise ValueError(f"{label} argv must not be empty")
    return out


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if exclusive_min is not None and fval <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {fval}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _parse_float(raw: str, name: str, **bounds: Any) -> float:
    validate_safe_arg(raw, name)
    try:
        val = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a valid float, got {raw!r}") from exc
    return _require_finite_float(val, name, **bounds)


def _parse_int(
    raw: str,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    text = validate_safe_arg(raw, name)
    if not re.fullmatch(r"[+-]?[0-9]+", text):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    val = int(text, 10)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}")
    return val


def sha256_file(path: Path) -> str:
    """Stream a regular file and return its lowercase SHA-256 hex digest."""
    if path.is_symlink():
        raise ValueError(f"refusing to hash symlink artifact: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strict_json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def write_json_atomic(path_str: str, payload: dict[str, Any]) -> str:
    """Atomically write strict JSON (allow_nan=False) to path_str."""
    safe_path = validate_safe_path(path_str, "receipt_out")
    target = Path(safe_path)
    if target.is_symlink():
        raise ValueError(f"refusing to write through symlink: {safe_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (_strict_json_dumps(payload) + "\n").encode("ascii")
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
    return safe_path


def _read_json_object(path_str: str, name: str) -> dict[str, Any]:
    safe_path = validate_safe_path(path_str, name)
    p = Path(safe_path)
    if p.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {safe_path}")
    raw = p.read_text(encoding="utf-8")

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"{name} contains non-standard JSON constant: {tok}")

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"{name} contains duplicate JSON key: {k!r}")
            obj[k] = v
        return obj

    parsed = json.loads(raw, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} root must be a JSON object")
    return parsed


def validate_kld_gate(
    kld_measured: float | None,
    kld_max: float,
    *,
    require_measured: bool = False,
) -> dict[str, Any]:
    """Evaluate a fail-closed KLD gate receipt."""
    limit = _require_finite_float(kld_max, "kld_max", min_value=0.0, max_value=1000.0)
    if kld_measured is None:
        return {
            "kld_measured": None,
            "kld_max": limit,
            "verdict": "HOLD_UNVERIFIED",
            "passed": not require_measured,
        }
    measured = _require_finite_float(kld_measured, "kld_measured", min_value=0.0, max_value=1000.0)
    if measured <= limit:
        return {
            "kld_measured": measured,
            "kld_max": limit,
            "verdict": "PASS",
            "passed": True,
        }
    return {
        "kld_measured": measured,
        "kld_max": limit,
        "verdict": "FAIL_KLD_EXCEEDED",
        "passed": False,
    }


def resolve_executable(name_or_path: str) -> str | None:
    """Resolve an executable path safely without shell expansion."""
    safe = validate_safe_arg(name_or_path, "executable")
    if "/" in safe:
        p = Path(safe)
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        return None
    return shutil.which(safe)


def execute_step(
    step_name: str,
    argv: Sequence[str],
    *,
    execute: bool,
    expected_outputs: Sequence[str] = (),
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Validate and optionally execute a single plain-argv subprocess step."""
    clean_name = validate_safe_arg(step_name, "step_name")
    clean_argv = validate_argv(argv, clean_name)
    timeout_val = _require_finite_float(
        timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC
    )
    clean_outputs = [validate_safe_path(p, f"{clean_name}.output") for p in expected_outputs]
    clean_cwd = validate_safe_path(cwd, f"{clean_name}.cwd") if cwd is not None else None

    resolved = resolve_executable(clean_argv[0])

    if not execute:
        return {
            "name": clean_name,
            "mode": "dry-run",
            "shell": False,
            "argv": clean_argv,
            "executable_found": resolved is not None,
            "resolved_executable": resolved,
            "exit_code": None,
            "wall_time_sec": 0.0,
            "artifacts": [],
            "status": "DRY_RUN",
            "ok": True,
            "error": None,
        }

    if resolved is None:
        return {
            "name": clean_name,
            "mode": "execute",
            "shell": False,
            "argv": clean_argv,
            "executable_found": False,
            "resolved_executable": None,
            "exit_code": None,
            "wall_time_sec": 0.0,
            "artifacts": [],
            "status": "TOOL_ABSENT",
            "ok": False,
            "error": f"executable not found or not executable: {clean_argv[0]}",
        }

    exec_argv = [resolved, *clean_argv[1:]]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            exec_argv,
            shell=False,
            capture_output=True,
            text=True,
            cwd=clean_cwd,
            env=env,
            timeout=timeout_val,
        )
    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 6)
        return {
            "name": clean_name,
            "mode": "execute",
            "shell": False,
            "argv": exec_argv,
            "executable_found": True,
            "resolved_executable": resolved,
            "exit_code": None,
            "wall_time_sec": elapsed,
            "artifacts": [],
            "status": "TIMEOUT",
            "ok": False,
            "error": f"step timed out after {timeout_val}s",
        }
    except OSError as exc:
        elapsed = round(time.monotonic() - t0, 6)
        return {
            "name": clean_name,
            "mode": "execute",
            "shell": False,
            "argv": exec_argv,
            "executable_found": True,
            "resolved_executable": resolved,
            "exit_code": None,
            "wall_time_sec": elapsed,
            "artifacts": [],
            "status": "EXEC_ERROR",
            "ok": False,
            "error": _one_line(exc),
        }

    elapsed = round(time.monotonic() - t0, 6)
    stdout_tail = (proc.stdout or "")[-_TAIL_CHARS:]
    stderr_tail = (proc.stderr or "")[-_TAIL_CHARS:]

    if proc.returncode != 0:
        return {
            "name": clean_name,
            "mode": "execute",
            "shell": False,
            "argv": exec_argv,
            "executable_found": True,
            "resolved_executable": resolved,
            "exit_code": proc.returncode,
            "wall_time_sec": elapsed,
            "artifacts": [],
            "status": "EXIT_NONZERO",
            "ok": False,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            "error": f"subprocess exited with code {proc.returncode}",
        }

    artifacts: list[dict[str, Any]] = []
    missing_outputs: list[str] = []
    for out_path in clean_outputs:
        p = Path(out_path)
        if not p.exists() or not p.is_file() or p.is_symlink():
            missing_outputs.append(out_path)
            continue
        artifacts.append(
            {
                "path": out_path,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    if missing_outputs:
        return {
            "name": clean_name,
            "mode": "execute",
            "shell": False,
            "argv": exec_argv,
            "executable_found": True,
            "resolved_executable": resolved,
            "exit_code": proc.returncode,
            "wall_time_sec": elapsed,
            "artifacts": artifacts,
            "missing_outputs": missing_outputs,
            "status": "OUTPUT_MISSING",
            "ok": False,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            "error": f"expected output missing: {', '.join(missing_outputs)}",
        }

    return {
        "name": clean_name,
        "mode": "execute",
        "shell": False,
        "argv": exec_argv,
        "executable_found": True,
        "resolved_executable": resolved,
        "exit_code": proc.returncode,
        "wall_time_sec": elapsed,
        "artifacts": artifacts,
        "status": "PASS",
        "ok": True,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "error": None,
    }


def _collect_artifacts(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for step in steps:
        for art in step.get("artifacts", []):
            artifacts.append(art)
    return artifacts


def _build_receipt(
    *,
    item_id: str,
    subcommand: str,
    execute: bool,
    ok: bool,
    verdict: str,
    planner_output: dict[str, Any],
    steps: list[dict[str, Any]],
    kld_gate: dict[str, Any] | None = None,
    extra_artifacts: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    artifacts = _collect_artifacts(steps)
    if extra_artifacts:
        artifacts.extend(extra_artifacts)
    total_wall = round(sum(float(s.get("wall_time_sec", 0.0)) for s in steps), 6)
    return {
        "schema": SCHEMA,
        "item_id": item_id,
        "subcommand": subcommand,
        "mode": "execute" if execute else "dry-run",
        "shell": False,
        "ok": ok,
        "verdict": verdict,
        "planner_output": planner_output,
        "steps": steps,
        "artifacts": artifacts,
        "kld_gate": kld_gate,
        "total_wall_time_sec": total_wall,
        "error": error,
    }


def _is_valid_hadamard_block_size(block_size: int) -> bool:
    if block_size == 0:
        return True
    if block_size < 64 or block_size > 8192:
        return False
    return (block_size & (block_size - 1)) == 0


def run_qt03_awq_fwht(
    *,
    input_gguf: str,
    output_gguf: str,
    quant_type: str = "Q4_K_M",
    imatrix: str | None = None,
    hadamard: bool = True,
    hadamard_block_size: int = rotation_quant.FWHT_BLOCK_SIZE,
    hadamard_seed: int | None = None,
    quantize_bin: str = "llama-quantize",
    eval_fixture_json: str | None = None,
    kld_measured: float | None = None,
    kld_max: float = 0.05,
    require_kld: bool = False,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-03: AWQ/FWHT H64 quantization via llama-quantize + optional KLD gate."""
    safe_in = validate_safe_path(input_gguf, "input_gguf")
    safe_out = validate_safe_path(output_gguf, "output_gguf")
    if safe_in == safe_out:
        raise ValueError("output_gguf must differ from input_gguf")
    safe_qtype = validate_safe_arg(quant_type, "quant_type").upper()
    if not _QUANT_TYPE_RE.fullmatch(safe_qtype):
        raise ValueError(f"invalid quant_type: {quant_type!r}")
    if not isinstance(hadamard_block_size, int) or isinstance(hadamard_block_size, bool):
        raise ValueError("hadamard_block_size must be an integer")
    if not _is_valid_hadamard_block_size(hadamard_block_size):
        raise ValueError(
            f"hadamard_block_size must be 0 or power-of-2 in [64, 8192], got {hadamard_block_size}"
        )
    if hadamard_seed is not None:
        if isinstance(hadamard_seed, bool) or not isinstance(hadamard_seed, int) or hadamard_seed < 0:
            raise ValueError("hadamard_seed must be a non-negative integer")

    safe_bin = validate_safe_arg(quantize_bin, "quantize_bin")
    argv = [safe_bin]
    if imatrix is not None:
        argv.extend(["--imatrix", validate_safe_path(imatrix, "imatrix")])
    if hadamard and hadamard_block_size > 0:
        argv.extend(["--hadamard", "--hadamard-block-size", str(hadamard_block_size)])
        if hadamard_seed is not None:
            argv.extend(["--hadamard-seed", str(hadamard_seed)])
    argv.extend([safe_in, safe_out, safe_qtype])

    planner_info: dict[str, Any] = {
        "schema": rotation_quant.SCHEMA_VERSION,
        "fwht_block_size": rotation_quant.FWHT_BLOCK_SIZE,
        "awq_alphas": list(rotation_quant.AWQ_ALPHAS),
        "hadamard_enabled": bool(hadamard and hadamard_block_size > 0),
        "hadamard_block_size": hadamard_block_size,
        "imatrix": imatrix,
        "quant_type": safe_qtype,
    }
    if eval_fixture_json is not None:
        fixture = _read_json_object(eval_fixture_json, "eval_fixture_json")
        eval_res = rotation_quant.evaluate_rotation_awq(
            fixture["weights"],
            fixture["activations"],
            bits=int(fixture.get("bits", 4)),
            group_size=int(fixture.get("group_size", 32)),
        )
        planner_info["rotation_eval"] = eval_res

    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    step = execute_step(
        "quantize_awq_fwht",
        argv,
        execute=execute,
        expected_outputs=(safe_out,),
        timeout_sec=timeout_sec,
    )
    steps = [step]

    if not execute:
        return _build_receipt(
            item_id="QT-03",
            subcommand="qt03-awq-fwht",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=planner_info,
            steps=steps,
            kld_gate=kld_gate,
        )

    if not step["ok"]:
        return _build_receipt(
            item_id="QT-03",
            subcommand="qt03-awq-fwht",
            execute=True,
            ok=False,
            verdict=step["status"],
            planner_output=planner_info,
            steps=steps,
            kld_gate=kld_gate,
            error=step["error"],
        )

    if not kld_gate["passed"]:
        return _build_receipt(
            item_id="QT-03",
            subcommand="qt03-awq-fwht",
            execute=True,
            ok=False,
            verdict=kld_gate["verdict"],
            planner_output=planner_info,
            steps=steps,
            kld_gate=kld_gate,
            error=f"KLD gate failed: {kld_gate['verdict']}",
        )

    return _build_receipt(
        item_id="QT-03",
        subcommand="qt03-awq-fwht",
        execute=True,
        ok=True,
        verdict="PASS",
        planner_output=planner_info,
        steps=steps,
        kld_gate=kld_gate,
    )


def run_qt10_prune(
    *,
    plan_input: str,
    base_gguf: str,
    out_gguf: str,
    executor_bin: str = "llama-prune",
    kld_measured: float | None = None,
    kld_max: float = 0.05,
    require_kld: bool = False,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-10: model_pruner plan + real pruning executor + KLD gate receipt."""
    safe_plan_in = validate_safe_path(plan_input, "plan_input")
    safe_base = validate_safe_path(base_gguf, "base_gguf")
    safe_out = validate_safe_path(out_gguf, "out_gguf")
    if safe_base == safe_out:
        raise ValueError("out_gguf must differ from base_gguf")
    safe_bin = validate_safe_arg(executor_bin, "executor_bin")

    raw_payload = model_pruner._read_regular_file(safe_plan_in)
    plan = model_pruner.load_plan(raw_payload)
    plan_artifact_path = f"{safe_out}.qt10_plan.json"
    extra_artifacts: list[dict[str, Any]] = []
    if execute:
        written = write_json_atomic(plan_artifact_path, plan)
        p = Path(written)
        extra_artifacts.append(
            {"path": written, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        )

    # Derive KLD gate from explicit flag or plan receipt.
    plan_gate = plan.get("kld_gate")
    if kld_measured is not None:
        kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    elif plan_gate == "FAIL_KLD_EXCEEDED":
        kld_gate = {
            "kld_measured": None,
            "kld_max": _require_finite_float(kld_max, "kld_max", min_value=0.0),
            "verdict": "FAIL_KLD_EXCEEDED",
            "passed": False,
        }
    elif plan_gate == "PASS":
        kld_gate = {
            "kld_measured": None,
            "kld_max": _require_finite_float(kld_max, "kld_max", min_value=0.0),
            "verdict": "PASS",
            "passed": True,
        }
    else:
        kld_gate = validate_kld_gate(None, kld_max, require_measured=require_kld and execute)

    argv = [safe_bin, "--plan", plan_artifact_path, "--base", safe_base, "--out", safe_out]
    step = execute_step(
        "prune_model",
        argv,
        execute=execute,
        expected_outputs=(safe_out,),
        timeout_sec=timeout_sec,
    )
    steps = [step]

    if not execute:
        return _build_receipt(
            item_id="QT-10",
            subcommand="qt10-prune",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=plan,
            steps=steps,
            kld_gate=kld_gate,
        )

    if not step["ok"]:
        return _build_receipt(
            item_id="QT-10",
            subcommand="qt10-prune",
            execute=True,
            ok=False,
            verdict=step["status"],
            planner_output=plan,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=step["error"],
        )

    if not kld_gate["passed"]:
        return _build_receipt(
            item_id="QT-10",
            subcommand="qt10-prune",
            execute=True,
            ok=False,
            verdict=kld_gate["verdict"],
            planner_output=plan,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=f"KLD gate failed: {kld_gate['verdict']}",
        )

    return _build_receipt(
        item_id="QT-10",
        subcommand="qt10-prune",
        execute=True,
        ok=True,
        verdict="PASS",
        planner_output=plan,
        steps=steps,
        kld_gate=kld_gate,
        extra_artifacts=extra_artifacts,
    )


def run_qt11_distill(
    *,
    family: str,
    teacher_id: str,
    student_id: str,
    teacher_params_b: float,
    student_params_b: float,
    vram_gib: float,
    output_dir: str,
    seq_len: int = 4096,
    temperature: float = 2.0,
    alpha_kl: float = 0.7,
    lora_rank: int = 16,
    dataset_tokens_m: float = 50.0,
    trainer_bin: str | None = None,
    artifact_path: str | None = None,
    kld_measured: float | None = None,
    kld_max: float = 0.15,
    require_kld: bool = False,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-11: distill_recipes VRAM preflight + real training subprocess executor."""
    safe_out_dir = validate_safe_path(output_dir, "output_dir")
    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    try:
        recipe = distill_recipes.build_distillation_recipe(
            family,
            teacher_id=teacher_id,
            student_id=student_id,
            teacher_params_b=teacher_params_b,
            student_params_b=student_params_b,
            vram_gib=vram_gib,
            seq_len=seq_len,
            temperature=temperature,
            alpha_kl=alpha_kl,
            lora_rank=lora_rank,
            dataset_tokens_m=dataset_tokens_m,
            output_dir=safe_out_dir,
        )
    except distill_recipes.DistillRecipeError as exc:
        if exc.code == distill_recipes.ERROR_INFEASIBLE_TRAINING_VRAM:
            return _build_receipt(
                item_id="QT-11",
                subcommand="qt11-distill",
                execute=execute,
                ok=False,
                verdict=distill_recipes.ERROR_INFEASIBLE_TRAINING_VRAM,
                planner_output={"family": family, "vram_gib": vram_gib, "error_code": exc.code},
                steps=[],
                kld_gate=kld_gate,
                error=exc.message,
            )
        raise

    feasible = bool(recipe["vram_budget"]["fits_vram"])
    recipe_path = f"{safe_out_dir}/qt11_recipe.json"
    extra_artifacts: list[dict[str, Any]] = []
    if execute and feasible:
        written = write_json_atomic(recipe_path, recipe)
        p = Path(written)
        extra_artifacts.append(
            {"path": written, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        )

    expected_out = (
        validate_safe_path(artifact_path, "artifact_path")
        if artifact_path is not None
        else f"{safe_out_dir}/student.{recipe['export_format']}"
    )

    if trainer_bin is not None:
        safe_trainer = validate_safe_arg(trainer_bin, "trainer_bin")
        argv = [
            safe_trainer,
            "--recipe",
            recipe_path,
            "--family",
            recipe["family"],
            "--output-dir",
            safe_out_dir,
            "--out",
            expected_out,
        ]
    elif recipe["export_commands"]:
        argv = list(recipe["export_commands"][0]["argv"])
    else:
        argv = [
            sys.executable,
            "-m",
            "sandrune_distill_trainer",
            "--recipe",
            recipe_path,
            "--output-dir",
            safe_out_dir,
        ]

    if execute and not feasible:
        return _build_receipt(
            item_id="QT-11",
            subcommand="qt11-distill",
            execute=True,
            ok=False,
            verdict="INFEASIBLE_TRAINING_VRAM",
            planner_output=recipe,
            steps=[],
            kld_gate=kld_gate,
            error=(
                f"training VRAM infeasible: need {recipe['vram_budget']['total_vram_gib']} GiB, "
                f"budget {recipe['vram_budget']['budget_vram_gib']} GiB"
            ),
        )

    step = execute_step(
        "distill_train",
        argv,
        execute=execute,
        expected_outputs=(expected_out,),
        timeout_sec=timeout_sec,
    )
    steps = [step]

    if not execute:
        return _build_receipt(
            item_id="QT-11",
            subcommand="qt11-distill",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=recipe,
            steps=steps,
            kld_gate=kld_gate,
        )

    if not step["ok"]:
        return _build_receipt(
            item_id="QT-11",
            subcommand="qt11-distill",
            execute=True,
            ok=False,
            verdict=step["status"],
            planner_output=recipe,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=step["error"],
        )

    if not kld_gate["passed"]:
        return _build_receipt(
            item_id="QT-11",
            subcommand="qt11-distill",
            execute=True,
            ok=False,
            verdict=kld_gate["verdict"],
            planner_output=recipe,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=f"KLD gate failed: {kld_gate['verdict']}",
        )

    return _build_receipt(
        item_id="QT-11",
        subcommand="qt11-distill",
        execute=True,
        ok=True,
        verdict="PASS",
        planner_output=recipe,
        steps=steps,
        kld_gate=kld_gate,
        extra_artifacts=extra_artifacts,
    )


def run_qt12_qat(
    *,
    fmt: str,
    model_params_b: float,
    vram_gib: float,
    base_gguf: str,
    out_gguf: str,
    calibration_tokens_m: float = 100.0,
    protect_embed_output: bool = True,
    quantize_bin: str = "llama-quantize",
    perplexity_bin: str | None = None,
    verify_bin: str | None = None,
    run_all_steps: bool = False,
    ptq_kld: float | None = None,
    qat_kld: float | None = None,
    ptq_ppl_delta_pct: float | None = None,
    qat_ppl_delta_pct: float | None = None,
    kld_max: float = 0.08,
    ppl_delta_max: float = 5.0,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-12: qat_lowbit recipe + VRAM check + real conversion step executor."""
    safe_base = validate_safe_path(base_gguf, "base_gguf")
    safe_out = validate_safe_path(out_gguf, "out_gguf")
    safe_qbin = validate_safe_arg(quantize_bin, "quantize_bin")

    recipe = qat_lowbit.build_qat_recipe(
        fmt,
        model_params_b=model_params_b,
        vram_gib=vram_gib,
        calibration_tokens_m=calibration_tokens_m,
        protect_embed_output=protect_embed_output,
        base_gguf=safe_base,
        out_gguf=safe_out,
    )

    eval_fields = (ptq_kld, qat_kld, ptq_ppl_delta_pct, qat_ppl_delta_pct)
    kld_gate: dict[str, Any] | None = None
    if any(v is not None for v in eval_fields):
        if not all(v is not None for v in eval_fields):
            raise ValueError(
                "ptq_kld, qat_kld, ptq_ppl_delta_pct, and qat_ppl_delta_pct must all be provided together"
            )
        eval_res = qat_lowbit.evaluate_qat_vs_ptq(
            ptq_kld=float(ptq_kld),  # type: ignore[arg-type]
            qat_kld=float(qat_kld),  # type: ignore[arg-type]
            ptq_ppl_delta_pct=float(ptq_ppl_delta_pct),  # type: ignore[arg-type]
            qat_ppl_delta_pct=float(qat_ppl_delta_pct),  # type: ignore[arg-type]
            max_kld=kld_max,
            max_ppl_delta_pct=ppl_delta_max,
        )
        recipe["qat_vs_ptq_eval"] = eval_res
        kld_gate = {
            "kld_measured": qat_kld,
            "kld_max": _require_finite_float(kld_max, "kld_max", min_value=0.0),
            "verdict": eval_res["verdict"],
            "passed": bool(eval_res["promote"]),
        }
    else:
        kld_gate = validate_kld_gate(None, kld_max, require_measured=False)

    if recipe["status"] != qat_lowbit.STATUS_READY:
        if execute:
            return _build_receipt(
                item_id="QT-12",
                subcommand="qt12-qat",
                execute=True,
                ok=False,
                verdict=recipe["status"],
                planner_output=recipe,
                steps=[],
                kld_gate=kld_gate,
                error=f"QAT recipe infeasible: {recipe['status']}",
            )
        return _build_receipt(
            item_id="QT-12",
            subcommand="qt12-qat",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=recipe,
            steps=[],
            kld_gate=kld_gate,
        )

    steps: list[dict[str, Any]] = []
    for raw_step in recipe["conversion_steps"]:
        sname = raw_step["name"]
        argv = list(raw_step["argv"])
        expected: tuple[str, ...] = ()
        if sname == "quantize_gguf":
            argv[0] = safe_qbin
            expected = (safe_out,)
        elif sname == "eval_kld":
            if perplexity_bin is not None:
                argv[0] = validate_safe_arg(perplexity_bin, "perplexity_bin")
            elif not run_all_steps:
                continue
        elif sname == "verify_sb8_kernel":
            if verify_bin is not None:
                argv[0] = validate_safe_arg(verify_bin, "verify_bin")
            elif not run_all_steps:
                continue

        res = execute_step(
            sname,
            argv,
            execute=execute,
            expected_outputs=expected,
            timeout_sec=timeout_sec,
        )
        steps.append(res)
        if execute and not res["ok"]:
            return _build_receipt(
                item_id="QT-12",
                subcommand="qt12-qat",
                execute=True,
                ok=False,
                verdict=res["status"],
                planner_output=recipe,
                steps=steps,
                kld_gate=kld_gate,
                error=res["error"],
            )

    if not execute:
        return _build_receipt(
            item_id="QT-12",
            subcommand="qt12-qat",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=recipe,
            steps=steps,
            kld_gate=kld_gate,
        )

    if kld_gate is not None and not kld_gate["passed"]:
        return _build_receipt(
            item_id="QT-12",
            subcommand="qt12-qat",
            execute=True,
            ok=False,
            verdict=kld_gate["verdict"],
            planner_output=recipe,
            steps=steps,
            kld_gate=kld_gate,
            error=f"QAT vs PTQ gate failed: {kld_gate['verdict']}",
        )

    return _build_receipt(
        item_id="QT-12",
        subcommand="qt12-qat",
        execute=True,
        ok=True,
        verdict="PASS",
        planner_output=recipe,
        steps=steps,
        kld_gate=kld_gate,
    )


def run_mo02_moe_prune(
    *,
    trace_path: str,
    base_gguf: str,
    out_gguf: str,
    target_keep_ratio: float = moe_pruner.DEFAULT_TARGET_KEEP_RATIO,
    min_experts_per_layer: int | None = None,
    merge_sim_threshold: float = moe_pruner.DEFAULT_MERGE_SIM_THRESHOLD,
    executor_bin: str = "sandrune-moe-prune",
    kld_measured: float | None = None,
    kld_max: float = moe_pruner.DEFAULT_KLD_MAX,
    require_kld: bool = False,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """MO-02: moe_pruner plan + expert prune/merge executor + KLD gate receipt."""
    safe_trace = validate_safe_path(trace_path, "trace_path")
    safe_base = validate_safe_path(base_gguf, "base_gguf")
    safe_out = validate_safe_path(out_gguf, "out_gguf")
    safe_bin = validate_safe_arg(executor_bin, "executor_bin")

    trace = moe_pruner.load_json_document(safe_trace, "trace")
    plan = moe_pruner.plan_expert_pruning(
        trace,
        target_keep_ratio=target_keep_ratio,
        min_experts_per_layer=min_experts_per_layer,
        merge_sim_threshold=merge_sim_threshold,
        kld_measured=kld_measured,
        kld_max=kld_max,
    )
    export_plan = moe_pruner.build_healing_export_plan(
        plan,
        base_gguf_path=safe_base,
        out_gguf_path=safe_out,
    )
    combined_planner = {"plan": plan, "export_plan": export_plan}

    plan_artifact_path = f"{safe_out}.mo02_plan.json"
    extra_artifacts: list[dict[str, Any]] = []
    if execute:
        written = write_json_atomic(plan_artifact_path, plan)
        p = Path(written)
        extra_artifacts.append(
            {"path": written, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        )

    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    argv = [safe_bin, "--plan", plan_artifact_path, "--base", safe_base, "--out", safe_out]
    step = execute_step(
        "moe_prune_merge",
        argv,
        execute=execute,
        expected_outputs=(safe_out,),
        timeout_sec=timeout_sec,
    )
    steps = [step]

    if not execute:
        return _build_receipt(
            item_id="MO-02",
            subcommand="mo02-moe-prune",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output=combined_planner,
            steps=steps,
            kld_gate=kld_gate,
        )

    if not step["ok"]:
        return _build_receipt(
            item_id="MO-02",
            subcommand="mo02-moe-prune",
            execute=True,
            ok=False,
            verdict=step["status"],
            planner_output=combined_planner,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=step["error"],
        )

    if not kld_gate["passed"]:
        return _build_receipt(
            item_id="MO-02",
            subcommand="mo02-moe-prune",
            execute=True,
            ok=False,
            verdict=kld_gate["verdict"],
            planner_output=combined_planner,
            steps=steps,
            kld_gate=kld_gate,
            extra_artifacts=extra_artifacts,
            error=f"KLD gate failed: {kld_gate['verdict']}",
        )

    return _build_receipt(
        item_id="MO-02",
        subcommand="mo02-moe-prune",
        execute=True,
        ok=True,
        verdict="PASS",
        planner_output=combined_planner,
        steps=steps,
        kld_gate=kld_gate,
        extra_artifacts=extra_artifacts,
    )


def run_sp13_drafter_train(
    *,
    target_model: str,
    drafter_family: str,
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
    harvest_bin: str | None = None,
    train_bin: str | None = None,
    export_bin: str | None = None,
    artifact_path: str | None = None,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """SP-13: drafter_train harvest/train/export subprocess chain with receipt."""
    safe_out_dir = validate_safe_path(out_dir, "out_dir")
    plan = drafter_train.build_drafter_training_plan(
        target_model,
        drafter_family,
        dataset_path=dataset_path,
        out_dir=safe_out_dir,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        n_draft_heads=n_draft_heads,
        seq_len=seq_len,
        lr=lr,
        epochs=epochs,
        seed=seed,
        vram_budget_gib=vram_budget_gib,
    )

    overrides = {
        "harvest": harvest_bin,
        "train": train_bin,
        "export": export_bin,
    }
    expected_export = (
        validate_safe_path(artifact_path, "artifact_path")
        if artifact_path is not None
        else plan["steps"][-1]["argv"][plan["steps"][-1]["argv"].index("--outfile") + 1]
    )

    steps: list[dict[str, Any]] = []
    for raw_step in plan["steps"]:
        sname = raw_step["name"]
        argv = list(raw_step["argv"])
        override = overrides.get(sname)
        if override is not None:
            safe_ov = validate_safe_arg(override, f"{sname}_bin")
            if sname == "harvest":
                argv = [safe_ov, *argv[1:]]
            elif sname == "train":
                argv = [safe_ov, *argv[3:]]
            elif sname == "export":
                argv = [safe_ov, *argv[2:]]
        if sname == "export" and artifact_path is not None and "--outfile" in argv:
            argv[argv.index("--outfile") + 1] = expected_export
        expected = (expected_export,) if sname == "export" else ()
        res = execute_step(
            sname,
            argv,
            execute=execute,
            expected_outputs=expected,
            timeout_sec=timeout_sec,
        )
        steps.append(res)
        if execute and not res["ok"]:
            return _build_receipt(
                item_id="SP-13",
                subcommand="sp13-drafter-train",
                execute=True,
                ok=False,
                verdict=res["status"],
                planner_output=plan,
                steps=steps,
                error=f"step '{sname}' failed: {res['error']}",
            )

    return _build_receipt(
        item_id="SP-13",
        subcommand="sp13-drafter-train",
        execute=execute,
        ok=True,
        verdict="PASS" if execute else "DRY_RUN",
        planner_output=plan,
        steps=steps,
    )


def run_kv14_lowrank_merge(
    *,
    mode: str,
    input_path: str,
    out_json: str,
    kld_measured: float | None = None,
    kld_max: float = kv_lowrank_merge.DEFAULT_KLD_MAX,
    niah_measured: float | None = None,
    niah_min: float = kv_lowrank_merge.DEFAULT_NIAH_MIN,
    require_quality: bool = False,
    execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """KV-14: execute kv_lowrank_merge subprocess with strict numeric bounds & receipt."""
    if mode not in ("lowrank", "merge"):
        raise ValueError(f"mode must be 'lowrank' or 'merge', got {mode!r}")
    safe_in = validate_safe_path(input_path, "input_path")
    safe_out = validate_safe_path(out_json, "out_json")
    limit_kld = _require_finite_float(kld_max, "kld_max", min_value=0.0, max_value=1000.0)
    floor_niah = _require_finite_float(niah_min, "niah_min", min_value=0.0, max_value=1.0)

    argv = [
        sys.executable,
        "-m",
        "tools.sandrune.kv_lowrank_merge",
        mode,
        "--input",
        safe_in,
        "--kld-max",
        repr(limit_kld),
        "--niah-min",
        repr(floor_niah),
        "--json",
    ]
    if kld_measured is not None:
        val = _require_finite_float(kld_measured, "kld_measured", min_value=0.0, max_value=1000.0)
        argv.extend(["--kld-measured", repr(val)])
    if niah_measured is not None:
        val = _require_finite_float(niah_measured, "niah_measured", min_value=0.0, max_value=1.0)
        argv.extend(["--niah-measured", repr(val)])

    if not execute:
        step = execute_step("kv14_plan", argv, execute=False, timeout_sec=timeout_sec)
        return _build_receipt(
            item_id="KV-14",
            subcommand="kv14-lowrank-merge",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output={"mode": mode, "input": safe_in, "out_json": safe_out},
            steps=[step],
            kld_gate=validate_kld_gate(kld_measured, limit_kld, require_measured=False),
        )

    t0 = time.monotonic()
    clean_argv = validate_argv(argv, "kv14_exec")
    proc = subprocess.run(
        clean_argv,
        shell=False,
        capture_output=True,
        text=True,
        timeout=_require_finite_float(timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC),
    )
    elapsed = round(time.monotonic() - t0, 6)

    if proc.returncode != 0:
        step = {
            "name": "kv14_exec",
            "mode": "execute",
            "shell": False,
            "argv": clean_argv,
            "executable_found": True,
            "resolved_executable": clean_argv[0],
            "exit_code": proc.returncode,
            "wall_time_sec": elapsed,
            "artifacts": [],
            "status": "EXIT_NONZERO",
            "ok": False,
            "stdout_tail": (proc.stdout or "")[-_TAIL_CHARS:],
            "stderr_tail": (proc.stderr or "")[-_TAIL_CHARS:],
            "error": _one_line(proc.stderr or f"exit {proc.returncode}"),
        }
        return _build_receipt(
            item_id="KV-14",
            subcommand="kv14-lowrank-merge",
            execute=True,
            ok=False,
            verdict="EXIT_NONZERO",
            planner_output={},
            steps=[step],
            kld_gate=validate_kld_gate(kld_measured, limit_kld, require_measured=require_quality),
            error=step["error"],
        )

    result_obj = kv_lowrank_merge.loads_strict_json(proc.stdout)
    if not isinstance(result_obj, dict):
        raise ValueError("kv_lowrank_merge output must be a JSON object")
    written = write_json_atomic(safe_out, result_obj)
    out_p = Path(written)
    artifact = {
        "path": written,
        "size_bytes": out_p.stat().st_size,
        "sha256": sha256_file(out_p),
    }

    status = str(result_obj.get("status", "UNKNOWN"))
    step = {
        "name": "kv14_exec",
        "mode": "execute",
        "shell": False,
        "argv": clean_argv,
        "executable_found": True,
        "resolved_executable": clean_argv[0],
        "exit_code": proc.returncode,
        "wall_time_sec": elapsed,
        "artifacts": [artifact],
        "status": "PASS",
        "ok": True,
        "error": None,
    }

    if status in (kv_lowrank_merge.STATUS_FAIL_QUALITY_GATE, kv_lowrank_merge.STATUS_FAIL_RECON_ERR, kv_lowrank_merge.STATUS_FAIL_VRAM_BUDGET):
        ok = False
        verdict = status
        error: str | None = f"KV-14 gate failed: {status}"
    elif require_quality and status != kv_lowrank_merge.STATUS_PASS:
        ok = False
        verdict = status
        error = f"KV-14 quality receipt required, got {status}"
    else:
        ok = True
        verdict = status if status == kv_lowrank_merge.STATUS_PASS else "HOLD_UNVERIFIED"
        error = None

    kld_gate = validate_kld_gate(kld_measured, limit_kld, require_measured=require_quality)
    return _build_receipt(
        item_id="KV-14",
        subcommand="kv14-lowrank-merge",
        execute=True,
        ok=ok,
        verdict=verdict,
        planner_output=result_obj,
        steps=[step],
        kld_gate=kld_gate,
        error=error,
    )


def run_tp06_hk_cts(
    *,
    deqp_bin: str | None = None,
    vk_driver_files: str | None = None,
    prefix_path: str | None = None,
    cts_case: str = "dEQP-VK.compute.cooperative_matrix.*",
    timeout_sec: float = 120.0,
    execute: bool = False,
) -> dict[str, Any]:
    """TP-06: live ICD check + dEQP-VK cooperative_matrix CTS probe (fail-closed)."""
    icd_info = hk_coopmat_readiness.check_live_icd(
        vk_driver_files=vk_driver_files,
        prefix_path=prefix_path,
    )
    if not execute:
        target_deqp = deqp_bin if deqp_bin is not None else "deqp-vk"
        resolved = resolve_executable(target_deqp)
        step = {
            "name": "deqp_cts_probe",
            "mode": "dry-run",
            "shell": False,
            "argv": [resolved or target_deqp, f"--deqp-case={validate_safe_arg(cts_case, 'cts_case')}"],
            "executable_found": resolved is not None,
            "resolved_executable": resolved,
            "exit_code": None,
            "wall_time_sec": 0.0,
            "artifacts": [],
            "status": "DRY_RUN",
            "ok": True,
            "error": None,
        }
        return _build_receipt(
            item_id="TP-06",
            subcommand="tp06-hk-cts",
            execute=False,
            ok=True,
            verdict="DRY_RUN",
            planner_output={"icd_check": icd_info},
            steps=[step],
        )

    probe_res = hk_coopmat_readiness.run_live_cts_probe(
        deqp_bin=deqp_bin,
        vk_driver_files=vk_driver_files,
        prefix_path=prefix_path,
        cts_case=cts_case,
        timeout_sec=timeout_sec,
    )
    step = {
        "name": "deqp_cts_probe",
        "mode": "execute",
        "shell": False,
        "argv": probe_res["argv"],
        "executable_found": probe_res["resolved_deqp_bin"] is not None,
        "resolved_executable": probe_res["resolved_deqp_bin"],
        "exit_code": probe_res["exit_code"],
        "wall_time_sec": probe_res["wall_time_sec"],
        "artifacts": [],
        "status": probe_res["verdict"],
        "ok": bool(probe_res["ok"]),
        "stdout_sha256": probe_res.get("stdout_sha256"),
        "error": probe_res.get("reason"),
    }
    return _build_receipt(
        item_id="TP-06",
        subcommand="tp06-hk-cts",
        execute=True,
        ok=bool(probe_res["ok"]),
        verdict=probe_res["verdict"],
        planner_output=probe_res,
        steps=[step],
        error=probe_res.get("reason"),
    )


def _add_common_exec_flags(parser: argparse.ArgumentParser) -> None:
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--execute", action="store_true", help="Run real subprocess execution.")
    mode_grp.add_argument("--dry-run", action="store_true", help="Validate and emit plan only (default).")
    parser.add_argument("--receipt-out", default=None, help="Optional path to write JSON receipt atomically.")
    parser.add_argument("--timeout-sec", default=str(_DEFAULT_TIMEOUT_SEC), help="Subprocess timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON receipt to stdout.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.offline_exec",
        description="Unified fail-closed executor for SandRunes offline tooling planners.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p03 = sub.add_parser("qt03-awq-fwht", help="QT-03 AWQ/FWHT quantization via llama-quantize")
    p03.add_argument("--input-gguf", required=True)
    p03.add_argument("--output-gguf", required=True)
    p03.add_argument("--quant-type", default="Q4_K_M")
    p03.add_argument("--imatrix", default=None)
    p03.add_argument("--no-hadamard", action="store_true")
    p03.add_argument("--hadamard-block-size", default="64")
    p03.add_argument("--hadamard-seed", default=None)
    p03.add_argument("--quantize-bin", default="llama-quantize")
    p03.add_argument("--eval-fixture-json", default=None)
    p03.add_argument("--kld-measured", default=None)
    p03.add_argument("--kld-max", default="0.05")
    p03.add_argument("--require-kld", action="store_true")
    _add_common_exec_flags(p03)

    p10 = sub.add_parser("qt10-prune", help="QT-10 depth/width model pruning")
    p10.add_argument("--plan-input", required=True)
    p10.add_argument("--base-gguf", required=True)
    p10.add_argument("--out-gguf", required=True)
    p10.add_argument("--executor-bin", default="llama-prune")
    p10.add_argument("--kld-measured", default=None)
    p10.add_argument("--kld-max", default="0.05")
    p10.add_argument("--require-kld", action="store_true")
    _add_common_exec_flags(p10)

    p11 = sub.add_parser("qt11-distill", help="QT-11 distillation recipe & executor")
    p11.add_argument("--family", default="logit_kd")
    p11.add_argument("--teacher-id", required=True)
    p11.add_argument("--student-id", required=True)
    p11.add_argument("--teacher-params-b", required=True)
    p11.add_argument("--student-params-b", required=True)
    p11.add_argument("--vram-gib", required=True)
    p11.add_argument("--output-dir", required=True)
    p11.add_argument("--seq-len", default="4096")
    p11.add_argument("--temperature", default="2.0")
    p11.add_argument("--alpha-kl", default="0.7")
    p11.add_argument("--lora-rank", default="16")
    p11.add_argument("--dataset-tokens-m", default="50.0")
    p11.add_argument("--trainer-bin", default=None)
    p11.add_argument("--artifact-path", default=None)
    p11.add_argument("--kld-measured", default=None)
    p11.add_argument("--kld-max", default="0.15")
    p11.add_argument("--require-kld", action="store_true")
    _add_common_exec_flags(p11)

    p12 = sub.add_parser("qt12-qat", help="QT-12 1-2 bit QAT recipe & conversion executor")
    p12.add_argument("--format", dest="fmt", required=True)
    p12.add_argument("--model-params-b", required=True)
    p12.add_argument("--vram-gib", required=True)
    p12.add_argument("--base-gguf", required=True)
    p12.add_argument("--out-gguf", required=True)
    p12.add_argument("--calibration-tokens-m", default="100.0")
    p12.add_argument("--no-protect-embed-output", action="store_true")
    p12.add_argument("--quantize-bin", default="llama-quantize")
    p12.add_argument("--perplexity-bin", default=None)
    p12.add_argument("--verify-bin", default=None)
    p12.add_argument("--run-all-steps", action="store_true")
    p12.add_argument("--ptq-kld", default=None)
    p12.add_argument("--qat-kld", default=None)
    p12.add_argument("--ptq-ppl-delta-pct", default=None)
    p12.add_argument("--qat-ppl-delta-pct", default=None)
    p12.add_argument("--kld-max", default="0.08")
    p12.add_argument("--ppl-delta-max", default="5.0")
    _add_common_exec_flags(p12)

    pmo = sub.add_parser("mo02-moe-prune", help="MO-02 MoE expert pruning & merging")
    pmo.add_argument("--trace", required=True)
    pmo.add_argument("--base-gguf", required=True)
    pmo.add_argument("--out-gguf", required=True)
    pmo.add_argument("--target-keep-ratio", default=str(moe_pruner.DEFAULT_TARGET_KEEP_RATIO))
    pmo.add_argument("--min-experts-per-layer", default=None)
    pmo.add_argument("--merge-sim-threshold", default=str(moe_pruner.DEFAULT_MERGE_SIM_THRESHOLD))
    pmo.add_argument("--executor-bin", default="sandrune-moe-prune")
    pmo.add_argument("--kld-measured", default=None)
    pmo.add_argument("--kld-max", default=str(moe_pruner.DEFAULT_KLD_MAX))
    pmo.add_argument("--require-kld", action="store_true")
    _add_common_exec_flags(pmo)

    psp = sub.add_parser("sp13-drafter-train", help="SP-13 drafter harvest/train/export chain")
    psp.add_argument("--target-model", required=True)
    psp.add_argument("--drafter-family", required=True)
    psp.add_argument("--dataset-path", required=True)
    psp.add_argument("--out-dir", required=True)
    psp.add_argument("--hidden-size", required=True)
    psp.add_argument("--vocab-size", required=True)
    psp.add_argument("--n-draft-heads", default="4")
    psp.add_argument("--seq-len", default="4096")
    psp.add_argument("--lr", default="3e-4")
    psp.add_argument("--epochs", default="2")
    psp.add_argument("--seed", default="42")
    psp.add_argument("--vram-budget-gib", default="16.0")
    psp.add_argument("--harvest-bin", default=None)
    psp.add_argument("--train-bin", default=None)
    psp.add_argument("--export-bin", default=None)
    psp.add_argument("--artifact-path", default=None)
    _add_common_exec_flags(psp)

    pkv = sub.add_parser("kv14-lowrank-merge", help="KV-14 low-rank KV projection & token merge")
    pkv.add_argument("--mode", choices=("lowrank", "merge"), required=True)
    pkv.add_argument("--input", required=True)
    pkv.add_argument("--out-json", required=True)
    pkv.add_argument("--kld-measured", default=None)
    pkv.add_argument("--kld-max", default=str(kv_lowrank_merge.DEFAULT_KLD_MAX))
    pkv.add_argument("--niah-measured", default=None)
    pkv.add_argument("--niah-min", default=str(kv_lowrank_merge.DEFAULT_NIAH_MIN))
    pkv.add_argument("--require-quality", action="store_true")
    _add_common_exec_flags(pkv)

    ptp = sub.add_parser("tp06-hk-cts", help="TP-06 live ICD & dEQP-VK coopmat CTS probe")
    ptp.add_argument("--deqp-bin", default=None)
    ptp.add_argument("--vk-driver-files", default=None)
    ptp.add_argument("--prefix", default=None)
    ptp.add_argument("--cts-case", default="dEQP-VK.compute.cooperative_matrix.*")
    _add_common_exec_flags(ptp)
    ptp.set_defaults(timeout_sec="120.0")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        execute = bool(args.execute)
        timeout_sec = _parse_float(
            args.timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC
        )
        cmd = args.command

        if cmd == "qt03-awq-fwht":
            receipt = run_qt03_awq_fwht(
                input_gguf=args.input_gguf,
                output_gguf=args.output_gguf,
                quant_type=args.quant_type,
                imatrix=args.imatrix,
                hadamard=not args.no_hadamard,
                hadamard_block_size=_parse_int(args.hadamard_block_size, "hadamard_block_size", min_value=0),
                hadamard_seed=None if args.hadamard_seed is None else _parse_int(args.hadamard_seed, "hadamard_seed", min_value=0),
                quantize_bin=args.quantize_bin,
                eval_fixture_json=args.eval_fixture_json,
                kld_measured=None if args.kld_measured is None else _parse_float(args.kld_measured, "kld_measured", min_value=0.0),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                require_kld=bool(args.require_kld),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "qt10-prune":
            receipt = run_qt10_prune(
                plan_input=args.plan_input,
                base_gguf=args.base_gguf,
                out_gguf=args.out_gguf,
                executor_bin=args.executor_bin,
                kld_measured=None if args.kld_measured is None else _parse_float(args.kld_measured, "kld_measured", min_value=0.0),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                require_kld=bool(args.require_kld),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "qt11-distill":
            receipt = run_qt11_distill(
                family=args.family,
                teacher_id=args.teacher_id,
                student_id=args.student_id,
                teacher_params_b=_parse_float(args.teacher_params_b, "teacher_params_b", exclusive_min=0.0),
                student_params_b=_parse_float(args.student_params_b, "student_params_b", exclusive_min=0.0),
                vram_gib=_parse_float(args.vram_gib, "vram_gib", exclusive_min=0.0),
                output_dir=args.output_dir,
                seq_len=_parse_int(args.seq_len, "seq_len", min_value=1),
                temperature=_parse_float(args.temperature, "temperature", exclusive_min=0.0),
                alpha_kl=_parse_float(args.alpha_kl, "alpha_kl", min_value=0.0, max_value=1.0),
                lora_rank=_parse_int(args.lora_rank, "lora_rank", min_value=1),
                dataset_tokens_m=_parse_float(args.dataset_tokens_m, "dataset_tokens_m", exclusive_min=0.0),
                trainer_bin=args.trainer_bin,
                artifact_path=args.artifact_path,
                kld_measured=None if args.kld_measured is None else _parse_float(args.kld_measured, "kld_measured", min_value=0.0),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                require_kld=bool(args.require_kld),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "qt12-qat":
            receipt = run_qt12_qat(
                fmt=args.fmt,
                model_params_b=_parse_float(args.model_params_b, "model_params_b", exclusive_min=0.0),
                vram_gib=_parse_float(args.vram_gib, "vram_gib", exclusive_min=0.0),
                base_gguf=args.base_gguf,
                out_gguf=args.out_gguf,
                calibration_tokens_m=_parse_float(args.calibration_tokens_m, "calibration_tokens_m", exclusive_min=0.0),
                protect_embed_output=not args.no_protect_embed_output,
                quantize_bin=args.quantize_bin,
                perplexity_bin=args.perplexity_bin,
                verify_bin=args.verify_bin,
                run_all_steps=bool(args.run_all_steps),
                ptq_kld=None if args.ptq_kld is None else _parse_float(args.ptq_kld, "ptq_kld", min_value=0.0),
                qat_kld=None if args.qat_kld is None else _parse_float(args.qat_kld, "qat_kld", min_value=0.0),
                ptq_ppl_delta_pct=None if args.ptq_ppl_delta_pct is None else _parse_float(args.ptq_ppl_delta_pct, "ptq_ppl_delta_pct"),
                qat_ppl_delta_pct=None if args.qat_ppl_delta_pct is None else _parse_float(args.qat_ppl_delta_pct, "qat_ppl_delta_pct"),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                ppl_delta_max=_parse_float(args.ppl_delta_max, "ppl_delta_max"),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "mo02-moe-prune":
            receipt = run_mo02_moe_prune(
                trace_path=args.trace,
                base_gguf=args.base_gguf,
                out_gguf=args.out_gguf,
                target_keep_ratio=_parse_float(args.target_keep_ratio, "target_keep_ratio", exclusive_min=0.0, max_value=1.0),
                min_experts_per_layer=None if args.min_experts_per_layer is None else _parse_int(args.min_experts_per_layer, "min_experts_per_layer", min_value=1),
                merge_sim_threshold=_parse_float(args.merge_sim_threshold, "merge_sim_threshold", min_value=0.0, max_value=1.0),
                executor_bin=args.executor_bin,
                kld_measured=None if args.kld_measured is None else _parse_float(args.kld_measured, "kld_measured", min_value=0.0),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                require_kld=bool(args.require_kld),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "sp13-drafter-train":
            receipt = run_sp13_drafter_train(
                target_model=args.target_model,
                drafter_family=args.drafter_family,
                dataset_path=args.dataset_path,
                out_dir=args.out_dir,
                hidden_size=_parse_int(args.hidden_size, "hidden_size", min_value=1),
                vocab_size=_parse_int(args.vocab_size, "vocab_size", min_value=1),
                n_draft_heads=_parse_int(args.n_draft_heads, "n_draft_heads", min_value=1),
                seq_len=_parse_int(args.seq_len, "seq_len", min_value=1),
                lr=_parse_float(args.lr, "lr", exclusive_min=0.0),
                epochs=_parse_int(args.epochs, "epochs", min_value=1),
                seed=_parse_int(args.seed, "seed", min_value=0),
                vram_budget_gib=_parse_float(args.vram_budget_gib, "vram_budget_gib", exclusive_min=0.0),
                harvest_bin=args.harvest_bin,
                train_bin=args.train_bin,
                export_bin=args.export_bin,
                artifact_path=args.artifact_path,
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "kv14-lowrank-merge":
            receipt = run_kv14_lowrank_merge(
                mode=args.mode,
                input_path=args.input,
                out_json=args.out_json,
                kld_measured=None if args.kld_measured is None else _parse_float(args.kld_measured, "kld_measured", min_value=0.0),
                kld_max=_parse_float(args.kld_max, "kld_max", min_value=0.0),
                niah_measured=None if args.niah_measured is None else _parse_float(args.niah_measured, "niah_measured", min_value=0.0, max_value=1.0),
                niah_min=_parse_float(args.niah_min, "niah_min", min_value=0.0, max_value=1.0),
                require_quality=bool(args.require_quality),
                execute=execute,
                timeout_sec=timeout_sec,
            )
        elif cmd == "tp06-hk-cts":
            receipt = run_tp06_hk_cts(
                deqp_bin=args.deqp_bin,
                vk_driver_files=args.vk_driver_files,
                prefix_path=args.prefix,
                cts_case=args.cts_case,
                timeout_sec=timeout_sec,
                execute=execute,
            )
        else:
            raise ValueError(f"unknown command: {cmd!r}")

        if args.receipt_out is not None:
            write_json_atomic(args.receipt_out, receipt)

        if args.json:
            print(_strict_json_dumps(receipt))
        else:
            print(
                f"{receipt['item_id']} {receipt['subcommand']}: "
                f"mode={receipt['mode']} verdict={receipt['verdict']} "
                f"ok={receipt['ok']} artifacts={len(receipt['artifacts'])} "
                f"wall={receipt['total_wall_time_sec']:.3f}s"
            )
        return 0 if receipt["ok"] else 1
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {_one_line(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
