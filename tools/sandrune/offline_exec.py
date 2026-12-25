#!/usr/bin/env python3
"""Unified fail-closed offline execution runner for SandRunes tooling planners.

Wires 8 planner modules into plain-argv subprocess execution (`shell=False`)
with strict JSON receipts (artifact SHA-256, exit code, wall time, KLD gates).
Pure Python 3 stdlib, strictly ASCII, zero bare asserts, no fabricated PASSes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb

from tools.sandrune import (
    distill_recipes,
    drafter_train,
    hk_coopmat_readiness,
    kv_lowrank_merge,
    model_pruner,
    moe_pruner,
    qat_lowbit,
    rotation_quant,
)

SCHEMA = "sandrune.offline_exec.v1"
_SHELL_META_RE = re.compile(r"[;&|`$<>\\!\r\n\x00]")
_QUANT_TYPE_RE = re.compile(r"^[A-Z0-9_]+$")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_CHUNK_BYTES = 1024 * 1024
_DEFAULT_TIMEOUT_SEC = 3600.0
_MAX_TIMEOUT_SEC = 86400.0
_TAIL_CHARS = 2000


def _one_line(text: object) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _reject_control_chars(value: Any, name: str) -> str:
    return _pb.reject_control_chars(value, name, error_cls=ValueError)


def validate_safe_arg(value: Any, name: str) -> str:
    """Validate a single CLI argument against control chars and shell metacharacters."""
    text = _reject_control_chars(value, name)
    if not text or text != text.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string")
    if _SHELL_META_RE.search(text):
        raise ValueError(f"{name} contains disallowed shell metacharacter")
    return text


def validate_safe_path(value: Any, name: str) -> str:
    """Validate a POSIX path against traversal, leading '-', control chars, and shell metachars."""
    text = validate_safe_arg(value, name)
    if ".." in text.split("/"):
        raise ValueError(f"{name} contains disallowed '..' traversal")
    if text.startswith("-"):
        raise ValueError(f"{name} must not start with '-'")
    return text


def _validate_distinct_paths(src: str, dst: str, src_name: str, dst_name: str) -> tuple[str, str]:
    safe_src, safe_dst = validate_safe_path(src, src_name), validate_safe_path(dst, dst_name)
    if safe_src == safe_dst:
        raise ValueError(f"{dst_name} must differ from {src_name}")
    return safe_src, safe_dst


def validate_argv(argv: Sequence[str], label: str) -> list[str]:
    """Validate a plain argv list suitable for subprocess.run(..., shell=False)."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence):
        raise ValueError(f"{label} argv must be a sequence of strings")
    out = [validate_safe_arg(item, f"{label}.argv[{idx}]") for idx, item in enumerate(argv)]
    if not out:
        raise ValueError(f"{label} argv must not be empty")
    return out


def _require_finite_float(
    value: Any, name: str, *, min_value: float | None = None,
    exclusive_min: float | None = None, max_value: float | None = None,
) -> float:
    fval = _pb.require_finite_float(value, name, min_value=min_value, max_value=max_value, error_cls=ValueError)
    if exclusive_min is not None and fval <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {fval}")
    return fval


def _parse_float(raw: str, name: str, **bounds: Any) -> float:
    validate_safe_arg(raw, name)
    try:
        val = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a valid float, got {raw!r}") from exc
    return _require_finite_float(val, name, **bounds)


def _parse_int(raw: str, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    text = validate_safe_arg(raw, name)
    if not _INT_RE.fullmatch(text):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    return _pb.require_int(int(text, 10), name, min_value=min_value, max_value=max_value, error_cls=ValueError)


def sha256_file(path: Path) -> str:
    """Stream a regular file and return its lowercase SHA-256 hex digest."""
    if path.is_symlink():
        raise ValueError(f"refusing to hash symlink artifact: {path}")
    return _pb.sha256_file(path, chunk_size=_CHUNK_BYTES)


def _strict_json_dumps(payload: dict[str, Any]) -> str:
    return _pb.dumps_strict_json(payload)


def write_json_atomic(path_str: str, payload: dict[str, Any]) -> str:
    """Atomically write strict JSON (allow_nan=False) to path_str."""
    safe_path = validate_safe_path(path_str, "receipt_out")
    _pb.atomic_write_bytes(Path(safe_path), (_strict_json_dumps(payload) + "\n").encode("ascii"), refuse_symlink=True)
    return safe_path


def _read_json_object(path_str: str, name: str) -> dict[str, Any]:
    safe_path = validate_safe_path(path_str, name)
    return _pb.load_json_spec(safe_path, max_bytes=None, reject_duplicates=True, require_object=True, error_cls=ValueError)


def _artifact_entry(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    return {"path": path_str, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}


def _write_plan_artifact(path_str: str, payload: dict[str, Any], execute: bool) -> list[dict[str, Any]]:
    return [_artifact_entry(write_json_atomic(path_str, payload))] if execute else []


def validate_kld_gate(
    kld_measured: float | None, kld_max: float, *, require_measured: bool = False,
) -> dict[str, Any]:
    """Evaluate a fail-closed KLD gate receipt."""
    limit = _require_finite_float(kld_max, "kld_max", min_value=0.0, max_value=1000.0)
    if kld_measured is None:
        return {"kld_measured": None, "kld_max": limit, "verdict": "HOLD_UNVERIFIED", "passed": not require_measured}
    measured = _require_finite_float(kld_measured, "kld_measured", min_value=0.0, max_value=1000.0)
    passed = measured <= limit
    return {"kld_measured": measured, "kld_max": limit, "verdict": "PASS" if passed else "FAIL_KLD_EXCEEDED", "passed": passed}


def resolve_executable(name_or_path: str) -> str | None:
    """Resolve an executable path safely without shell expansion."""
    safe = validate_safe_arg(name_or_path, "executable")
    if "/" in safe:
        p = Path(safe)
        return str(p) if (p.is_file() and os.access(str(p), os.X_OK)) else None
    return shutil.which(safe)


def _step_record(
    name: str, mode: str, argv: list[str], *, resolved: str | None = None,
    exit_code: int | None = None, wall_time_sec: float = 0.0,
    artifacts: list[dict[str, Any]] | None = None,
    status: str, ok: bool, error: str | None = None, **extra: Any,
) -> dict[str, Any]:
    return {
        "name": name, "mode": mode, "shell": False, "argv": argv,
        "executable_found": resolved is not None, "resolved_executable": resolved,
        "exit_code": exit_code, "wall_time_sec": wall_time_sec,
        "artifacts": artifacts if artifacts is not None else [],
        "status": status, "ok": ok, "error": error, **extra,
    }


def execute_step(
    step_name: str, argv: Sequence[str], *, execute: bool,
    expected_outputs: Sequence[str] = (), cwd: str | None = None,
    env: dict[str, str] | None = None, timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Validate and optionally execute a single plain-argv subprocess step."""
    clean_name = validate_safe_arg(step_name, "step_name")
    clean_argv = validate_argv(argv, clean_name)
    timeout_val = _require_finite_float(timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC)
    clean_outputs = [validate_safe_path(p, f"{clean_name}.output") for p in expected_outputs]
    clean_cwd = validate_safe_path(cwd, f"{clean_name}.cwd") if cwd is not None else None
    resolved = resolve_executable(clean_argv[0])

    if not execute:
        return _step_record(clean_name, "dry-run", clean_argv, resolved=resolved, status="DRY_RUN", ok=True)
    if resolved is None:
        return _step_record(
            clean_name, "execute", clean_argv, status="TOOL_ABSENT", ok=False,
            error=f"executable not found or not executable: {clean_argv[0]}",
        )

    exec_argv = [resolved, *clean_argv[1:]]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(exec_argv, shell=False, capture_output=True, text=True, cwd=clean_cwd, env=env, timeout=timeout_val)
    except subprocess.TimeoutExpired:
        return _step_record(clean_name, "execute", exec_argv, resolved=resolved, wall_time_sec=round(time.monotonic() - t0, 6), status="TIMEOUT", ok=False, error=f"step timed out after {timeout_val}s")
    except OSError as exc:
        return _step_record(clean_name, "execute", exec_argv, resolved=resolved, wall_time_sec=round(time.monotonic() - t0, 6), status="EXEC_ERROR", ok=False, error=_one_line(exc))

    elapsed = round(time.monotonic() - t0, 6)
    tails = {"stdout_tail": (proc.stdout or "")[-_TAIL_CHARS:], "stderr_tail": (proc.stderr or "")[-_TAIL_CHARS:]}
    if proc.returncode != 0:
        return _step_record(clean_name, "execute", exec_argv, resolved=resolved, exit_code=proc.returncode, wall_time_sec=elapsed, status="EXIT_NONZERO", ok=False, error=f"subprocess exited with code {proc.returncode}", **tails)

    artifacts: list[dict[str, Any]] = []
    missing_outputs: list[str] = []
    for out_path in clean_outputs:
        p = Path(out_path)
        if not p.exists() or not p.is_file() or p.is_symlink():
            missing_outputs.append(out_path)
        else:
            artifacts.append(_artifact_entry(out_path))
    if missing_outputs:
        return _step_record(clean_name, "execute", exec_argv, resolved=resolved, exit_code=proc.returncode, wall_time_sec=elapsed, artifacts=artifacts, status="OUTPUT_MISSING", ok=False, error=f"expected output missing: {', '.join(missing_outputs)}", missing_outputs=missing_outputs, **tails)
    return _step_record(clean_name, "execute", exec_argv, resolved=resolved, exit_code=proc.returncode, wall_time_sec=elapsed, artifacts=artifacts, status="PASS", ok=True, **tails)


def _build_receipt(
    *, item_id: str, subcommand: str, execute: bool, ok: bool, verdict: str,
    planner_output: dict[str, Any], steps: list[dict[str, Any]],
    kld_gate: dict[str, Any] | None = None,
    extra_artifacts: list[dict[str, Any]] | None = None, error: str | None = None,
) -> dict[str, Any]:
    artifacts = [art for step in steps for art in step.get("artifacts", [])]
    if extra_artifacts:
        artifacts.extend(extra_artifacts)
    return {
        "schema": SCHEMA, "item_id": item_id, "subcommand": subcommand,
        "mode": "execute" if execute else "dry-run", "shell": False,
        "ok": ok, "verdict": verdict, "planner_output": planner_output,
        "steps": steps, "artifacts": artifacts, "kld_gate": kld_gate,
        "total_wall_time_sec": round(sum(float(s.get("wall_time_sec", 0.0)) for s in steps), 6),
        "error": error,
    }


def _finalize_exec_receipt(
    item_id: str, subcommand: str, *, execute: bool, planner_output: dict[str, Any],
    steps: list[dict[str, Any]], kld_gate: dict[str, Any] | None = None,
    extra_artifacts: list[dict[str, Any]] | None = None, gate_label: str = "KLD gate failed",
) -> dict[str, Any]:
    if not execute:
        return _build_receipt(item_id=item_id, subcommand=subcommand, execute=False, ok=True, verdict="DRY_RUN", planner_output=planner_output, steps=steps, kld_gate=kld_gate)
    for step in steps:
        if not step["ok"]:
            return _build_receipt(item_id=item_id, subcommand=subcommand, execute=True, ok=False, verdict=step["status"], planner_output=planner_output, steps=steps, kld_gate=kld_gate, extra_artifacts=extra_artifacts, error=step["error"])
    if kld_gate is not None and not kld_gate["passed"]:
        return _build_receipt(item_id=item_id, subcommand=subcommand, execute=True, ok=False, verdict=kld_gate["verdict"], planner_output=planner_output, steps=steps, kld_gate=kld_gate, extra_artifacts=extra_artifacts, error=f"{gate_label}: {kld_gate['verdict']}")
    return _build_receipt(item_id=item_id, subcommand=subcommand, execute=True, ok=True, verdict="PASS", planner_output=planner_output, steps=steps, kld_gate=kld_gate, extra_artifacts=extra_artifacts)


def _is_valid_hadamard_block_size(block_size: int) -> bool:
    return block_size == 0 or (64 <= block_size <= 8192 and (block_size & (block_size - 1)) == 0)


def run_qt03_awq_fwht(
    *, input_gguf: str, output_gguf: str, quant_type: str = "Q4_K_M",
    imatrix: str | None = None, hadamard: bool = True,
    hadamard_block_size: int = rotation_quant.FWHT_BLOCK_SIZE,
    hadamard_seed: int | None = None, quantize_bin: str = "llama-quantize",
    eval_fixture_json: str | None = None, kld_measured: float | None = None,
    kld_max: float = 0.05, require_kld: bool = False, execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-03: AWQ/FWHT H64 quantization via llama-quantize + optional KLD gate."""
    safe_in, safe_out = _validate_distinct_paths(input_gguf, output_gguf, "input_gguf", "output_gguf")
    safe_qtype = validate_safe_arg(quant_type, "quant_type").upper()
    if not _QUANT_TYPE_RE.fullmatch(safe_qtype):
        raise ValueError(f"invalid quant_type: {quant_type!r}")
    _pb.require_int(hadamard_block_size, "hadamard_block_size", error_cls=ValueError)
    if not _is_valid_hadamard_block_size(hadamard_block_size):
        raise ValueError(f"hadamard_block_size must be 0 or power-of-2 in [64, 8192], got {hadamard_block_size}")
    if hadamard_seed is not None:
        _pb.require_int(hadamard_seed, "hadamard_seed", min_value=0, error_cls=ValueError)

    argv = [validate_safe_arg(quantize_bin, "quantize_bin")]
    if imatrix is not None:
        argv.extend(["--imatrix", validate_safe_path(imatrix, "imatrix")])
    if hadamard and hadamard_block_size > 0:
        argv.extend(["--hadamard", "--hadamard-block-size", str(hadamard_block_size)])
        if hadamard_seed is not None:
            argv.extend(["--hadamard-seed", str(hadamard_seed)])
    argv.extend([safe_in, safe_out, safe_qtype])

    planner_info: dict[str, Any] = {
        "schema": rotation_quant.SCHEMA_VERSION, "fwht_block_size": rotation_quant.FWHT_BLOCK_SIZE,
        "awq_alphas": list(rotation_quant.AWQ_ALPHAS),
        "hadamard_enabled": bool(hadamard and hadamard_block_size > 0),
        "hadamard_block_size": hadamard_block_size, "imatrix": imatrix, "quant_type": safe_qtype,
    }
    if eval_fixture_json is not None:
        fixture = _read_json_object(eval_fixture_json, "eval_fixture_json")
        planner_info["rotation_eval"] = rotation_quant.evaluate_rotation_awq(
            fixture["weights"], fixture["activations"],
            bits=int(fixture.get("bits", 4)), group_size=int(fixture.get("group_size", 32)),
        )
    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    step = execute_step("quantize_awq_fwht", argv, execute=execute, expected_outputs=(safe_out,), timeout_sec=timeout_sec)
    return _finalize_exec_receipt("QT-03", "qt03-awq-fwht", execute=execute, planner_output=planner_info, steps=[step], kld_gate=kld_gate)


def run_qt10_prune(
    *, plan_input: str, base_gguf: str, out_gguf: str, executor_bin: str = "llama-prune",
    kld_measured: float | None = None, kld_max: float = 0.05, require_kld: bool = False,
    execute: bool = False, timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-10: model_pruner plan + real pruning executor + KLD gate receipt."""
    safe_plan_in = validate_safe_path(plan_input, "plan_input")
    safe_base, safe_out = _validate_distinct_paths(base_gguf, out_gguf, "base_gguf", "out_gguf")
    safe_bin = validate_safe_arg(executor_bin, "executor_bin")
    plan = model_pruner.load_plan(model_pruner._read_regular_file(safe_plan_in))
    plan_path = f"{safe_out}.qt10_plan.json"
    extra_artifacts = _write_plan_artifact(plan_path, plan, execute)

    plan_gate = plan.get("kld_gate")
    if kld_measured is None and plan_gate in ("FAIL_KLD_EXCEEDED", "PASS"):
        kld_gate = {"kld_measured": None, "kld_max": _require_finite_float(kld_max, "kld_max", min_value=0.0), "verdict": plan_gate, "passed": plan_gate == "PASS"}
    else:
        kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    step = execute_step("prune_model", [safe_bin, "--plan", plan_path, "--base", safe_base, "--out", safe_out], execute=execute, expected_outputs=(safe_out,), timeout_sec=timeout_sec)
    return _finalize_exec_receipt("QT-10", "qt10-prune", execute=execute, planner_output=plan, steps=[step], kld_gate=kld_gate, extra_artifacts=extra_artifacts)


def run_qt11_distill(
    *, family: str, teacher_id: str, student_id: str, teacher_params_b: float,
    student_params_b: float, vram_gib: float, output_dir: str, seq_len: int = 4096,
    temperature: float = 2.0, alpha_kl: float = 0.7, lora_rank: int = 16,
    dataset_tokens_m: float = 50.0, trainer_bin: str | None = None,
    artifact_path: str | None = None, kld_measured: float | None = None,
    kld_max: float = 0.15, require_kld: bool = False, execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-11: distill_recipes VRAM preflight + real training subprocess executor."""
    safe_out_dir = validate_safe_path(output_dir, "output_dir")
    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    try:
        recipe = distill_recipes.build_distillation_recipe(
            family, teacher_id=teacher_id, student_id=student_id,
            teacher_params_b=teacher_params_b, student_params_b=student_params_b,
            vram_gib=vram_gib, seq_len=seq_len, temperature=temperature,
            alpha_kl=alpha_kl, lora_rank=lora_rank, dataset_tokens_m=dataset_tokens_m,
            output_dir=safe_out_dir,
        )
    except distill_recipes.DistillRecipeError as exc:
        if exc.code == distill_recipes.ERROR_INFEASIBLE_TRAINING_VRAM:
            return _build_receipt(item_id="QT-11", subcommand="qt11-distill", execute=execute, ok=False, verdict=distill_recipes.ERROR_INFEASIBLE_TRAINING_VRAM, planner_output={"family": family, "vram_gib": vram_gib, "error_code": exc.code}, steps=[], kld_gate=kld_gate, error=exc.message)
        raise

    feasible = bool(recipe["vram_budget"]["fits_vram"])
    recipe_path = f"{safe_out_dir}/qt11_recipe.json"
    extra_artifacts = _write_plan_artifact(recipe_path, recipe, execute and feasible)
    expected_out = validate_safe_path(artifact_path, "artifact_path") if artifact_path is not None else f"{safe_out_dir}/student.{recipe['export_format']}"
    if trainer_bin is not None:
        argv = [validate_safe_arg(trainer_bin, "trainer_bin"), "--recipe", recipe_path, "--family", recipe["family"], "--output-dir", safe_out_dir, "--out", expected_out]
    elif recipe["export_commands"]:
        argv = list(recipe["export_commands"][0]["argv"])
    else:
        argv = [sys.executable, "-m", "sandrune_distill_trainer", "--recipe", recipe_path, "--output-dir", safe_out_dir]
    if execute and not feasible:
        vb = recipe["vram_budget"]
        return _build_receipt(item_id="QT-11", subcommand="qt11-distill", execute=True, ok=False, verdict="INFEASIBLE_TRAINING_VRAM", planner_output=recipe, steps=[], kld_gate=kld_gate, error=f"training VRAM infeasible: need {vb['total_vram_gib']} GiB, budget {vb['budget_vram_gib']} GiB")
    step = execute_step("distill_train", argv, execute=execute, expected_outputs=(expected_out,), timeout_sec=timeout_sec)
    return _finalize_exec_receipt("QT-11", "qt11-distill", execute=execute, planner_output=recipe, steps=[step], kld_gate=kld_gate, extra_artifacts=extra_artifacts)


def run_qt12_qat(
    *, fmt: str, model_params_b: float, vram_gib: float, base_gguf: str, out_gguf: str,
    calibration_tokens_m: float = 100.0, protect_embed_output: bool = True,
    quantize_bin: str = "llama-quantize", perplexity_bin: str | None = None,
    verify_bin: str | None = None, run_all_steps: bool = False,
    ptq_kld: float | None = None, qat_kld: float | None = None,
    ptq_ppl_delta_pct: float | None = None, qat_ppl_delta_pct: float | None = None,
    kld_max: float = 0.08, ppl_delta_max: float = 5.0, execute: bool = False,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """QT-12: qat_lowbit recipe + VRAM check + real conversion step executor."""
    safe_base, safe_out = validate_safe_path(base_gguf, "base_gguf"), validate_safe_path(out_gguf, "out_gguf")
    safe_qbin = validate_safe_arg(quantize_bin, "quantize_bin")
    recipe = qat_lowbit.build_qat_recipe(
        fmt, model_params_b=model_params_b, vram_gib=vram_gib,
        calibration_tokens_m=calibration_tokens_m, protect_embed_output=protect_embed_output,
        base_gguf=safe_base, out_gguf=safe_out,
    )
    eval_fields = (ptq_kld, qat_kld, ptq_ppl_delta_pct, qat_ppl_delta_pct)
    if any(v is not None for v in eval_fields):
        if not all(v is not None for v in eval_fields):
            raise ValueError("ptq_kld, qat_kld, ptq_ppl_delta_pct, and qat_ppl_delta_pct must all be provided together")
        eval_res = qat_lowbit.evaluate_qat_vs_ptq(
            ptq_kld=float(ptq_kld),  # type: ignore[arg-type]
            qat_kld=float(qat_kld),  # type: ignore[arg-type]
            ptq_ppl_delta_pct=float(ptq_ppl_delta_pct),  # type: ignore[arg-type]
            qat_ppl_delta_pct=float(qat_ppl_delta_pct),  # type: ignore[arg-type]
            max_kld=kld_max, max_ppl_delta_pct=ppl_delta_max,
        )
        recipe["qat_vs_ptq_eval"] = eval_res
        kld_gate = {"kld_measured": qat_kld, "kld_max": _require_finite_float(kld_max, "kld_max", min_value=0.0), "verdict": eval_res["verdict"], "passed": bool(eval_res["promote"])}
    else:
        kld_gate = validate_kld_gate(None, kld_max, require_measured=False)

    if recipe["status"] != qat_lowbit.STATUS_READY:
        return _build_receipt(item_id="QT-12", subcommand="qt12-qat", execute=execute, ok=not execute, verdict=recipe["status"] if execute else "DRY_RUN", planner_output=recipe, steps=[], kld_gate=kld_gate, error=f"QAT recipe infeasible: {recipe['status']}" if execute else None)

    optional_bins = {"eval_kld": (perplexity_bin, "perplexity_bin"), "verify_sb8_kernel": (verify_bin, "verify_bin")}
    steps: list[dict[str, Any]] = []
    for raw_step in recipe["conversion_steps"]:
        sname, argv, expected = raw_step["name"], list(raw_step["argv"]), ()
        if sname == "quantize_gguf":
            argv[0], expected = safe_qbin, (safe_out,)
        elif sname in optional_bins:
            override, label = optional_bins[sname]
            if override is not None:
                argv[0] = validate_safe_arg(override, label)
            elif not run_all_steps:
                continue
        res = execute_step(sname, argv, execute=execute, expected_outputs=expected, timeout_sec=timeout_sec)
        steps.append(res)
        if execute and not res["ok"]:
            break
    return _finalize_exec_receipt("QT-12", "qt12-qat", execute=execute, planner_output=recipe, steps=steps, kld_gate=kld_gate, gate_label="QAT vs PTQ gate failed")


def run_mo02_moe_prune(
    *, trace_path: str, base_gguf: str, out_gguf: str,
    target_keep_ratio: float = moe_pruner.DEFAULT_TARGET_KEEP_RATIO,
    min_experts_per_layer: int | None = None,
    merge_sim_threshold: float = moe_pruner.DEFAULT_MERGE_SIM_THRESHOLD,
    executor_bin: str = "sandrune-moe-prune", kld_measured: float | None = None,
    kld_max: float = moe_pruner.DEFAULT_KLD_MAX, require_kld: bool = False,
    execute: bool = False, timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """MO-02: moe_pruner plan + expert prune/merge executor + KLD gate receipt."""
    safe_trace = validate_safe_path(trace_path, "trace_path")
    safe_base, safe_out = validate_safe_path(base_gguf, "base_gguf"), validate_safe_path(out_gguf, "out_gguf")
    safe_bin = validate_safe_arg(executor_bin, "executor_bin")
    plan = moe_pruner.plan_expert_pruning(
        moe_pruner.load_json_document(safe_trace, "trace"),
        target_keep_ratio=target_keep_ratio, min_experts_per_layer=min_experts_per_layer,
        merge_sim_threshold=merge_sim_threshold, kld_measured=kld_measured, kld_max=kld_max,
    )
    export_plan = moe_pruner.build_healing_export_plan(plan, base_gguf_path=safe_base, out_gguf_path=safe_out)
    plan_path = f"{safe_out}.mo02_plan.json"
    extra_artifacts = _write_plan_artifact(plan_path, plan, execute)
    kld_gate = validate_kld_gate(kld_measured, kld_max, require_measured=require_kld and execute)
    step = execute_step("moe_prune_merge", [safe_bin, "--plan", plan_path, "--base", safe_base, "--out", safe_out], execute=execute, expected_outputs=(safe_out,), timeout_sec=timeout_sec)
    return _finalize_exec_receipt("MO-02", "mo02-moe-prune", execute=execute, planner_output={"plan": plan, "export_plan": export_plan}, steps=[step], kld_gate=kld_gate, extra_artifacts=extra_artifacts)


def run_sp13_drafter_train(
    *, target_model: str, drafter_family: str, dataset_path: str, out_dir: str,
    hidden_size: int, vocab_size: int, n_draft_heads: int = 4, seq_len: int = 4096,
    lr: float = 3e-4, epochs: int = 2, seed: int = 42, vram_budget_gib: float = 16.0,
    harvest_bin: str | None = None, train_bin: str | None = None,
    export_bin: str | None = None, artifact_path: str | None = None,
    execute: bool = False, timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """SP-13: drafter_train harvest/train/export subprocess chain with receipt."""
    safe_out_dir = validate_safe_path(out_dir, "out_dir")
    plan = drafter_train.build_drafter_training_plan(
        target_model, drafter_family, dataset_path=dataset_path, out_dir=safe_out_dir,
        hidden_size=hidden_size, vocab_size=vocab_size, n_draft_heads=n_draft_heads,
        seq_len=seq_len, lr=lr, epochs=epochs, seed=seed, vram_budget_gib=vram_budget_gib,
    )
    overrides = {"harvest": (harvest_bin, 1), "train": (train_bin, 3), "export": (export_bin, 2)}
    last_argv = plan["steps"][-1]["argv"]
    expected_export = validate_safe_path(artifact_path, "artifact_path") if artifact_path is not None else last_argv[last_argv.index("--outfile") + 1]
    steps: list[dict[str, Any]] = []
    for raw_step in plan["steps"]:
        sname, argv = raw_step["name"], list(raw_step["argv"])
        if sname in overrides and overrides[sname][0] is not None:
            ov_bin, slice_start = overrides[sname]
            argv = [validate_safe_arg(ov_bin, f"{sname}_bin"), *argv[slice_start:]]
        if sname == "export" and artifact_path is not None and "--outfile" in argv:
            argv[argv.index("--outfile") + 1] = expected_export
        res = execute_step(sname, argv, execute=execute, expected_outputs=(expected_export,) if sname == "export" else (), timeout_sec=timeout_sec)
        steps.append(res)
        if execute and not res["ok"]:
            return _build_receipt(item_id="SP-13", subcommand="sp13-drafter-train", execute=True, ok=False, verdict=res["status"], planner_output=plan, steps=steps, error=f"step '{sname}' failed: {res['error']}")
    return _build_receipt(item_id="SP-13", subcommand="sp13-drafter-train", execute=execute, ok=True, verdict="PASS" if execute else "DRY_RUN", planner_output=plan, steps=steps)


def run_kv14_lowrank_merge(
    *, mode: str, input_path: str, out_json: str, kld_measured: float | None = None,
    kld_max: float = kv_lowrank_merge.DEFAULT_KLD_MAX, niah_measured: float | None = None,
    niah_min: float = kv_lowrank_merge.DEFAULT_NIAH_MIN, require_quality: bool = False,
    execute: bool = False, timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """KV-14: execute kv_lowrank_merge subprocess with strict numeric bounds & receipt."""
    if mode not in ("lowrank", "merge"):
        raise ValueError(f"mode must be 'lowrank' or 'merge', got {mode!r}")
    safe_in, safe_out = validate_safe_path(input_path, "input_path"), validate_safe_path(out_json, "out_json")
    limit_kld = _require_finite_float(kld_max, "kld_max", min_value=0.0, max_value=1000.0)
    floor_niah = _require_finite_float(niah_min, "niah_min", min_value=0.0, max_value=1.0)
    argv = [sys.executable, "-m", "tools.sandrune.kv_lowrank_merge", mode, "--input", safe_in, "--kld-max", repr(limit_kld), "--niah-min", repr(floor_niah), "--json"]
    if kld_measured is not None:
        argv.extend(["--kld-measured", repr(_require_finite_float(kld_measured, "kld_measured", min_value=0.0, max_value=1000.0))])
    if niah_measured is not None:
        argv.extend(["--niah-measured", repr(_require_finite_float(niah_measured, "niah_measured", min_value=0.0, max_value=1.0))])
    if not execute:
        step = execute_step("kv14_plan", argv, execute=False, timeout_sec=timeout_sec)
        return _build_receipt(item_id="KV-14", subcommand="kv14-lowrank-merge", execute=False, ok=True, verdict="DRY_RUN", planner_output={"mode": mode, "input": safe_in, "out_json": safe_out}, steps=[step], kld_gate=validate_kld_gate(kld_measured, limit_kld, require_measured=False))

    t0 = time.monotonic()
    clean_argv = validate_argv(argv, "kv14_exec")
    proc = subprocess.run(clean_argv, shell=False, capture_output=True, text=True, timeout=_require_finite_float(timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC))
    elapsed = round(time.monotonic() - t0, 6)
    kld_gate = validate_kld_gate(kld_measured, limit_kld, require_measured=require_quality)
    if proc.returncode != 0:
        err = _one_line(proc.stderr or f"exit {proc.returncode}")
        step = _step_record("kv14_exec", "execute", clean_argv, resolved=clean_argv[0], exit_code=proc.returncode, wall_time_sec=elapsed, status="EXIT_NONZERO", ok=False, error=err, stdout_tail=(proc.stdout or "")[-_TAIL_CHARS:], stderr_tail=(proc.stderr or "")[-_TAIL_CHARS:])
        return _build_receipt(item_id="KV-14", subcommand="kv14-lowrank-merge", execute=True, ok=False, verdict="EXIT_NONZERO", planner_output={}, steps=[step], kld_gate=kld_gate, error=err)

    result_obj = kv_lowrank_merge.loads_strict_json(proc.stdout)
    if not isinstance(result_obj, dict):
        raise ValueError("kv_lowrank_merge output must be a JSON object")
    artifact = _artifact_entry(write_json_atomic(safe_out, result_obj))
    step = _step_record("kv14_exec", "execute", clean_argv, resolved=clean_argv[0], exit_code=proc.returncode, wall_time_sec=elapsed, artifacts=[artifact], status="PASS", ok=True)
    status = str(result_obj.get("status", "UNKNOWN"))
    fail_statuses = (kv_lowrank_merge.STATUS_FAIL_QUALITY_GATE, kv_lowrank_merge.STATUS_FAIL_RECON_ERR, kv_lowrank_merge.STATUS_FAIL_VRAM_BUDGET)
    if status in fail_statuses:
        ok, verdict, error = False, status, f"KV-14 gate failed: {status}"
    elif require_quality and status != kv_lowrank_merge.STATUS_PASS:
        ok, verdict, error = False, status, f"KV-14 quality receipt required, got {status}"
    else:
        ok, verdict, error = True, status if status == kv_lowrank_merge.STATUS_PASS else "HOLD_UNVERIFIED", None
    return _build_receipt(item_id="KV-14", subcommand="kv14-lowrank-merge", execute=True, ok=ok, verdict=verdict, planner_output=result_obj, steps=[step], kld_gate=kld_gate, error=error)


def run_tp06_hk_cts(
    *, deqp_bin: str | None = None, vk_driver_files: str | None = None,
    prefix_path: str | None = None, cts_case: str = "dEQP-VK.compute.cooperative_matrix.*",
    timeout_sec: float = 120.0, execute: bool = False,
) -> dict[str, Any]:
    """TP-06: live ICD check + dEQP-VK cooperative_matrix CTS probe (fail-closed)."""
    icd_info = hk_coopmat_readiness.check_live_icd(vk_driver_files=vk_driver_files, prefix_path=prefix_path)
    if not execute:
        target_deqp = deqp_bin if deqp_bin is not None else "deqp-vk"
        resolved = resolve_executable(target_deqp)
        step = _step_record("deqp_cts_probe", "dry-run", [resolved or target_deqp, f"--deqp-case={validate_safe_arg(cts_case, 'cts_case')}"], resolved=resolved, status="DRY_RUN", ok=True)
        return _build_receipt(item_id="TP-06", subcommand="tp06-hk-cts", execute=False, ok=True, verdict="DRY_RUN", planner_output={"icd_check": icd_info}, steps=[step])

    probe_res = hk_coopmat_readiness.run_live_cts_probe(deqp_bin=deqp_bin, vk_driver_files=vk_driver_files, prefix_path=prefix_path, cts_case=cts_case, timeout_sec=timeout_sec)
    step = _step_record("deqp_cts_probe", "execute", probe_res["argv"], resolved=probe_res["resolved_deqp_bin"], exit_code=probe_res["exit_code"], wall_time_sec=probe_res["wall_time_sec"], status=probe_res["verdict"], ok=bool(probe_res["ok"]), error=probe_res.get("reason"), stdout_sha256=probe_res.get("stdout_sha256"))
    return _build_receipt(item_id="TP-06", subcommand="tp06-hk-cts", execute=True, ok=bool(probe_res["ok"]), verdict=probe_res["verdict"], planner_output=probe_res, steps=[step], error=probe_res.get("reason"))


# Unified CLI spec tuple: (flag, argparse_kwargs, kwarg_key, kind, bounds).
_ArgRow = tuple[str, dict[str, Any], str, str, dict[str, Any]]
_CLI_SPECS: list[tuple[str, str, Callable[..., dict[str, Any]], list[_ArgRow], dict[str, Any]]] = [
    ("qt03-awq-fwht", "QT-03 AWQ/FWHT quantization via llama-quantize", run_qt03_awq_fwht, [
        ("--input-gguf", {"required": True}, "input_gguf", "s", {}),
        ("--output-gguf", {"required": True}, "output_gguf", "s", {}),
        ("--quant-type", {"default": "Q4_K_M"}, "quant_type", "s", {}),
        ("--imatrix", {"default": None}, "imatrix", "s", {}),
        ("--no-hadamard", {"action": "store_true"}, "hadamard", "inv", {}),
        ("--hadamard-block-size", {"default": "64"}, "hadamard_block_size", "i", {"min_value": 0}),
        ("--hadamard-seed", {"default": None}, "hadamard_seed", "oi", {"min_value": 0}),
        ("--quantize-bin", {"default": "llama-quantize"}, "quantize_bin", "s", {}),
        ("--eval-fixture-json", {"default": None}, "eval_fixture_json", "s", {}),
        ("--kld-measured", {"default": None}, "kld_measured", "of", {"min_value": 0.0}),
        ("--kld-max", {"default": "0.05"}, "kld_max", "f", {"min_value": 0.0}),
        ("--require-kld", {"action": "store_true"}, "require_kld", "b", {}),
    ], {}),
    ("qt10-prune", "QT-10 depth/width model pruning", run_qt10_prune, [
        ("--plan-input", {"required": True}, "plan_input", "s", {}),
        ("--base-gguf", {"required": True}, "base_gguf", "s", {}),
        ("--out-gguf", {"required": True}, "out_gguf", "s", {}),
        ("--executor-bin", {"default": "llama-prune"}, "executor_bin", "s", {}),
        ("--kld-measured", {"default": None}, "kld_measured", "of", {"min_value": 0.0}),
        ("--kld-max", {"default": "0.05"}, "kld_max", "f", {"min_value": 0.0}),
        ("--require-kld", {"action": "store_true"}, "require_kld", "b", {}),
    ], {}),
    ("qt11-distill", "QT-11 distillation recipe & executor", run_qt11_distill, [
        ("--family", {"default": "logit_kd"}, "family", "s", {}),
        ("--teacher-id", {"required": True}, "teacher_id", "s", {}),
        ("--student-id", {"required": True}, "student_id", "s", {}),
        ("--teacher-params-b", {"required": True}, "teacher_params_b", "f", {"exclusive_min": 0.0}),
        ("--student-params-b", {"required": True}, "student_params_b", "f", {"exclusive_min": 0.0}),
        ("--vram-gib", {"required": True}, "vram_gib", "f", {"exclusive_min": 0.0}),
        ("--output-dir", {"required": True}, "output_dir", "s", {}),
        ("--seq-len", {"default": "4096"}, "seq_len", "i", {"min_value": 1}),
        ("--temperature", {"default": "2.0"}, "temperature", "f", {"exclusive_min": 0.0}),
        ("--alpha-kl", {"default": "0.7"}, "alpha_kl", "f", {"min_value": 0.0, "max_value": 1.0}),
        ("--lora-rank", {"default": "16"}, "lora_rank", "i", {"min_value": 1}),
        ("--dataset-tokens-m", {"default": "50.0"}, "dataset_tokens_m", "f", {"exclusive_min": 0.0}),
        ("--trainer-bin", {"default": None}, "trainer_bin", "s", {}),
        ("--artifact-path", {"default": None}, "artifact_path", "s", {}),
        ("--kld-measured", {"default": None}, "kld_measured", "of", {"min_value": 0.0}),
        ("--kld-max", {"default": "0.15"}, "kld_max", "f", {"min_value": 0.0}),
        ("--require-kld", {"action": "store_true"}, "require_kld", "b", {}),
    ], {}),
    ("qt12-qat", "QT-12 1-2 bit QAT recipe & conversion executor", run_qt12_qat, [
        ("--format", {"dest": "fmt", "required": True}, "fmt", "s", {}),
        ("--model-params-b", {"required": True}, "model_params_b", "f", {"exclusive_min": 0.0}),
        ("--vram-gib", {"required": True}, "vram_gib", "f", {"exclusive_min": 0.0}),
        ("--base-gguf", {"required": True}, "base_gguf", "s", {}),
        ("--out-gguf", {"required": True}, "out_gguf", "s", {}),
        ("--calibration-tokens-m", {"default": "100.0"}, "calibration_tokens_m", "f", {"exclusive_min": 0.0}),
        ("--no-protect-embed-output", {"action": "store_true"}, "protect_embed_output", "inv", {}),
        ("--quantize-bin", {"default": "llama-quantize"}, "quantize_bin", "s", {}),
        ("--perplexity-bin", {"default": None}, "perplexity_bin", "s", {}),
        ("--verify-bin", {"default": None}, "verify_bin", "s", {}),
        ("--run-all-steps", {"action": "store_true"}, "run_all_steps", "b", {}),
        ("--ptq-kld", {"default": None}, "ptq_kld", "of", {"min_value": 0.0}),
        ("--qat-kld", {"default": None}, "qat_kld", "of", {"min_value": 0.0}),
        ("--ptq-ppl-delta-pct", {"default": None}, "ptq_ppl_delta_pct", "of", {}),
        ("--qat-ppl-delta-pct", {"default": None}, "qat_ppl_delta_pct", "of", {}),
        ("--kld-max", {"default": "0.08"}, "kld_max", "f", {"min_value": 0.0}),
        ("--ppl-delta-max", {"default": "5.0"}, "ppl_delta_max", "f", {}),
    ], {}),
    ("mo02-moe-prune", "MO-02 MoE expert pruning & merging", run_mo02_moe_prune, [
        ("--trace", {"required": True}, "trace_path", "s", {}),
        ("--base-gguf", {"required": True}, "base_gguf", "s", {}),
        ("--out-gguf", {"required": True}, "out_gguf", "s", {}),
        ("--target-keep-ratio", {"default": str(moe_pruner.DEFAULT_TARGET_KEEP_RATIO)}, "target_keep_ratio", "f", {"exclusive_min": 0.0, "max_value": 1.0}),
        ("--min-experts-per-layer", {"default": None}, "min_experts_per_layer", "oi", {"min_value": 1}),
        ("--merge-sim-threshold", {"default": str(moe_pruner.DEFAULT_MERGE_SIM_THRESHOLD)}, "merge_sim_threshold", "f", {"min_value": 0.0, "max_value": 1.0}),
        ("--executor-bin", {"default": "sandrune-moe-prune"}, "executor_bin", "s", {}),
        ("--kld-measured", {"default": None}, "kld_measured", "of", {"min_value": 0.0}),
        ("--kld-max", {"default": str(moe_pruner.DEFAULT_KLD_MAX)}, "kld_max", "f", {"min_value": 0.0}),
        ("--require-kld", {"action": "store_true"}, "require_kld", "b", {}),
    ], {}),
    ("sp13-drafter-train", "SP-13 drafter harvest/train/export chain", run_sp13_drafter_train, [
        ("--target-model", {"required": True}, "target_model", "s", {}),
        ("--drafter-family", {"required": True}, "drafter_family", "s", {}),
        ("--dataset-path", {"required": True}, "dataset_path", "s", {}),
        ("--out-dir", {"required": True}, "out_dir", "s", {}),
        ("--hidden-size", {"required": True}, "hidden_size", "i", {"min_value": 1}),
        ("--vocab-size", {"required": True}, "vocab_size", "i", {"min_value": 1}),
        ("--n-draft-heads", {"default": "4"}, "n_draft_heads", "i", {"min_value": 1}),
        ("--seq-len", {"default": "4096"}, "seq_len", "i", {"min_value": 1}),
        ("--lr", {"default": "3e-4"}, "lr", "f", {"exclusive_min": 0.0}),
        ("--epochs", {"default": "2"}, "epochs", "i", {"min_value": 1}),
        ("--seed", {"default": "42"}, "seed", "i", {"min_value": 0}),
        ("--vram-budget-gib", {"default": "16.0"}, "vram_budget_gib", "f", {"exclusive_min": 0.0}),
        ("--harvest-bin", {"default": None}, "harvest_bin", "s", {}),
        ("--train-bin", {"default": None}, "train_bin", "s", {}),
        ("--export-bin", {"default": None}, "export_bin", "s", {}),
        ("--artifact-path", {"default": None}, "artifact_path", "s", {}),
    ], {}),
    ("kv14-lowrank-merge", "KV-14 low-rank KV projection & token merge", run_kv14_lowrank_merge, [
        ("--mode", {"choices": ("lowrank", "merge"), "required": True}, "mode", "s", {}),
        ("--input", {"required": True}, "input_path", "s", {}),
        ("--out-json", {"required": True}, "out_json", "s", {}),
        ("--kld-measured", {"default": None}, "kld_measured", "of", {"min_value": 0.0}),
        ("--kld-max", {"default": str(kv_lowrank_merge.DEFAULT_KLD_MAX)}, "kld_max", "f", {"min_value": 0.0}),
        ("--niah-measured", {"default": None}, "niah_measured", "of", {"min_value": 0.0, "max_value": 1.0}),
        ("--niah-min", {"default": str(kv_lowrank_merge.DEFAULT_NIAH_MIN)}, "niah_min", "f", {"min_value": 0.0, "max_value": 1.0}),
        ("--require-quality", {"action": "store_true"}, "require_quality", "b", {}),
    ], {}),
    ("tp06-hk-cts", "TP-06 live ICD & dEQP-VK coopmat CTS probe", run_tp06_hk_cts, [
        ("--deqp-bin", {"default": None}, "deqp_bin", "s", {}),
        ("--vk-driver-files", {"default": None}, "vk_driver_files", "s", {}),
        ("--prefix", {"default": None}, "prefix_path", "s", {}),
        ("--cts-case", {"default": "dEQP-VK.compute.cooperative_matrix.*"}, "cts_case", "s", {}),
    ], {"timeout_sec": "120.0"}),
]
_SPEC_MAP = {name: (fn, rows) for name, _help, fn, rows, _defs in _CLI_SPECS}


def _convert_cli_args(args: argparse.Namespace, rows: list[_ArgRow]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for flag, kw, key, kind, bounds in rows:
        attr = kw.get("dest", flag.lstrip("-").replace("-", "_"))
        val = getattr(args, attr)
        if kind == "s":
            out[key] = val
        elif kind == "b":
            out[key] = bool(val)
        elif kind == "inv":
            out[key] = not val
        elif kind == "i":
            out[key] = _parse_int(val, key, **bounds)
        elif kind == "oi":
            out[key] = None if val is None else _parse_int(val, key, **bounds)
        elif kind == "f":
            out[key] = _parse_float(val, key, **bounds)
        elif kind == "of":
            out[key] = None if val is None else _parse_float(val, key, **bounds)
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.offline_exec",
        description="Unified fail-closed executor for SandRunes offline tooling planners.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text, _fn, rows, defaults in _CLI_SPECS:
        sp = sub.add_parser(name, help=help_text)
        for flag, kw, _key, _kind, _bounds in rows:
            sp.add_argument(flag, **kw)
        mode_grp = sp.add_mutually_exclusive_group()
        mode_grp.add_argument("--execute", action="store_true", help="Run real subprocess execution.")
        mode_grp.add_argument("--dry-run", action="store_true", help="Validate and emit plan only (default).")
        sp.add_argument("--receipt-out", default=None, help="Optional path to write JSON receipt atomically.")
        sp.add_argument("--timeout-sec", default=str(_DEFAULT_TIMEOUT_SEC), help="Subprocess timeout in seconds.")
        sp.add_argument("--json", action="store_true", help="Emit strict JSON receipt to stdout.")
        if defaults:
            sp.set_defaults(**defaults)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        timeout_sec = _parse_float(args.timeout_sec, "timeout_sec", exclusive_min=0.0, max_value=_MAX_TIMEOUT_SEC)
        if args.command not in _SPEC_MAP:
            raise ValueError(f"unknown command: {args.command!r}")
        handler, rows = _SPEC_MAP[args.command]
        kwargs = _convert_cli_args(args, rows)
        kwargs["execute"], kwargs["timeout_sec"] = bool(args.execute), timeout_sec
        receipt = handler(**kwargs)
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
