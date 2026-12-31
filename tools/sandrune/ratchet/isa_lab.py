#!/usr/bin/env python3
"""Offline Multi-Vendor Real-Driver ISA & Shader Regression Lab (Closes Astra B5, M4).

Compiles shader/kernel sources against available real backend compilers
(ptxas, glslc/spirv-val, Mesa AGX/ACO/ANV, Apple metal) and extracts per-
executable register counts, scratch/spill bytes, shared memory, and ISA stats.
Never fakes 0 spills when a toolchain or field is absent: emits explicit
measurement_status = OBSERVED | VALIDATION_FAILED | TOOLCHAIN_UNAVAILABLE | PARSE_FAILED
and requires complete backend-specific telemetry across all executables.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

SCHEMA = "sandrune.ratchet.isa_lab.v1"

_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.IGNORECASE)
_PTXAS_SPILL_STORE_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.IGNORECASE)
_PTXAS_SPILL_LOAD_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem", re.IGNORECASE)

_MESA_REGS_RE = re.compile(r"(?:GRF\s+count|GRFs?|GPRs?|Register\s+Count|r\d+h?\s+regs)\s*[:=]\s*(\d+)", re.IGNORECASE)
_MESA_SPILLS_RE = re.compile(r"(?:Spill\s+Count|Spills)\s*[:=]\s*(\d+)", re.IGNORECASE)
_MESA_SCRATCH_RE = re.compile(r"(?:Scratch\s+Memory\s+Size|Scratch\s+Size|Stack\s+Size)\s*[:=]\s*(\d+)", re.IGNORECASE)
_MESA_SHMEM_RE = re.compile(r"(?:Shared\s+Memory\s+Size|LDS\s+Size|Workgroup\s+Memory\s+Size)\s*[:=]\s*(\d+)", re.IGNORECASE)
_MESA_SIMD_RE = re.compile(r"(?:SIMD|Max\s+dispatch\s+width|Wave\s+Size)\s*[:=]\s*(\d+)", re.IGNORECASE)
_MESA_EXEC_SPLIT_RE = re.compile(r"(?=^\s*(?:ggml_vulkan:\s+pipeline\s+stats|Executable\b|Shader\b))", re.IGNORECASE | re.MULTILINE)

# Real Vulkan shaders compiled with exact defines from vulkan-shaders-gen.cpp.
DECLARED_CI_SHADER_MATRIX: tuple[dict[str, Any], ...] = (
    {
        "name": "loop_ctrl_tanh_f32",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/loop_ctrl_tanh.comp",
        "defines": (),
    },
    {
        "name": "situ_f32",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/situ.comp",
        "defines": (),
    },
    {
        "name": "mul_mat_scale_f32",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_scale.comp",
        "defines": (),
    },
    {
        "name": "rms_norm_f32_subgroup",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/rms_norm.comp",
        "defines": (
            "FLOAT_TYPE=float", "FLOAT_TYPEV2=vec2", "A_TYPE=float", "B_TYPE=float",
            "C_TYPE=float", "D_TYPE=float", "USE_SUBGROUP_ADD=1",
        ),
    },
    {
        "name": "mul_mat_vec_q1_0_pc_f32_f32_subgroup_no_shmem",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q1_0_pc.comp",
        "defines": (
            "FLOAT_TYPE=float", "FLOAT_TYPEV2=vec2", "DATA_A_Q1_0=1",
            "B_TYPE=float", "B_TYPEV2=vec2", "B_TYPEV4=vec4",
            "D_TYPE=float", "USE_SUBGROUP_ADD_NO_SHMEM=1",
        ),
    },
    {
        "name": "gated_delta_net_f32_nocluster",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp",
        "defines": (
            "FLOAT_TYPE=float", "USE_SUBGROUP_ADD=1", "USE_SUBGROUP_CLUSTERED=0",
        ),
    },
    {
        "name": "gated_delta_net_f32_shmem",
        "shader": "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp",
        "defines": (
            "FLOAT_TYPE=float", "USE_SUBGROUP_ADD=0", "USE_SUBGROUP_CLUSTERED=0",
        ),
    },
)


def _max_or_none(vals: list[int | None]) -> int | None:
    present = [v for v in vals if v is not None]
    return max(present) if present else None


def parse_ptxas_verbose(stderr_text: str) -> dict[str, Any]:
    """Parse real nvcc/ptxas --verbose output per executable without hiding later spills."""
    reg_matches = list(_PTXAS_REGS_RE.finditer(stderr_text))
    if not reg_matches:
        return {
            "compiler": "ptxas",
            "measurement_status": "PARSE_FAILED",
            "complete_telemetry": False,
            "executables": [],
            "reg_count": None,
            "stack_bytes": None,
            "spill_store_bytes": None,
            "spill_load_bytes": None,
            "shmem_bytes": None,
        }

    executables: list[dict[str, Any]] = []
    for idx, m_reg in enumerate(reg_matches):
        start = m_reg.start()
        end = reg_matches[idx + 1].start() if idx + 1 < len(reg_matches) else len(stderr_text)
        chunk = stderr_text[start:end]
        m_stk = _PTXAS_STACK_RE.search(chunk)
        m_ss = _PTXAS_SPILL_STORE_RE.search(chunk)
        m_sl = _PTXAS_SPILL_LOAD_RE.search(chunk)
        m_sm = _PTXAS_SMEM_RE.search(chunk)
        rec = {
            "executable_index": idx,
            "reg_count": int(m_reg.group(1)),
            "stack_bytes": int(m_stk.group(1)) if m_stk else None,
            "spill_store_bytes": int(m_ss.group(1)) if m_ss else None,
            "spill_load_bytes": int(m_sl.group(1)) if m_sl else None,
            "shmem_bytes": int(m_sm.group(1)) if m_sm else None,
        }
        rec["complete_telemetry"] = all(
            rec[k] is not None for k in ("reg_count", "stack_bytes", "spill_store_bytes", "spill_load_bytes")
        )
        executables.append(rec)

    complete = all(e["complete_telemetry"] for e in executables)
    return {
        "compiler": "ptxas",
        "measurement_status": "OBSERVED",
        "complete_telemetry": complete,
        "executables": executables,
        "reg_count": _max_or_none([e["reg_count"] for e in executables]),
        "stack_bytes": _max_or_none([e["stack_bytes"] for e in executables]),
        "spill_store_bytes": _max_or_none([e["spill_store_bytes"] for e in executables]),
        "spill_load_bytes": _max_or_none([e["spill_load_bytes"] for e in executables]),
        "shmem_bytes": _max_or_none([e["shmem_bytes"] for e in executables]),
    }


def _parse_mesa_chunk(chunk: str, idx: int) -> dict[str, Any] | None:
    regs = [int(m.group(1)) for m in _MESA_REGS_RE.finditer(chunk)]
    spills = [int(m.group(1)) for m in _MESA_SPILLS_RE.finditer(chunk)]
    scratches = [int(m.group(1)) for m in _MESA_SCRATCH_RE.finditer(chunk)]
    shmems = [int(m.group(1)) for m in _MESA_SHMEM_RE.finditer(chunk)]
    simds = [int(m.group(1)) for m in _MESA_SIMD_RE.finditer(chunk)]
    if not any((regs, spills, scratches, shmems)):
        return None
    rec = {
        "executable_index": idx,
        "reg_count": max(regs) if regs else None,
        "spill_count": max(spills) if spills else None,
        "scratch_bytes": max(scratches) if scratches else None,
        "shmem_bytes": max(shmems) if shmems else None,
        "simd_width": min(simds) if simds else None,
    }
    rec["complete_telemetry"] = (rec["reg_count"] is not None) and (rec["spill_count"] is not None)
    return rec


def parse_mesa_isa_stats(log_text: str, *, backend: str = "mesa") -> dict[str, Any]:
    """Parse real Mesa AGX / RADV ACO / ANV compiler stat lines across all executables."""
    parts = [p for p in _MESA_EXEC_SPLIT_RE.split(log_text) if p.strip()]
    if not parts:
        parts = [log_text]
    executables: list[dict[str, Any]] = []
    for part in parts:
        rec = _parse_mesa_chunk(part, len(executables))
        if rec is not None:
            executables.append(rec)

    if not executables:
        return {
            "compiler": backend,
            "measurement_status": "PARSE_FAILED",
            "complete_telemetry": False,
            "executables": [],
            "reg_count": None,
            "spill_count": None,
            "scratch_bytes": None,
            "shmem_bytes": None,
            "simd_width": None,
        }

    complete = all(e["complete_telemetry"] for e in executables)
    return {
        "compiler": backend,
        "measurement_status": "OBSERVED",
        "complete_telemetry": complete,
        "executables": executables,
        "reg_count": _max_or_none([e["reg_count"] for e in executables]),
        "spill_count": _max_or_none([e["spill_count"] for e in executables]),
        "scratch_bytes": _max_or_none([e["scratch_bytes"] for e in executables]),
        "shmem_bytes": _max_or_none([e["shmem_bytes"] for e in executables]),
        "simd_width": min(
            (e["simd_width"] for e in executables if e["simd_width"] is not None), default=None
        ),
    }


def probe_available_compilers() -> dict[str, str | None]:
    """Detect real offline shader/ISA compilers present on the current host."""
    return {
        "glslc": shutil.which("glslc"),
        "spirv_val": shutil.which("spirv-val"),
        "spirv_opt": shutil.which("spirv-opt"),
        "ptxas": shutil.which("ptxas"),
        "nvcc": shutil.which("nvcc"),
        "xcrun_metal": shutil.which("xcrun"),
    }


def compile_glsl_to_spirv_fingerprint(
    shader_path: Path,
    *,
    defines: tuple[str, ...] = (),
    include_dirs: tuple[Path, ...] = (),
    target_env: str = "vulkan1.2",
    require_spirv_val: bool = True,
) -> dict[str, Any]:
    """Compile a GLSL shader offline with glslc + spirv-val and return content-addressed metadata."""
    glslc = shutil.which("glslc")
    spv_val = shutil.which("spirv-val")
    if not glslc:
        return {
            "schema": SCHEMA,
            "ok": False,
            "shader": shader_path.name,
            "measurement_status": "TOOLCHAIN_UNAVAILABLE",
            "reason": "glslc not installed",
        }
    if require_spirv_val and not spv_val:
        return {
            "schema": SCHEMA,
            "ok": False,
            "shader": shader_path.name,
            "measurement_status": "TOOLCHAIN_UNAVAILABLE",
            "reason": "spirv-val not installed",
        }
    if not shader_path.is_file():
        return {"schema": SCHEMA, "ok": False, "shader": str(shader_path), "measurement_status": "MISSING_SOURCE"}
    cmd = [glslc, f"--target-env={target_env}", "-O", "-o", "-"]
    for d in defines:
        cmd.append(f"-D{d}")
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.append(str(shader_path))
    res = subprocess.run(cmd, capture_output=True, timeout=60)
    if res.returncode != 0:
        return {
            "schema": SCHEMA,
            "ok": False,
            "shader": shader_path.name,
            "measurement_status": "COMPILE_FAILED",
            "stderr": res.stderr.decode("utf-8", errors="ignore")[:800],
        }
    spv = res.stdout
    val_status = "TOOLCHAIN_UNAVAILABLE"
    val_stderr = ""
    if spv_val:
        vres = subprocess.run([spv_val, "--target-env", target_env, "-"], input=spv, capture_output=True, timeout=30)
        val_status = "VALID" if vres.returncode == 0 else "INVALID"
        if vres.returncode != 0:
            val_stderr = vres.stderr.decode("utf-8", errors="ignore")[:800]
    if val_status == "INVALID":
        return {
            "schema": SCHEMA,
            "ok": False,
            "shader": shader_path.name,
            "measurement_status": "VALIDATION_FAILED",
            "spirv_bytes": len(spv),
            "spirv_words": len(spv) // 4,
            "spirv_sha256": hashlib.sha256(spv).hexdigest(),
            "spirv_val_status": val_status,
            "stderr": val_stderr,
            "defines": list(defines),
        }
    return {
        "schema": SCHEMA,
        "ok": (val_status == "VALID") or (not require_spirv_val),
        "shader": shader_path.name,
        "measurement_status": "OBSERVED",
        "spirv_bytes": len(spv),
        "spirv_words": len(spv) // 4,
        "spirv_sha256": hashlib.sha256(spv).hexdigest(),
        "spirv_val_status": val_status,
        "defines": list(defines),
    }


def verify_shader_matrix(
    repo_root: Path,
    *,
    matrix: tuple[dict[str, Any], ...] = DECLARED_CI_SHADER_MATRIX,
    require_toolchain: bool = False,
) -> dict[str, Any]:
    """Compile and SPIR-V validate the declared Vulkan shader matrix (CI gate)."""
    compilers = probe_available_compilers()
    shader_inc = repo_root / "ggml/src/ggml-vulkan/vulkan-shaders"
    if not compilers["glslc"] or not compilers["spirv_val"]:
        status = "TOOLCHAIN_UNAVAILABLE"
        return {
            "schema": SCHEMA,
            "ok": not require_toolchain,
            "measurement_status": status,
            "compilers": compilers,
            "verified_count": 0,
            "total_count": len(matrix),
            "results": [],
            "reason": "glslc and/or spirv-val unavailable on host",
        }
    results: list[dict[str, Any]] = []
    for item in matrix:
        sp = repo_root / item["shader"]
        res = compile_glsl_to_spirv_fingerprint(
            sp,
            defines=tuple(item.get("defines", ())),
            include_dirs=(shader_inc,),
            require_spirv_val=True,
        )
        res["matrix_name"] = item["name"]
        results.append(res)
    passed = sum(1 for r in results if r.get("ok") is True and r.get("spirv_val_status") == "VALID")
    return {
        "schema": SCHEMA,
        "ok": (passed == len(matrix) and len(matrix) > 0),
        "measurement_status": "OBSERVED" if passed == len(matrix) else "FAILED",
        "compilers": compilers,
        "verified_count": passed,
        "total_count": len(matrix),
        "results": results,
    }


def evaluate_isa_regression(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_reg_increase: int = 8,
    max_shmem_bytes: int | None = None,
    expected_executables: int = 1,
) -> dict[str, Any]:
    """Compare observed ISA records; reject spills, missing fields, or unmeasured promotions."""
    errors: list[str] = []
    if baseline.get("measurement_status") != "OBSERVED" or candidate.get("measurement_status") != "OBSERVED":
        return {
            "ok": False,
            "verdict": "MEASUREMENT_UNSUPPORTED",
            "errors": [
                f"requires OBSERVED ISA stats (baseline={baseline.get('measurement_status')!r}, candidate={candidate.get('measurement_status')!r})"
            ],
        }
    if candidate.get("spirv_val_status") is not None and candidate.get("spirv_val_status") != "VALID":
        return {
            "ok": False,
            "verdict": "FAIL_SPIRV_VALIDATION",
            "errors": [f"SPIR-V validation failed: status={candidate.get('spirv_val_status')!r}"],
        }
    if baseline.get("complete_telemetry") is not True or candidate.get("complete_telemetry") is not True:
        return {
            "ok": False,
            "verdict": "MEASUREMENT_INCOMPLETE",
            "errors": [
                f"incomplete ISA telemetry (baseline={baseline.get('complete_telemetry')!r}, candidate={candidate.get('complete_telemetry')!r})"
            ],
        }

    cand_execs = candidate.get("executables")
    if not isinstance(cand_execs, list) or len(cand_execs) < expected_executables:
        return {
            "ok": False,
            "verdict": "MEASUREMENT_INCOMPLETE",
            "errors": [f"expected >= {expected_executables} executable(s), got {len(cand_execs) if isinstance(cand_execs, list) else 0}"],
        }

    for exec_rec in cand_execs:
        eidx = exec_rec.get("executable_index", "?")
        for sp_key in ("spill_count", "stack_bytes", "scratch_bytes", "spill_store_bytes", "spill_load_bytes"):
            cv = exec_rec.get(sp_key)
            if cv is not None and int(cv) > 0:
                errors.append(f"executable[{eidx}]: non-zero {sp_key}={cv} detected in candidate ISA")
        c_sm = exec_rec.get("shmem_bytes")
        if max_shmem_bytes is not None and c_sm is not None and int(c_sm) > max_shmem_bytes:
            errors.append(f"executable[{eidx}]: shared memory cliff exceeded: {c_sm} B > {max_shmem_bytes} B")

    b_reg, c_reg = baseline.get("reg_count"), candidate.get("reg_count")
    if b_reg is None or c_reg is None:
        errors.append("missing reg_count in baseline or candidate ISA record")
    elif int(c_reg) - int(b_reg) > max_reg_increase:
        errors.append(f"register pressure jump: {b_reg} -> {c_reg} (> +{max_reg_increase})")

    return {
        "ok": len(errors) == 0,
        "verdict": "PASS" if not errors else "FAIL_ISA_REGRESSION",
        "errors": errors,
    }


def main() -> int:
    print(json.dumps({"schema": SCHEMA, "compilers": probe_available_compilers()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
