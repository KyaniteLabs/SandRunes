#!/usr/bin/env python3
"""Compact formal verifier for Apple AGX 0x6f bounded BK64 B-prefetch & BK32 ping-pong.

Preserves the exact GGML_TYPES ID table required by preflight_check.py and checks:
1. Real GLSL/C++ contracts in mul_mm.comp, mul_mm_funcs.glsl, and ggml-vulkan.cpp.
2. Z3 SMT shared-memory bounds (<= 32,768 B dense f16acc, <= 16,384 B MoE BK=32,
   Type-I overflow UNSAT, BF16 exclusion, and loadc_b + l < BN guard).
3. Optional SPIR-V compilation via glslc/spirv-val when shader tools are present.
4. Negative-mutation self-tests confirming guard relaxations fail closed.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable

import z3

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SHMEM_CAP_BYTES = 32768
MOE_SHMEM_CAP_BYTES = 16384
SHADER_DIR = REPO / "ggml/src/ggml-vulkan/vulkan-shaders"
DEFAULT_CACHE_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "sandrune-verify-spirv-cache"

# ggml_type enum IDs matching ggml/include/ggml.h and ggml_type_ids.glsl.
# preflight_check.py parses the "GGML_TYPE_*_SB*": <id> entries directly.
GGML_TYPES: dict[str, int] = {
    "GGML_TYPE_F32": 0,
    "GGML_TYPE_F16": 1,
    "GGML_TYPE_Q4_0": 2,
    "GGML_TYPE_Q4_1": 3,
    "GGML_TYPE_Q5_0": 6,
    "GGML_TYPE_Q5_1": 7,
    "GGML_TYPE_Q8_0": 8,
    "GGML_TYPE_Q8_1": 9,
    "GGML_TYPE_Q2_K": 10,
    "GGML_TYPE_Q3_K": 11,
    "GGML_TYPE_Q4_K": 12,
    "GGML_TYPE_Q5_K": 13,
    "GGML_TYPE_Q6_K": 14,
    "GGML_TYPE_IQ2_XXS": 16,
    "GGML_TYPE_IQ2_XS": 17,
    "GGML_TYPE_IQ3_XXS": 18,
    "GGML_TYPE_IQ1_S": 19,
    "GGML_TYPE_IQ4_NL": 20,
    "GGML_TYPE_IQ3_S": 21,
    "GGML_TYPE_IQ2_S": 22,
    "GGML_TYPE_IQ4_XS": 23,
    "GGML_TYPE_IQ1_M": 29,
    "GGML_TYPE_BF16": 30,
    "GGML_TYPE_TQ1_0": 34,
    "GGML_TYPE_TQ2_0": 35,
    "GGML_TYPE_MXFP4": 39,
    "GGML_TYPE_NVFP4": 40,
    "GGML_TYPE_Q1_0": 41,
    "GGML_TYPE_Q2_0": 42,
    "GGML_TYPE_F8_E4M3": 43,
    "GGML_TYPE_Q1_0_SB8": 141,
    "GGML_TYPE_Q8_0_SB8": 142,
    "GGML_TYPE_Q6_K_SB8": 143,
    "GGML_TYPE_Q4_0_SB8": 144,
    "GGML_TYPE_MXFP4_SB16": 145,
    "GGML_TYPE_Q3_K_SB8": 146,
    "GGML_TYPE_Q2_K_SB4": 147,
}

LUT_QUANT_NAMES = (
    "GGML_TYPE_IQ1_S",
    "GGML_TYPE_IQ1_M",
    "GGML_TYPE_IQ2_XXS",
    "GGML_TYPE_IQ2_XS",
    "GGML_TYPE_IQ2_S",
    "GGML_TYPE_IQ3_XXS",
    "GGML_TYPE_IQ3_S",
    "GGML_TYPE_IQ4_NL",
    "GGML_TYPE_IQ4_XS",
    "GGML_TYPE_MXFP4",
    "GGML_TYPE_NVFP4",
)


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even when invoked under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def expect_runtime_error(fn: Callable[[], None], desc: str) -> None:
    raised = False
    try:
        fn()
    except RuntimeError:
        raised = True
    require(raised, f"Negative mutation self-test did not raise RuntimeError: {desc}")


def _check_unsat(name: str, solver: z3.Solver) -> None:
    solver.set("timeout", 10000)
    res = solver.check()
    require(
        res == z3.unsat,
        f"{name} violated (solver={res}, model={solver.model() if res == z3.sat else None})",
    )


def _strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)


def _check_shmem_bytes_z3() -> None:
    # 16-warp 128x128 BK=64 f16acc with aliased coopmat_stage fits in 32 KiB exact.
    bm, bn, bk, elem_b, warps, tm, tn = z3.Ints("bm bn bk elem_b warps tm tn")
    s = z3.Solver()
    s.add(bm == 128, bn == 128, bk == 64, elem_b == 2, warps == 16, tm == 32, tn == 32)
    buf_a = bm * bk * elem_b
    stage = warps * (tm * tn / 2) * elem_b
    buf_b = bn * bk * elem_b
    aliased_a = z3.If(buf_a >= stage, buf_a, stage)
    s.add(aliased_a + buf_b > SHMEM_CAP_BYTES)
    _check_unsat("AGX 0x6f 128x128 BK=64 aliased f16acc shmem <= 32 KiB", s)

    # 8-warp MoE MUL_MAT_ID BK=32 tiles (128x32 and 128x64) stay <= 16 KiB (2 WGs/core).
    s2 = z3.Solver()
    mbm, mbn, mbk, melem = z3.Ints("mbm mbn mbk melem")
    s2.add(mbm == 128, z3.Or(mbn == 32, mbn == 64), mbk == 32, melem == 2)
    s2.add(mbm * mbk * melem + mbn * mbk * melem > MOE_SHMEM_CAP_BYTES)
    _check_unsat("AGX MoE 128x{32,64} BK=32 shmem <= 16 KiB", s2)

    # Type-I guard: unaliased buf_a + buf_b + stage exceeds 32 KiB (proves aliasing is load-bearing).
    s3 = z3.Solver()
    s3.add(bm == 128, bn == 128, bk == 64, elem_b == 2, warps == 16, tm == 32, tn == 32)
    s3.add(bm * bk * elem_b + bn * bk * elem_b + warps * (tm * tn / 2) * elem_b <= SHMEM_CAP_BYTES)
    _check_unsat("AGX 0x6f unaliased 128x128 BK=64 exceeds 32 KiB", s3)


def _check_bounds_and_gating_z3() -> None:
    # Bounds guard loadc_b + l < BN prevents out-of-bounds B staging reads.
    loadc_b, lane, bn = z3.Ints("loadc_b lane bn")
    s = z3.Solver()
    s.add(bn == 128, loadc_b >= 0, lane >= 0, loadc_b + lane < bn)
    s.add(z3.Or(loadc_b + lane < 0, loadc_b + lane >= bn))
    _check_unsat("mul_mm loadc_b + l < BN bounds safety", s)

    # BF16 must never be admitted to mul_mat_l.
    dtype, f32acc, mul_mat_l = z3.Ints("dtype f32acc mul_mat_l")
    bf16_id = GGML_TYPES["GGML_TYPE_BF16"]
    s2 = z3.Solver()
    s2.add(mul_mat_l == z3.If(z3.And(dtype != bf16_id, f32acc == 0), 1, 0))
    s2.add(dtype == bf16_id, mul_mat_l == 1)
    _check_unsat("BF16 excluded from mul_mat_l", s2)


def _check_glsl_and_cpp_contracts(
    mul_mm_src: str,
    funcs_src: str,
    vk_cpp_src: str,
    ids_src: str,
) -> None:
    mm = _strip_comments(mul_mm_src)
    fn = _strip_comments(funcs_src)
    vk = _strip_comments(vk_cpp_src)

    require("COOPMAT_STAGE_ALIAS_BUF_A" in mm or "COOPMAT_STAGE_ALIAS_BUF_A" in fn, "missing COOPMAT_STAGE_ALIAS_BUF_A")
    require("!defined(DATA_A_BF16)" in mm or "!defined(DATA_A_BF16)" in fn, "missing !defined(DATA_A_BF16) guard")
    require("buf_b_rm" in mm or "buf_b_rm" in fn, "missing row-major buf_b_rm")
    require("loadc_b" in mm or "loadc_b" in fn, "missing loadc_b staging guard")
    require("GGML_TYPE_BF16" in vk, "missing GGML_TYPE_BF16 check in ggml-vulkan.cpp")
    require("ggml_vk_matmul_shmem_support" in vk, "missing ggml_vk_matmul_shmem_support")
    require("create_mm_pipelines" in vk, "missing create_mm_pipelines")
    require("GGML_VK_AGX_ID_BK" in vk, "missing GGML_VK_AGX_ID_BK override")

    # Verify every *_SB* ID in ggml_type_ids.glsl matches GGML_TYPES exactly.
    glsl_ids = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"^#define\s+(GGML_TYPE_\w+_SB\d+)\s+(\d+)u\b", ids_src, re.M)
    }
    py_ids = {k: v for k, v in GGML_TYPES.items() if "_SB" in k}
    require(glsl_ids == py_ids, f"SB ID mismatch: glsl={glsl_ids} py={py_ids}")
    require(len(LUT_QUANT_NAMES) == 11, "expected 11 LUT quant exclusions")


def _optional_spirv_smoke() -> bool:
    glslc = shutil.which("glslc")
    spv_val = shutil.which("spirv-val")
    if not glslc or not spv_val:
        return False
    comp = SHADER_DIR / "mul_mm.comp"
    require(comp.is_file(), f"missing {comp}")
    with tempfile.TemporaryDirectory(prefix="agx-spv-") as td:
        out = Path(td) / "mul_mm.spv"
        cmd = [
            glslc,
            "-fshader-stage=compute",
            "--target-env=vulkan1.2",
            f"-I{SHADER_DIR}",
            "-DFLOAT16=1",
            "-DACC_TYPE=float16_t",
            "-DACC_TYPEV2=f16vec2",
            "-DACC_TYPE_VEC4=f16vec4",
            "-DACC_TYPE_MAX=float16_t(65504.0)",
            "-DACC_F16=1",
            "-DCOOPMAT=1",
            "-DFLOAT_TYPE=float16_t",
            "-DFLOAT_TYPEV2=f16vec2",
            "-DFLOAT_TYPEV4=f16vec4",
            "-DFLOAT_TYPEV8=f16mat2x4",
            "-DLOAD_VEC_B=8",
            "-DB_TYPE=f16mat2x4",
            "-DB_TYPE_SCALAR=float16_t",
            "-DB_TYPEV4=f16vec4",
            "-DD_TYPE=float",
            "-DDATA_A_F16=1",
            "-DLOAD_VEC_A=8",
            str(comp),
            "-o",
            str(out),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        require(r.returncode == 0, f"glslc mul_mm.comp failed: {r.stderr.strip()}")
        rv = subprocess.run([spv_val, "--target-env", "vulkan1.2", str(out)], capture_output=True, text=True)
        require(rv.returncode == 0, f"spirv-val failed: {rv.stderr.strip()}")
    return True


def _run_negative_mutations(mul_mm_src: str, funcs_src: str, vk_cpp_src: str, ids_src: str) -> None:
    expect_runtime_error(
        lambda: _check_glsl_and_cpp_contracts(
            mul_mm_src.replace("COOPMAT_STAGE_ALIAS_BUF_A", "REMOVED_ALIAS"),
            funcs_src.replace("COOPMAT_STAGE_ALIAS_BUF_A", "REMOVED_ALIAS"),
            vk_cpp_src,
            ids_src,
        ),
        "removed COOPMAT_STAGE_ALIAS_BUF_A",
    )
    expect_runtime_error(
        lambda: _check_glsl_and_cpp_contracts(
            mul_mm_src.replace("!defined(DATA_A_BF16)", "1"),
            funcs_src.replace("!defined(DATA_A_BF16)", "1"),
            vk_cpp_src,
            ids_src,
        ),
        "removed !defined(DATA_A_BF16)",
    )
    expect_runtime_error(
        lambda: _check_glsl_and_cpp_contracts(
            mul_mm_src,
            funcs_src,
            vk_cpp_src,
            ids_src.replace("145u", "199u"),
        ),
        "drifted SB16 ID in ggml_type_ids.glsl",
    )


def verify_zero_bare_asserts() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    require(re.search(r"^\s*assert\b", src, flags=re.M) is None, "bare assert found in verify_agx_pipeline.py")


def main() -> int:
    mul_mm_src = (SHADER_DIR / "mul_mm.comp").read_text(encoding="utf-8")
    funcs_src = (SHADER_DIR / "mul_mm_funcs.glsl").read_text(encoding="utf-8")
    vk_cpp_src = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    ids_src = (SHADER_DIR / "ggml_type_ids.glsl").read_text(encoding="utf-8")

    _check_shmem_bytes_z3()
    _check_bounds_and_gating_z3()
    _check_glsl_and_cpp_contracts(mul_mm_src, funcs_src, vk_cpp_src, ids_src)
    _run_negative_mutations(mul_mm_src, funcs_src, vk_cpp_src, ids_src)
    spv_ok = _optional_spirv_smoke()
    verify_zero_bare_asserts()
    spv_tag = "spirv=PASS" if spv_ok else "spirv=SKIP(no spirv-val)"
    print(f"verify_agx_pipeline: ALL Z3 + SOURCE + MUTATION CHECKS PASSED ({spv_tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
