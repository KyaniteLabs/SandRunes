"""Real Compiled-GLSL Mutation Anti-Vacuity Self-Tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

from .compiler import DEFAULT_SHADER_DIR, PC_MUL_MAT_VEC, PC_MUL_MM, REPO_ROOT, SANDRUNE_SHADERS, CompiledShader, compile_glsl_source, compile_shaders

@dataclass
class MutationResult:
    name: str
    shader: str
    mutation_desc: str
    compiled_ok: bool
    spirv_val_ok: bool
    killed: bool
    verifier_status: str
    detection_method: str = "z3_explicit_sat"
    counterexample: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "elapsed_ms": round(self.elapsed_ms, 2)}

def _mutate_exact(src: str, replacements: list[tuple[str, str]], label: str) -> str:
    out = src
    for target, repl in replacements:
        if target not in out:
            raise AssertionError(f"Mutation {label}: expected substring not found: {target!r}")
        out = out.replace(target, repl)
    return out

_MUTATION_SPECS: tuple[tuple[str, str, list[tuple[str, str]], str, bool], ...] = (
    ("mut_q4_k_hi_nibble_scale", "mul_mat_vec_q4_k.comp", [("0x54005400u", "0x64006400u"), ("f16vec2(-64.0)", "f16vec2(-1024.0)")], "mul_mat_vec_q4_k_f32_sg", True),
    ("mut_q4_k_hi_nibble_nan", "mul_mat_vec_q4_k.comp", [("0x54005400u", "0x7C007C00u")], "mul_mat_vec_q4_k_f32_sg", True),
    ("mut_q8_0_sign_xor", "mul_mat_vec.comp", [("^ 0x8080u", "^ 0x8000u")], "mul_mat_vec_q8_0_f32_sg", True),
    ("mut_mul_mm_missing_bn_guard", "mul_mm.comp", [("if (loadc_b + l < BN) {", "if (true) {")], "mul_mm_quant_f16_cm1_f16acc", False),
    ("mut_q1_0_pc_sign_flip", "mul_mat_vec_q1_0_pc.comp", [("-bitCount(w & p47.w)", "+bitCount(w & p47.w)")], "mul_mat_vec_q1_0_pc_sg", True),
)

def compile_mutated_shaders(shader_dir: Path = DEFAULT_SHADER_DIR, workers: int = 4) -> dict[str, CompiledShader]:
    capped, src_cache = max(1, min(int(workers), 4)), {}

    def _compile_one(item: tuple[str, str, list[tuple[str, str]], str, bool]) -> tuple[str, CompiledShader]:
        mname, src_file, repls, base_spec, opt = item
        src = src_cache.setdefault(src_file, (shader_dir / src_file).read_text(encoding="utf-8"))
        return mname, compile_glsl_source(_mutate_exact(src, repls, mname), name=mname, defines=SANDRUNE_SHADERS[base_spec].defines, include_dir=shader_dir, target_env="vulkan1.2", optimize=opt)

    with ThreadPoolExecutor(max_workers=capped) as pool:
        compiled = dict(pool.map(_compile_one, _MUTATION_SPECS))
    base = compile_shaders(["mul_mm_iq4_xs_f16_cm1_f16acc", "mul_mat_vec_q1_0_pc_sg"], shader_dir=shader_dir, workers=capped)
    compiled["mut_mul_mm_iq4_xs_bk64"], compiled["mut_q1_0_pc_subgroup_nonportable"] = base["mul_mm_iq4_xs_f16_cm1_f16acc"], base["mul_mat_vec_q1_0_pc_sg"]
    return compiled

def _rec(name: str, shader: str, desc: str, killed: bool, cex: dict[str, Any], t0: float, status: str | None = None, method: str = "z3_explicit_sat") -> MutationResult:
    return MutationResult(name, shader, desc, True, True, killed, status if status is not None else ("FAIL" if killed else "PASS"), method, cex, (time.monotonic() - t0) * 1000.0)

def verify_mutated_spvs(spv_map: dict[str, bytes], repo_root: Path = REPO_ROOT) -> list[MutationResult]:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bv, _try_concrete_int
    from .spv_parser import parse_spirv_bytes
    from .verifiers import _bv8_read, _check_wg_bounds, _concrete_mm_pcs, _fp_mismatch, _is_explicit_sat, _prove_unsat, verify_subgroup_portability

    results: list[MutationResult] = []
    mem_a, mem_b = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8)), z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8))
    base_pcs = {"p.stride_d": 1024, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0}
    env_q4 = SymbolicEnv({"p.ncols": 256, **base_pcs}, PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=2, subgroup_id=0, subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_a, 1: mem_b})

    t0 = time.monotonic()
    fadds = [e for e in SpvSymbolicLifter(parse_spirv_bytes(spv_map["mut_q4_k_hi_nibble_scale"]), {0: 64, 1: 1, 2: 1}, env_q4).lift_entry().float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
    killed, cex = False, {}
    if len(fadds) == 16:
        ok, cex = _prove_unsat([_fp_mismatch(fadds[2].result_val[0], z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.LShR(_bv8_read(mem_a, 16), 4)), z3.Float16()))])
        killed = _is_explicit_sat(ok, cex)
    results.append(_rec("mut_q4_k_hi_nibble_scale", "mul_mat_vec_q4_k.comp", "0x54005400u / -64.0 -> 0x64006400u / -1024.0 (16x high-nibble corruption)", killed, cex, t0))

    t0, killed, cex = time.monotonic(), False, {}
    for bc in SpvSymbolicLifter(parse_spirv_bytes(spv_map["mut_q4_k_hi_nibble_nan"]), {0: 64, 1: 1, 2: 1}, env_q4).lift_entry().bitcasts:
        if bc.dst_type_desc == "v2half":
            ok, c = _prove_unsat([bc.path_cond, z3.Or(fsmt.bv16_is_nan_or_inf(z3.Extract(15, 0, bc.src_bv32)), fsmt.bv16_is_nan_or_inf(z3.Extract(31, 16, bc.src_bv32)))])
            if _is_explicit_sat(ok, c):
                killed, cex = True, {"word_offset": str(bc.word_offset), **c}
                break
    results.append(_rec("mut_q4_k_hi_nibble_nan", "mul_mat_vec_q4_k.comp", "0x54005400u -> 0x7C007C00u (injects FP16 NaN/Inf exponent 0x1F in bitcast)", killed, cex, t0))

    t0, killed, cex = time.monotonic(), False, {}
    fadds_q8 = [e for e in SpvSymbolicLifter(parse_spirv_bytes(spv_map["mut_q8_0_sign_xor"]), {0: 64, 1: 1, 2: 1}, env_q4).lift_entry().float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
    if fadds_q8:
        ok, cex = _prove_unsat([_fp_mismatch(fadds_q8[0].result_val[0] * fsmt.fp16_from_float(128.0), z3.fpSignedToFP(fsmt.rne(), _bv8_read(mem_a, 2), z3.Float16()))])
        killed = _is_explicit_sat(ok, cex)
    results.append(_rec("mut_q8_0_sign_xor", "mul_mat_vec.comp", "^ 0x8080u -> ^ 0x8000u (drops low-byte sign flip on int8 weight)", killed, cex, t0))

    t0, killed, cex = time.monotonic(), False, {}
    mod_mm = parse_spirv_bytes(spv_map["mut_mul_mm_missing_bn_guard"])
    spec_s = {0: 128, 1: 64, 2: 16, 3: 32, 4: 16, 5: 16, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 8, 13: 0, 14: 0, 15: 0}
    for lid_c in (64, 96, 127):
        env_mm = SymbolicEnv(_concrete_mm_pcs(128, 128, 32, is_id=False), PC_MUL_MM, subgroup_size=32, num_subgroups=4, subgroup_id=lid_c // 32, subgroup_local_invocation_id=lid_c % 32, workgroup_id=(0, 0, 0), local_invocation_id=(lid_c, 0, 0), max_dynamic_iters=1)
        ok, c, _ = _check_wg_bounds(SpvSymbolicLifter(mod_mm, spec_s, env_mm).lift_entry(), [])
        if _is_explicit_sat(ok, c):
            killed, cex = True, {"lid": str(lid_c), **c}
            break
    results.append(_rec("mut_mul_mm_missing_bn_guard", "mul_mm.comp", "if (loadc_b + l < BN) -> if (true) on AGX_64x16_BK32_s ALIGNED=1 (OOB buf_b_rm write)", killed, cex, t0))

    t0 = time.monotonic()
    mod_iq, spec_iq = parse_spirv_bytes(spv_map["mut_mul_mm_iq4_xs_bk64"]), {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 14: 0}
    kp_rows = {
        row: [k for w in SpvSymbolicLifter(mod_iq, spec_iq, SymbolicEnv({"p.M": 128, "p.N": 128, "p.K": 256, "p.stride_a": 256}, PC_MUL_MM, symbolic_bindings={0: mem_a, 1: mem_b})).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, 256]).wg_accesses if w.kind == "store" and w.var_name == "buf_a" and (k := _try_concrete_int(w.indices[0])) is not None]
        for row in range(8)
    }
    all_kps = [k for ks in kp_rows.values() for k in ks]
    results.append(_rec("mut_mul_mm_iq4_xs_bk64", "mul_mm.comp (DATA_A_IQ4_XS)", "Specialize mul_mm_iq4_xs at SpecId BK=64 -> shmem k_pair store collision", len(all_kps) == 32 and len(set(all_kps)) < 32, {"kp_total": len(all_kps), "kp_unique": len(set(all_kps)), "row0": kp_rows.get(0), "row4": kp_rows.get(4)}, t0, method="concrete_shmem_collision"))

    t0, killed, cex = time.monotonic(), False, {}
    env_q1m = SymbolicEnv({"p.ncols": 1024, **{**base_pcs, "p.stride_d": 1}}, PC_MUL_MAT_VEC, subgroup_size=32, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=0, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_a, 1: mem_b})
    stofs = [e for e in SpvSymbolicLifter(parse_spirv_bytes(spv_map["mut_q1_0_pc_sign_flip"]), {0: 32, 1: 1, 2: 1, 3: 1, 4: 8}, env_q1m).lift_entry().i2f_ops if e.signed]
    if stofs:
        w0_bit, q0_raw = z3.BitVec("w_mut_b0", 1), z3.BitVec("qm_0", 8)
        q0_32, w32_m = z3.SignExt(24, q0_raw), z3.If(w0_bit == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        subs = [(_bv8_read(mem_a, bi), z3.Extract(bi * 8 + 7, bi * 8, w32_m)) for bi in range(4)]
        for bit in range(8):
            pw, base = z3.If(z3.Extract(bit, bit, q0_raw) == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)), ((bit & 3) * 4 if bit < 4 else 16 + (bit - 4) * 4)
            subs.extend((_bv8_read(mem_b, base + bi), z3.Extract(bi * 8 + 7, bi * 8, pw)) for bi in range(4))
        ok, cex = _prove_unsat([q0_raw >= -127, q0_raw <= 127, (2 * z3.simplify(z3.substitute(z3.simplify(_as_bv(stofs[0].int_val, 32)), *subs)) - q0_32) != z3.If(w0_bit == 1, q0_32, -q0_32)])
        killed = _is_explicit_sat(ok, cex)
    results.append(_rec("mut_q1_0_pc_sign_flip", "mul_mat_vec_q1_0_pc.comp", "-bitCount(w & p47.w) -> +bitCount(w & p47.w) (breaks sign-bit weight -128)", killed, cex, t0))

    t0 = time.monotonic()
    sg_res = verify_subgroup_portability({"mul_mat_vec_q1_0_pc_sg": parse_spirv_bytes(spv_map["mut_q1_0_pc_subgroup_nonportable"])}, cpp_text="")
    sg_cex = sg_res[0].counterexample if sg_res else {}
    c16, c64 = sg_cex.get("16", {}), sg_cex.get("64", {})
    killed_sg = len(sg_res) == 1 and sg_res[0].status == "FAIL" and isinstance(c16, dict) and "z3_status" not in c16 and isinstance(c64, dict) and "z3_status" not in c64 and "lane_a" in c64 and "lane_b" in c64
    results.append(_rec("mut_q1_0_pc_subgroup_nonportable", "mul_mat_vec_q1_0_pc.comp", "Remove ggml-vulkan.cpp subgroup_size==32 guard -> fails SubgroupSize={16,64}", killed_sg, sg_cex, t0, status=sg_res[0].status if sg_res else "ERROR", method="subgroup_unsat_and_explicit_sat"))
    return results
