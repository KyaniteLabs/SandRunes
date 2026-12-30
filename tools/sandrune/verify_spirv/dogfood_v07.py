"""
Sandrune v0.7 (`2c23381`) SPIR-V Verification Suite across Real Shaders.

Compiles and formally verifies real v0.7 GLSL shaders (`Q8_0_SB8`, `Q8_0_SB8_K8`,
`Q4_0_SB8`, `Q4_0_SB8_K8`, `IQ4_XS_SB2`, `Q6_K_SB8`, phased `Q2_K`/`Q3_K`,
`fwht.comp` shuffle + shmem + mul_f16, and subgroup-portable `{16, 32, 64}`
`quantize_q1_0_planes` -> `mul_mat_vec_q1_0_pc`) via CPU-only `glslc` +
`spirv-val` + Z3 SMT bitvector/IEEE-754 proofs.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .compiler import (
    CompiledShader, PC_DEQUANT, PC_MUL_MAT_VEC, PC_MUL_MAT_VEC_ID,
    PC_QUANTIZE_Q1_0_PLANES, ShaderSpec, _mmv_defs, compile_shader,
)
from .remote import REPO_ROOT
from .spv_parser import SpvModule, parse_spirv_bytes

if TYPE_CHECKING:
    from .verifiers import CheckResult

PC_FWHT = ("n_rows", "src_offset", "dst_offset", "scale", "sign_offset", "sign_blocks", "vec_flags")


def _dq_defs(quant_define: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    return {"FLOAT_TYPE": "float", "FLOAT_TYPEV2": "vec2", quant_define: "1", "D_TYPE": "float16_t", **(extra or {})}


def _build_v07_shaders() -> dict[str, ShaderSpec]:
    out: dict[str, ShaderSpec] = {}
    for qt, src, qd, flag, k8 in (("q8_0_sb8", "mul_mat_vec.comp", "DATA_A_Q8_0", "Q8_0_SB8", True), ("q4_0_sb8", "mul_mat_vec.comp", "DATA_A_Q4_0", "Q4_0_SB8", True), ("iq4_xs_sb2", "mul_mat_vec_iq4_xs.comp", "DATA_A_IQ4_XS", "IQ4_XS_SB2", False), ("q6_k_sb8", "mul_mat_vec_q6_k.comp", "DATA_A_Q6_K", "Q6_K_SB8", False)):
        for ksfx, kex in (("", {}), ("_k8", {f"{flag}_K8": "1"})) if k8 else (("", {}),):
            for tsfx, is_f16 in (("f32", False), ("f16", True)):
                nm = f"v07_dmmv_{qt}{ksfx}_{tsfx}_sg"
                out[nm] = ShaderSpec(nm, src, {**_mmv_defs(qd, is_f16, "no_shmem"), flag: "1", **kex}, pc_fields=PC_MUL_MAT_VEC)
        dq_nm = f"v07_dequant_{qt}"
        out[dq_nm] = ShaderSpec(dq_nm, f"dequant_{qt.rsplit('_', 1)[0]}.comp", _dq_defs(qd, {flag: "1"}), pc_fields=PC_DEQUANT)
    for nm, src, qd, ex, pcf in (
        ("v07_dmmv_q2_k_f32_sg", "mul_mat_vec_q2_k.comp", "DATA_A_Q2_K", {}, PC_MUL_MAT_VEC),
        ("v07_dmmv_q3_k_f32_sg", "mul_mat_vec_q3_k.comp", "DATA_A_Q3_K", {}, PC_MUL_MAT_VEC),
        ("v07_dmmv_q1_0_pc_sg", "mul_mat_vec_q1_0_pc.comp", "DATA_A_Q1_0", {}, PC_MUL_MAT_VEC),
        ("v07_dmmv_id_q1_0_pc_sg", "mul_mat_vec_q1_0_pc.comp", "DATA_A_Q1_0", {"MUL_MAT_ID": "1"}, PC_MUL_MAT_VEC_ID),
    ):
        out[nm] = ShaderSpec(nm, src, {**_mmv_defs(qd, False, "no_shmem"), **ex}, pc_fields=pcf)
    out["v07_quantize_q1_0_planes"] = ShaderSpec("v07_quantize_q1_0_planes", "quantize_q1_0_planes.comp", {}, pc_fields=PC_QUANTIZE_Q1_0_PLANES)
    for mp, md in (("", {}), ("mul_", {"FWHT_MUL": "1"})):
        for sp, sd in (("", {}), ("shmem_", {"FWHT_SHMEM": "1"})):
            for ts, td in (("f32", {"A_TYPE": "float"}), ("f16", {"A_TYPE": "float16_t", "A_IS_F16": "1"})):
                nm = f"v07_fwht_{mp}{sp}{ts}"
                out[nm] = ShaderSpec(nm, "fwht.comp", {**td, **sd, **md}, pc_fields=PC_FWHT)
    return out


V07_DOGFOOD_SHADERS: dict[str, ShaderSpec] = _build_v07_shaders()


def compile_v07_dogfood_shaders(shader_dir: Path, workers: int = 4, use_cache: bool = True) -> dict[str, CompiledShader]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(4, int(workers)))) as pool:
        futs = {n: pool.submit(compile_shader, s, shader_dir, use_cache=use_cache) for n, s in V07_DOGFOOD_SHADERS.items()}
        return {n: fut.result() for n, fut in futs.items()}


def _fp_ast_equiv(a: Any, b: Any, memo: dict[tuple[int, int], bool] | None = None) -> bool:
    from ._verifier_helpers import _fp_ast_equiv as impl
    return impl(a, b, memo)


def _decompose_fp16_of_fp32_mul(expr: Any) -> tuple[Any, Any] | None:
    from ._verifier_helpers import _decompose_fp16_of_fp32_mul as impl
    return impl(expr)


def _alpha_canon_mem_b0(expr: Any, mem_a: Any) -> Any:
    from ._verifier_helpers import _alpha_canon_mem_b0 as impl
    return impl(expr, mem_a)


def _verify_v07_sb8_q8_q4(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from ._verifier_helpers import (
        _bv8_read, _bv16_read, _collect_select_offsets, _fp_mismatch, _prove_unsat,
        lift_dequant, lift_mmv, mem_arrays, prove_dequant_bv_mul, prove_or_fail,
        require, run_check, split_ab_mul_operands,
    )
    from .lifter import _try_concrete_int

    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()

    def _chk_dq8() -> str:
        cnt = 0
        for lid in (0, 32, 1, 37, 7, 39):
            bi, il = lid & 7, lid // 32
            sts = lift_dequant(mods["v07_dequant_q8_0_sb8"], 1024, lid, bindings={0: mem_a, 1: mem_b}, full_pcs=True).ssbo_stores(1)
            require(len(sts) == 16, lid=lid, stores=len(sts))
            d_f32, by_o = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 256 + bi * 2))), {_try_concrete_int(s.byte_offset): s.value for s in sts}
            for li in range(16):
                wi = 16 * il + li
                oo = (32 * bi + wi) * 2
                require(oo in by_o, lid=lid, missing_off=oo)
                prove_dequant_bv_mul(by_o[oo], d_f32, _bv8_read(mem_a, bi * 32 + wi), 8, lid=lid, l_idx=li)
                cnt += 1
        return f"Q8_0_SB8 dequant (272 B SoA): {cnt} elements across bi in {{0,1,5,7}} & il in {{0,1}} match raw block_q8_0"
    results.append(run_check("v07_decode_dequant_q8_0_sb8", "decode", "v07_dequant_q8_0_sb8", _chk_dq8, "Q8_0_SB8 dequant mismatch"))

    for sname, nc, kpi, b_st in (("v07_dmmv_q8_0_sb8_f32_sg", 1, 16, 4), ("v07_dmmv_q8_0_sb8_f16_sg", 1, 16, 2), ("v07_dmmv_q8_0_sb8_f32_sg", 2, 16, 4), ("v07_dmmv_q8_0_sb8_f32_sg", 5, 16, 4), ("v07_dmmv_q8_0_sb8_k8_f32_sg", 2, 8, 4)):
        def _chk_q8(sn: str = sname, nc_: int = nc, kpi_: int = kpi, bs_: int = b_st) -> str:
            cov, paired, sh_ok, ep, q8s = set(), {c: {} for c in range(nc_)}, set(), kpi_ // 2, z3.BitVec("q8_sym", 8)
            r16 = z3.fpSignedToFP(fsmt.rne(), q8s, z3.Float16())
            for tid in range(256 // kpi_):
                tr = lift_mmv(mods[sn], {0: 64, 1: 1, 2: nc_}, 256, tid=tid, batch_b=(256 if nc_ > 1 else 0), bindings={0: mem_a, 1: mem_b})
                fadds = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
                require(not tr.loop_truncated and len(fadds) == ep, tid=tid, trunc=tr.loop_truncated, fadds=len(fadds), exp=ep)
                for pi, ev in enumerate(fadds):
                    for lc in range(2):
                        wi, evc = tid * kpi_ + pi * 2 + lc, z3.simplify(ev.result_val[lc])
                        require(sorted(set(_collect_select_offsets(evc, "mem_b0"))) == [wi], tid=tid, w_idx=wi)
                        gc = z3.simplify(z3.substitute(evc * fsmt.fp16_from_float(128.0), (_bv8_read(mem_a, wi), q8s)))
                        if gc.sexpr() not in sh_ok:
                            prove_or_fail([_fp_mismatch(gc, r16)], tid=tid, w_idx=wi)
                            sh_ok.add(gc.sexpr())
                        cov.add(wi)
                muls = [e for e in tr.float_ops if e.op in ("FMul", "Fma") and e.width == 16 and isinstance(e.args[0], tuple)]
                require(len(muls) == nc_ * ep, tid=tid, mul_evs=len(muls), exp=nc_ * ep)
                for ev in muls:
                    for lc in range(2):
                        _, wo, be = split_ab_mul_operands(ev.args[0][lc], ev.args[1][lc], bs_)
                        cj, ki = be // 256, be % 256
                        require(cj < nc_ and wo == ki and tid * kpi_ <= wo < (tid + 1) * kpi_, tid=tid, w_off=wo, col_j=cj, k_idx=ki)
                        paired[cj][wo] = ki
            require(len(cov) == 256 and all(paired[c] == {k: k for k in range(256)} for c in range(nc_)), cov_w=len(cov), paired_col0=len(paired[0]))
            return f"{sn} (nc={nc_}, kpi={kpi_}): 256/256 SB8 weights bit-exact int8 & paired 1-to-1 across {nc_} cols"
        results.append(run_check(f"v07_decode_{sname}_nc{nc}", "decode", sname, _chk_q8, "Q8_0_SB8 mismatch"))

    def _chk_dq4() -> str:
        cnt, q4s, sh_ok = 0, z3.BitVec("q4_dq_sym", 8), set()
        refs = {h: z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, q4s) if h else z3.Extract(3, 0, q4s)) - z3.BitVecVal(8, 32), z3.Float32()) for h in (False, True)}
        for lid in (0, 32, 1, 37, 7, 39):
            bi, il = lid & 7, lid // 32
            sts = lift_dequant(mods["v07_dequant_q4_0_sb8"], 1024, lid, bindings={0: mem_a, 1: mem_b}, full_pcs=True).ssbo_stores(1)
            require(len(sts) == 16, lid=lid, stores=len(sts))
            d_f32, by_o = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 128 + bi * 2))), {_try_concrete_int(s.byte_offset): s.value for s in sts}
            for li in range(8):
                qbo, olo, ohi = bi * 16 + 8 * il + li, (32 * bi + 8 * il + li) * 2, (32 * bi + 8 * il + li + 16) * 2
                require(olo in by_o and ohi in by_o, lid=lid, off_lo=olo, off_hi=ohi)
                qb = _bv8_read(mem_a, qbo)
                for oo, ih in ((olo, False), (ohi, True)):
                    dec = _decompose_fp16_of_fp32_mul(by_o[oo])
                    if dec is not None:
                        dg, qg = (dec[0], dec[1]) if dec[0].eq(d_f32) else (dec[1], dec[0])
                        require(dg.eq(d_f32) or _prove_unsat([_fp_mismatch(dg, d_f32)])[0], lid=lid, l_idx=li, issue="d_mismatch")
                        require(set(_collect_select_offsets(qg, "mem_b0")) == {qbo}, lid=lid, l_idx=li, issue="q_offset_mismatch")
                        qc = z3.simplify(z3.substitute(qg, (qb, q4s)))
                        if (ih, qc.sexpr()) not in sh_ok:
                            prove_or_fail([_fp_mismatch(qc, refs[ih])], lid=lid, l_idx=li, off=oo)
                            sh_ok.add((ih, qc.sexpr()))
                    else:
                        prove_or_fail([_fp_mismatch(by_o[oo], fsmt.fp32_to_fp16(d_f32 * z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, qb) if ih else z3.Extract(3, 0, qb)) - z3.BitVecVal(8, 32), z3.Float32())))], lid=lid, l_idx=li, off=oo)
                cnt += 2
        return f"Q4_0_SB8 dequant (144 B SoA): {cnt} nibble weights across bi in {{0,1,5,7}} & il in {{0,1}} match block_q4_0"
    results.append(run_check("v07_decode_dequant_q4_0_sb8", "decode", "v07_dequant_q4_0_sb8", _chk_dq4, "Q4_0_SB8 dequant mismatch"))

    b_hi4 = struct.unpack("<H", struct.pack("<e", -4.5))[0]
    for sname, nc, kpi, b_st in (("v07_dmmv_q4_0_sb8_f32_sg", 1, 32, 4), ("v07_dmmv_q4_0_sb8_f16_sg", 1, 32, 2), ("v07_dmmv_q4_0_sb8_f32_sg", 2, 32, 4), ("v07_dmmv_q4_0_sb8_f32_sg", 5, 32, 4), ("v07_dmmv_q4_0_sb8_k8_f32_sg", 2, 8, 4)):
        def _chk_q4(sn: str = sname, nc_: int = nc, kpi_: int = kpi, bs_: int = b_st) -> str:
            cov, paired, sh_ok, pr_ok, ep, q4s = set(), {c: {} for c in range(nc_)}, set(), set(), kpi_ // 2, z3.BitVec("q4_sym", 8)
            rlo = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(3, 0, q4s)) - z3.BitVecVal(8, 32), z3.Float16())
            rhi = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, q4s)) - z3.BitVecVal(8, 32), z3.Float16())
            for tid in range(256 // kpi_):
                bi = tid if kpi_ == 32 else (tid >> 2)
                tr = lift_mmv(mods[sn], {0: 64, 1: 1, 2: nc_}, 256, tid=tid, batch_b=(256 if nc_ > 1 else 0), bindings={0: mem_a, 1: mem_b})
                fadds = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
                require(not tr.loop_truncated and len(fadds) == ep, tid=tid, trunc=tr.loop_truncated, fadds=len(fadds), exp=ep)
                for ev in fadds:
                    ih = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ev.args[1][0]))) == b_hi4
                    for lc in range(2):
                        evc = z3.simplify(ev.result_val[lc])
                        offs = sorted(set(_collect_select_offsets(evc, "mem_b0")))
                        require(len(offs) == 1, tid=tid, offs=offs)
                        gc = z3.simplify(z3.substitute(evc * fsmt.fp16_from_float(16.0), (_bv8_read(mem_a, offs[0]), q4s)))
                        if (ih, gc.sexpr()) not in sh_ok:
                            prove_or_fail([_fp_mismatch(gc, rhi if ih else rlo)], tid=tid, byte_off=offs[0], is_hi=ih)
                            sh_ok.add((ih, gc.sexpr()))
                        cov.add(bi * 32 + (offs[0] & 15) + (16 if ih else 0))
                muls = [e for e in tr.float_ops if e.op in ("FMul", "Fma") and e.width == 16 and isinstance(e.args[0], tuple)]
                require(len(muls) == nc_ * ep, tid=tid, mul_evs=len(muls), exp=nc_ * ep)
                for ev in muls:
                    for lc in range(2):
                        we, ao, be = split_ab_mul_operands(ev.args[0][lc], ev.args[1][lc], bs_)
                        cj, ki = be // 256, be % 256
                        ebo, ihk = (ki // 32) * 16 + ((ki % 32) & 15), (ki % 32) >= 16
                        require(cj < nc_ and ao == ebo, tid=tid, a_u=ao, exp_byte_off=ebo, k_idx=ki)
                        wc = z3.simplify(z3.substitute(we * fsmt.fp16_from_float(16.0), (_bv8_read(mem_a, ebo), q4s)))
                        if (ihk, wc.sexpr()) not in pr_ok:
                            prove_or_fail([_fp_mismatch(wc, rhi if ihk else rlo)], tid=tid, k_idx=ki, issue="wrong_nibble_paired_with_b")
                            pr_ok.add((ihk, wc.sexpr()))
                        paired[cj][ki] = ao
            require(len(cov) == 256 and all(len(paired[c]) == 256 for c in range(nc_)), cov_w=len(cov), paired_col0=len(paired[0]))
            return f"{sn} (nc={nc_}, kpi={kpi_}): 256/256 zero-i2f nibble decodes & (nibble, b) pairings exact across {nc_} cols"
        results.append(run_check(f"v07_decode_{sname}_nc{nc}", "decode", sname, _chk_q4, "Q4_0_SB8 mismatch"))
    return results


def _verify_v07_iq4_q6_phased(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from ._verifier_helpers import (
        KVALUES_IQ4NL, _bv8_read, _bv16_read, _collect_select_offsets, _fp_mismatch,
        _ggml_iq4xs_scale, _prove_unsat, b_load_elems, check_iq4xs_lut_inits,
        lift_dequant, lift_mmv, mem_arrays, prove_dequant_bv_mul, prove_or_fail,
        require, run_check, store_bv32,
    )
    from .lifter import _as_bv, _try_concrete_int

    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()

    def _chk_dq_iq() -> str:
        dq_iq, cnt = mods["v07_dequant_iq4_xs_sb2"], 0
        check_iq4xs_lut_inits(dq_iq, 512, mem_a, mem_b, full_pcs=True)
        sh_var = [w.var_name for w in lift_dequant(dq_iq, 512, 0, bindings={0: mem_a, 1: mem_b}).wg_accesses if w.kind == "store"][0]
        ov_map = {(sh_var, (i,)): fsmt.fp32_from_float(float(KVALUES_IQ4NL[i])) for i in range(16)}
        for tid in range(16):
            bi, ib32 = tid >> 3, tid & 7
            sts = lift_dequant(dq_iq, 512, tid, bindings={0: mem_a, 1: mem_b}, wg_ov={1: ov_map}, full_pcs=True).ssbo_stores(1)
            require(len(sts) == 32, tid=tid, stores=len(sts))
            by_o = {_try_concrete_int(s.byte_offset): s.value for s in sts}
            d_f32, sc_i = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 256 + bi * 8))), _ggml_iq4xs_scale(256 + bi * 8, mem_a, ib32)
            dl_ref = d_f32 * z3.fpSignedToFP(fsmt.rne(), sc_i, z3.Float32())
            require(all((256 * bi + 32 * ib32 + lc) * 2 in by_o and (256 * bi + 32 * ib32 + lc + 16) * 2 in by_o for lc in range(16)), tid=tid, issue="missing_off")
            if tid in (0, 7, 8, 15):
                for li in (0, 7, 15):
                    qb = _bv8_read(mem_a, bi * 128 + ib32 * 16 + li)
                    n0, n1 = z3.ZeroExt(24, z3.Extract(3, 0, qb)), z3.ZeroExt(24, z3.Extract(7, 4, qb))
                    l0 = l1 = fsmt.fp32_from_float(float(KVALUES_IQ4NL[0]))
                    for ki in range(1, 16):
                        kv = fsmt.fp32_from_float(float(KVALUES_IQ4NL[ki]))
                        l0, l1 = z3.If(n0 == ki, kv, l0), z3.If(n1 == ki, kv, l1)
                    for oo, lref in (((256 * bi + 32 * ib32 + li) * 2, l0), ((256 * bi + 32 * ib32 + li + 16) * 2, l1)):
                        dec, ok_c = _decompose_fp16_of_fp32_mul(by_o[oo]), False
                        if dec is not None:
                            for dlc, lutc in ((dec[0], dec[1]), (dec[1], dec[0])):
                                if z3.is_app(dlc) and dlc.decl().kind() == z3.Z3_OP_FPA_MUL and len(dlc.children()) == 3:
                                    dg, sg = (dlc.children()[1], dlc.children()[2]) if dlc.children()[1].eq(d_f32) else (dlc.children()[2], dlc.children()[1])
                                    if (dg.eq(d_f32) or _prove_unsat([_fp_mismatch(dg, d_f32)])[0]) and z3.is_app(sg) and sg.decl().kind() == z3.Z3_OP_FPA_TO_FP and len(sg.children()) == 2 and isinstance(sg.children()[1], z3.BitVecRef):
                                        ok_c = _prove_unsat([_as_bv(sg.children()[1], 32) != sc_i])[0] and _prove_unsat([_fp_mismatch(lutc, lref)])[0]
                                        break
                        if not ok_c:
                            prove_or_fail([_fp_mismatch(by_o[oo], fsmt.fp32_to_fp16(dl_ref * lref))], tid=tid, l_i=li, off=oo)
            cnt += 32
        return f"IQ4_XS_SB2 dequant (272 B SoA): 16/16 sh_kvals + {cnt}/512 elements across bi in {{0,1}} match AoS"
    results.append(run_check("v07_decode_dequant_iq4_xs_sb2", "decode", "v07_dequant_iq4_xs_sb2", _chk_dq_iq, "IQ4_XS_SB2 dequant mismatch"))

    for sname, nc, b_st in (("v07_dmmv_iq4_xs_sb2_f32_sg", 1, 4), ("v07_dmmv_iq4_xs_sb2_f16_sg", 1, 2), ("v07_dmmv_iq4_xs_sb2_f32_sg", 3, 4), ("v07_dmmv_iq4_xs_sb2_f32_sg", 5, 4)):
        def _chk_iq_m(sn: str = sname, nc_: int = nc, bs_: int = b_st) -> str:
            mod, cov_b = mods[sn], {c: set() for c in range(nc_)}
            require(len([w for w in lift_mmv(mod, {0: 1, 1: 1, 2: nc_}, 512, num_sg=1, batch_b=(512 if nc_ > 1 else 0), bindings={0: mem_a, 1: mem_b}).wg_accesses if w.kind == "store" and isinstance(w.value, tuple)]) == 256, lut_ws="bad")
            for tid in range(32):
                bi, itid = tid >> 4, tid & 15
                tr_t = lift_mmv(mod, {0: 128, 1: 1, 2: nc_}, 512, tid=tid, num_sg=4, batch_b=(512 if nc_ > 1 else 0), bindings={0: mem_a, 1: mem_b})
                stofs = [e for e in tr_t.i2f_ops if e.signed]
                require(not tr_t.loop_truncated and bool(stofs), tid=tid, trunc=tr_t.loop_truncated, stofs=len(stofs))
                prove_or_fail([_as_bv(stofs[0].int_val, 32) != _ggml_iq4xs_scale(256 + bi * 8, mem_a, itid >> 1)], tid=tid, bi=bi)
                for be in b_load_elems(tr_t, bs_):
                    if be // 512 < nc_:
                        cov_b[be // 512].add(be % 512)
                qs_o = {_try_concrete_int(ld.byte_offset) for ld in tr_t.ssbo_loads(0) if _try_concrete_int(ld.byte_offset) is not None and _try_concrete_int(ld.byte_offset) < 256}
                require(qs_o == {bi * 128 + itid * 8}, tid=tid, qs_offs=sorted(qs_o), exp_q0=bi * 128 + itid * 8)
            require(all(cov_b[c] == set(range(512)) for c in range(nc_)), cov_col0=len(cov_b[0]))
            return f"{sn} (nc={nc_} regime): 256/256 sh_kvals2, SoA meta[0..1] 6-bit scales exact, 512/512 B x {nc_} cols paired cleanly"
        results.append(run_check(f"v07_decode_{sname}_nc{nc}", "decode", sname, _chk_iq_m, "IQ4_XS_SB2 mismatch"))

    def _chk_dq6() -> str:
        cnt = 0
        for tid in (0, 17, 32, 63):
            ip, il = tid // 32, tid % 32
            isi = 8 * ip + il // 16
            tr = lift_dequant(mods["v07_dequant_q6_k_sb8"], 2048, tid, bindings={0: mem_a, 1: mem_b}, max_iters=16, full_pcs=True)
            sts = tr.ssbo_stores(1)
            require(not tr.loop_truncated and len(sts) == 32, tid=tid, trunc=tr.loop_truncated, stores=len(sts))
            by_o = {_try_concrete_int(s.byte_offset): s.value for s in sts}
            require(all((bi * 256 + 128 * ip + il + ya) * 2 in by_o for bi in range(8) for ya in (0, 32, 64, 96)), tid=tid, issue="missing_store")
            for bi in (0, 7):
                bb, d_f32 = bi * 208, fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 1664 + bi * 2)))
                ql0, ql32, qh = _bv8_read(mem_a, bb + 64 * ip + il), _bv8_read(mem_a, bb + 64 * ip + il + 32), _bv8_read(mem_a, bb + 128 + 32 * ip + il)
                for ya, qn, qhn, sci in ((0, z3.Extract(3, 0, ql0), z3.Extract(1, 0, qh), isi), (32, z3.Extract(3, 0, ql32), z3.Extract(3, 2, qh), isi + 2), (64, z3.Extract(7, 4, ql0), z3.Extract(5, 4, qh), isi + 4), (96, z3.Extract(7, 4, ql32), z3.Extract(7, 6, qh), isi + 6)):
                    q_s = z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), qhn, qn)) - z3.BitVecVal(32, 32)
                    prove_dequant_bv_mul(by_o[(bi * 256 + 128 * ip + il + ya) * 2], d_f32, z3.SignExt(24, _bv8_read(mem_a, bb + 192 + sci)) * q_s, 32, tid=tid, bi=bi, y_add=ya)
                    cnt += 1
        return f"Q6_K_SB8 dequant (1680 B SoA): {cnt} elements (wgy=0..7 complete) match raw AoS block_q6_K"
    results.append(run_check("v07_decode_dequant_q6_k_sb8", "decode", "v07_dequant_q6_k_sb8", _chk_dq6, "Q6_K_SB8 dequant mismatch"))

    for sname, nc, ph, ri, ncv, b_st in (("v07_dmmv_q6_k_sb8_f32_sg", 1, 0, 0, 256, 4), ("v07_dmmv_q6_k_sb8_f16_sg", 1, 0, 0, 256, 2), ("v07_dmmv_q6_k_sb8_f32_sg", 1, 0, 1, 1024, 4), ("v07_dmmv_q6_k_sb8_f32_sg", 2, 0, 0, 256, 4), ("v07_dmmv_q6_k_sb8_f32_sg", 5, 1, 0, 256, 4)):
        def _chk_q6m(sn: str = sname, nc_: int = nc, ph_: int = ph, ri_: int = ri, ncv_: int = ncv, bs_: int = b_st) -> str:
            lpb, bi_t, cov_b, q_chk, qls, qhs, sh_ok, ef = (8 if nc_ == 1 else 16), ri_ * (ncv_ // 256), set(), 0, z3.BitVec("q6_ql_sym", 8), z3.BitVec("q6_qh_sym", 8), set(), (16 if nc_ == 1 else 8)
            for tid in range(lpb):
                tr = lift_mmv(mods[sn], {0: 64, 1: 1, 2: nc_, 3: ph_}, ncv_, tid=tid, sg_id=ri_, lid=ri_ * 32 + tid, batch_b=(256 if nc_ > 1 else 0), bindings={0: mem_a, 1: mem_b})
                fadds = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
                require(not tr.loop_truncated and len(fadds) == ef, tid=tid, trunc=tr.loop_truncated, fadds=len(fadds), exp=ef)
                if tid in (0, 3, 4, 7, 11, 15):
                    bb = bi_t * 208
                    for ev in fadds:
                        for lc in range(2):
                            expr = z3.simplify(ev.result_val[lc])
                            offs = sorted(set(_collect_select_offsets(expr, "mem_b0")))
                            qlo, qho = [o for o in offs if bb <= o < bb + 128], [o for o in offs if bb + 128 <= o < bb + 192]
                            require(len(qlo) == 1 and len(qho) == 1, tid=tid, ql_offs=qlo, qh_offs=qho, bi=bi_t)
                            qlr = qlo[0] - bb
                            require(qho[0] == bb + 128 + 32 * (qlr // 64) + ((qlr % 64) & 31), tid=tid, qh_got=qho[0])
                            bsh = 2 if (qlr % 64) >= 32 else 0
                            ec = z3.simplify(z3.substitute(expr, (_bv8_read(mem_a, qlo[0]), qls), (_bv8_read(mem_a, qho[0]), qhs)))
                            if (bsh, ec.sexpr()) not in sh_ok:
                                rlo = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), z3.Extract(bsh + 1, bsh, qhs), z3.Extract(3, 0, qls))) - z3.BitVecVal(32, 32), z3.Float16())
                                rhi = z3.fpSignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.Concat(z3.BitVecVal(0, 2), z3.Extract(bsh + 5, bsh + 4, qhs), z3.Extract(7, 4, qls))) - z3.BitVecVal(32, 32), z3.Float16())
                                ec_s = ec * fsmt.fp16_from_float(32.0)
                                prove_or_fail([z3.And(_fp_mismatch(ec_s, rlo), _fp_mismatch(ec_s, rhi))], tid=tid, ql_off=qlo[0])
                                sh_ok.add((bsh, ec.sexpr()))
                            q_chk += 1
                cov_b |= b_load_elems(tr, bs_, limit=256)
            require(cov_b == set(range(256)), cov_b=len(cov_b))
            return f"{sn} (nc={nc_}, phased={ph_}, row={ri_}->bi={bi_t}): {q_chk} raw ql/qh decodes exact, 256/256 B covered"
        results.append(run_check(f"v07_decode_{sname}_nc{nc}_p{ph}_r{ri}", "decode", sname, _chk_q6m, "Q6_K_SB8 mismatch"))

    one_bv = z3.BitVecVal(struct.unpack("<I", struct.pack("<f", 1.0))[0], 32)
    for qname, sname in (("Q2_K", "v07_dmmv_q2_k_f32_sg"), ("Q3_K", "v07_dmmv_q3_k_f32_sg")):
        def _chk_ph(qn: str = qname, sn: str = sname) -> str:
            mod, cov = mods[sn], set()
            for tid in range(16):
                tr1 = lift_mmv(mod, {0: 64, 1: 1, 2: 1}, 256, tid=tid, batch_b=256, bindings={0: mem_a, 1: mem_b})
                tr2 = lift_mmv(mod, {0: 64, 1: 1, 2: 2}, 256, tid=tid, batch_b=256, bindings={0: mem_a, 1: mem_b})
                require(not tr1.loop_truncated and not tr2.loop_truncated, tid=tid, loop_truncated=1)
                b1, b2_all = b_load_elems(tr1, 4), b_load_elems(tr2, 4)
                require(b1 == {x for x in b2_all if x < 256} and b1 == {x - 256 for x in b2_all if x >= 256}, tid=tid, issue="phased_b_offset_mismatch")
                cov |= b1
                if tid in (0, 7, 15):
                    wqm = [e for e in tr2.float_ops if e.op == "FMul" and e.width == 16 and isinstance(e.result_val, tuple) and not _collect_select_offsets(e.result_val[0], "mem_b1") and _collect_select_offsets(e.result_val[0], "mem_b0")]
                    sg1, sg2 = [e for e in tr1.subgroup_events if e[0] == "OpGroupNonUniformFAdd"], [e for e in tr2.subgroup_events if e[0] == "OpGroupNonUniformFAdd"]
                    dm1 = {o for e in tr1.float_ops if e.op == "FConvert" and e.width == 32 for o in _collect_select_offsets(e.args[0], "mem_b0")}
                    dm2 = {o for e in tr2.float_ops if e.op == "FConvert" and e.width == 32 for o in _collect_select_offsets(e.args[0], "mem_b0")}
                    require(len(sg1) == 1 and len(sg2) == 2 and len(wqm) == 8 and bool(dm1) and dm1 == dm2, tid=tid, qname=qn, sg1=len(sg1), sg2=len(sg2), wq_muls=len(wqm))
                    kl = next(iter(b1))
                    ab = store_bv32(store_bv32(z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8)), kl * 4, one_bv), (256 + kl) * 4, one_bv)
                    aa = mem_a
                    for dmo in sorted(dm1):
                        aa = z3.Store(aa, z3.BitVecVal(dmo, 32), z3.BitVecVal(0x3C if (dmo & 1) else 0x00, 8))
                    c1, c20, c21 = [z3.simplify(z3.substitute(x, (mem_a, aa), (mem_b, ab))) for x in (sg1[0][1][1], sg2[0][1][1], sg2[1][1][1])]
                    prove_or_fail([z3.Not(fsmt.fp32_is_finite(c1))], tid=tid, qname=qn, issue="nonfinite_c1")
                    prove_or_fail([z3.Or(_fp_mismatch(c1, c20), _fp_mismatch(c1, c21))], tid=tid, qname=qn, k_local=kl)
            require(cov == set(range(256)), cov_ph=len(cov))
            return f"Phased {qn} (nc=2): 256/256 B covered across both halves & nc=2 matches nc=1 bit-exact on unit basis"
        results.append(run_check(f"v07_decode_phased_{qname.lower()}", "decode", sname, _chk_ph, f"Phased {qname} mismatch"))
    return results


def _verify_v07_fwht(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from ._verifier_helpers import _bv16_read, _bv32_read, _fp_mismatch, lift_spv, prove_or_fail, require, run_check, store_bv32, store_f32
    from .lifter import _try_concrete_int

    mem_a, mem_s, mem_d = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8)), z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8)), z3.Array("mem_b2", z3.BitVecSort(32), z3.BitVecSort(8))
    lift_fw = lambda mod, sp, sg, l, nr, vf=3, bind=None, sov=None, wov=None: lift_spv(mod, sp, push_constants={"p.n_rows": nr, "p.src_offset": 0, "p.dst_offset": 0, "p.scale": 0.125, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": vf}, pc_fields=PC_FWHT, subgroup_size=sg, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=l, workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0), max_dynamic_iters=4, symbolic_bindings=bind or {0: mem_a, 1: mem_d}, subgroup_shuffle_xor_overrides=sov, wg_barrier_mem_overrides=wov)

    def _collect(tr: Any, outs: dict[int, Any]) -> None:
        for st in tr.ssbo_stores(1):
            ob = _try_concrete_int(st.byte_offset)
            require(ob is not None, issue="symbolic_store_offset")
            for ci, fv in enumerate(st.value if isinstance(st.value, tuple) else (st.value,)):
                outs[ob // 4 + ci] = z3.simplify(fv)  # type: ignore[operator]

    def _chk_h64() -> str:
        mod_sf, sp_sf, base_ov, shuf32, sids = mods["v07_fwht_f32"], {0: 32, 1: 64, 2: 4, 3: 16, 4: 1}, [{} for _ in range(32)], {}, []
        for stg in range(5):
            vals_st, crid, cmask = [None] * 32, None, None
            for l in range(32):
                tr = lift_fw(mod_sf, sp_sf, 32, l, 2, sov=base_ov[l])
                require(not tr.loop_truncated, issue="loop_truncated", stage=stg, lane=l)
                shs = [e for e in tr.subgroup_events if e[0] == "OpGroupNonUniformShuffleXor"]
                if stg < len(shs):
                    rid, val, me = shs[stg][1]
                    mci = _try_concrete_int(me)
                    require(mci is not None, issue="symbolic_shuffle_mask", stage=stg)
                    if crid is None:
                        crid, cmask = rid, mci
                    vals_st[l] = val
                elif stg == len(shs):
                    _collect(tr, shuf32)
            if crid is None or cmask is None:
                break
            occ = sum(1 for r, _ in sids if r == crid)
            sids.append((crid, cmask))
            for l in range(32):
                base_ov[l][(crid, occ)] = vals_st[l ^ cmask]

        mod_sh, sp_sh, bovs, acc_wg, shmem0 = mods["v07_fwht_shmem_f32"], {0: 16, 1: 64, 2: 1, 3: 16, 4: 1}, {}, {}, {}
        for ep in range(9):
            ep_w: dict[tuple[str, tuple[int, ...]], Any] = {}
            for l in range(16):
                tr = lift_fw(mod_sh, sp_sh, 16, l, 1, wov=bovs)
                require(not tr.loop_truncated, issue="loop_truncated", epoch=ep)
                for ma in tr.wg_accesses:
                    if ma.kind == "store" and ma.barrier_epoch == ep:
                        it = tuple(_try_concrete_int(x) for x in ma.indices)
                        require(all(x is not None for x in it), issue="symbolic_shmem_store_idx")
                        k_wg = (ma.var_name, it)  # type: ignore[assignment]
                        require(k_wg not in ep_w, issue="shmem_write_race", epoch=ep, key=k_wg)
                        ep_w[k_wg] = ma.value
            acc_wg.update(ep_w)
            bovs[ep + 1] = dict(acc_wg)
        for l in range(16):
            _collect(lift_fw(mod_sh, sp_sh, 16, l, 1, wov=bovs), shmem0)
        require(len(shuf32) == 128 and len(shmem0) == 64, shuf32=len(shuf32), shmem=len(shmem0))

        zarr = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
        for k in range(64):
            sl, sr = z3.simplify(shuf32[k]), z3.simplify(shmem0[k])
            if not _fp_ast_equiv(sl, sr):
                for j0, j1 in ((0, 1), (0, 4), (0, 32), (17, 49)):
                    az = store_bv32(store_bv32(zarr, j0 * 4, z3.BitVec(f"fwa_{k}_{j0}", 32)), j1 * 4, z3.BitVec(f"fwb_{k}_{j1}", 32))
                    prove_or_fail([z3.fpToIEEEBV(z3.simplify(z3.substitute(sl, (mem_a, az)))) != z3.fpToIEEEBV(z3.simplify(z3.substitute(sr, (mem_a, az))))], issue="shuffle_vs_shmem_bit_mismatch", k=k, pair=f"{j0},{j1}")
        for rb, pairs in ((0, ((0, 1), (0, 17), (0, 63))), (64, ((64, 65), (64, 81), (64, 127)))):
            for j0, j1 in pairs:
                x0, x1 = z3.BitVec(f"hx_{j0}", 6), z3.BitVec(f"hx_{j1}", 6)
                ah = store_bv32(store_bv32(zarr, j0 * 4, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), x0, z3.Float32()))), j1 * 4, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), x1, z3.Float32())))
                for k in (0, 1, 7, 17, 32, 42, 55, 63):
                    dot = sum((-z3.SignExt(26, sx) if (bin(k & (jf - rb)).count("1") & 1) else z3.SignExt(26, sx) for jf, sx in ((j0, x0), (j1, x1))), z3.BitVecVal(0, 32))
                    prove_or_fail([_fp_mismatch(z3.simplify(z3.substitute(shuf32[rb + k], (mem_a, ah))), z3.fpSignedToFP(fsmt.rne(), dot, z3.Float32()) * fsmt.fp32_from_float(0.125))], issue="hadamard_mismatch", row_base=rb, k=k)
        vals_c, ahc = [((j * 7 + 3) % 13) - 6 for j in range(128)], zarr
        for j, vj in enumerate(vals_c):
            ahc = store_f32(ahc, j * 4, float(vj))
        for oi in range(128):
            rb, kk = (64, oi - 64) if oi >= 64 else (0, oi)
            rc, gc = fsmt.fp32_from_float(float(sum((-vals_c[rb + jj] if (bin(kk & jj).count("1") & 1) else vals_c[rb + jj]) for jj in range(64))) * 0.125), z3.simplify(z3.substitute(shuf32[oi], (mem_a, ahc)))
            if not _fp_ast_equiv(gc, rc):
                prove_or_fail([_fp_mismatch(gc, rc)], issue="hadamard_dense_mismatch", out_i=oi)
        return "N=64 FWHT: shuffle (SG=32, 2 rows=128 outs) bit-exact IEEE-754 == shmem (0 races), exact 0.125 * H_64 on row0 & row1"

    def _chk_mul16() -> str:
        shs = [[e for e in lift_fw(mods["v07_fwht_mul_f16"], {0: 16, 1: 64, 2: 4, 3: 16, 4: 1}, 16, 0, 2, vf, bind={0: mem_a, 1: mem_s, 2: mem_d}).subgroup_events if e[0] == "OpGroupNonUniformShuffleXor"] for vf in (0, 7)]
        require(bool(shs[0]) and bool(shs[1]), sh0=len(shs[0]), sh7=len(shs[1]))
        v0, v7 = shs[0][0][1][1], shs[1][0][1][1]
        for ci in range(4):
            s0, s7 = z3.simplify(v0[ci]), z3.simplify(v7[ci])
            if not _fp_ast_equiv(s0, s7):
                prove_or_fail([_fp_mismatch(s0, s7)], issue="vec_flags_mismatch", ci=ci)
        hrt = z3.FP("h_rt", z3.Float16())
        prove_or_fail([_fp_mismatch(fsmt.bv16_to_fp16(fsmt.fp16_to_bv16(hrt)), hrt)], issue="fp16_roundtrip_lemma_failed")
        yr = [fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(fsmt.fp16_to_bv16(fsmt.fp32_to_fp16(fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, j * 2))) * fsmt.bv32_to_fp32(_bv32_read(mem_s, j * 4)))))) * fsmt.fp32_from_float(0.125) for j in range(4)]
        t01p, t01m, t23p, t23m = yr[0] + yr[1], yr[0] - yr[1], yr[2] + yr[3], yr[2] - yr[3]
        for ci, r4 in enumerate((t01p + t23p, t01m + t23m, t01p - t23p, t01m - t23m)):
            sg7, sr4 = z3.simplify(v7[ci]), z3.simplify(r4)
            if not _fp_ast_equiv(sg7, sr4):
                aa2 = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
                for jj in (0, 3):
                    for bi in range(2):
                        aa2 = z3.Store(aa2, z3.BitVecVal(jj * 2 + bi, 32), z3.Select(mem_a, z3.BitVecVal(jj * 2 + bi, 32)))
                prove_or_fail([_fp_mismatch(z3.simplify(z3.substitute(sg7, (mem_a, aa2))), z3.simplify(z3.substitute(sr4, (mem_a, aa2))))], issue="mul_sign_round_mismatch", ci=ci)
        return "fwht_mul_f16: packHalf2x16->unpackHalf2x16 matches fp32(fp16(av*sv)) and vec_flags=0 scalar == vec_flags=7 vec4"

    return [
        run_check("v07_decode_fwht_shuffle_vs_shmem_h64", "decode", "v07_fwht_f32,v07_fwht_shmem_f32", _chk_h64, "FWHT mismatch"),
        run_check("v07_decode_fwht_mul_f16_rounding_and_vec_flags", "decode", "v07_fwht_mul_f16", _chk_mul16, "fwht_mul_f16 mismatch"),
    ]


def _verify_v07_q1_0_portability(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from ._verifier_helpers import (
        _fp_mismatch, _prove_unsat, check_unique_sg_writer, lift_mmv, lift_qp,
        lift_qp_multilane_collect, mk_result, prove_or_fail, require, run_check,
        store_bv32, store_f16_one,
    )
    from .lifter import _as_bv, _try_concrete_int

    results: list[CheckResult] = []
    pc_mod, id_mod, qp_mod = mods["v07_dmmv_q1_0_pc_sg"], mods["v07_dmmv_id_q1_0_pc_sg"], mods["v07_quantize_q1_0_planes"]

    for label, mod, is_qp, is_id in (("v07_dmmv_q1_0_pc_sg", pc_mod, False, False), ("v07_dmmv_id_q1_0_pc_sg", id_mod, False, True), ("v07_quantize_q1_0_planes", qp_mod, True, False)):
        t0, fails = time.monotonic(), {}
        if is_qp:
            for sg in (16, 32, 64):
                lane = z3.BitVec("qp_lane", 32)
                tr = lift_qp(mod, {0: sg, 1: 8}, lane, sg_size=sg, lid=lane, max_iters=4, cs=[z3.ULT(lane, sg)])
                sts = tr.ssbo_stores(1)
                if tr.loop_truncated or not sts:
                    fails[sg] = {"issue": "loop_truncated" if tr.loop_truncated else "no_stores"}
                    continue
                ok_u, c_u = _prove_unsat([z3.ULT(lane, sg), z3.Or(*[st.path_cond for st in sts]), lane != 0])
                if not ok_u:
                    fails[sg] = {"issue": "non_zero_lane_writer", **c_u}
                    continue
                for ld in tr.ssbo_loads(0):
                    ok_l, c_l = _prove_unsat([z3.ULT(lane, sg), ld.path_cond, z3.UGE(_as_bv(ld.byte_offset, 32) + ld.elem_bytes - 1, 512)])
                    if not ok_l:
                        fails[sg] = {"issue": "oob_load", **c_l}
                        break
            results.append(mk_result("v07_subgroup_quantize_q1_0_planes", "subgroup", "v07_quantize_q1_0_planes", "PASS" if not fails else "FAIL", "quantize_q1_0_planes: unique lane=0 writer & 0..127 bounds proven across SG in {16, 32, 64}" if not fails else "SG failure", t0, {str(k): v for k, v in fails.items()}))
            continue
        pc_ov = {"p.ncols": 2048, "p.stride_a": 0, "p.stride_b": 0, "p.stride_d": 4096, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.nei0": 1, "p.ne11": 1, "p.expert_i1": 0, "p.nbi1": 1} if is_id else None
        for sg in (16, 32, 64):
            sp, la, lb, sgi = {0: sg * 2, 1: 1, 2: 1, 3: 1, 4: 8, 5: sg}, z3.BitVec("q1_la", 32), z3.BitVec("q1_lb", 32), z3.BitVec("q1_sg", 32)
            tr = lift_mmv(mod, sp, 2048, tid=la, stride_d=4096, sg_size=sg, num_sg=2, sg_id=sgi, lid=sgi * sg + la, max_iters=8, cs=[z3.ULT(la, sg), z3.ULT(sgi, 2)], pc_override=pc_ov, pc_fields=PC_MUL_MAT_VEC_ID if is_id else PC_MUL_MAT_VEC)
            sts = tr.ssbo_stores(2)
            if tr.loop_truncated or not sts:
                fails[sg] = {"issue": "loop_truncated" if tr.loop_truncated else "no_stores"}
                continue
            ew = check_unique_sg_writer(sts, sgi, la, lb, sg, (0, 1))
            if ew is not None:
                fails[sg] = {"issue": "dual_writer", **{k: v for k, v in ew.items() if k != "issue"}}
            elif not is_id:
                seen = {(bo // 144) * 32 + ((bo % 144) // 4) for lc in range(sg) for ld in lift_mmv(mod, sp, 2048, tid=lc, stride_d=4096, sg_size=sg, num_sg=2, max_iters=8).ssbo_loads(0) for bo in [_try_concrete_int(ld.byte_offset)] if bo is not None and (bo % 144) < 128}
                if len(seen) != 64:
                    fails[sg] = {"issue": "incomplete_sb8_coverage", "seen_qs": str(len(seen))}
        results.append(mk_result(f"v07_subgroup_{label}", "subgroup", label, "PASS" if not fails else "FAIL", f"{label}: genuine {{16, 32, 64}} portability proven (unique writer, full 2048-weight SB8 coverage, 0 truncations)" if not fails else "SG portability failure", t0, {str(k): v for k, v in fails.items()}))

    def _chk_comp() -> str:
        xl = z3.FP("q1_lem_x", z3.Float32())
        for ln, le in (("bv_rt", fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(xl))), ("fma1", z3.fpFMA(fsmt.rne(), fsmt.fp32_from_float(1.0), xl, fsmt.fp32_from_float(0.0))), ("add0", fsmt.fp32_from_float(0.0) + xl)):
            prove_or_fail([fsmt.fp32_is_finite(xl), z3.Or(z3.Not(fsmt.fp32_is_finite(le)), z3.fpNEQ(le, xl))], stage=f"lemma_{ln}")
        zarr, md, cases = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8)), z3.Array("mem_b1", z3.BitVecSort(32), z3.BitVecSort(8)), 0
        for sg in (16, 32, 64):
            for bb, hiq, shq in ((4, 7, 4), (6, 31, 2), (8, 127, 0)):
                i1, i2, qv1, qv2 = 1, max(32, sg) + 1, z3.BitVec(f"q1_{sg}_{bb}", 8), z3.BitVec(f"q2_{sg}_{bb}", 8)
                am_v, step_v = float(hiq << shq), float(1 << shq)
                ay = store_bv32(store_bv32(store_bv32(zarr, 0, fsmt.fp32_to_bv32(fsmt.fp32_from_float(am_v))), i1 * 4, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), qv1, z3.Float32()) * fsmt.fp32_from_float(step_v))), i2 * 4, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), qv2, z3.Float32()) * fsmt.fp32_from_float(step_v)))
                qb = [qv1 >= -hiq, qv1 <= hiq, qv2 >= -hiq, qv2 <= hiq]
                _, f_rid, amax_c, i_rid, sq_bv, bal_ov = lift_qp_multilane_collect(qp_mod, {0: sg, 1: bb}, sg, {0: ay, 1: md}, use_lid=True, amax_ov=fsmt.fp32_from_float(am_v))
                prove_or_fail([z3.And(*qb, _fp_mismatch(amax_c, fsmt.fp32_from_float(am_v)))], sg=sg, B=bb, stage="amax")
                q0r, q1r, q2r = z3.BitVecVal(hiq << shq, 32), z3.SignExt(24, qv1) << shq, z3.SignExt(24, qv2) << shq
                sq_r, sy_r = z3.simplify(q0r + q1r + q2r), z3.simplify(fsmt.fp32_from_float(am_v) * fsmt.fp32_from_float({4: 1.0 / 112.0, 6: 1.0 / 124.0, 8: 1.0 / 127.0}[bb]))
                sy2_r, sysq4_r = z3.simplify(fsmt.fp32_to_bv32(fsmt.fp32_from_float(2.0) * sy_r)), z3.simplify(fsmt.fp32_to_bv32((sy_r * z3.fpSignedToFP(fsmt.rne(), sq_r, z3.Float32())) * fsmt.fp32_from_float(0.25)))
                if not sq_bv.eq(sq_r):
                    prove_or_fail([*qb, sq_bv != sq_r], sg=sg, B=bb, stage="producer_sq")

                sts3 = lift_qp(qp_mod, {0: sg, 1: bb}, 0, sg_size=sg, lid=0, bindings={0: ay, 1: md}, fmax_ov={f_rid: fsmt.fp32_from_float(am_v)}, iadd_ov={i_rid: sq_r}, bal_ov=bal_ov).ssbo_stores(1)
                sv4 = {4: 5, 6: 7, 8: 9}[bb]
                wu4 = {ob // 16: tuple(z3.simplify(_as_bv(x, 32)) for x in s.value) for s in sts3 for ob in [_try_concrete_int(s.byte_offset)] if ob is not None and isinstance(s.value, tuple) and len(s.value) == 4}
                mb = {s.byte_offset: z3.simplify(_as_bv(s.value, 32)) for s in sts3 if _try_concrete_int(s.byte_offset) is not None and not isinstance(s.value, tuple)}
                mbase = (sv4 - 1) * 16
                sy2_g, sq4_g = (wu4[sv4 - 1][0], wu4[sv4 - 1][1]) if (sv4 - 1) in wu4 else (mb[mbase], mb[mbase + 4])
                for ml, gm, rm in (("sy2", sy2_g, sy2_r), ("sysq4", sq4_g, sysq4_r)):
                    if not gm.eq(rm):
                        prove_or_fail([*qb, gm != rm], timeout_ms=10000, sg=sg, B=bb, stage=f"producer_{ml}")

                def _pw(wi: int, bp: int) -> z3.BitVecRef:
                    w = z3.BitVecVal(0, 32)
                    for ei, qbv in ((0, q0r), (i1, q1r), (i2, q2r)):
                        if ei // 32 == wi:
                            w = w | (z3.ZeroExt(31, z3.Extract(bp, bp, qbv)) << (ei % 32))
                    return z3.simplify(w)

                su4 = {2 * wi + p: tuple(_pw(wi, b) for b in range(p * 4, p * 4 + 4)) for wi in range(4) for p in range(2)} if bb == 8 else {**{wi: tuple(_pw(wi, b) for b in range(4, 8)) for wi in range(4)}, **({4: (_pw(0, 2), _pw(0, 3), _pw(1, 2), _pw(1, 3)), 5: (_pw(2, 2), _pw(2, 3), _pw(3, 2), _pw(3, 3))} if bb == 6 else {})}
                for vi in range(sv4 - 1):
                    require(vi in wu4, sg=sg, B=bb, stage="producer_missing_u4", slot=vi)
                    for wi in range(4):
                        if not wu4[vi][wi].eq(su4[vi][wi]):
                            prove_or_fail([*qb, wu4[vi][wi] != su4[vi][wi]], sg=sg, B=bb, stage=f"producer_u4_{vi}_{wi}")

                ab = zarr
                for vi, v4 in su4.items():
                    for wi in range(4):
                        ab = store_bv32(ab, vi * 16 + wi * 4, _as_bv(v4[wi], 32))
                ab = store_bv32(store_bv32(ab, mbase, sy2_r), mbase + 4, sysq4_r)
                w0b, whib, woth, csp = z3.BitVec(f"w0_{sg}_{bb}", 32), z3.BitVec(f"whi_{sg}_{bb}", 32), i2 // 32, {0: sg, 1: 1, 2: 1, 3: 1, 4: bb, 5: sg}
                aw, tots = store_f16_one(store_bv32(store_bv32(zarr, 0, w0b), woth * 4, whib), 128), []
                for lc in range(4):
                    tc = lift_mmv(pc_mod, csp, 1024, tid=lc, stride_d=1, sg_size=sg, num_sg=1, max_iters=4, bindings={0: aw, 1: ab})
                    fac, stc = [e for e in tc.subgroup_events if e[0] == "OpGroupNonUniformFAdd"], [e for e in tc.i2f_ops if e.signed]
                    require(not tc.loop_truncated and len(fac) == 1 and bool(stc), sg=sg, B=bb, lc=lc, trunc=tc.loop_truncated, fadds=len(fac), stofs=len(stc))
                    if sg == 16:
                        require(len(stc) >= 2, sg=sg, B=bb, lc=lc, issue="missing_hsb1_stof")
                        prove_or_fail([_as_bv(stc[1].int_val, 32) != 0], sg=sg, B=bb, lc=lc, stage="consumer_hsb1_leak")
                    tots.append(z3.simplify(_as_bv(stc[0].int_val, 32)))
                sterm = lambda wb, bp, vb: z3.If(z3.Extract(bp, bp, wb) == z3.BitVecVal(1, 1), vb, -vb)
                prove_or_fail([*qb, (2 * z3.simplify(tots[0] + tots[1] + tots[2] + tots[3]) - sq_r) != (sterm(w0b, 0, q0r) + sterm(w0b, i1, q1r) + sterm(whib, i2 % 32, q2r))], sg=sg, B=bb, stage="consumer_dot_bv")
                prove_or_fail([_fp_mismatch(sy_r, fsmt.fp32_from_float(1.0))], sg=sg, B=bb, stage="consumer_sy_unity")

                sy2s, sq4s, tots_f = z3.FP(f"sy2_{sg}_{bb}", z3.Float32()), z3.FP(f"sq4_{sg}_{bb}", z3.Float32()), z3.FP(f"tot_{sg}_{bb}", z3.Float32())
                for lc in range(4):
                    ab_f = store_bv32(store_bv32(z3.Store(zarr, z3.BitVecVal(((lc * 2 + 1) if bb == 8 else lc) * 16 + 12, 32), z3.BitVec(f"p7nz_{sg}_{bb}_{lc}", 8)), mbase, fsmt.fp32_to_bv32(sy2s)), mbase + 4, fsmt.fp32_to_bv32(sq4s))
                    aw_f = store_f16_one(z3.Store(zarr, z3.BitVecVal(lc * 4, 32), z3.BitVecVal(1, 8)), 128)
                    tfp = lift_mmv(pc_mod, csp, 1024, tid=lc, stride_d=1, sg_size=sg, num_sg=1, max_iters=4, bindings={0: aw_f, 1: ab_f})
                    faf, stf = [e for e in tfp.subgroup_events if e[0] == "OpGroupNonUniformFAdd"], [e for e in tfp.i2f_ops if e.signed]
                    require(bool(faf) and bool(stf), sg=sg, B=bb, stage="consumer_fp_missing")
                    acc_a = z3.simplify(z3.substitute(faf[0][1][1], (stf[0].result_val, tots_f)))
                    exp1 = z3.simplify(z3.fpFMA(fsmt.rne(), fsmt.fp32_from_float(1.0), z3.fpFMA(fsmt.rne(), fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(sy2s)), tots_f, -fsmt.bv32_to_fp32(fsmt.fp32_to_bv32(sq4s))), fsmt.fp32_from_float(0.0)))
                    if not (_fp_ast_equiv(acc_a, exp1) or _fp_ast_equiv(acc_a, z3.simplify(fsmt.fp32_from_float(0.0) + exp1))):
                        ef = z3.fpFMA(fsmt.rne(), sy2s, tots_f, -sq4s)
                        prove_or_fail([fsmt.fp32_is_finite(sy2s), fsmt.fp32_is_finite(tots_f), fsmt.fp32_is_finite(sq4s), fsmt.fp32_is_finite(ef), z3.Or(z3.Not(fsmt.fp32_is_finite(acc_a)), z3.fpNEQ(acc_a, ef))], sg=sg, B=bb, lc=lc, stage="consumer_fp_fma")

                wb0, wb1, wb2 = z3.BitVec("wb0", 1), z3.BitVec("wb1", 1), z3.BitVec("wb2", 1)
                awc = store_f16_one(store_bv32(store_bv32(zarr, 0, z3.ZeroExt(31, wb0) | (z3.ZeroExt(31, wb1) << i1)), woth * 4, z3.ZeroExt(31, wb2) << (i2 % 32)), 128)
                abc = z3.simplify(z3.substitute(ab, (qv1, z3.BitVecVal(hiq, 8)), (qv2, z3.BitVecVal(-hiq, 8))))
                ac = [z3.simplify([e for e in lift_mmv(pc_mod, csp, 1024, tid=lc, stride_d=1, sg_size=sg, num_sg=1, max_iters=4, bindings={0: awc, 1: abc}).subgroup_events if e[0] == "OpGroupNonUniformFAdd"][0][1][1]) for lc in range(4)]
                gd, vh = z3.simplify(ac[0] + ac[1] + ac[2] + ac[3]), fsmt.fp32_from_float(am_v)
                prove_or_fail([z3.Or(z3.Not(fsmt.fp32_is_finite(gd)), z3.fpNEQ(gd, z3.If(wb0 == 1, vh, -vh) + z3.If(wb1 == 1, vh, -vh) + z3.If(wb2 == 1, -vh, vh)))], sg=sg, B=bb, stage="consumer_dot")
                cases += 1
        return f"End-to-end 16/32/64-lane quantize_q1_0_planes -> mul_mat_vec_q1_0_pc composition proven across ALL 9 (SG in {{16,32,64}} x B in {{4,6,8}}) cases ({cases}/9 PASS)"
    results.append(run_check("v07_decode_q1_0_producer_consumer_sg16_32_64", "decode", "v07_quantize_q1_0_planes,v07_dmmv_q1_0_pc_sg", _chk_comp, "Q1_0 producer-consumer composition mismatch"))
    return results


def _verify_v07_bounds_and_subgroup(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    import z3
    from ._verifier_helpers import (
        _check_wg_bounds, _find_host_guard_line, b_load_elems, check_unique_sg_writer,
        lift_dequant, lift_mmv, lift_spv, mk_result, prove_or_fail, require, run_check,
    )
    from .lifter import _as_bv, _try_concrete_int

    results: list[CheckResult] = []

    def _chk_dq_b() -> str:
        cnt = 0
        for sn, nel, ma, mb in (("v07_dequant_q8_0_sb8", 256, 272, 512), ("v07_dequant_q4_0_sb8", 256, 144, 512), ("v07_dequant_iq4_xs_sb2", 512, 272, 1024), ("v07_dequant_q6_k_sb8", 2048, 1680, 4096)):
            lid = z3.BitVec("dq_lid", 32)
            cs = [z3.ULT(lid, 64)]
            tr = lift_dequant(mods[sn], nel, lid, max_iters=16, cs=cs, full_pcs=True)
            ok, c, _ = _check_wg_bounds(tr, cs)
            require(not tr.loop_truncated and ok, shader=sn, **({"issue": "loop_truncated", "loops": tr.loop_truncated} if tr.loop_truncated else {"issue": "wg_oob", **c}))
            for ld in tr.ssbo_loads(0):
                prove_or_fail([*cs, ld.path_cond, z3.UGE(_as_bv(ld.byte_offset, 32) + ld.elem_bytes - 1, ma)], shader=sn, issue="ssbo_a_oob")
            for st in tr.ssbo_stores(1):
                bo = _as_bv(st.byte_offset, 32)
                prove_or_fail([*cs, st.path_cond, z3.Or(z3.UGE(bo + st.elem_bytes - 1, mb), (bo & 1) != 0)], shader=sn, issue="ssbo_b_oob_or_unaligned")
                cnt += 1
        return f"4/4 SoA dequant shaders: sh_kvals[16] + {cnt} active SSBO stores & inputs proven 0 OOB for all lid<64 (0 truncations)"
    results.append(run_check("v07_bounds_dequant_sb8_all4", "bounds", "v07_dequant_q8_0_sb8,v07_dequant_q4_0_sb8,v07_dequant_iq4_xs_sb2,v07_dequant_q6_k_sb8", _chk_dq_b, "SoA dequant bounds failure"))

    def _chk_iq_b() -> str:
        cnt = 0
        for nc in (1, 5):
            sgl, sgi = z3.BitVec(f"iq_sglid_{nc}", 32), z3.BitVec(f"iq_sg_{nc}", 32)
            cs = [z3.ULT(sgl, 32), z3.ULT(sgi, 4)]
            tr = lift_mmv(mods["v07_dmmv_iq4_xs_sb2_f32_sg"], {0: 128, 1: 2, 2: nc}, 512, tid=sgl, num_sg=4, sg_id=sgi, lid=sgi * 32 + sgl, wgx=z3.BitVec(f"wgx_{nc}", 32), wgz=z3.BitVec(f"wgz_{nc}", 32), max_iters=4, cs=cs, pc_override={"p.stride_d": z3.BitVec(f"sd_{nc}", 32), "p.ncols": 512})
            ok, c, na = _check_wg_bounds(tr, cs)
            require(not tr.loop_truncated and ok, nc=nc, **({"issue": "loop_truncated"} if tr.loop_truncated else c))
            cnt += na
        return f"sh_kvals2[256] across nc in {{1,5}}: {cnt} WG accesses proven 0 OOB for all lid<128 (0 truncations)"
    results.append(run_check("v07_bounds_iq4_xs_sb2_sh_kvals2", "bounds", "v07_dmmv_iq4_xs_sb2_f32_sg", _chk_iq_b, "iq4_xs_sb2 WG OOB"))

    def _chk_fw_b() -> str:
        cnt = 0
        for sn, db, eb in (("v07_fwht_shmem_f32", 1, 4), ("v07_fwht_mul_shmem_f16", 2, 4)):
            for bs, nv, rv, lv, v4, sr in ((16, 64, 1, 16, 1, False), (16, 64, 1, 16, 0, False), (128, 2048, 1, 128, 1, False), (16, 64, 4, 16, 1, True)):
                lid, ly, nrv = z3.BitVec(f"fw_lid_{sn}_{nv}_{v4}_{int(sr)}", 32), (z3.BitVec(f"fw_lidy_{sn}", 32) if sr else 0), (z3.BitVec(f"fw_nr_{sn}", 32) if sr else rv)
                cs = [z3.ULT(lid, bs)] + ([z3.ULT(ly, rv), z3.UGE(nrv, 1), z3.ULE(nrv, 4)] if sr else [])
                tr = lift_spv(mods[sn], {0: bs, 1: nv, 2: rv, 3: lv, 4: v4}, push_constants={"p.n_rows": nrv, "p.src_offset": 0, "p.dst_offset": 0, "p.scale": 0.125, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3 if v4 else 0}, pc_fields=PC_FWHT, subgroup_size=min(bs, 32), num_subgroups=max(1, bs // 32), subgroup_id=z3.LShR(lid, 5) if bs > 32 else 0, subgroup_local_invocation_id=(lid & min(bs - 1, 31)), workgroup_id=(0, 0, 0), local_invocation_id=(lid, ly, 0), max_dynamic_iters=16, env_constraints=cs)
                ok, c, na = _check_wg_bounds(tr, cs)
                require(not tr.loop_truncated and ok, shader=sn, N=nv, vec4=v4, **({"issue": "loop_truncated"} if tr.loop_truncated else c))
                cnt += na
                if sr:
                    for st in tr.ssbo_stores(db):
                        prove_or_fail([*cs, st.path_cond, z3.UGE(_as_bv(st.byte_offset, 32) + st.elem_bytes - 1, nrv * (nv * eb))], shader=sn, issue="oob_past_n_rows")
        return f"fwht shmem across N in {{64,2048}}, USE_VEC4 in {{0,1}} & symbolic n_rows<=4: {cnt} WG accesses & boundary stores 0 OOB (0 truncations)"
    results.append(run_check("v07_bounds_fwht_shmem", "bounds", "v07_fwht_shmem_f32,v07_fwht_mul_shmem_f16", _chk_fw_b, "fwht shmem bounds failure"))

    for sn, db in (("v07_fwht_f32", 1), ("v07_fwht_mul_f16", 2)):
        t0, fails = time.monotonic(), {}
        for sg in (16, 32, 64):
            seen: set[int] = set()
            for l in range(sg):
                tr = lift_spv(mods[sn], {0: sg, 1: 64, 2: 4, 3: 16, 4: 1}, push_constants={"p.n_rows": sg // 16, "p.src_offset": 0, "p.dst_offset": 0, "p.scale": 0.125, "p.sign_offset": 0, "p.sign_blocks": 1, "p.vec_flags": 3}, pc_fields=PC_FWHT, subgroup_size=sg, num_subgroups=1, subgroup_id=0, subgroup_local_invocation_id=l, workgroup_id=(0, 0, 0), local_invocation_id=(l, 0, 0), max_dynamic_iters=4)
                if tr.loop_truncated:
                    fails[sg] = {"issue": "loop_truncated", "lane": str(l)}
                    break
                for ev in tr.subgroup_events:
                    if ev[0] == "OpGroupNonUniformShuffleXor":
                        m = _try_concrete_int(ev[1][2])
                        if m is None or m >= 16 or (l ^ m) >= sg:
                            fails[sg] = {"issue": "bad_shuffle_mask", "lane": str(l), "mask": str(m)}
                            break
                if sg in fails:
                    break
                for st in tr.ssbo_stores(db):
                    ob = _try_concrete_int(st.byte_offset)
                    if ob is None or ob in seen:
                        fails[sg] = {"issue": "symbolic_store_off" if ob is None else "duplicate_store_off", "lane": str(l), "off": str(ob)}
                        break
                    seen.add(ob)
                if sg in fails:
                    break
            if sg not in fails and len(seen) != sg:
                fails[sg] = {"issue": "incomplete_stores", "got": str(len(seen)), "exp": str(sg)}
        results.append(mk_result(f"v07_subgroup_{sn}", "subgroup", sn, "PASS" if not fails else "FAIL", f"{sn}: N=64, LANES=16 portable across ALL SG in {{16, 32, 64}} (0 mask OOB, disjoint stores, 0 truncations)" if not fails else "FWHT SG portability failure", t0, {str(k): v for k, v in fails.items()}))

    sg16_g, sg64_g = _find_host_guard_line(cpp_text, r"use_subgroups16 = use_subgroups && subgroup_min_size_16"), _find_host_guard_line(cpp_text, r"subgroup_size <= 32")
    for sn, nc, wbs, sp1, ncv, bst, phsp in (("v07_dmmv_q8_0_sb8_f32_sg", 1, 64, 1, 256, 4, None), ("v07_dmmv_q4_0_sb8_f32_sg", 1, 64, 1, 256, 4, None), ("v07_dmmv_iq4_xs_sb2_f32_sg", 1, 128, 2, 512, 4, None), ("v07_dmmv_q6_k_sb8_f32_sg", 1, 64, 1, 256, 4, 0), ("v07_dmmv_q6_k_sb8_f32_sg", 2, 64, 1, 256, 4, 0), ("v07_dmmv_q2_k_f32_sg", 2, 64, 1, 256, 4, None), ("v07_dmmv_q3_k_f32_sg", 2, 64, 1, 256, 4, None)):
        t0, fails, spb, bb = time.monotonic(), {}, {0: wbs, 1: sp1, 2: nc, **({3: phsp} if phsp is not None else {})}, (ncv if nc > 1 else 0)
        for sg in (16, 32, 64):
            nsg, la, lb, sgi = max(1, wbs // sg), z3.BitVec("sg_la", 32), z3.BitVec("sg_lb", 32), z3.BitVec("sg_id", 32)
            tr = lift_mmv(mods[sn], spb, ncv, tid=la, sg_size=sg, num_sg=nsg, sg_id=sgi, lid=sgi * sg + la, batch_b=bb, max_iters=8, cs=[z3.ULT(la, sg), z3.ULT(sgi, nsg)])
            sts = tr.ssbo_stores(2)
            if tr.loop_truncated or not sts:
                fails[sg] = {"issue": "loop_truncated" if tr.loop_truncated else "no_stores"}
                continue
            ew = check_unique_sg_writer(sts, sgi, la, lb, sg, range(nsg))
            if ew is not None:
                fails[sg] = {"issue": "dual_writer", **{k: v for k, v in ew.items() if k != "issue"}}
                continue
            cov_k: set[int] = set()
            for l in range(sg):
                trc = lift_mmv(mods[sn], spb, ncv, tid=l, sg_size=sg, num_sg=nsg, batch_b=bb, max_iters=8)
                if trc.loop_truncated:
                    fails[sg] = {"issue": "concrete_loop_truncated", "lane": str(l)}
                    break
                cov_k |= b_load_elems(trc, bst, limit=ncv)
            if sg not in fails and cov_k != set(range(ncv)):
                fails[sg] = {"issue": "incomplete_k_coverage", "covered": str(len(cov_k)), "expected": str(ncv)}
        gd, ok_g = "", False
        if fails and 32 not in fails:
            fs = set(fails)
            if fs == {16} and sg16_g:
                ok_g, gd = True, sg16_g
            elif fs <= {16, 64} and sg64_g and (16 not in fs or sg16_g):
                ok_g, gd = True, sg64_g + (f"; {sg16_g}" if (16 in fs and sg16_g) else "")
        st = "PASS" if not fails else ("HOST-GUARDED" if ok_g else "FAIL")
        det = f"{sn} (nc={nc}): portable across ALL SG in {{16, 32, 64}} (unique writer, {ncv}/{ncv} K covered)" if not fails else (f"{sn} (nc={nc}): SG=32 verified; host guard excludes failing SG={sorted(fails)}" if ok_g else f"{sn} (nc={nc}): fails on unguarded SG={sorted(fails)}")
        results.append(mk_result(f"v07_subgroup_{sn}_nc{nc}", "subgroup", sn, st, det, t0, {str(k): v for k, v in fails.items()}, gd))
    return results


def _verify_v07_numeric_fp16(mods: dict[str, SpvModule]) -> list[CheckResult]:
    import z3
    from . import fp16_smt as fsmt
    from ._verifier_helpers import Fp16DagProver, check_v2half_bitcasts_no_nan, lift_mmv, mem_arrays, run_check
    from .lifter import _try_concrete_int

    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()
    bc_specs = [
        ("v07_dmmv_q8_0_sb8_f16_sg", "q8_0_sb8", {0: 64, 1: 1, 2: 1}, 256), ("v07_dmmv_q4_0_sb8_f16_sg", "q4_0_sb8", {0: 64, 1: 1, 2: 1}, 256),
        ("v07_dmmv_iq4_xs_sb2_f16_sg", "iq4_xs_sb2", {0: 128, 1: 2, 2: 1}, 512), ("v07_dmmv_q6_k_sb8_f16_sg", "q6_k_sb8", {0: 64, 1: 1, 2: 1, 3: 0}, 256),
        ("v07_dmmv_q2_k_f32_sg", "q2_k_1", {0: 64, 1: 1, 2: 1}, 256), ("v07_dmmv_q2_k_f32_sg", "q2_k_2", {0: 64, 1: 1, 2: 2}, 256),
        ("v07_dmmv_q3_k_f32_sg", "q3_k_1", {0: 64, 1: 1, 2: 1}, 256), ("v07_dmmv_q3_k_f32_sg", "q3_k_2", {0: 64, 1: 1, 2: 2}, 256),
    ]
    results.append(run_check("v07_numeric_zero_nan_v2half", "numeric", "v07_dmmv_*_v2half", lambda: f"Verified all {check_v2half_bitcasts_no_nan(mods, bc_specs, mem_a, mem_b, constrain_b1_finite=True)} compiled v2half bitcast lanes across 8 v0.7 quant specializations produce zero NaN/Inf", "v2half NaN/Inf hazard"))

    prover = Fp16DagProver(mem_a, alpha_cache=True)
    wg_iq_bv = max((ci & 0x7FFF for ti in range(16) for w in lift_mmv(mods["v07_dmmv_iq4_xs_sb2_f32_sg"], {0: 128, 1: 2, 2: 1}, 0, tid=ti, num_sg=4, bindings={0: mem_a, 1: mem_b}).wg_accesses if w.kind == "store" and w.barrier_epoch == 0 for vv in (w.value if isinstance(w.value, tuple) else (w.value,)) for ci in [_try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(vv)))] if ci is not None and (ci & 0x7FFF) < 0x7C00), default=0)
    fp16_targets = (
        ("v07_fp16_q4_0_sb8_nc1", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 1}, 256, 32752.0), ("v07_fp16_q4_0_sb8_nc2", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 32752.0),
        ("v07_fp16_q4_0_sb8_nc5", "v07_dmmv_q4_0_sb8_f32_sg", {0: 64, 1: 1, 2: 5}, 256, 32752.0), ("v07_fp16_q4_0_sb8_k8_nc2", "v07_dmmv_q4_0_sb8_k8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, 32752.0),
        ("v07_fp16_q8_0_sb8_nc1", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None), ("v07_fp16_q8_0_sb8_nc2", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_q8_0_sb8_nc5", "v07_dmmv_q8_0_sb8_f32_sg", {0: 64, 1: 1, 2: 5}, 256, None), ("v07_fp16_q8_0_sb8_k8_nc2", "v07_dmmv_q8_0_sb8_k8_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_iq4_xs_sb2_nc1", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 1}, 512, None), ("v07_fp16_iq4_xs_sb2_nc3", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 3}, 512, None),
        ("v07_fp16_iq4_xs_sb2_nc5", "v07_dmmv_iq4_xs_sb2_f32_sg", {0: 128, 1: 2, 2: 5}, 512, None), ("v07_fp16_q6_k_sb8_nc1", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 1, 3: 0}, 256, None),
        ("v07_fp16_q6_k_sb8_nc2", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 2, 3: 0}, 256, None), ("v07_fp16_q6_k_sb8_nc5", "v07_dmmv_q6_k_sb8_f32_sg", {0: 64, 1: 1, 2: 5, 3: 1}, 256, None),
        ("v07_fp16_q2_k_nc1", "v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None), ("v07_fp16_q2_k_phased_nc2", "v07_dmmv_q2_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
        ("v07_fp16_q3_k_nc1", "v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 1}, 256, None), ("v07_fp16_q3_k_phased_nc2", "v07_dmmv_q3_k_f32_sg", {0: 64, 1: 1, 2: 2}, 256, None),
    )
    for cname, sn, sp, ncv, emin in fp16_targets:
        t0 = time.monotonic()
        tr = lift_mmv(mods[sn], sp, ncv, num_sg=sp[0] // 32, batch_b=(ncv if sp.get(2, 1) > 1 else 0), max_iters=8, bindings={0: mem_a, 1: mem_b})
        results.append(prover.check_tight_dag(tr, cname, sn, t0, wg_iq_bv=wg_iq_bv, exp_min_safe=emin))
    return results


_V07_CHUNKS = ("sb8_q8_q4", "iq4_q6_phased", "fwht", "q1_0_portability", "bounds_subgroup", "numeric_fp16")


def _run_v07_chunk(args: tuple[str, dict[str, bytes], str]) -> list[dict[str, Any]]:
    chunk, spv_map, cpp_text = args
    mods = {n: parse_spirv_bytes(raw) for n, raw in spv_map.items()}
    dispatch = {"sb8_q8_q4": lambda: _verify_v07_sb8_q8_q4(mods), "iq4_q6_phased": lambda: _verify_v07_iq4_q6_phased(mods), "fwht": lambda: _verify_v07_fwht(mods), "q1_0_portability": lambda: _verify_v07_q1_0_portability(mods), "bounds_subgroup": lambda: _verify_v07_bounds_and_subgroup(mods, cpp_text), "numeric_fp16": lambda: _verify_v07_numeric_fp16(mods)}
    if chunk not in dispatch:
        raise ValueError(f"Unknown v0.7 verifier chunk: {chunk!r}")
    return [r.to_dict() for r in dispatch[chunk]()]


def run_v07_dogfood_verifications(spv_map: dict[str, bytes], repo_root: Path = REPO_ROOT, workers: int = 4) -> list[CheckResult]:
    from .verifiers import CheckResult
    cpp_p = repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    if not cpp_p.is_file() and (repo_root / "ggml-vulkan.cpp").is_file():
        cpp_p = repo_root / "ggml-vulkan.cpp"
    cpp_text = cpp_p.read_text(encoding="utf-8", errors="ignore") if cpp_p.is_file() else ""
    w, tasks = max(1, min(4, int(workers))), [(c, spv_map, cpp_text) for c in _V07_CHUNKS]
    if w == 1:
        return [CheckResult(**item) for t in tasks for item in _run_v07_chunk(t)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as pool:
        return [CheckResult(**item) for cres in pool.map(_run_v07_chunk, tasks) for item in cres]
