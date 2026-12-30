"""
Four Real-Surface Verification Passes over Compiled Sandrune SPIR-V Binaries:
  1. Bit-Level Decode Equivalence (`verify_decode_equivalence`)
  2. Buffer & Shared-Memory Bounds Safety (`verify_bounds_safety`)
  3. Subgroup-Size Portability (`verify_subgroup_portability`)
  4. Numeric Hazards (`verify_numeric_hazards`)
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import struct
import time
from pathlib import Path
from typing import Any

import z3

from . import fp16_smt as fsmt
from ._verifier_helpers import (
    CheckResult, Fp16DagProver, KVALUES_IQ4NL, Z3_TIMEOUT_MS,
    _bv8_read, _bv16_read, _bv32_read, _check_wg_bounds, _collect_select_offsets,
    _concrete_mm_pcs, _find_host_guard_line, _fp_mismatch, _ggml_iq4xs_scale,
    _ggml_q3k_scale, _ggml_q4k_scale_min, _has_array_prefix, _is_explicit_sat,
    _model_dict, _new_solver, _prove_unsat, b_load_elems, bv32_subs, bytes_subs,
    check_iq4xs_lut_inits, check_unique_sg_writer, check_v2half_bitcasts_no_nan,
    find_wg_root_sym, fold_fp32_max, lift_dequant, lift_mmv, lift_qp,
    lift_qp_multilane_collect, mem_arrays, mk_result, prove_or_fail,
    prove_q1_popcount_1_and_2_lane, require, run_check, split_ab_mul_operands,
)
from .compiler import PC_MUL_MM, PC_MUL_MM_ID, PC_MUL_MM_Q1_0_PC, REPO_ROOT
from .lifter import SpvSymbolicLifter, SymbolicEnv, _as_bool, _as_bv, _try_concrete_int
from .spv_constants import CooperativeMatrixLayout
from .spv_parser import SpvModule, parse_spirv_bytes

__all__ = [
    "Z3_TIMEOUT_MS", "KVALUES_IQ4NL", "CheckResult", "_new_solver", "_model_dict",
    "_prove_unsat", "_is_explicit_sat", "_has_array_prefix", "_fp_mismatch",
    "_collect_select_offsets", "_bv8_read", "_bv16_read", "_bv32_read",
    "_ggml_q4k_scale_min", "_ggml_q3k_scale", "_ggml_iq4xs_scale", "_find_host_guard_line",
    "_check_wg_bounds", "_concrete_mm_pcs", "_verify_q8_0_decode", "_verify_q4_k_decode",
    "_verify_iq4_xs_decode", "_verify_q1_0_decode", "_verify_extended_kquants_decode",
    "verify_decode_equivalence", "verify_bounds_safety", "verify_subgroup_portability",
    "verify_numeric_hazards", "_VERIFY_CHUNKS", "_run_verify_chunk", "run_all_verifications",
]


def _lift_load_a(mod: SpvModule, spec: dict[int, int], k: int, row: int, mem_a: z3.ArrayRef, mem_b: z3.ArrayRef) -> Any:
    env = SymbolicEnv(push_constants={"p.M": 128, "p.N": 128, "p.K": k, "p.stride_a": k}, pc_fields=PC_MUL_MM, symbolic_bindings={0: mem_a, 1: mem_b})
    return SpvSymbolicLifter(mod, spec, env).lift_function("load_a_to_shmem(", [0, row, 0, 0, 0, k])


def _verify_q8_0_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()

    for sname in ("mul_mat_vec_q8_0_f32_sg", "mul_mat_vec_q8_0_f16_sg"):
        def _chk(sn: str = sname) -> str:
            mod, b_st, cov, paired = mods[sn], (2 if "f16" in sn else 4), set(), {}
            for tid in range(4):
                tr = lift_mmv(mod, {0: 64, 1: 1, 2: 1}, 32, tid=tid, bindings={0: mem_a, 1: mem_b})
                fadds = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
                require(len(fadds) == 4, reason=f"tid={tid}: expected 4 FAdd v2half decodes, got {len(fadds)}")
                for pi, ev in enumerate(fadds):
                    for lc in range(2):
                        wi = tid * 8 + pi * 2 + lc
                        prove_or_fail([z3.fpNEQ(ev.result_val[lc] * fsmt.fp16_from_float(128.0), z3.fpSignedToFP(fsmt.rne(), _bv8_read(mem_a, 2 + wi), z3.Float16()))], tid=tid, w_idx=wi)
                        cov.add(wi)
                muls = [e for e in tr.float_ops if e.op in ("FMul", "Fma") and e.width == 16]
                require(len(muls) == 4, tid=tid, mul_events=len(muls))
                for ev in muls:
                    require(isinstance(ev.args[0], tuple) and isinstance(ev.args[1], tuple) and len(ev.args[0]) == 2 and len(ev.args[1]) == 2, tid=tid, reason="Expected f16vec2 FMul/Fma operands")
                    for lc in range(2):
                        _, ao, be = split_ab_mul_operands(ev.args[0][lc], ev.args[1][lc], b_st)
                        wi = ao - 2
                        require(wi == be and tid * 8 <= wi < tid * 8 + 8, tid=tid, w_idx=wi, b_elem=be)
                        paired[wi] = be
            require(len(cov) == 32 and paired == {i: i for i in range(32)}, covered=len(cov), paired=len(paired))
            return "32/32 weights decoded bit-exact via Z3 Float16 (0x4800^0x8080 - 9.0)*128 == int8(qs) with exact (qs, b) pairing"
        results.append(run_check(f"decode_q8_0_{sname}", "decode", sname, _chk, "Decode mismatch"))

    def _chk_dq8() -> str:
        d_f32, cov = fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 0))), set()
        for tid in (0, 32):
            sts = lift_dequant(mods["dequant_q8_0"], 32, tid, bindings={0: mem_a, 1: mem_b}).ssbo_stores(1)
            require(len(sts) == 16, tid=tid, stores=len(sts))
            for st in sts:
                oo = _try_concrete_int(st.byte_offset)
                assert oo is not None and oo % 2 == 0
                elem = oo // 2
                prove_or_fail([_fp_mismatch(st.value, fsmt.fp32_to_fp16(d_f32 * z3.fpSignedToFP(fsmt.rne(), _bv8_read(mem_a, 2 + elem), z3.Float32())))], elem=elem)
                cov.add(elem)
        require(cov == set(range(32)), covered=sorted(cov))
        return "32/32 elements bit-exact in Z3 Float16/Float32 vs GGML dequantize_row_q8_0"
    results.append(run_check("decode_dequant_q8_0", "decode", "dequant_q8_0", _chk_dq8, "dequant_q8_0 mismatch"))

    def _chk_mm_q8() -> str:
        mm_mod = mods["mul_mm_quant_f16_cm1_f16acc"]
        sp, cov = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 8, 13: 0, 14: 0, 15: 0}, set()
        for row in range(16):
            tr = _lift_load_a(mm_mod, sp, 128, row, mem_a, mem_b)
            wgs = [w for w in tr.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
            fsubs = [e for e in tr.float_ops if e.op in ("FSub", "FAdd") and e.width == 16 and isinstance(e.result_val, tuple)]
            require(len(wgs) == 2 and len(fsubs) == 2, row=row, wg_stores=len(wgs), fsubs=len(fsubs))
            for ws, fs in zip(wgs, fsubs):
                kp = _try_concrete_int(ws.indices[0])
                assert kp is not None
                ib, in_b = kp // 16, (kp % 16) * 2
                d_f16 = fsmt.bv16_to_fp16(_bv16_read(mem_a, ib * 34))
                for ci in range(2):
                    prove_or_fail([_fp_mismatch(fs.result_val[ci], z3.fpSignedToFP(fsmt.rne(), _bv8_read(mem_a, ib * 34 + 2 + in_b + ci), z3.Float16()))], k_elem=kp * 2 + ci)
                    qa = z3.FP(f"q_abs_{row}_{ci}", z3.Float16())
                    prove_or_fail([_fp_mismatch(z3.substitute(ws.value[ci], (fs.result_val[ci], qa)), qa * d_f16)], k_elem=kp * 2 + ci)
                    cov.add(kp * 2 + ci)
        for ws in [w for w in _lift_load_a(mm_mod, {**sp, 11: 0}, 32, 8, mem_a, mem_b).wg_accesses if w.kind == "store" and w.var_name == "buf_a"]:
            for ci in range(2):
                prove_or_fail([z3.fpNEQ(ws.value[ci], fsmt.fp16_from_float(0.0))], tail_zero_fail=1)
        require(cov == set(range(64)), covered=len(cov))
        return "BK=64 load_a_to_shmem Q8_0: 64/64 shmem writes bit-exact vs fp16(qs)*d + tail zero-fill verified"
    results.append(run_check("decode_mul_mm_q8_0_load_a", "decode", "mul_mm_quant_f16_cm1_f16acc", _chk_mm_q8, "mul_mm Q8_0 load_a mismatch"))
    return results


def _verify_q4_k_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()

    def _chk_nibs(fadds: list[Any], tid: int, simp: bool = False) -> tuple[set[int], set[int]]:
        clo, chi = set(), set()
        for i, ev in enumerate(fadds):
            ih = (i % 4) >= 2
            for c in range(2):
                reads = _collect_select_offsets(z3.simplify(ev.result_val[c]) if simp else ev.result_val[c], "mem_b0")
                require(len(reads) == 1, tid=tid, idx_fa=i, reads=reads)
                qi, rb = reads[0] - 16, _bv8_read(mem_a, reads[0])
                prove_or_fail([_fp_mismatch(ev.result_val[c], z3.fpUnsignedToFP(fsmt.rne(), z3.Extract(7, 4, rb) if ih else z3.Extract(3, 0, rb), z3.Float16()))], tid=tid, qs_idx=qi, is_hi=ih)
                (chi if ih else clo).add((qi // 32) * 64 + (32 if ih else 0) + (qi % 32))
        return clo, chi

    for sname in ("mul_mat_vec_q4_k_f32_sg", "mul_mat_vec_q4_k_f16_sg"):
        def _chk_8l(sn: str = sname) -> str:
            mod, b_st, clo, chi = mods[sn], (2 if "f16" in sn else 4), set(), set()
            for tid in range(8):
                ch, hid = tid >> 1, tid & 1
                tr = lift_mmv(mod, {0: 64, 1: 1, 2: 1}, 256, tid=tid, bindings={0: mem_a, 1: mem_b})
                utofs = [e for e in tr.i2f_ops if not e.signed]
                require(len(utofs) == 4, tid=tid, utofs=len(utofs))
                sc0, m0 = _ggml_q4k_scale_min(4, mem_a, 2 * ch)
                sc1, m1 = _ggml_q4k_scale_min(4, mem_a, 2 * ch + 1)
                for lbl, g, e in (("sc_lo", utofs[0].int_val, sc0), ("sc_hi", utofs[1].int_val, sc1), ("m_lo", utofs[2].int_val, m0), ("m_hi", utofs[3].int_val, m1)):
                    prove_or_fail([_as_bv(g, 32) != e], tid=tid, field=lbl)
                fadds = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
                require(len(fadds) == 16, tid=tid, fadds_16=len(fadds))
                lt, ht = _chk_nibs(fadds, tid)
                clo, chi = clo | lt, chi | ht
                ylo = ch * 64 + hid * 16
                require(sorted(b_load_elems(tr, b_st)) == list(range(ylo, ylo + 16)) + list(range(ylo + 32, ylo + 48)), tid=tid)
            require(len(clo) == 128 and len(chi) == 128 and (clo | chi) == set(range(256)), lo=len(clo), hi=len(chi))
            return "NUM_COLS=1 8-lane packed128: 6-bit scale/min == get_scale_min_k4 & 256/256 nibbles (0x6400-1024, 0x5400-64) bit-exact"
        results.append(run_check(f"decode_q4_k_8lane_{sname}", "decode", sname, _chk_8l, "Q4_K 8-lane decode mismatch"))

    def _chk_16l() -> str:
        cov = set()
        for tid in range(16):
            fadds = [e for e in lift_mmv(mods["mul_mat_vec_q4_k_f32_sg"], {0: 64, 1: 1, 2: 2}, 256, tid=tid, bindings={0: mem_a, 1: mem_b}).float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple)]
            require(len(fadds) == 8, tid=tid, fadds_16=len(fadds))
            lt, ht = _chk_nibs(fadds, tid, simp=True)
            cov |= lt | ht
        require(cov == set(range(256)), covered=len(cov))
        return "NUM_COLS=2 16-lane calc_superblock: 256/256 weights bit-exact in Z3 Float16"
    results.append(run_check("decode_q4_k_16lane_NUM_COLS2", "decode", "mul_mat_vec_q4_k_f32_sg", _chk_16l, "Q4_K 16-lane mismatch"))

    def _chk_dq4() -> str:
        for tid in (0, 8, 16, 24):
            tr = lift_dequant(mods["dequant_q4_k"], 256, tid, bindings={0: mem_a, 1: mem_b})
            require(len(tr.ssbo_stores(1)) == 8, tid=tid, stores=len(tr.ssbo_stores(1)))
            utofs = [e for e in tr.i2f_ops if not e.signed]
            sc1, m1 = _ggml_q4k_scale_min(4, mem_a, 2 * (tid // 8))
            sc2, m2 = _ggml_q4k_scale_min(4, mem_a, 2 * (tid // 8) + 1)
            for lbl, idx_u, exp_b in (("sc1", 0, sc1), ("m1", 1, m1), ("sc2", 2, sc2), ("m2", 3, m2)):
                prove_or_fail([_as_bv(utofs[idx_u].int_val, 32) != exp_b], tid=tid, field=lbl)
        return "is in {0,2,4,6} scale/min unpacking matches GGML get_scale_min_k4 bit-exact across 96-bit scales"
    results.append(run_check("decode_dequant_q4_k", "decode", "dequant_q4_k", _chk_dq4, "dequant_q4_k mismatch"))

    def _chk_mm_q4k() -> str:
        sp, cov = {0: 512, 1: 128, 2: 128, 3: 64, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 12, 13: 0, 14: 0, 15: 0}, set()
        for row in range(16):
            tr = _lift_load_a(mods["mul_mm_quant_f16_cm1_f16acc"], sp, 256, row, mem_a, mem_b)
            wgs = [w for w in tr.wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
            fadds = [e for e in tr.float_ops if e.op in ("FAdd", "FSub") and e.width == 16 and isinstance(e.result_val, tuple)]
            require(len(wgs) == 2 and len(fadds) == 2, row=row, wg_stores=len(wgs), fadds=len(fadds))
            ih = ((row * 4) // 32) % 2 == 1
            for ws, fa in zip(wgs, fadds):
                kp = _try_concrete_int(ws.indices[0])
                assert kp is not None
                for c in range(2):
                    reads = _collect_select_offsets(z3.simplify(fa.result_val[c]), "mem_b0")
                    require(len(reads) == 1, row=row, kp=kp, reads=reads)
                    rb = _bv8_read(mem_a, reads[0])
                    prove_or_fail([z3.fpNEQ(fa.result_val[c], z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(24, z3.LShR(rb, 4) if ih else (rb & 0x0F)), z3.Float16()))], row=row)
                    cov.add(kp * 2 + c)
        require(cov == set(range(64)), covered=len(cov))
        return "BK=64 load_a_to_shmem Q4_K: 64/64 shmem writes covered, zero-i2f 0x6400-1024 nibbles bit-exact"
    results.append(run_check("decode_mul_mm_q4_k_load_a", "decode", "mul_mm_quant_f16_cm1_f16acc", _chk_mm_q4k, "mul_mm Q4_K mismatch"))
    return results


def _verify_iq4_xs_decode(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()

    for sname in ("mul_mat_vec_iq4_xs_f32_sg", "mul_mat_vec_iq4_xs_f16_sg"):
        def _chk_iq(sn: str = sname) -> str:
            mod, b_st, cov = mods[sn], (2 if "f16" in sn else 4), set()
            sh_w = [w for w in lift_mmv(mod, {0: 1, 1: 1, 2: 1}, 256, num_sg=1, bindings={0: mem_a, 1: mem_b}).wg_accesses if w.kind == "store" and len(w.indices) == 1 and isinstance(w.value, tuple) and len(w.value) == 2]
            require(len(sh_w) == 256, sh_writes=len(sh_w))
            for ws in sh_w:
                b = _try_concrete_int(ws.indices[0])
                assert b is not None
                prove_or_fail([z3.Or(z3.fpNEQ(ws.value[0], fsmt.fp16_from_float(KVALUES_IQ4NL[b & 15] * 0.0625)), z3.fpNEQ(ws.value[1], fsmt.fp16_from_float(KVALUES_IQ4NL[b >> 4] * 0.0625)))], lut_byte=b)
            for tid in range(16):
                tr_t = lift_mmv(mod, {0: 128, 1: 1, 2: 1}, 256, tid=tid, num_sg=4, bindings={0: mem_a, 1: mem_b})
                stofs = [e for e in tr_t.i2f_ops if e.signed]
                require(bool(stofs), tid=tid, stofs=0)
                prove_or_fail([_as_bv(stofs[0].int_val, 32) != _ggml_iq4xs_scale(0, mem_a, tid >> 1)], tid=tid)
                cov |= b_load_elems(tr_t, b_st)
            require(cov == set(range(256)), covered=len(cov))
            return f"{sn}: 256/256 compiled sh_kvals2[b] == kvalues_iq4nl/16 exact, 6-bit scale matches GGML, 256/256 B-weights (stride={b_st}B) bijective"
        results.append(run_check(f"decode_{sname}", "decode", sname, _chk_iq, f"{sname} mismatch"))

    def _chk_dq_iq() -> str:
        dq_iq, dq_cov = mods["dequant_iq4_xs"], set()
        check_iq4xs_lut_inits(dq_iq, 256, mem_a, mem_b)
        dl_sym, d_f32 = z3.FP("dl_iq4xs_sym", z3.Float32()), fsmt.fp16_to_fp32(fsmt.bv16_to_fp16(_bv16_read(mem_a, 0)))
        eqf = lambda a, b: (True, {}) if a.get_id() == b.get_id() else _prove_unsat([_fp_mismatch(a, b)])
        for tid in range(8):
            tr = lift_dequant(dq_iq, 256, tid, bindings={0: mem_a, 1: mem_b})
            sts, fm32, fc16 = tr.ssbo_stores(1), [e for e in tr.float_ops if e.op == "FMul" and e.width == 32], [e for e in tr.float_ops if e.op == "FConvert" and e.width == 16]
            require(len(sts) == 32 and len(fm32) == 33 and len(fc16) == 32, tid=tid, stores=len(sts), fmul32s=len(fm32), fconv16s=len(fc16))
            dl_ev = fm32[0]
            prove_or_fail([_fp_mismatch(dl_ev.result_val, d_f32 * z3.fpSignedToFP(fsmt.rne(), _ggml_iq4xs_scale(0, mem_a, tid), z3.Float32()))], tid=tid, check="dl_scale")
            wg_root = find_wg_root_sym(sts[0].value)
            require(wg_root is not None, tid=tid, issue="missing_wg_root")
            lut_arr = z3.Array("iq4xs_lut_bv", z3.BitVecSort(32), wg_root.range())
            lut_c = lut_arr[tid] == (fsmt.fp32_from_float(float(KVALUES_IQ4NL[tid])) if isinstance(lut_arr.range(), z3.FPSortRef) else z3.BitVecVal(struct.unpack("<I", struct.pack("<f", float(KVALUES_IQ4NL[tid])))[0], 32))
            for j, (st, fm_e, fc_e) in enumerate(zip(sts, fm32[1:], fc16)):
                ob = _try_concrete_int(st.byte_offset)
                require(ob is not None and ob % 2 == 0 and (ob // 2) // 32 == tid, tid=tid, j=j, byte_offset=st.byte_offset)
                ei = ob // 2  # type: ignore[operator]
                qb = _bv8_read(mem_a, 8 + 16 * tid + ((ei % 32) % 16))
                nib = z3.Extract(7, 4, qb) if (ei % 32) >= 16 else z3.Extract(3, 0, qb)
                ok1, c1 = eqf(st.value, fc_e.result_val)
                ok2, c2 = eqf(fc_e.args[0], fm_e.result_val) if ok1 else (False, c1)
                require(ok1 and ok2, tid=tid, elem=ei, issue="store_fconv_fmul_wiring", **(c1 if not ok1 else c2))
                if eqf(fm_e.args[0], dl_ev.result_val)[0]:
                    lut_arg = fm_e.args[1]
                else:
                    ok_a1, c_a1 = eqf(fm_e.args[1], dl_ev.result_val)
                    require(ok_a1, tid=tid, elem=ei, issue="fmul_dl_mismatch", **c_a1)
                    lut_arg = fm_e.args[0]
                re = z3.Select(lut_arr, z3.ZeroExt(28, nib))
                rf32 = re if z3.is_fp(re) else fsmt.bv32_to_fp32(re)
                prove_or_fail([lut_c, _fp_mismatch(z3.simplify(z3.substitute(lut_arg, (wg_root, lut_arr))), rf32)], tid=tid, elem=ei, issue="lut_nibble_mismatch")
                if tid == 0 and j in (0, 16):
                    prove_or_fail([lut_c, _fp_mismatch(z3.simplify(z3.substitute(st.value, (dl_ev.result_val, dl_sym), (wg_root, lut_arr))), fsmt.fp32_to_fp16(dl_sym * rf32))], tid=tid, elem=ei, issue="e2e_fp16_round")
                dq_cov.add(ei)
        require(dq_cov == set(range(256)), covered=len(dq_cov))
        return "256/256 elements + 16/16 sh_kvals LUT writes + 8/8 dl=d*sc subblock scales proven bit-exact vs GGML IQ4_XS"
    results.append(run_check("decode_dequant_iq4_xs", "decode", "dequant_iq4_xs", _chk_dq_iq, "dequant_iq4_xs mismatch"))

    t0 = time.monotonic()
    mmiq, sp32 = mods["mul_mm_iq4_xs_f16_cm1_f16acc"], {0: 512, 1: 128, 2: 128, 3: 32, 4: 32, 5: 32, 6: 1, 7: 8, 8: 8, 9: 8, 10: 32, 11: 1, 12: 0, 13: 0, 14: 0}
    kp = lambda bk, nr: [_try_concrete_int(w.indices[0]) for r in range(nr) for w in _lift_load_a(mmiq, {**sp32, 3: bk}, 256, r, mem_a, mem_b).wg_accesses if w.kind == "store" and w.var_name == "buf_a"]
    kp32, kp64, guard = kp(32, 4), kp(64, 8), _find_host_guard_line(cpp_text, r"bk64_safe_type")
    ok_32, col_64 = sorted(kp32) == list(range(16)), (len(kp64) == 32 and len(set(kp64)) < 32)  # type: ignore[type-var]
    results.append(mk_result("decode_mul_mm_iq4_xs_bk32_vs_bk64", "decode", "mul_mm_iq4_xs_f16_cm1_f16acc", "PASS" if (ok_32 and col_64 and guard) else "FAIL", "BK=32 writes 16/16 unique k_pairs (32/32 elements); BK=64 confirmed store collision on k_pair=8..15 (host clamps LUT quants to BK=32)", t0, {} if (ok_32 and col_64) else {"kp32": str(kp32), "kp64_unique": str(len(set(kp64)))}, guard))
    return results


def _verify_q1_0_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()
    zero_f32 = struct.pack("<f", 0.0)

    pc_mod = mods["mul_mat_vec_q1_0_pc_sg"]
    for b_bits, lo, hi, shift in ((4, -7, 7, 4), (6, -31, 31, 2), (8, -127, 127, 0)):
        def _chk_pc(bb: int = b_bits, l_: int = lo, h_: int = hi, sh: int = shift) -> str:
            stofs = [e for e in lift_mmv(pc_mod, {0: 32, 1: 1, 2: 1, 3: 1, 4: bb}, 1024, stride_d=1, num_sg=1, bindings={0: mem_a, 1: mem_b}).i2f_ops if e.signed]
            require(bool(stofs), stofs=0)
            tot_raw = z3.simplify(_as_bv(stofs[0].int_val, 32))
            prove_q1_popcount_1_and_2_lane(tot_raw, mem_a, l_, h_, sh, lambda ps: [p for b, pw in enumerate(ps) for p in bv32_subs(mem_b, (b & 3) * 4 if b < 4 else 16 + (b - 4) * 4, pw)], prefix=f"q1_B{bb}")
            stofs_a = [e for e in lift_mmv(pc_mod, {0: 32, 1: 1, 2: 1, 3: 0, 4: bb}, 128, stride_d=1, num_sg=1, bindings={0: mem_a, 1: mem_b}).i2f_ops if e.signed]
            require(bool(stofs_a), stofs_aos=0)
            prove_or_fail([z3.substitute(tot_raw, *[(_bv8_read(mem_a, bi), _bv8_read(mem_a, 2 + bi)) for bi in range(4)]) != z3.simplify(_as_bv(stofs_a[0].int_val, 32))])
            return f"Lifted compiled OpBitCount B={bb}: universal k in [0..31] + 2-lane (0, k2 in 1..31) + USE_SB8 vs AoS exact"
        results.append(run_check(f"decode_q1_0_pc_B{b_bits}", "decode", "mul_mat_vec_q1_0_pc_sg", _chk_pc, "Q1_0 popcount mismatch"))

    mem_aos, mem_sb8 = mem_arrays("mem_aos", "mem_sb8")

    def _chk_sb8() -> str:
        il_s = z3.BitVec("il_sb8", 32)
        for b in range(8):
            eqs: list[z3.BoolRef] = [z3.ULT(il_s, 16)] + [_bv8_read(mem_sb8, b * 16 + k) == _bv8_read(mem_aos, b * 18 + 2 + k) for k in range(16)] + [_bv8_read(mem_sb8, 128 + b * 2 + j) == _bv8_read(mem_aos, b * 18 + j) for j in range(2)]
            lid_s = z3.BitVecVal(64 * (b // 4) + (b % 4), 32) + il_s * 4
            tr_a, tr_s = lift_dequant(mods["dequant_q1_0"], 1024, lid_s, bindings={0: mem_aos, 1: mem_b}, cs=eqs), lift_dequant(mods["dequant_q1_0_sb8"], 1024, lid_s, bindings={0: mem_sb8, 1: mem_b}, cs=eqs)
            sa_l, ss_l = tr_a.ssbo_stores(1), tr_s.ssbo_stores(1)
            require(not tr_a.loop_truncated and not tr_s.loop_truncated and len(sa_l) == 8 and len(ss_l) == 8, block=b, stores=f"{len(sa_l)} vs {len(ss_l)}")
            for li, (sa, ss) in enumerate(zip(sa_l, ss_l)):
                prove_or_fail([*eqs, _as_bv(sa.byte_offset, 32) != _as_bv(ss.byte_offset, 32)], block=b, l=li, issue="byte_offset_mismatch")
                prove_or_fail([*eqs, fsmt.fp16_to_bv16(sa.value) != fsmt.fp16_to_bv16(ss.value)], block=b, l=li)
        return "Q1_0_SB8 144B SoA vs AoS proven bit-identical across all 8 blocks x symbolic il<16 x 8 bits (1,024/1,024 outputs)"
    results.append(run_check("decode_q1_0_sb8_vs_aos", "decode", "dequant_q1_0_sb8", _chk_sb8, "SB8 mismatch"))

    def _chk_pair() -> str:
        sts_p = lift_mmv(mods["mul_mat_vec_q1_0_sg"], {0: 64, 1: 1, 2: 1}, 128, bindings={0: mem_aos, 1: mem_b}).ssbo_stores(2)
        require(len(sts_p) == 1, stores=len(sts_p))
        st_raw, w0, w1 = z3.simplify(sts_p[0].value), z3.BitVec("w_p0", 8), z3.BitVec("w_p1", 8)
        w16 = z3.Concat(w1, w0)
        a_subs = [(_bv8_read(mem_aos, 0), z3.BitVecVal(0x00, 8)), (_bv8_read(mem_aos, 1), z3.BitVecVal(0x3C, 8)), (_bv8_read(mem_aos, 2), w0), (_bv8_read(mem_aos, 3), w1)]
        for grp in range(4):
            b_subs, ref_i = [], z3.BitVecVal(0, 32)
            for k in range(16):
                v = (1 << (k - 4 * grp)) if (k // 4 == grp) else 0
                b_subs.extend(bytes_subs(mem_b, k * 4, struct.pack("<f", float(v))))
                if v:
                    ref_i = ref_i + z3.If(z3.Extract(k, k, w16) == 1, z3.BitVecVal(v, 32), -z3.BitVecVal(v, 32))
            prove_or_fail([z3.fpNEQ(z3.simplify(z3.substitute(st_raw, *(a_subs + b_subs))), z3.fpSignedToFP(fsmt.rne(), ref_i, z3.Float32()))], grp=grp)
        for pi in range(8):
            b0, b1 = z3.BitVec(f"b0_p{pi}", 8), z3.BitVec(f"b1_p{pi}", 8)
            subs_s = list(a_subs)
            for k in range(16):
                bs = b0 if k == 2 * pi else (b1 if k == 2 * pi + 1 else None)
                subs_s.extend(bv32_subs(mem_b, k * 4, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), z3.SignExt(24, bs), z3.Float32()))) if bs is not None else bytes_subs(mem_b, k * 4, zero_f32))
            b0_32, b1_32 = z3.SignExt(24, b0), z3.SignExt(24, b1)
            ref_s = z3.If(z3.Extract(2 * pi, 2 * pi, w16) == 1, b0_32, -b0_32) + z3.If(z3.Extract(2 * pi + 1, 2 * pi + 1, w16) == 1, b1_32, -b1_32)
            prove_or_fail([b0 >= -16, b0 <= 16, b1 >= -16, b1 <= 16, z3.fpNEQ(z3.simplify(z3.substitute(st_raw, *subs_s)), z3.fpSignedToFP(fsmt.rne(), ref_s, z3.Float32()))], timeout_ms=30000, pair=pi)
        return "2-bit XOR/select pair reduction (acc.x+acc.y)*d proven exact for all 2^16 weight patterns + symbolic (b0,b1)"
    results.append(run_check("decode_q1_0_pair_reduction", "decode", "mul_mat_vec_q1_0_sg", _chk_pair, "Pair reduction mismatch"))

    def _chk_qp_mm() -> str:
        qp_mod, mmq1_mod = mods["quantize_q1_0_planes"], mods["mul_mm_q1_0_pc"]
        for bb, sh, lo, hi, denom in ((4, 4, -7, 7, 112.0), (6, 2, -31, 31, 124.0), (8, 0, -127, 127, 127.0)):
            recp = fsmt.fp32_from_float(float(struct.unpack("<f", struct.pack("<f", 1.0 / denom))[0]))
            mqa, mqd = mem_arrays("mem_qp_a", "mem_qp_d")
            y0_s = fsmt.bv32_to_fp32(_bv32_read(mqa, 0))
            amax_s = z3.fpAbs(y0_s)
            qp_cs = [fsmt.fp32_is_finite(y0_s), z3.fpGT(amax_s, fsmt.fp32_from_float(1e-20)), z3.fpLT(amax_s, fsmt.fp32_from_float(1e20))]
            z123 = [p for off in (128, 256, 384) for p in bytes_subs(mqa, off, zero_f32)]
            z123_cs = [l == r for l, r in z123]

            tr_qp = lift_qp(qp_mod, {0: bb}, 0, bindings={0: mqa, 1: mqd}, num_wg=(1, 1, 1))
            by_o = {_try_concrete_int(s.byte_offset): s for s in tr_qp.ssbo_stores(1)}
            iadds = [e for e in tr_qp.subgroup_events if e[0] == "OpGroupNonUniformIAdd"]
            require(128 in by_o and 132 in by_o and 16 in by_o and bool(iadds) and (bb == 4 or 0 in by_o), B=bb, reason="Missing producer stores or subgroup events")
            sy2_e, sq4_e, sq_raw = z3.simplify(by_o[128].value), z3.simplify(by_o[132].value), z3.simplify(_as_bv(iadds[0][1][1], 32))
            sq_l, sy_ref = z3.simplify(z3.substitute(sq_raw, *z123)), amax_s * recp
            prove_or_fail([*qp_cs, *z123_cs, _fp_mismatch(z3.simplify(z3.substitute(sy2_e, *z123)), fsmt.fp32_from_float(2.0) * sy_ref)], B=bb, check="producer_sy2")
            prove_or_fail([*qp_cs, *z123_cs, _fp_mismatch(z3.simplify(z3.substitute(sq4_e, *z123)), (sy_ref * z3.fpSignedToFP(fsmt.rne(), sq_l, z3.Float32())) * fsmt.fp32_from_float(0.25))], B=bb, check="producer_sy_sq4")

            bal_p = {f"ballot_{e[1][0]}": z3.simplify(z3.substitute(z3.simplify(_as_bool(e[1][1])), *z123)) for e in tr_qp.subgroup_events if e[0] == "ballot"}
            wp_slots = ([(by_o[0], 0)] if bb > 4 else []) + [(by_o[16], 4)]
            for wp_st, b0 in wp_slots:
                for lw in range(4):
                    bit, wc = b0 + lw, wp_st.value[lw]
                    if bit < (8 - bb):
                        require(_try_concrete_int(wc) == 0, B=bb, bit=bit, reason="Expected unused zero plane")
                    else:
                        wn = str(z3.simplify(_as_bv(wc, 32)))
                        require(wn in bal_p, B=bb, bit=bit, w_name=wn, reason="Missing ballot predicate")
                        prove_or_fail([*qp_cs, *z123_cs, bal_p[wn] != (z3.Extract(bit, bit, sq_l) == 1)], B=bb, check="producer_ballot", bit=bit)

            q8, db = z3.BitVec("q_qp_sym", 8), struct.pack("<f", denom)
            qsh = z3.SignExt(24, q8) << sh
            sq_qe = z3.simplify(z3.substitute(sq_raw, *(bv32_subs(mqa, 0, fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), qsh, z3.Float32()))) + bytes_subs(mqa, 128, db) + bytes_subs(mqa, 256, zero_f32) + bytes_subs(mqa, 384, zero_f32))))
            require(not _has_array_prefix(sq_qe, "mem_qp_a"), B=bb, check="producer_quantize_exact", issue="unsubstituted_mem_qp_a")
            prove_or_fail([q8 >= lo, q8 <= hi, sq_qe != (qsh + z3.BitVecVal(int(denom), 32))], B=bb, check="producer_quantize_exact")

            tr_dw = SpvSymbolicLifter(mmq1_mod, {0: 2, 1: 1, 2: bb}, SymbolicEnv(push_constants={"p.M": 64, "p.N": 16, "p.K": 128, "p.stride_d": 64, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.ne02": 1, "p.ne12": 1, "p.broadcast2": 1, "p.broadcast3": 1}, pc_fields=PC_MUL_MM_Q1_0_PC, workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_a, 1: mem_b}, max_dynamic_iters=1)).lift_entry()
            stofs_dw, d_sts = [e for e in tr_dw.i2f_ops if e.signed], tr_dw.ssbo_stores(2)
            p47_l = [w.value for w in tr_dw.wg_accesses if w.kind == "load" and len(w.indices) == 2 and _try_concrete_int(w.indices[0]) == 0 and _try_concrete_int(w.indices[1]) == 1 and isinstance(w.value, tuple) and len(w.value) == 4]
            require(bool(stofs_dw) and bool(p47_l) and bool(d_sts), B=bb, stofs=len(stofs_dw), p47_loads=len(p47_l), d_stores=len(d_sts))
            p47_s = p47_l[0]
            p47_0 = z3.simplify(_as_bv(p47_s[0], 32))
            p47_wg = z3.simplify(p47_0.arg(0)) if (z3.is_app(p47_0) and p47_0.decl().kind() == z3.Z3_OP_EXTRACT and p47_0.arg(0).sort() == z3.BitVecSort(128)) else None
            mm_zw = [(_bv8_read(mem_a, o), z3.BitVecVal(0, 8)) for o in range(4, 16)]

            def _mm_psubs(ps: list[z3.BitVecRef]) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
                return [p for b in range(4) for p in bv32_subs(mem_b, b * 4, ps[b])] + ([(p47_wg, z3.Concat(ps[7], ps[6], ps[5], ps[4]))] if p47_wg is not None else []) + [(z3.simplify(_as_bv(p47_s[j], 32)), ps[4 + j]) for j in range(4)]

            prove_q1_popcount_1_and_2_lane(z3.simplify(_as_bv(stofs_dw[0].int_val, 32)), mem_a, lo, hi, sh, _mm_psubs, extra_subs=mm_zw, prefix=f"mm_B{bb}")
            unread = []
            for wa in tr_dw.wg_accesses:
                if wa.kind == "load" and len(wa.indices) == 2 and isinstance(wa.value, tuple) and len(wa.value) == 4 and (_try_concrete_int(wa.indices[1]) or 0) >= 2:
                    wa0 = z3.simplify(_as_bv(wa.value[0], 32))
                    if z3.is_app(wa0) and wa0.decl().kind() == z3.Z3_OP_EXTRACT and wa0.arg(0).sort() == z3.BitVecSort(128):
                        unread.append((z3.simplify(wa0.arg(0)), z3.BitVecVal(0, 128)))
                    unread.extend((z3.simplify(_as_bv(wa.value[jj], 32)), z3.BitVecVal(0, 32)) for jj in range(4))
            d0_raw = z3.simplify(d_sts[0].value)
            eval_d0 = lambda w32v, sy2f, sq4f, wps: z3.simplify(z3.substitute(d0_raw, *(mm_zw + [(_bv8_read(mem_a, 128), z3.BitVecVal(0x00, 8)), (_bv8_read(mem_a, 129), z3.BitVecVal(0x3C, 8))] + bv32_subs(mem_a, 0, w32v) + bv32_subs(mem_b, 128, fsmt.fp32_to_bv32(sy2f)) + bv32_subs(mem_b, 132, fsmt.fp32_to_bv32(sq4f)) + _mm_psubs(wps) + unread)))

            subs_pc, p07 = z123 + bytes_subs(mqa, 0, db), [z3.BitVecVal(0, 32)] * 8
            for wp_st, b0 in wp_slots:
                for lw in range(4):
                    if b0 + lw >= (8 - bb):
                        p07[b0 + lw] = z3.If(z3.simplify(z3.substitute(z3.simplify(_as_bool(bal_p[str(z3.simplify(_as_bv(wp_st.value[lw], 32)))])), *subs_pc)), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
            w_e, sy_c = z3.BitVec("w_e2e_bit", 1), fsmt.fp32_from_float(denom) * recp
            prove_or_fail([_fp_mismatch(eval_d0(z3.If(w_e == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)), z3.simplify(z3.substitute(sy2_e, *subs_pc)), z3.simplify(z3.substitute(sq4_e, *subs_pc)), p07), z3.If(w_e == 1, fsmt.fp32_from_float(denom) * sy_c, -fsmt.fp32_from_float(denom) * sy_c))], B=bb, check="producer_consumer_e2e")

            di, (m32a, m32d), p1_c = int(denom), mem_arrays("mem_qp32_a", "mem_qp32_d"), None
            f128 = lambda ov: [(_bv8_read(m32a, fi * 4 + bi), z3.BitVecVal(ov[fi][bi], 8) if isinstance(ov.get(fi), bytes) else (ov[fi][bi] if fi in ov else z3.BitVecVal(zero_f32[bi], 8))) for fi in range(128) for bi in range(4)]

            def _run_32(ls: list[tuple[z3.ExprRef, z3.ExprRef]], amax_ov: z3.FPRef | None = None):
                nonlocal p1_c
                p1_c, f_rid, amax32, i_rid, sq32, bal_ov = lift_qp_multilane_collect(qp_mod, {0: bb}, 32, {0: m32a, 1: m32d}, lsubs=ls, num_wg=(1, 1, 1), p1_cache=p1_c, amax_ov=amax_ov)
                b3 = {_try_concrete_int(s.byte_offset): s for s in lift_qp(qp_mod, {0: bb}, 0, bindings={0: m32a, 1: m32d}, num_wg=(1, 1, 1), fmax_ov={f_rid: amax_ov if amax_ov is not None else amax32}, iadd_ov={i_rid: sq32}, bal_ov=bal_ov).ssbo_stores(1)}
                wps = [z3.simplify(z3.substitute(z3.simplify(_as_bv(b3[0].value[j], 32)), *ls)) if 0 in b3 else z3.BitVecVal(0, 32) for j in range(4)] + [z3.simplify(z3.substitute(z3.simplify(_as_bv(b3[16].value[j], 32)), *ls)) for j in range(4)]
                return amax32, sq32, z3.simplify(z3.substitute(z3.simplify(b3[128].value), *ls)), z3.simplify(z3.substitute(z3.simplify(b3[132].value), *ls)), wps

            for tag, ovm, q0e, q1e, mbit in (("both", {0: db, 1: db}, di, di, 0x3), ("l0z", {1: db}, 0, di, 0x2)):
                _, sq32, sy2_32, sq4_32, wps = _run_32(f128(ovm))
                sqs = q0e + q1e
                prove_or_fail([z3.Or(_fp_mismatch(sy2_32, fsmt.fp32_from_float(2.0) * sy_c), _fp_mismatch(sq4_32, sy_c * fsmt.fp32_from_float(float(sqs)) * fsmt.fp32_from_float(0.25)), sq32 != z3.BitVecVal(sqs, 32))], B=bb, check=f"32lane_{tag}")
                for bi in range(8):
                    prove_or_fail([wps[bi] != z3.BitVecVal(mbit if (bi >= (8 - bb) and ((di >> bi) & 1)) else 0, 32)], B=bb, check=f"32lane_{tag}_ballot", bit=bi)
                w0b, w1b = z3.BitVec(f"w0_32_{tag}_B{bb}", 1), z3.BitVec(f"w1_32_{tag}_B{bb}", 1)
                t0r = z3.If(w0b == 1, z3.BitVecVal(q0e, 32), z3.BitVecVal(0, 32)) + z3.If(w1b == 1, z3.BitVecVal(q1e, 32), z3.BitVecVal(0, 32))
                sdr = z3.If(w0b == 1, z3.BitVecVal(q0e, 32), z3.BitVecVal(-q0e, 32)) + z3.If(w1b == 1, z3.BitVecVal(q1e, 32), z3.BitVecVal(-q1e, 32))
                prove_or_fail([(2 * t0r - z3.BitVecVal(sqs, 32)) != sdr], B=bb, check=f"32lane_{tag}_alg")
                exp2 = fsmt.fp32_fma(fsmt.fp32_from_float(1.0), fsmt.fp32_fma(fsmt.fp32_from_float(2.0) * sy_c, z3.fpSignedToFP(fsmt.rne(), t0r, z3.Float32()), -((sy_c * fsmt.fp32_from_float(float(sqs)) * fsmt.fp32_from_float(0.25)) * fsmt.fp32_from_float(4.0))), fsmt.fp32_from_float(0.0))
                prove_or_fail([_fp_mismatch(eval_d0(z3.If(w0b == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) | z3.If(w1b == 1, z3.BitVecVal(2, 32), z3.BitVecVal(0, 32)), sy2_32, sq4_32, wps), exp2)], B=bb, check=f"32lane_{tag}_e2e")

            if bb == 8 and p1_c is not None:
                q0s = z3.BitVec("q0_32lane", 8)
                q0e = z3.SignExt(24, q0s)
                q0bv = fsmt.fp32_to_bv32(z3.fpSignedToFP(fsmt.rne(), q0e, z3.Float32()))
                ls3, amax_127 = f128({0: tuple(z3.Extract(bi * 8 + 7, bi * 8, q0bv) for bi in range(4)), 1: db}), fsmt.fp32_from_float(127.0)
                prove_or_fail([q0s >= -127, q0s <= 127, _fp_mismatch(fold_fp32_max([z3.simplify(z3.substitute(z3.simplify(v), *ls3)) for _, v in p1_c]), amax_127)], B=8, check="32lane_symbolic_amax")
                am3, sq3, sy2_3, _, _ = _run_32(ls3, amax_ov=amax_127)
                prove_or_fail([q0s >= -127, q0s <= 127, z3.Or(_fp_mismatch(am3, amax_127), _fp_mismatch(sy2_3, fsmt.fp32_from_float(2.0) * sy_c), sq3 != (q0e + z3.BitVecVal(127, 32)))], timeout_ms=30000, B=8, check="32lane_symbolic_q0_q1")
        return "quantize_q1_0_planes single-active-lane + true 32-lane FMax/IAdd/Ballot ([d,d], [0,d], sym(q0,127)) + mul_mm_q1_0_pc 2-lane e2e exact across B in {4,6,8}"
    results.append(run_check("decode_quantize_and_mul_mm_q1_0_pc", "decode", "quantize_q1_0_planes,mul_mm_q1_0_pc", _chk_qp_mm, "q1_0_pc producer-consumer mismatch"))
    return results


def _verify_extended_kquants_decode(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()
    b_m64, b_m33 = struct.unpack("<H", struct.pack("<e", -64.0))[0], struct.unpack("<H", struct.pack("<e", -33.0))[0]
    u16 = lambda bv: z3.fpUnsignedToFP(fsmt.rne(), bv, z3.Float16())
    s16 = lambda bv: z3.fpSignedToFP(fsmt.rne(), bv, z3.Float16())

    def _ext_refs(qname: str) -> list[tuple[str, float, z3.FPRef, z3.FPRef, set[int]]]:
        if qname == "Q2_K":
            return (
                [(k, 16.0, u16(z3.ZeroExt(28, z3.Extract(hi, lo, _bv8_read(mem_a, oa)))), u16(z3.ZeroExt(28, z3.Extract(hi, lo, _bv8_read(mem_a, ob)))), {oa, ob}) for k, hi, lo in (("scale", 3, 0), ("min", 7, 4)) for oa, ob in ((0, 2), (1, 3), (4, 6), (5, 7))]
                + [("q2", 1.0, u16(z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, oa)))), u16(z3.ZeroExt(30, z3.Extract(sh + 1, sh, _bv8_read(mem_a, ob)))), {oa, ob}) for sh in (0, 2, 4, 6) for oa, ob in ((16, 32), (17, 33))]
            )
        if qname == "Q3_K":
            return (
                [("scale", 32.0, s16(_ggml_q3k_scale(96, mem_a, ia)), s16(_ggml_q3k_scale(96, mem_a, ib)), so) for ia, ib, so in ((0, 2, {96, 98, 104, 106}), (1, 3, {97, 99, 105, 107}), (4, 6, {100, 102, 104, 106}), (5, 7, {101, 103, 105, 107}))]
                + [("q3", 1.0, s16((z3.ZeroExt(30, z3.Extract(2 * g + 1, 2 * g, _bv8_read(mem_a, qa))) | (z3.ZeroExt(31, z3.Extract(g, g, _bv8_read(mem_a, ha))) << 2)) - z3.BitVecVal(4, 32)), s16((z3.ZeroExt(30, z3.Extract(2 * g + 1, 2 * g, _bv8_read(mem_a, qb))) | (z3.ZeroExt(31, z3.Extract(g, g, _bv8_read(mem_a, hb))) << 2)) - z3.BitVecVal(4, 32)), {qa, qb, ha, hb}) for g in range(4) for qa, qb, ha, hb in ((32, 48, 0, 16), (33, 49, 1, 17))]
            )
        if qname == "Q5_K":
            return [
                (k, 1.0, u16(z3.ZeroExt(28, z3.Extract(nh, nl, _bv8_read(mem_a, 48 + 4 * wj + o0))) | (z3.ZeroExt(31, z3.Extract(hb, hb, _bv8_read(mem_a, 16 + 4 * wj + o0))) << 4)), u16(z3.ZeroExt(28, z3.Extract(nh, nl, _bv8_read(mem_a, 48 + 4 * wj + o1))) | (z3.ZeroExt(31, z3.Extract(hb, hb, _bv8_read(mem_a, 16 + 4 * wj + o1))) << 4)), {48 + 4 * wj + o0, 48 + 4 * wj + o1, 16 + 4 * wj + o0, 16 + 4 * wj + o1})
                for wj in range(4) for o0, o1 in ((0, 2), (1, 3)) for k, nh, nl, hb in (("q5l", 3, 0, 0), ("q5h", 7, 4, 1))
            ]
        return [
            ("q6", 32.0, s16((z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, qlb + o0)) if hn else z3.Extract(3, 0, _bv8_read(mem_a, qlb + o0))) | (z3.ZeroExt(30, z3.Extract(qhl + 1, qhl, _bv8_read(mem_a, 128 + o0))) << 4)) - z3.BitVecVal(32, 32)), s16((z3.ZeroExt(28, z3.Extract(7, 4, _bv8_read(mem_a, qlb + o1)) if hn else z3.Extract(3, 0, _bv8_read(mem_a, qlb + o1))) | (z3.ZeroExt(30, z3.Extract(qhl + 1, qhl, _bv8_read(mem_a, 128 + o1))) << 4)) - z3.BitVecVal(32, 32)), {qlb + o0, qlb + o1, 128 + o0, 128 + o1})
            for qlb, hn, qhl in ((0, False, 0), (32, False, 2), (0, True, 4), (32, True, 6)) for o0, o1 in ((0, 2), (1, 3))
        ]

    for sname, qname, exp_c in (("mul_mat_vec_q2_k_f32_sg", "Q2_K", 16), ("mul_mat_vec_q3_k_f32_sg", "Q3_K", 12), ("mul_mat_vec_q5_k_f32_sg", "Q5_K", 16), ("mul_mat_vec_q6_k_f32_sg", "Q6_K", 8)):
        def _chk_ext(sn: str = sname, qn: str = qname, ec: int = exp_c) -> str:
            tr = lift_mmv(mods[sn], {0: 64, 1: 1, 2: 1}, 256, bindings={0: mem_a, 1: mem_b})
            bc_ids = {id(bc.result_val[c]) for bc in tr.bitcasts if bc.dst_type_desc == "v2half" for c in range(2)}
            zf = [e for e in tr.float_ops if e.op == "FAdd" and e.width == 16 and isinstance(e.result_val, tuple) and isinstance(e.args[0], tuple) and (id(e.args[0][0]) in bc_ids or (isinstance(e.args[1], tuple) and id(e.args[1][0]) in bc_ids))]
            refs = _ext_refs(qn)
            assert len(refs) == ec
            require(len(zf) == len(refs), z_fadds=len(zf), expected=len(refs))
            einfo = [(ev, set(_collect_select_offsets(z3.simplify(ev.result_val[0]), "mem_b0")) | set(_collect_select_offsets(z3.simplify(ev.result_val[1]), "mem_b0")), 16.0 if (qn == "Q2_K" and _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ev.args[1][0]))) == b_m64) else (32.0 if (qn in ("Q3_K", "Q6_K") and _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ev.args[1][0]))) == b_m33) else 1.0)) for ev in zf]
            used: set[int] = set()
            for ri, (rk, rsm, r0, r1, ro) in enumerate(refs):
                matched, last_c = None, {}
                cands = [ei for ei, (_, offs, sm) in enumerate(einfo) if ei not in used and sm == rsm and offs == ro]
                for ei in cands:
                    ev = einfo[ei][0]
                    g0, g1 = (ev.result_val[0], ev.result_val[1]) if rsm == 1.0 else (ev.result_val[0] * fsmt.fp16_from_float(rsm), ev.result_val[1] * fsmt.fp16_from_float(rsm))
                    ok_p, c_p = _prove_unsat([z3.Or(_fp_mismatch(g0, r0), _fp_mismatch(g1, r1))])
                    if ok_p:
                        matched = ei
                        break
                    last_c = c_p
                require(matched is not None, ref_idx=ri, kind=rk, expected_offs=sorted(ro), candidates=len(cands), **last_c)
                used.add(matched)  # type: ignore[arg-type]
            return f"{qn} (tid=0): {len(refs)}/{len(refs)} compiled OpBitcast+OpFAdd unpacks matched 1-to-1 against independent raw mem_b0 byte decodes"
        results.append(run_check(f"decode_{qname.lower()}_zero_i2f", "decode", sname, _chk_ext, f"{qname} mismatch"))
    return results


def verify_decode_equivalence(mods: dict[str, SpvModule], cpp_text: str = "") -> list[CheckResult]:
    return _verify_q8_0_decode(mods) + _verify_q4_k_decode(mods) + _verify_iq4_xs_decode(mods, cpp_text) + _verify_q1_0_decode(mods) + _verify_extended_kquants_decode(mods)


def verify_bounds_safety(mods: dict[str, SpvModule], only_moe: bool | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []
    if only_moe is not True:
        def _chk_iq_b() -> str:
            m, lid, sgl, sgi = mods["mul_mat_vec_iq4_xs_f32_sg"], z3.BitVec("lid", 32), z3.BitVec("sglid", 32), z3.BitVec("sg_id", 32)
            cs = [z3.ULT(lid, 128), z3.ULT(sgl, 32), z3.ULT(sgi, 4)]
            tr = lift_mmv(m, {0: 128, 1: 2, 2: 1}, 256, tid=sgl, num_sg=4, sg_id=sgi, lid=lid, wgx=z3.BitVec("wgx", 32), wgz=z3.BitVec("wgz", 32), max_iters=4, cs=cs, pc_override={"p.stride_d": z3.BitVec("p.stride_d", 32), "p.ncols": 256})
            ok, c, n = _check_wg_bounds(tr, cs)
            require(ok and not tr.loop_truncated, **(c if not ok else {"issue": "loop_truncated", "loops": tr.loop_truncated}))
            return f"sh_kvals2[256] ({m.workgroup_memory_bytes({0: 128, 1: 2, 2: 1})[0]}B): {n} Workgroup accesses proven 0 OOB for all lid<128, p.ncols=256 (0 loop truncations)"
        results.append(run_check("bounds_iq4_xs_sh_kvals2", "bounds", "mul_mat_vec_iq4_xs_f32_sg", _chk_iq_b, "sh_kvals2 OOB"))

        for sname, ncols_s in (("mul_mat_vec_q8_0_f32_shmem", 32), ("mul_mat_vec_q4_k_f32_shmem", 256)):
            def _chk_sh(sn: str = sname, nc: int = ncols_s) -> str:
                m, lid, sp = mods[sn], z3.BitVec("lid", 32), {0: 128, 1: 2, 2: 2}
                cs = [z3.ULT(lid, 128)]
                tr = lift_mmv(m, sp, nc, tid=lid, num_sg=1, lid=lid, wgx=z3.BitVec("wgx", 32), max_iters=4, cs=cs, pc_override={"p.stride_d": z3.BitVec("p.stride_d", 32), "p.ncols": nc})
                ok, c, n = _check_wg_bounds(tr, cs)
                require(ok and not tr.loop_truncated, **(c if not ok else {"issue": "loop_truncated", "loops": tr.loop_truncated}))
                return f"tmpsh[2][2][128] ({m.workgroup_memory_bytes(sp)[0]}B): {n} Workgroup accesses (incl. zero-trip reduction lanes) proven 0 OOB for all lid<128, 0 loop truncations"
            results.append(run_check(f"bounds_{sname}_tmpsh", "bounds", sname, _chk_sh, "tmpsh OOB"))

        def _chk_mmq1() -> str:
            chk = 0
            for tn in (2, 4):
                lid = z3.BitVec(f"lid_tn{tn}", 32)
                cs = [z3.ULT(lid, 128)]
                tr = SpvSymbolicLifter(mods["mul_mm_q1_0_pc"], {0: tn, 1: 1, 2: 8}, SymbolicEnv(push_constants={"p.M": z3.BitVec("p.M", 32), "p.N": z3.BitVec("p.N", 32), "p.K": 128, "p.stride_d": z3.BitVec("p.stride_d", 32)}, pc_fields=PC_MUL_MM_Q1_0_PC, workgroup_id=(z3.BitVec("wgx", 32), z3.BitVec("wgy", 32), 0), local_invocation_id=(lid, 0, 0), max_dynamic_iters=4, env_constraints=cs)).lift_entry()
                ok, c, n = _check_wg_bounds(tr, cs)
                require(not tr.loop_truncated and ok, TN=tn, **({"issue": "loop_truncated", "loops": tr.loop_truncated} if tr.loop_truncated else c))
                chk += n
            return f"sh_w[64], sh_d[64], sh_p[32][8], sh_sy2[32], sh_sy_sq[32]: {chk} accesses across TN={{2,4}} proven 0 OOB (full 2-pass sh_p loop, 0 truncations)"
        results.append(run_check("bounds_mul_mm_q1_0_pc", "bounds", "mul_mm_q1_0_pc", _chk_mmq1, "mul_mm_q1_0_pc OOB"))

    for wt in (
        ("AGX_128x128_BK64_f16acc", "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 64, 32, 32, 1, 8, 8, 8, 32, 0, 32768),
        ("AGX_64x64_BK64_f16acc", "mul_mm_quant_f16_cm1_f16acc", False, 128, 64, 64, 64, 32, 32, 1, 8, 8, 8, 32, 0, 16384),
        ("AGX_64x16_BK32_s", "mul_mm_quant_f16_cm1_f16acc", False, 128, 64, 16, 32, 16, 16, 1, 8, 8, 8, 32, 0, 5120),
        ("AGX_128x64_BK64_MoE", "mul_mm_id_quant_f16_cm1_f16acc", True, 256, 128, 64, 64, 32, 32, 1, 8, 8, 8, 32, 0, 24832),
        ("AGX_128x32_BK64_MoE", "mul_mm_id_quant_f16_cm1_f16acc", True, 256, 128, 32, 64, 16, 32, 1, 8, 8, 8, 32, 0, 20608),
        ("Intel_Xe1_128x128_BK16", "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 16, 8, 32, 2, 8, 8, 16, 8, 4, 65536),
        ("Intel_Xe2_128x128_BK16", "mul_mm_quant_f16_cm1_f16acc", False, 512, 128, 128, 16, 16, 32, 2, 8, 16, 16, 16, 4, 65536),
    ):
        cfg, sname, is_id = wt[0], wt[1], wt[2]
        if only_moe is not None and is_id != only_moe:
            continue

        def _chk_wt(w=wt) -> str:
            cfg_, sn_, iid_, bs_, bm_, bn_, bk_, wm_, wn_, wmi_, tm_, tn_, tk_, warp_, pad_, bud_ = w
            m_mm, sp = mods[sn_], {0: bs_, 1: bm_, 2: bn_, 3: bk_, 4: wm_, 5: wn_, 6: wmi_, 7: tm_, 8: tn_, 9: tk_, 10: warp_, 11: 0, 12: 8, 13: pad_, 14: 0, **({} if iid_ else {15: 0})}
            wg_b, _ = m_mm.workgroup_memory_bytes(sp)
            require(wg_b <= bud_, wg_bytes=wg_b, budget=bud_)
            nw, ba_len, bb_len = bs_ // warp_, max(bm_ * (bk_ // 2 + pad_), (bs_ // warp_) * (tm_ * tn_ // 2)), bk_ * (bn_ + 2 * pad_)
            mi, kp, ni, zp = z3.BitVec("m_idx", 32), z3.BitVec("k_pair", 32), z3.BitVec("n_idx", 32), (fsmt.fp16_from_float(0.0), fsmt.fp16_from_float(0.0))
            sa = [x.indices[0] for x in SpvSymbolicLifter(m_mm, sp, SymbolicEnv()).lift_function("store_a(", [mi, kp, zp]).wg_accesses if x.kind == "index" and x.var_name == "buf_a"]
            sb = [x.indices[0] for x in SpvSymbolicLifter(m_mm, sp, SymbolicEnv()).lift_function("store_b(", [ni, kp, zp]).wg_accesses if x.kind == "index" and x.var_name == "buf_b_rm"]
            require(bool(sa) and len(sb) == 2, sa_idxs=len(sa), sb_idxs=len(sb))
            prove_or_fail([z3.ULT(mi, bm_), z3.ULT(kp, bk_ // 2), z3.UGE(_as_bv(sa[0], 32), ba_len)])
            prove_or_fail([z3.ULT(ni, bn_), z3.ULT(kp, bk_ // 2), z3.Or(z3.UGE(_as_bv(sb[0], 32), bb_len), z3.UGE(_as_bv(sb[1], 32), bb_len))])
            mem_rm = z3.Array("mem_b4", z3.BitVecSort(32), z3.BitVecSort(8))
            rm_cs = [z3.UGT(_bv32_read(mem_rm, 0), 0), z3.UGT(_bv32_read(mem_rm, 8), 0), z3.ULE(_bv32_read(mem_rm, 8), bn_)] if iid_ else []
            alias_c = 0

            def _chk_e(pcs: dict[str, int], al: int, lv: int) -> None:
                nonlocal alias_c
                tr_m = SpvSymbolicLifter(m_mm, {**sp, 11: al}, SymbolicEnv(push_constants=pcs, pc_fields=PC_MUL_MM_ID if iid_ else PC_MUL_MM, subgroup_size=warp_, num_subgroups=nw, subgroup_id=lv // warp_, subgroup_local_invocation_id=lv % warp_, workgroup_id=(0, 0, 0), local_invocation_id=(lv, 0, 0), symbolic_bindings={4: mem_rm} if iid_ else {}, max_dynamic_iters=4, env_constraints=rm_cs)).lift_entry()
                ok_m, c_m, _ = _check_wg_bounds(tr_m, rm_cs)
                require(not tr_m.loop_truncated and ok_m, aligned=al, lid=lv, **({"issue": "loop_truncated", "loops": tr_m.loop_truncated} if tr_m.loop_truncated else c_m))
                for cm in tr_m.coopmat_events:
                    if cm.storage_class != "Workgroup" or cm.array_len_elems is None:
                        continue
                    if cm.kind == "store" and cm.var_name == "buf_a":
                        alias_c += 1
                    outer, inner = (cm.rows, cm.cols) if cm.layout == CooperativeMatrixLayout.RowMajorKHR else (cm.cols, cm.rows)
                    max_o = _as_bv(cm.base_offset, 32) + z3.BitVecVal(outer - 1, 32) * _as_bv(cm.stride, 32) + z3.BitVecVal((inner // 2 if cm.var_name == "buf_a" else inner) - 1, 32)
                    prove_or_fail([*rm_cs, cm.path_cond, z3.UGE(max_o, z3.BitVecVal(cm.array_len_elems, 32))], aligned=al, lid=lv, coopmat=cm.var_name, arr_len=cm.array_len_elems)

            for al in (0, 1):
                for lv in sorted({0, bs_ // 2, bs_ - 1}):
                    _chk_e(_concrete_mm_pcs(128, 128, bk_, is_id=iid_), al, lv)
            if not iid_:
                _chk_e({**_concrete_mm_pcs(129, 129, bk_, is_id=False), "p.stride_d": 129, "p.padded_N": 129}, 0, bs_ - 1)
                require(alias_c > 0, issue="Expected COOPMAT_STAGE_ALIAS_BUF_A store path when stride_d=129")
            return f"{cfg_}: shmem={wg_b}B <= {bud_}B; helper store_a/store_b exhaustive + sampled entry lid in {{0,bs/2,bs-1}} ALIGNED={{0,1}} + coopmat{(f', alias_stores={alias_c}' if not iid_ else '')} in-bounds"
        results.append(run_check(f"bounds_{cfg}", "bounds", sname, _chk_wt, f"{cfg} bounds failure"))
    return results


def verify_subgroup_portability(mods: dict[str, SpvModule], cpp_text: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    q1_g = _find_host_guard_line(cpp_text, r"device->subgroup_size == 32 && device->subgroup_require_full_support")
    sg16_g = _find_host_guard_line(cpp_text, r"use_subgroups16 = use_subgroups && subgroup_min_size_16")
    for sname in ("mul_mat_vec_q8_0_f32_sg", "mul_mat_vec_q4_k_f32_sg", "mul_mat_vec_iq4_xs_f32_sg", "mul_mat_vec_q1_0_sg", "mul_mat_vec_q1_0_pc_sg", "mul_mat_vec_q2_k_f32_sg", "mul_mat_vec_q3_k_f32_sg", "mul_mat_vec_q5_k_f32_sg", "mul_mat_vec_q6_k_f32_sg", "quantize_q1_0_planes"):
        if sname not in mods:
            continue
        t0, mod, fails = time.monotonic(), mods[sname], {}
        for sg in (16, 32, 64):
            if sname == "quantize_q1_0_planes":
                lane = z3.BitVec("lane", 32)
                tr_q = lift_qp(mod, {0: 8}, lane, sg_size=sg, num_wg=(1, 1, 1), cs=[z3.ULT(lane, sg)])
                oob = [z3.And(z3.ULT(lane, sg), ld.path_cond, z3.UGE(_as_bv(ld.byte_offset, 32), 512)) for ld in tr_q.ssbo_loads(0)]
                ok_o, c_o = _prove_unsat([z3.Or(*oob)]) if oob else (True, {})
                if tr_q.loop_truncated:
                    fails[sg] = {"issue": "loop_truncated", "loops": str(tr_q.loop_truncated)}
                elif not ok_o:
                    fails[sg] = {"issue": "SSBO read past 128-float block", **c_o}
                elif sg != 32:
                    fails[sg] = {"issue": f"SubgroupSize={sg} only covers {4 * sg}/128 elements per block"}
                continue
            sp = {0: sg * 2, 1: 1, 2: 1, **({3: 1, 4: 8} if sname == "mul_mat_vec_q1_0_pc_sg" else {})}
            nc_sg = 32 if "q8_0" in sname else (1024 if "q1_0_pc" in sname else (128 if "q1_0" in sname else 256))
            tr0 = lift_mmv(mod, sp, nc_sg, stride_d=4096, sg_size=sg, num_sg=2, max_iters=16)
            if tr0.loop_truncated or len(tr0.ssbo_stores(2)) != 1:
                fails[sg] = {"issue": "loop_truncated_lane0", "loops": str(tr0.loop_truncated)} if tr0.loop_truncated else {"issue": f"lane 0 produced {len(tr0.ssbo_stores(2))} stores"}
                continue
            la, lb, sgi = z3.BitVec("lane_a", 32), z3.BitVec("lane_b", 32), z3.BitVec("sg_id", 32)
            tr_s = lift_mmv(mod, sp, nc_sg, tid=la, stride_d=4096, sg_size=sg, num_sg=2, sg_id=sgi, lid=sgi * sg + la, max_iters=16, cs=[z3.ULT(la, sg), z3.ULT(sgi, 2)])
            sts = tr_s.ssbo_stores(2)
            if tr_s.loop_truncated or not sts:
                fails[sg] = {"issue": "loop_truncated", "loops": str(tr_s.loop_truncated)} if tr_s.loop_truncated else {"issue": "No SSBO store path reachable"}
                continue
            ew = check_unique_sg_writer(sts, sgi, la, lb, sg, (0, 1), require_writer=True, check_distinct_sgs=True)
            if ew is not None:
                fails[sg] = ew
            elif not tr0.ssbo_loads(0):
                fails[sg] = {"issue": "Loop stride/it_size zero — 0 blocks loaded (infinite loop / dropped work)!"}
        gd = (sg16_g if "q1_0_pc" not in sname else "") if not fails else (q1_g if sname in ("mul_mat_vec_q1_0_pc_sg", "quantize_q1_0_planes") else "")
        ex = bool(fails) and bool(gd) and (32 not in fails) and set(fails).issubset({16, 64})
        st = "PASS" if not fails else ("HOST-GUARDED" if ex else "FAIL")
        det = "Proven portable across SubgroupSize in {16, 32, 64}: 1 writer/subgroup, distinct row offsets, 0 cross-row collisions, 0 loop truncations" if not fails else (f"Requires SubgroupSize=32 (fails only at {sorted(fails)}); host-guarded in ggml-vulkan.cpp" if ex else f"UNGUARDED or supported-subgroup failure at {sorted(fails)}")
        results.append(mk_result(f"subgroup_{sname}", "subgroup", sname, st, det, t0, {str(k): v for k, v in fails.items()}, gd))
    return results


def verify_numeric_hazards(mods: dict[str, SpvModule]) -> list[CheckResult]:
    results: list[CheckResult] = []
    mem_a, mem_b = mem_arrays()
    nan_specs = [
        ("mul_mat_vec_q8_0_f32_sg", "Q8_0", {0: 64, 1: 1, 2: 1}, 256), ("mul_mat_vec_q4_k_f32_sg", "Q4_K", {0: 64, 1: 1, 2: 1}, 256),
        ("mul_mat_vec_q4_k_f32_sg", "Q4_K_c2", {0: 64, 1: 1, 2: 2}, 256), ("mul_mat_vec_q5_k_f32_sg", "Q5_K", {0: 64, 1: 1, 2: 1}, 256),
        ("mul_mat_vec_q5_k_f32_sg", "Q5_K_c2", {0: 64, 1: 1, 2: 2}, 256), ("mul_mat_vec_q2_k_f32_sg", "Q2_K", {0: 64, 1: 1, 2: 1}, 256),
        ("mul_mat_vec_q3_k_f32_sg", "Q3_K", {0: 64, 1: 1, 2: 1}, 256), ("mul_mat_vec_q6_k_f32_sg", "Q6_K", {0: 64, 1: 1, 2: 1}, 256),
    ]
    results.append(run_check("numeric_bitcast_zero_nan_inf", "numeric", ",".join(dict.fromkeys(s for s, *_ in nan_specs)), lambda: f"{check_v2half_bitcasts_no_nan(mods, nan_specs, mem_a, mem_b)} traced OpBitcast->v2half events across 6 zero-i2f shaders (tid=0, NUM_COLS={{1,2}}) proven UNSAT for FP16 NaN/Inf (exp==0x1F)", "NaN/Inf hazard"))

    dag_specs = (
        ("Q8_0(nc=1)", "mul_mat_vec_q8_0_f32_sg", 16376.0, 2.0**-17, 128.0, 1.0, 1, 1, 64, None),
        ("Q4_K(nc=1)", "mul_mat_vec_q4_k_f32_sg", 545.0, 2.0**-24, 1.0, 1.0, 1, 1, 64, None),
        ("Q5_K(nc=1)", "mul_mat_vec_q5_k_f32_sg", 528.0, 2.0**-24, 1.0, 1.0, 1, 1, 64, None),
        ("Q2_K(nc=1)", "mul_mat_vec_q2_k_f32_sg", 2908.0, 2.0**-20, 16.0, 1.0, 1, 1, 64, None),
        ("Q3_K(nc=1)", "mul_mat_vec_q3_k_f32_sg", 2046.0, 2.0**-19, 32.0, 1.0, 1, 1, 64, None),
        ("Q6_K(nc=1)", "mul_mat_vec_q6_k_f32_sg", 32752.0, 2.0**-19, 32.0, 1.0, 1, 1, 64, None),
        ("IQ4_XS(nc=1)", "mul_mat_vec_iq4_xs_f32_sg", 2062.0, 2.0**-19, 16.0, 1.0, 1, 1, 128, None),
        ("Q4_K(nc=2,|dm|<=1)", "mul_mat_vec_q4_k_f32_sg", 8.0, 2.0**-24, 1.0, 1.0, 2, 1, 128, 144),
        ("Q5_K(nc=2,|dm|<=1)", "mul_mat_vec_q5_k_f32_sg", 4.0, 2.0**-24, 1.0, 1.0, 2, 1, 128, 176),
    )

    def _chk_ts() -> str:
        prover, wg_iq_bv = Fp16DagProver(mem_a, alpha_cache=False), struct.unpack("<H", struct.pack("<e", 127.0 / 16.0))[0]
        bv63, dm_one = struct.unpack("<H", struct.pack("<e", 63.0))[0] & 0x7FFF, fsmt.fp16_from_float(1.0)
        fa, fb = z3.FP("dm_scale_fa", z3.Float32()), z3.FP("dm_scale_fb", z3.Float32())
        r16 = fsmt.fp32_to_fp16(fa * fb)
        prove_or_fail([fsmt.fp32_is_finite(fa), fsmt.fp32_is_finite(fb), z3.fpLEQ(z3.fpAbs(fa), fsmt.fp32_from_float(1.0)), z3.fpLEQ(z3.fpAbs(fb), fsmt.fp32_from_float(63.0)), z3.Or(z3.Not(fsmt.fp16_is_finite(r16)), z3.fpGT(z3.fpAbs(r16), fsmt.fp16_from_float(63.0)))], issue="fp32_mul_fp16_scale_lemma_failed")

        def _fconv_dm(e16: z3.FPRef, sf32: z3.FPRef, xcs: tuple[z3.BoolRef, ...]) -> int | None:
            if z3.is_app(sf32) and sf32.decl().kind() == z3.Z3_OP_FPA_MUL and sf32.num_args() == 3:
                for f1, f63 in ((sf32.arg(1), sf32.arg(2)), (sf32.arg(2), sf32.arg(1))):
                    if _prove_unsat([*xcs, z3.Or(z3.Not(fsmt.fp32_is_finite(f1)), z3.fpGT(z3.fpAbs(f1), fsmt.fp32_from_float(1.0)))])[0] and _prove_unsat([*xcs, z3.Or(z3.Not(fsmt.fp32_is_finite(f63)), z3.fpGT(z3.fpAbs(f63), fsmt.fp32_from_float(63.0)))])[0]:
                        return bv63
            return prover.prove_pure_weight_max_bv16(e16, extra_cs=xcs)

        parts: list[str] = []
        for lbl, sn, bc, bf, sden, wmin, ncd, nrd, wgd, dmb in dag_specs:
            b_bv = struct.unpack("<H", struct.pack("<e", bc))[0]
            assert (b_bv & 0x7FFF) < 0x7C00 and struct.unpack("<e", struct.pack("<H", b_bv))[0] == bc
            dm_cs = [c for ri in range(nrd) for off in ((ri * dmb, ri * dmb + 2) if dmb is not None else ()) for dv in [fsmt.bv16_to_fp16(_bv16_read(mem_a, off))] for c in (fsmt.fp16_is_finite(dv), z3.fpLEQ(z3.fpAbs(dv), dm_one))]
            xcs, bmap, acc, peak = tuple(dm_cs), {}, 0, 0.0
            tr = lift_mmv(mods[sn], {0: wgd, 1: nrd, 2: ncd}, 32 if "Q8_0" in lbl else 256, num_sg=(4 if wgd == 128 else 2), batch_b=(256 if ncd > 1 else 0), bindings={0: mem_a, 1: mem_b}, cs=dm_cs)
            for ei, ev in enumerate(tr.float_ops):
                if ev.width != 16 or ev.op not in (("FMul", "FAdd", "FSub", "Fma", "FConvert") if xcs else ("FMul", "FAdd", "FSub", "Fma")):
                    continue
                rl, al = (list(ev.result_val) if isinstance(ev.result_val, tuple) else [ev.result_val]), [list(a) if isinstance(a, tuple) else [a] for a in ev.args]
                for lc, rc in enumerate(rl):
                    pure = not _has_array_prefix(rc, "mem_b1") and not _has_array_prefix(rc, "wg_")
                    if ev.op == "FConvert":
                        if pure:
                            wb = _fconv_dm(rc, al[0][lc] if lc < len(al[0]) else al[0][0], xcs) if xcs else prover.prove_pure_weight_max_bv16(rc, extra_cs=xcs)
                            require(wb is not None, quant=lbl, node=ei, op=ev.op, word_offset=ev.word_offset, issue="fconvert_inf_or_nan")
                            bmap[rc.get_id()] = wb
                    elif pure and not (xcs and ev.op == "Fma"):
                        wb = prover.prove_pure_weight_max_bv16(rc, extra_cs=xcs)
                        require(wb is not None, quant=lbl, node=ei, op=ev.op, word_offset=ev.word_offset, issue="decode_inf_or_nan")
                        bmap[rc.get_id()] = wb
                    else:
                        cbvs = [prover.resolve_child(ce, bmap, b_bv, allow_iq4xs=("IQ4_XS" in lbl), wg_iq4xs_bv=wg_iq_bv, extra_cs=xcs) for ce in [a[lc] for a in al]]
                        require(all(c is not None for c in cbvs), quant=lbl, node=ei, issue="unresolved_child_bound")
                        cabs, cn = prover.prove_1step_lemma(ev.op, tuple(cbvs))  # type: ignore[arg-type]
                        require(cabs is not None, quant=lbl, node=ei, op=ev.op, word_offset=ev.word_offset, **cn)
                        bmap[rc.get_id()], acc, peak = cabs, acc + 1, max(peak, prover.bv16_to_f64(cabs))  # type: ignore[arg-type]
            require(acc > 0, quant=lbl, issue="no_fp16_accum_nodes_checked")
            blo = fsmt.fp16_from_float(bf)
            prove_or_fail([z3.fpNEQ(fsmt.fp16_fma(fsmt.fp16_from_float(wmin / sden), blo, fsmt.fp16_from_float(0.0)) * fsmt.fp16_from_float(sden), blo)], quant=lbl, check="subnormal_floor")
            parts.append(f"{lbl}:|b|<={int(bc)}/peak={peak:.0f}/nodes={acc}/floor={bf:.1e}")
        return "Compiled-DAG Float16 proofs: " + "; ".join(parts)
    results.append(run_check("numeric_two_sided_fp16_bounds", "numeric", ",".join(s for _, s, *_ in dag_specs), _chk_ts, "Two-sided FP16 DAG bound violation"))

    def _chk_i32() -> str:
        for bb in (4, 6, 8):
            stofs = [e for e in lift_mmv(mods["mul_mat_vec_q1_0_pc_sg"], {0: 32, 1: 1, 2: 1, 3: 1, 4: bb}, 1024, stride_d=1, num_sg=1, bindings={0: mem_a, 1: mem_b}).i2f_ops if e.signed]
            require(bool(stofs), B=bb, stofs=0)
            tot = _as_bv(stofs[0].int_val, 32)
            prove_or_fail([z3.Or(tot < z3.BitVecVal(-4096, 32), tot > z3.BitVecVal(4096, 32))], B=bb)
        return "Lifted dot_planes int32 output strictly bounded in [-4096, +4096] per word ([-16384, +16384] per block << INT32_MAX)"
    results.append(run_check("numeric_q1_0_int32_no_overflow", "numeric", "mul_mat_vec_q1_0_pc_sg", _chk_i32, "int32 overflow hazard"))
    return results


_VERIFY_CHUNKS = ("decode_q8_0", "decode_q4_k", "decode_iq4_xs", "decode_q1_0", "decode_ext_k", "bounds_dense", "bounds_moe", "subgroup", "numeric")


def _run_verify_chunk(chunk_name: str, spv_map: dict[str, bytes], cpp_text: str) -> list[dict[str, Any]]:
    mods = {n: parse_spirv_bytes(d) for n, d in spv_map.items()}
    dispatch = {"decode_q8_0": lambda: _verify_q8_0_decode(mods), "decode_q4_k": lambda: _verify_q4_k_decode(mods), "decode_iq4_xs": lambda: _verify_iq4_xs_decode(mods, cpp_text), "decode_q1_0": lambda: _verify_q1_0_decode(mods), "decode_ext_k": lambda: _verify_extended_kquants_decode(mods), "bounds_dense": lambda: verify_bounds_safety(mods, only_moe=False), "bounds_moe": lambda: verify_bounds_safety(mods, only_moe=True), "subgroup": lambda: verify_subgroup_portability(mods, cpp_text), "numeric": lambda: verify_numeric_hazards(mods)}
    if chunk_name not in dispatch:
        raise ValueError(f"Unknown verification chunk: {chunk_name}")
    return [r.to_dict() for r in dispatch[chunk_name]()]


def run_all_verifications(spv_map: dict[str, bytes], repo_root: Path = REPO_ROOT, workers: int = 1) -> list[CheckResult]:
    cpp_p = repo_root / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
    cpp_text = cpp_p.read_text(encoding="utf-8", errors="replace") if cpp_p.is_file() else ""
    w = max(1, min(int(workers), 4))
    if w <= 1:
        mods = {n: parse_spirv_bytes(d) for n, d in spv_map.items()}
        return verify_decode_equivalence(mods, cpp_text) + verify_bounds_safety(mods) + verify_subgroup_portability(mods, cpp_text) + verify_numeric_hazards(mods)
    with concurrent.futures.ProcessPoolExecutor(max_workers=w, mp_context=multiprocessing.get_context("spawn")) as pool:
        return [CheckResult(**item) for fut in [pool.submit(_run_verify_chunk, c, spv_map, cpp_text) for c in _VERIFY_CHUNKS] for item in fut.result()]
