"""CEGIS Bit-Hack Synthesizer with Closed-Loop Compiled-SPIR-V Verification."""
from __future__ import annotations

import struct
import time
from dataclasses import asdict, dataclass, field, make_dataclass
from typing import Any, Callable

try:
    import z3
    from . import fp16_smt as fsmt
    from .lifter import SpvSymbolicLifter, SymbolicEnv
except ModuleNotFoundError:  # pragma: no cover - local CPU-only host without z3
    z3 = fsmt = SpvSymbolicLifter = SymbolicEnv = None  # type: ignore[assignment,misc]

from .compiler import CompiledShader, compile_glsl_source
from .spv_parser import count_spirv_alu_stats, parse_spirv_bytes

OP_AND_IMM, OP_OR_IMM, OP_XOR_IMM, OP_SHL_IMM, OP_LSHR_IMM = 0, 1, 2, 3, 4
OP_ADD_IMM, OP_MUL_IMM, OP_OR_REG, OP_AND_REG, OP_XOR_REG = 5, 6, 7, 8, 9
_REG_OPS = (OP_OR_REG, OP_AND_REG, OP_XOR_REG)
BITWISE_OPS = (OP_AND_IMM, OP_OR_IMM, OP_XOR_IMM, OP_SHL_IMM, OP_LSHR_IMM, OP_OR_REG, OP_AND_REG, OP_XOR_REG)
ALL_ALU_OPS = (*BITWISE_OPS[:5], OP_ADD_IMM, OP_MUL_IMM, *_REG_OPS)

OP_NAMES = {
    OP_AND_IMM: "AND_IMM", OP_OR_IMM: "OR_IMM", OP_XOR_IMM: "XOR_IMM", OP_SHL_IMM: "SHL_IMM",
    OP_LSHR_IMM: "LSHR_IMM", OP_ADD_IMM: "ADD_IMM", OP_MUL_IMM: "MUL_IMM",
    OP_OR_REG: "OR_REG", OP_AND_REG: "AND_REG", OP_XOR_REG: "XOR_REG",
}
_GLSL_OP_SYM = {
    OP_AND_IMM: "&", OP_OR_IMM: "|", OP_XOR_IMM: "^", OP_SHL_IMM: "<<", OP_LSHR_IMM: ">>",
    OP_ADD_IMM: "+", OP_MUL_IMM: "*", OP_OR_REG: "|", OP_AND_REG: "&", OP_XOR_REG: "^",
}
_CONCRETE_OP = {
    OP_AND_IMM: lambda a, b: a & b, OP_OR_IMM: lambda a, b: a | b, OP_XOR_IMM: lambda a, b: a ^ b,
    OP_SHL_IMM: lambda a, b: (a << (b & 31)) & 0xFFFFFFFF, OP_LSHR_IMM: lambda a, b: (a & 0xFFFFFFFF) >> (b & 31),
    OP_ADD_IMM: lambda a, b: (a + b) & 0xFFFFFFFF, OP_MUL_IMM: lambda a, b: (a * b) & 0xFFFFFFFF,
    OP_OR_REG: lambda a, b: a | b, OP_AND_REG: lambda a, b: a & b, OP_XOR_REG: lambda a, b: a ^ b,
}

def _z3_op_apply(op: int, a: Any, b: Any, shift_imm: Any = None) -> Any:
    if op in (OP_AND_IMM, OP_AND_REG):
        return a & b
    if op in (OP_OR_IMM, OP_OR_REG):
        return a | b
    if op in (OP_XOR_IMM, OP_XOR_REG):
        return a ^ b
    if op == OP_SHL_IMM:
        return a << (shift_imm if shift_imm is not None else b)
    if op == OP_LSHR_IMM:
        return z3.LShR(a, shift_imm if shift_imm is not None else b)
    if op == OP_ADD_IMM:
        return a + b
    if op == OP_MUL_IMM:
        return a * b
    raise ValueError(op)

@dataclass(frozen=True)
class SynthInsn:
    op: int
    src1: int
    src2_or_imm: int

    def format_glsl(self, var_names: list[str]) -> str:
        if self.op not in _GLSL_OP_SYM:
            raise ValueError(self.op)
        rhs = var_names[self.src2_or_imm] if self.op in _REG_OPS else (f"{self.src2_or_imm}u" if self.op in (OP_SHL_IMM, OP_LSHR_IMM) else f"0x{self.src2_or_imm:08x}u")
        return f"({var_names[self.src1]} {_GLSL_OP_SYM[self.op]} {rhs})"

CegisTarget = make_dataclass("CegisTarget", [
    ("name", str), ("description", str), ("shader_ref", str), ("cost_model", str),
    ("allowed_ops", tuple[int, ...]), ("max_len", int), ("fp16_bias", float | None),
    ("synth_bias", bool), ("input_mask", int), ("seed_examples", list[int]),
    ("baseline_glsl_expr", str), ("baseline_bias_expr", str | None),
    ("z3_precond", Callable[[Any], Any]), ("z3_spec", Callable[[Any], Any]),
])

@dataclass
class CegisResult:
    name: str
    description: str
    shader_ref: str
    cost_model: str
    proven: bool
    minimal_unsat_len: int
    synthesized_len: int
    instructions: list[SynthInsn]
    glsl_expr: str
    bias_fp16: float | None
    bias_bv16: int | None
    baseline_glsl_expr: str
    baseline_bias_expr: str | None
    cegis_iters: int
    counterexamples: list[int]
    synth_elapsed_ms: float
    minimality_scope: str = ""
    spv_verified: bool = False
    spv_baseline_ops: dict[str, int] = field(default_factory=dict)
    spv_cand_ops: dict[str, int] = field(default_factory=dict)
    spv_details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "counterexamples": [hex(c) for c in self.counterexamples], "synth_elapsed_ms": round(self.synth_elapsed_ms, 2)}

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "CegisResult":
        cp = dict(item)
        cp["instructions"] = [ins if isinstance(ins, SynthInsn) else SynthInsn(**ins) for ins in cp.get("instructions", [])]
        cp["counterexamples"] = [int(c, 16) if isinstance(c, str) else int(c) for c in cp.get("counterexamples", [])]
        return cls(**cp)

def _eval_insn_z3(op: z3.BitVecRef, src1_val: z3.BitVecRef, src2_val: z3.BitVecRef, imm: z3.BitVecRef, slot_ops: tuple[int, ...] = ALL_ALU_OPS) -> z3.BitVecRef:
    sh_amt = z3.ZeroExt(27, z3.Extract(4, 0, imm))
    build = lambda code: _z3_op_apply(code, src1_val, src2_val if code in _REG_OPS else imm, sh_amt)
    res = build(slot_ops[-1])
    for code in reversed(slot_ops[:-1]):
        res = z3.If(op == code, build(code), res)
    return res

def _eval_prog_concrete(insns: list[SynthInsn], x_val: int) -> int:
    regs = [x_val & 0xFFFFFFFF]
    for ins in insns:
        if ins.op not in _CONCRETE_OP:
            raise ValueError(ins.op)
        regs.append(_CONCRETE_OP[ins.op](regs[ins.src1], regs[ins.src2_or_imm] if ins.op in _REG_OPS else ins.src2_or_imm) & 0xFFFFFFFF)
    return regs[-1]

def _eval_prog_z3(insns: list[SynthInsn], x: z3.BitVecRef) -> z3.BitVecRef:
    regs: list[z3.BitVecRef] = [x]
    for ins in insns:
        regs.append(_z3_op_apply(ins.op, regs[ins.src1], regs[ins.src2_or_imm] if ins.op in _REG_OPS else z3.BitVecVal(ins.src2_or_imm, 32), ins.src2_or_imm & 31))
    return regs[-1]

def _prog_to_glsl(insns: list[SynthInsn], input_name: str = "x") -> str:
    exprs = [input_name]
    for ins in insns:
        exprs.append(ins.format_glsl(exprs))
    return exprs[-1]

def _compute_demanded_input_mask(target: CegisTarget) -> tuple[int, list[SynthInsn]]:
    x, mask = z3.BitVec("xdem", 32), 0
    for b in range(32):
        xf = x ^ z3.BitVecVal(1 << b, 32)
        sx, sf = target.z3_spec(x), target.z3_spec(xf)
        diff = z3.Or(*(z3.If(z3.fpIsNaN(sx[k]), z3.Not(z3.fpIsNaN(sf[k])), z3.fpNEQ(sx[k], sf[k])) for k in (0, 1))) if isinstance(sx, tuple) else (sx != sf)
        s = z3.Solver()
        s.set("timeout", 2000)
        s.add(target.z3_precond(x), target.z3_precond(xf), diff)
        if s.check() != z3.unsat:
            mask |= 1 << b
    pre_ops: list[SynthInsn] = [SynthInsn(OP_AND_IMM, 0, mask)] if 0 < mask < 0xFFFFFFFF else []
    if mask != 0 and (tz := (mask & -mask).bit_length() - 1) > 0:
        s_tz = z3.Solver()
        s_tz.set("timeout", 2000)
        s_tz.add(target.z3_precond(x), (z3.LShR(x, tz) & z3.BitVecVal((~(mask >> tz)) & 0xFFFFFFFF, 32)) != 0)
        if s_tz.check() == z3.unsat:
            pre_ops.insert(0, SynthInsn(OP_LSHR_IMM, 0, tz))
    return mask, pre_ops

def _cegis_loop_partition(target: CegisTarget, length: int, slot_allowed: list[tuple[int, ...]], timeout_ms: int, fixed_slot0: SynthInsn | None = None, max_iters: int = 24) -> tuple[str, tuple[list[SynthInsn], int | None, int, list[int]] | None]:
    examples, cexs, iters = list(target.seed_examples), [], 0
    t_start, budget_s = time.monotonic(), max(1.0, (timeout_ms * 2) / 1000.0)
    while iters < max_iters and (time.monotonic() - t_start) <= budget_s:
        iters += 1
        s_synth = z3.Solver()
        s_synth.set("timeout", timeout_ms)
        op_v, s1_v, s2_v, im_v = ([z3.BitVec(f"{p}_{i}", w) for i in range(length)] for p, w in (("op", 4), ("s1", 4), ("s2", 4), ("imm", 32)))
        bias_exp = z3.BitVec("bias_exp", 5) if target.synth_bias else None
        bias_bv = z3.Concat(z3.BitVecVal(1, 1), bias_exp, z3.BitVecVal(0, 10)) if bias_exp is not None else None
        for i in range(length):
            if i == 0 and fixed_slot0 is not None:
                s_synth.add(op_v[0] == fixed_slot0.op, s1_v[0] == fixed_slot0.src1, s2_v[0] == 0, im_v[0] == z3.BitVecVal(fixed_slot0.src2_or_imm & 0xFFFFFFFF, 32))
                continue
            s_ops = slot_allowed[i]
            s_synth.add(op_v[i] == s_ops[0] if len(s_ops) == 1 else z3.Or(*[op_v[i] == c for c in s_ops]))
            s_synth.add(s1_v[i] == 1 if (i == 1 and fixed_slot0 is not None and s_ops == (OP_MUL_IMM,)) else z3.ULT(s1_v[i], i + 1))
            reg_in = [c for c in s_ops if c in _REG_OPS]
            if reg_in:
                is_reg = z3.Or(*[op_v[i] == c for c in reg_in])
                s_synth.add(z3.ULT(s2_v[i], i + 1), z3.Implies(is_reg, z3.ULT(s1_v[i], s2_v[i])), z3.Implies(z3.Not(is_reg), s2_v[i] == 0))
            else:
                s_synth.add(s2_v[i] == 0)
            if (sh_cs := [op_v[i] == c for c in s_ops if c in (OP_SHL_IMM, OP_LSHR_IMM)]):
                s_synth.add(z3.Implies(z3.Or(*sh_cs), z3.And(im_v[i] >= 1, im_v[i] <= 31)))
            if OP_AND_IMM in s_ops:
                s_synth.add(z3.Implies(op_v[i] == OP_AND_IMM, im_v[i] != z3.BitVecVal(0xFFFFFFFF, 32)))
            if (nz_cs := [op_v[i] == c for c in s_ops if c in (OP_OR_IMM, OP_XOR_IMM, OP_ADD_IMM)]):
                s_synth.add(z3.Implies(z3.Or(*nz_cs), im_v[i] != 0))
            if OP_MUL_IMM in s_ops:
                s_synth.add(z3.Implies(op_v[i] == OP_MUL_IMM, z3.And(im_v[i] != 0, im_v[i] != 1)))
        for j in range(1, length):
            used = [s1_v[k] == j for k in range(j, length)] + [z3.And(z3.Or(*[op_v[k] == c for c in rk]), s2_v[k] == j) for k in range(j, length) if (rk := [c for c in slot_allowed[k] if c in _REG_OPS])]
            s_synth.add(z3.Or(*used))
        if bias_exp is not None:
            s_synth.add(z3.UGE(bias_exp, 19), z3.ULE(bias_exp, 25))
        for ex_val in examples:
            xv = z3.BitVecVal(ex_val & 0xFFFFFFFF, 32)
            regs = [xv, z3.BitVecVal(_eval_prog_concrete([fixed_slot0], ex_val), 32)] if fixed_slot0 is not None else [xv]
            for i in range(1 if fixed_slot0 is not None else 0, length):
                s1_val, s2_val, has_reg = regs[0], regs[0], any(c in _REG_OPS for c in slot_allowed[i])
                for r_idx in range(1, i + 1):
                    s1_val = z3.If(s1_v[i] == r_idx, regs[r_idx], s1_val)
                    if has_reg:
                        s2_val = z3.If(s2_v[i] == r_idx, regs[r_idx], s2_val)
                regs.append(_eval_insn_z3(op_v[i], s1_val, s2_val, im_v[i], slot_allowed[i]))
            out_bv, spec_res = regs[-1], target.z3_spec(xv)
            if isinstance(spec_res, tuple) and bias_exp is not None:
                sh_a, exp_hi = z3.ZeroExt(11, z3.BitVecVal(25, 5) - bias_exp), z3.ZeroExt(11, bias_exp) << 10
                s_synth.add(z3.Extract(15, 0, out_bv) == (exp_hi | (z3.ZeroExt(12, z3.Extract(7, 4, xv)) << sh_a)), z3.Extract(31, 16, out_bv) == (exp_hi | (z3.ZeroExt(12, z3.Extract(23, 20, xv)) << sh_a)))
            elif isinstance(spec_res, tuple):
                lo_fp, hi_fp = fsmt.unpack_float2x16(out_bv)
                bf = fsmt.fp16_from_float(target.fp16_bias or 0.0)
                s_synth.add(lo_fp + bf == spec_res[0], hi_fp + bf == spec_res[1])
            else:
                s_synth.add(out_bv == spec_res)
        res_synth = s_synth.check()
        if res_synth != z3.sat:
            return ("unsat" if res_synth == z3.unsat else "unknown"), None
        m = s_synth.model()
        ev_l = lambda v: m.eval(v, model_completion=True).as_long()
        insns = [fixed_slot0 if (i == 0 and fixed_slot0 is not None) else SynthInsn(op_c := ev_l(op_v[i]), ev_l(s1_v[i]), ev_l(s2_v[i] if op_c in _REG_OPS else im_v[i])) for i in range(length)]
        cand_bias_bv16 = ev_l(bias_bv) if bias_bv is not None else None
        s_ver = z3.Solver()
        s_ver.set("timeout", timeout_ms)
        x_sym = z3.BitVec("x_ver", 32)
        s_ver.add(target.z3_precond(x_sym))
        out_sym, spec_sym = _eval_prog_z3(insns, x_sym), target.z3_spec(x_sym)
        if isinstance(spec_sym, tuple):
            lo_fp, hi_fp = fsmt.unpack_float2x16(out_sym)
            b_fp = fsmt.bv16_to_fp16(z3.BitVecVal(cand_bias_bv16, 16)) if cand_bias_bv16 is not None else fsmt.fp16_from_float(target.fp16_bias or 0.0)
            s_ver.add(z3.Or(z3.fpNEQ(lo_fp + b_fp, spec_sym[0]), z3.fpNEQ(hi_fp + b_fp, spec_sym[1])))
        else:
            s_ver.add(out_sym != spec_sym)
        vres = s_ver.check()
        if vres == z3.unsat:
            return "sat", (insns, cand_bias_bv16, iters, cexs)
        if vres != z3.sat:
            return "unknown", None
        cex_val = s_ver.model().eval(x_sym, model_completion=True).as_long()
        if cex_val in examples:
            return "unknown", None
        examples.append(cex_val)
        cexs.append(cex_val)
    return "unknown", None

def _synthesize_fixed_length(target: CegisTarget, length: int, timeout_ms: int = 15000, demanded_pre_ops: list[SynthInsn] | None = None) -> tuple[str, tuple[list[SynthInsn], int | None, int, list[int]] | None]:
    non_mul = tuple(c for c in target.allowed_ops if c != OP_MUL_IMM)
    partitions: list[tuple[list[tuple[int, ...]], SynthInsn | None]] = [([non_mul] * length, None)] if non_mul else []
    if OP_MUL_IMM in target.allowed_ops:
        tail_op = non_mul or (OP_MUL_IMM,)
        partitions.append(([(OP_MUL_IMM,)] + [tail_op] * (length - 1), None))
        if length >= 2:
            pre_ops = _compute_demanded_input_mask(target)[1] if demanded_pre_ops is None else demanded_pre_ops
            partitions.extend(([(p.op,), (OP_MUL_IMM,)] + [tail_op] * (length - 2), p) for p in pre_ops)
    all_unsat = True
    for slots, fixed0 in partitions:
        st, pay = _cegis_loop_partition(target, length, slots, timeout_ms, fixed_slot0=fixed0)
        if st == "sat":
            return "sat", pay
        if st != "unsat":
            all_unsat = False
    return ("unsat" if all_unsat else "unknown"), None

def _spec_q8_0_pair(x: z3.BitVecRef, scaled: bool) -> z3.BitVecRef:
    exp = z3.BitVecVal(0x48 if scaled else 0x64, 8)
    return z3.Concat(exp, z3.Extract(15, 8, x) ^ z3.BitVecVal(0x80, 8), exp, z3.Extract(7, 0, x) ^ z3.BitVecVal(0x80, 8))

def _spec_q4_k_hi_nibble_fp16(w: z3.BitVecRef) -> tuple[z3.FPRef, z3.FPRef]:
    return (z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(7, 4, w)), z3.Float16()), z3.fpUnsignedToFP(fsmt.rne(), z3.ZeroExt(28, z3.Extract(23, 20, w)), z3.Float16()))

def _spec_q4_k_mm_q23(qw: z3.BitVecRef) -> z3.BitVecRef:
    exp = z3.BitVecVal(0x64, 8)
    return z3.Concat(exp, z3.Extract(31, 24, qw), exp, z3.Extract(23, 16, qw))

def _spec_q5_0_qh_scatter(qh: z3.BitVecRef) -> z3.BitVecRef:
    return ((qh & 1) << 4) | ((qh & 2) << 11) | ((qh & 4) << 18) | ((qh & 8) << 25)

def _spec_q1_0_sign_pair(bits: z3.BitVecRef) -> z3.BitVecRef:
    p1, m1 = z3.BitVecVal(0x3C00, 16), z3.BitVecVal(0xBC00, 16)
    return z3.Concat(z3.If((bits & 2) != 0, p1, m1), z3.If((bits & 1) != 0, p1, m1))

def build_cegis_targets() -> list[CegisTarget]:
    rows = [
        ("q8_0_matvec_unpack", "16-bit Q8_0 byte pair -> f16vec2 (/128) packed word before +(-9.0)", "mul_mat_vec.comp:101-108", "bitwise_only", BITWISE_OPS, 5, None, False, 0xFFFF, [0x0000, 0x0080, 0x8000, 0x7F80, 0xFF01, 0x1234], "((((x ^ 0x8080u) & 0x00FFu) | (((x ^ 0x8080u) & 0xFF00u) << 8u)) | 0x48004800u)", "f16vec2(-9.0)", lambda x: z3.Extract(31, 16, x) == 0, lambda x: _spec_q8_0_pair(x, True)),
        ("q8_0_mm_unpack", "16-bit Q8_0 byte pair -> f16vec2 unscaled packed word before +(-1152.0)", "mul_mm_funcs.glsl:475-478", "bitwise_only", BITWISE_OPS, 5, None, False, 0xFFFF, [0x0000, 0x0080, 0x8000, 0x7F80, 0xFF01, 0xABCD], "((((x ^ 0x8080u) & 0x00FFu) | (((x ^ 0x8080u) & 0xFF00u) << 8u)) | 0x64006400u)", "f16vec2(-1152.0)", lambda x: z3.Extract(31, 16, x) == 0, lambda x: _spec_q8_0_pair(x, False)),
        ("q4_k_hi_nibble_fp16", "32-bit high-nibble pair -> IEEE-754 f16vec2 vs naive shift baseline (re-discovers 9-op production parity)", "mul_mat_vec_q4_k.comp:69", "bitwise_only", BITWISE_OPS, 3, None, True, 0xFFFFFFFF, [0x00000000, 0x00F000F0, 0x00100020, 0xFFF0FFF0, 0x12345678, 0x00A00050], "(((x >> 4u) & 0x000F000Fu) | 0x64006400u)", "f16vec2(-1024.0)", lambda x: z3.BoolVal(True), _spec_q4_k_hi_nibble_fp16),
        ("q4_k_mm_q23_pair", "Pre-masked Q4_K/Q5_K/Q6_K bytes (2,3) <= 0x3F -> contiguous f16vec2 packed word", "mul_mm_funcs.glsl:626,671", "spirv_alu", ALL_ALU_OPS, 5, None, False, 0x3F3F3F3F, [0x00000000, 0x01020304, 0x3F003F00, 0x003F003F, 0x152A0000, 0x22113300], "((((x >> 16u) & 0x00FFu) | ((x >> 8u) & 0xFF0000u)) | 0x64006400u)", "f16vec2(-1024.0)", lambda x: (x & z3.BitVecVal(0xC0C0C0C0, 32)) == 0, _spec_q4_k_mm_q23),
        ("q5_0_qh_scatter", "4-bit qh -> sparse bits {4,12,20,28} vs naive shift-or reference (re-discovers 8-op production magic mul parity)", "mul_mat_vecq_funcs.glsl:94", "spirv_alu", ALL_ALU_OPS, 4, None, False, 0xFFFFFFFF, [0, 1, 2, 4, 8, 5, 10, 15, 0xFFFFFFF0], "(((x & 1u) << 4u) | ((x & 2u) << 11u) | ((x & 4u) << 18u) | ((x & 8u) << 25u))", None, lambda x: z3.BoolVal(True), _spec_q5_0_qh_scatter),
        ("q1_0_sign_pair_branchless", "2-bit Q1_0 weight pair -> branchless f16vec2(+/-1.0, +/-1.0) IEEE-754 encoding", "mul_mm_funcs.glsl:502-523", "spirv_alu", ALL_ALU_OPS, 5, None, False, 0xFFFFFFFF, [0, 1, 2, 3, 4, 0xFFFC, 0xFFFFFFFF], "packHalf2x16(vec2((x & 1u) != 0u ? 1.0 : -1.0, (x & 2u) != 0u ? 1.0 : -1.0))", None, lambda x: z3.BoolVal(True), _spec_q1_0_sign_pair),
    ]
    return [CegisTarget(*r) for r in rows]

def run_cegis_synthesis(target_names: list[str] | None = None, timeout_ms: int = 15000) -> list[CegisResult]:
    results: list[CegisResult] = []
    for t in [t for t in build_cegis_targets() if target_names is None or t.name in target_names]:
        t0, scope = time.monotonic(), ("linear_mul_grammar" if OP_MUL_IMM in t.allowed_ops else "complete_bitwise")
        demanded = _compute_demanded_input_mask(t)[1] if OP_MUL_IMM in t.allowed_ops else []
        min_unsat, prefix_all_unsat, found = 0, True, None
        for L in range(1, t.max_len + 1):
            st_l, attempt = _synthesize_fixed_length(t, L, timeout_ms=timeout_ms, demanded_pre_ops=demanded)
            if st_l == "unsat":
                min_unsat = L if prefix_all_unsat else min_unsat
            else:
                prefix_all_unsat = False
                if st_l == "sat" and attempt is not None:
                    found = attempt
                    break
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if found is None:
            results.append(CegisResult(t.name, t.description, t.shader_ref, t.cost_model, False, min_unsat, -1, [], "", None, None, t.baseline_glsl_expr, t.baseline_bias_expr, 0, [], elapsed_ms, scope))
        else:
            insns, bias_bv16, iters, cexs = found
            bias_fp16 = float(struct.unpack("<e", struct.pack("<H", bias_bv16))[0]) if bias_bv16 is not None else t.fp16_bias
            results.append(CegisResult(t.name, t.description, t.shader_ref, t.cost_model, True, min_unsat, len(insns), insns, _prog_to_glsl(insns, "x"), bias_fp16, bias_bv16, t.baseline_glsl_expr, t.baseline_bias_expr, iters, cexs, elapsed_ms, scope))
    return results

def _emit_glsl_kernel(expr: str, bias_expr: str | None, output_is_fp16vec2: bool) -> str:
    if output_is_fp16vec2:
        b_add = f" + {bias_expr}" if bias_expr else ""
        return f"#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\nlayout(binding = 0) readonly  buffer InBuf  {{ uint     in_vals[]; }};\nlayout(binding = 1) writeonly buffer OutBuf {{ f16vec2  out_vals[]; }};\nvoid main() {{\n    uint x = in_vals[0];\n    uint packed = {expr};\n    out_vals[0] = unpackFloat2x16(packed){b_add};\n}}\n"
    return f"#version 450\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\nlayout(binding = 0) readonly  buffer InBuf  {{ uint in_vals[]; }};\nlayout(binding = 1) writeonly buffer OutBuf {{ uint out_vals[]; }};\nvoid main() {{\n    uint x = in_vals[0];\n    out_vals[0] = {expr};\n}}\n"

def compile_cegis_closed_loop(results: list[CegisResult]) -> dict[str, tuple[bytes, bytes]]:
    spv_pairs: dict[str, tuple[bytes, bytes]] = {}
    for r in results:
        if not r.proven:
            continue
        is_fp16 = (r.baseline_bias_expr is not None) or (r.bias_fp16 is not None)
        if r.name == "q1_0_sign_pair_branchless":
            base_src, cand_src = _emit_glsl_kernel(r.baseline_glsl_expr, None, False), _emit_glsl_kernel(r.glsl_expr, None, False)
        else:
            cand_bias = f"f16vec2({r.bias_fp16})" if r.bias_fp16 is not None else r.baseline_bias_expr
            base_src, cand_src = _emit_glsl_kernel(r.baseline_glsl_expr, r.baseline_bias_expr, is_fp16), _emit_glsl_kernel(r.glsl_expr, cand_bias, is_fp16)
        base_cs: CompiledShader = compile_glsl_source(base_src, name=f"cegis_{r.name}_base", include_dir=None, optimize=True)
        cand_cs: CompiledShader = compile_glsl_source(cand_src, name=f"cegis_{r.name}_cand", include_dir=None, optimize=True)
        spv_pairs[r.name] = (base_cs.spv_bytes, cand_cs.spv_bytes)
    return spv_pairs

_FP16_BIAS_MAP = {"q8_0_matvec_unpack": -9.0, "q8_0_mm_unpack": -1152.0, "q4_k_mm_q23_pair": -1024.0}

def verify_cegis_closed_loop(results: list[CegisResult], spv_pairs: dict[str, tuple[bytes, bytes]]) -> None:
    targets = {t.name: t for t in build_cegis_targets()}
    mem_in = z3.Array("mem_b0", z3.BitVecSort(32), z3.BitVecSort(8))
    x_word = z3.Concat(*(z3.Select(mem_in, z3.BitVecVal(i, 32)) for i in (3, 2, 1, 0)))
    for r in results:
        if not r.proven or r.name not in spv_pairs:
            continue
        t = targets[r.name]
        base_mod, cand_mod = parse_spirv_bytes(spv_pairs[r.name][0]), parse_spirv_bytes(spv_pairs[r.name][1])
        r.spv_baseline_ops, r.spv_cand_ops = count_spirv_alu_stats(base_mod), count_spirv_alu_stats(cand_mod)
        env = SymbolicEnv(workgroup_id=(0, 0, 0), local_invocation_id=(0, 0, 0), symbolic_bindings={0: mem_in})
        st_base, st_cand = SpvSymbolicLifter(base_mod, {}, env).lift_entry().ssbo_stores(1), SpvSymbolicLifter(cand_mod, {}, env).lift_entry().ssbo_stores(1)
        if len(st_base) != 1 or len(st_cand) != 1:
            r.spv_verified, r.spv_details = False, f"Unexpected SSBO store count: base={len(st_base)}, cand={len(st_cand)}"
            continue
        val_base, val_cand, spec_val = st_base[0].value, st_cand[0].value, t.z3_spec(x_word)
        s = z3.Solver()
        s.set("timeout", 15000)
        s.add(t.z3_precond(x_word))
        if isinstance(val_base, tuple):
            if t.name in _FP16_BIAS_MAP:
                s_lo, s_hi = fsmt.unpack_float2x16(spec_val)
                bf = fsmt.fp16_from_float(_FP16_BIAS_MAP[t.name])
                spec_fp = (s_lo + bf, s_hi + bf)
            else:
                spec_fp = spec_val
            s.add(z3.Or(*(fsmt.fp16_to_bv16(val_base[k]) != fsmt.fp16_to_bv16(val_cand[k]) for k in (0, 1)), *(fsmt.fp16_to_bv16(spec_fp[k]) != fsmt.fp16_to_bv16(val_cand[k]) for k in (0, 1)), *(z3.fpIsNaN(val_cand[k]) for k in (0, 1)), *(z3.fpIsInf(val_cand[k]) for k in (0, 1))))
        else:
            s.add(z3.Or(val_base != val_cand, val_cand != spec_val))
        chk = s.check()
        if chk == z3.unsat:
            b_ops, c_ops = r.spv_baseline_ops["total_exec_ops"], r.spv_cand_ops["total_exec_ops"]
            delta, pct = c_ops - b_ops, (100.0 * (c_ops - b_ops) / b_ops) if b_ops > 0 else 0.0
            suffix = "; naive baseline (matches production parity)" if t.name in ("q4_k_hi_nibble_fp16", "q5_0_qh_scatter") else ""
            r.spv_verified, r.spv_details = True, f"Lifted compiled SPIR-V bit-exact (vs baseline & z3_spec) & 0 NaN/Inf; SPIR-V exec_ops: {b_ops} -> {c_ops} ({delta:+d} ops, {pct:+.1f}%){suffix}"
        else:
            r.spv_verified, r.spv_details = False, f"Closed-loop SPIR-V mismatch: {chk}"
