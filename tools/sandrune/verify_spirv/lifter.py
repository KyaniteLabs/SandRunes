"""Compiled-SPIR-V SSA + Memory Lifter to Z3 SMT."""
from __future__ import annotations

import copy
import struct
from dataclasses import dataclass, field, make_dataclass
from typing import Any

import z3

from . import fp16_smt as fsmt
from .spv_constants import BuiltIn, GLSLstd450, Op, StorageClass
from .spv_parser import SpvFunction, SpvInstruction, SpvModule, SpvType

def _is_z3(v: Any) -> bool:
    return isinstance(v, z3.AstRef)

def _as_bv(v: Any, width: int = 32, *, signed: bool = False) -> z3.BitVecRef:
    if isinstance(v, z3.BitVecRef):
        if v.size() == width:
            return v
        return (z3.SignExt if signed else z3.ZeroExt)(width - v.size(), v) if v.size() < width else z3.Extract(width - 1, 0, v)
    if isinstance(v, z3.BoolRef):
        return z3.If(v, z3.BitVecVal(1, width), z3.BitVecVal(0, width))
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, width)
    if isinstance(v, int):
        return z3.BitVecVal(v & ((1 << width) - 1), width)
    raise TypeError(f"Cannot convert {type(v).__name__} ({v!r}) to BitVec({width})")

def _as_sbv(v: Any, width: int = 32) -> z3.BitVecRef:
    return _as_bv(v, width, signed=True)

def _as_bool(v: Any) -> z3.BoolRef:
    if isinstance(v, z3.BoolRef):
        return v
    if isinstance(v, (bool, int)):
        return z3.BoolVal(bool(v))
    if isinstance(v, z3.BitVecRef):
        return v != 0
    raise TypeError(f"Cannot convert {type(v).__name__} to Bool")

def _try_concrete_int(v: Any) -> int | None:
    if isinstance(v, (bool, int)):
        return int(v)
    if isinstance(v, z3.BitVecNumRef):
        return v.as_long()
    if isinstance(v, z3.BitVecRef):
        s = z3.simplify(v)
        return s.as_long() if isinstance(s, z3.BitVecNumRef) else None
    return None

def _try_concrete_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, z3.BoolRef):
        s = z3.simplify(v)
        return True if z3.is_true(s) else (False if z3.is_false(s) else None)
    return None

def _ite_merge(cond: z3.BoolRef, a: Any, b: Any) -> Any:
    if a is b:
        return a
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        res = [_ite_merge(cond, x, y) for x, y in zip(a, b)]
        return tuple(res) if isinstance(a, tuple) else res
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _ite_merge(cond, a[k], b[k]) for k in set(a) & set(b)}
    if a is None or b is None:
        return a if b is None else b
    if isinstance(a, bool) and isinstance(b, bool):
        return z3.BoolVal(a) if a == b else z3.If(cond, z3.BoolVal(a), z3.BoolVal(b))
    if isinstance(a, int) and isinstance(b, int):
        return a if a == b else z3.If(cond, z3.BitVecVal(a, 32), z3.BitVecVal(b, 32))
    if isinstance(a, float) and isinstance(b, float):
        return a if a == b else z3.If(cond, fsmt.fp32_from_float(a), fsmt.fp32_from_float(b))
    if _is_z3(a) or _is_z3(b):
        if isinstance(a, z3.BoolRef) or isinstance(b, z3.BoolRef):
            return z3.If(cond, _as_bool(a), _as_bool(b))
        if isinstance(a, z3.BitVecRef) or isinstance(b, z3.BitVecRef):
            w = a.size() if isinstance(a, z3.BitVecRef) else b.size()
            return z3.If(cond, _as_bv(a, w), _as_bv(b, w))
        if isinstance(a, z3.FPRef) or isinstance(b, z3.FPRef):
            sort = a.sort() if isinstance(a, z3.FPRef) else b.sort()
            mk = fsmt.fp16_from_float if sort == z3.Float16() else fsmt.fp32_from_float
            return z3.If(cond, a if isinstance(a, z3.FPRef) else mk(a), b if isinstance(b, z3.FPRef) else mk(b))
        if isinstance(a, z3.ArrayRef) and isinstance(b, z3.ArrayRef):
            return z3.If(cond, a, b)
    return a

PointerRef = make_dataclass("PointerRef", [
    ("storage_class", int), ("var_id", int), ("var_name", str), ("pointee_type_id", int),
    ("binding", int | None, None), ("byte_offset", Any, 0), ("index_path", tuple[Any, ...], ()),
], frozen=True)
MemAccess = make_dataclass("MemAccess", [
    ("kind", str), ("storage_class", str), ("var_name", str), ("binding", int | None),
    ("byte_offset", Any), ("elem_bytes", int), ("indices", tuple[Any, ...]), ("array_dims", tuple[int, ...]),
    ("value", Any), ("path_cond", z3.BoolRef), ("word_offset", int), ("ssa_id", int | None),
    ("write_id", int, -1), ("barrier_epoch", int, 0),
], frozen=True)
BitcastEvent = make_dataclass("BitcastEvent", [
    ("word_offset", int), ("ssa_id", int), ("src_bv32", Any), ("dst_type_desc", str), ("result_val", Any), ("path_cond", z3.BoolRef),
], frozen=True)
FloatOpEvent = make_dataclass("FloatOpEvent", [
    ("op", str), ("word_offset", int), ("ssa_id", int), ("width", int), ("args", tuple[Any, ...]), ("result_val", Any), ("path_cond", z3.BoolRef),
], frozen=True)
IntToFloatEvent = make_dataclass("IntToFloatEvent", [
    ("signed", bool), ("word_offset", int), ("ssa_id", int), ("int_val", Any), ("result_val", Any), ("path_cond", z3.BoolRef),
], frozen=True)
CoopMatEvent = make_dataclass("CoopMatEvent", [
    ("kind", str), ("var_name", str), ("storage_class", str), ("base_offset", Any), ("stride", Any),
    ("layout", int), ("rows", int), ("cols", int), ("elem_bytes", int), ("array_len_elems", int | None),
    ("path_cond", z3.BoolRef), ("word_offset", int),
], frozen=True)

@dataclass
class SymbolicEnv:
    """Execution environment configuration for lifting a compiled SPIR-V module."""
    push_constants: dict[Any, Any] = field(default_factory=dict)
    pc_fields: tuple[str, ...] = ()
    builtins: dict[int, Any] = field(default_factory=dict)
    subgroup_size: Any = 32
    num_subgroups: Any = 1
    subgroup_id: Any = 0
    subgroup_local_invocation_id: Any = 0
    workgroup_id: tuple[Any, Any, Any] = (0, 0, 0)
    local_invocation_id: tuple[Any, Any, Any] = (0, 0, 0)
    num_workgroups: tuple[Any, Any, Any] = (1, 1, 1)
    max_dynamic_iters: int = 1
    max_unroll_iters: int = 512
    fp32_as_z3: bool = True
    symbolic_bindings: dict[int, z3.ArrayRef] = field(default_factory=dict)
    env_constraints: list[z3.BoolRef] = field(default_factory=list)
    subgroup_fmax_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_iadd_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_ballot_overrides: dict[int, Any] = field(default_factory=dict)
    subgroup_shuffle_xor_overrides: dict[int | tuple[int, int], Any] = field(default_factory=dict)
    wg_barrier_mem_overrides: dict[int, dict[tuple[str, tuple[int, ...]], Any]] = field(default_factory=dict)

    def builtin_value(self, builtin_code: int, local_size: tuple[int, int, int]) -> Any:
        if builtin_code in self.builtins:
            return self.builtins[builtin_code]
        if builtin_code == BuiltIn.GlobalInvocationId:
            return tuple(_as_bv(self.workgroup_id[i], 32) * _as_bv(local_size[i], 32) + _as_bv(self.local_invocation_id[i], 32) for i in range(3))
        table = {
            BuiltIn.WorkgroupSize: local_size, BuiltIn.WorkgroupId: self.workgroup_id,
            BuiltIn.LocalInvocationId: self.local_invocation_id, BuiltIn.NumWorkgroups: self.num_workgroups,
            BuiltIn.SubgroupSize: self.subgroup_size, BuiltIn.NumSubgroups: self.num_subgroups,
            BuiltIn.SubgroupId: self.subgroup_id, BuiltIn.SubgroupLocalInvocationId: self.subgroup_local_invocation_id,
            BuiltIn.LocalInvocationIndex: self.local_invocation_id[0],
        }
        if builtin_code in table:
            return table[builtin_code]
        raise KeyError(f"Unsupported BuiltIn {builtin_code}")

@dataclass
class ExecState:
    ssa: dict[int, Any]
    local_mem: dict[int, Any]
    wg_mem: dict[int, dict[tuple[int, ...], Any]]
    wg_sym_arrays: dict[int, z3.ArrayRef]
    binding_writes: dict[int, list[MemAccess]]
    path_cond: z3.BoolRef
    barrier_epoch: int = 0
    shuffle_xor_occ: dict[int, int] = field(default_factory=dict)

    def clone(self, new_cond: z3.BoolRef | None = None) -> "ExecState":
        return ExecState(
            dict(self.ssa), copy.deepcopy(self.local_mem),
            {k: dict(v) for k, v in self.wg_mem.items()}, dict(self.wg_sym_arrays),
            {k: list(v) for k, v in self.binding_writes.items()},
            self.path_cond if new_cond is None else new_cond, self.barrier_epoch, dict(self.shuffle_xor_occ),
        )

@dataclass
class LiftTrace:
    module: SpvModule
    spec_values: dict[int, int]
    const_env: dict[int, Any]
    mem_accesses: list[MemAccess] = field(default_factory=list)
    wg_accesses: list[MemAccess] = field(default_factory=list)
    bitcasts: list[BitcastEvent] = field(default_factory=list)
    float_ops: list[FloatOpEvent] = field(default_factory=list)
    i2f_ops: list[IntToFloatEvent] = field(default_factory=list)
    coopmat_events: list[CoopMatEvent] = field(default_factory=list)
    subgroup_events: list[tuple[str, Any, z3.BoolRef]] = field(default_factory=list)
    barrier_events: list[tuple[int, int]] = field(default_factory=list)
    loop_truncated: list[tuple[int, int, str]] = field(default_factory=list)
    final_states: list[tuple[ExecState, Any]] = field(default_factory=list)

    def ssbo_stores(self, binding: int) -> list[MemAccess]:
        out = [w for st, _ in self.final_states for w in st.binding_writes.get(binding, [])]
        return out if out else [m for m in self.mem_accesses if m.kind == "store" and m.binding == binding]

    def ssbo_loads(self, binding: int) -> list[MemAccess]:
        return [m for m in self.mem_accesses if m.kind == "load" and m.binding == binding]

_INT_BINOP_CONCRETE = {
    Op.IAdd: lambda ux, uy, w, m: (ux + uy) & m, Op.ISub: lambda ux, uy, w, m: (ux - uy) & m,
    Op.IMul: lambda ux, uy, w, m: (ux * uy) & m, Op.UDiv: lambda ux, uy, w, m: (ux // uy) if uy else 0,
    Op.UMod: lambda ux, uy, w, m: (ux % uy) if uy else 0, Op.BitwiseAnd: lambda ux, uy, w, m: ux & uy,
    Op.BitwiseOr: lambda ux, uy, w, m: ux | uy, Op.BitwiseXor: lambda ux, uy, w, m: ux ^ uy,
    Op.ShiftLeftLogical: lambda ux, uy, w, m: (ux << (uy & (w - 1))) & m,
    Op.ShiftRightLogical: lambda ux, uy, w, m: (ux >> (uy & (w - 1))) & m,
    Op.ShiftRightArithmetic: lambda ux, uy, w, m: ((ux - (1 << w) if (ux & (1 << (w - 1))) else ux) >> (uy & (w - 1))) & m,
}
_INT_BINOP_Z3 = {
    Op.IAdd: lambda a, b: a + b, Op.ISub: lambda a, b: a - b, Op.IMul: lambda a, b: a * b,
    Op.UDiv: z3.UDiv, Op.SDiv: lambda a, b: a / b, Op.UMod: z3.URem, Op.SRem: z3.SRem, Op.SMod: lambda a, b: a % b,
    Op.BitwiseAnd: lambda a, b: a & b, Op.BitwiseOr: lambda a, b: a | b, Op.BitwiseXor: lambda a, b: a ^ b,
    Op.ShiftLeftLogical: lambda a, b: a << b, Op.ShiftRightLogical: z3.LShR, Op.ShiftRightArithmetic: lambda a, b: a >> b,
}
_INT_CMP_CONCRETE = {
    Op.IEqual: lambda ua, ub, sa, sb: ua == ub, Op.INotEqual: lambda ua, ub, sa, sb: ua != ub,
    Op.UGreaterThan: lambda ua, ub, sa, sb: ua > ub, Op.UGreaterThanEqual: lambda ua, ub, sa, sb: ua >= ub,
    Op.ULessThan: lambda ua, ub, sa, sb: ua < ub, Op.ULessThanEqual: lambda ua, ub, sa, sb: ua <= ub,
    Op.SGreaterThan: lambda ua, ub, sa, sb: sa > sb, Op.SGreaterThanEqual: lambda ua, ub, sa, sb: sa >= sb,
    Op.SLessThan: lambda ua, ub, sa, sb: sa < sb, Op.SLessThanEqual: lambda ua, ub, sa, sb: sa <= sb,
}
_INT_CMP_Z3 = {
    Op.IEqual: lambda a, b: a == b, Op.INotEqual: lambda a, b: a != b,
    Op.UGreaterThan: z3.UGT, Op.UGreaterThanEqual: z3.UGE, Op.ULessThan: z3.ULT, Op.ULessThanEqual: z3.ULE,
    Op.SGreaterThan: lambda a, b: a > b, Op.SGreaterThanEqual: lambda a, b: a >= b,
    Op.SLessThan: lambda a, b: a < b, Op.SLessThanEqual: lambda a, b: a <= b,
}
_FP_BINOP_SPEC = {
    Op.FAdd: ("FAdd", lambda a, b: a + b), Op.FSub: ("FSub", lambda a, b: a - b),
    Op.FMul: ("FMul", lambda a, b: a * b), Op.FDiv: (None, lambda a, b: a / b),
}
_FP_ORD_CMP = {
    Op.FOrdEqual: lambda a, b: a == b, Op.FOrdNotEqual: z3.fpNEQ, Op.FOrdLessThan: z3.fpLT,
    Op.FOrdLessThanEqual: z3.fpLEQ, Op.FOrdGreaterThan: z3.fpGT, Op.FOrdGreaterThanEqual: z3.fpGEQ,
}

def _composite_extract(cur: Any, idxs: tuple[int, ...]) -> Any:
    for i in idxs:
        cur = cur[i]
    return cur

def _composite_insert(obj: Any, comp: Any, idx: int) -> tuple[Any, ...]:
    lst = list(comp)
    lst[idx] = obj
    return tuple(lst)

def _umul_ext(a: Any, b: Any) -> tuple[z3.BitVecRef, z3.BitVecRef]:
    prod = z3.ZeroExt(32, _as_bv(a, 32)) * z3.ZeroExt(32, _as_bv(b, 32))
    return z3.Extract(31, 0, prod), z3.Extract(63, 32, prod)

_SIMPLE_OP_DISPATCH = {
    Op.CopyObject: lambda sf, ops, rty, st, inst: st.ssa[ops[0]],
    Op.AccessChain: lambda sf, ops, rty, st, inst: sf._access_chain(st.ssa[ops[0]], [st.ssa[i] for i in ops[1:]], st, inst),
    Op.InBoundsAccessChain: lambda sf, ops, rty, st, inst: sf._access_chain(st.ssa[ops[0]], [st.ssa[i] for i in ops[1:]], st, inst),
    Op.Load: lambda sf, ops, rty, st, inst: sf._load_ptr(st.ssa[ops[0]], st, inst),
    Op.CompositeConstruct: lambda sf, ops, rty, st, inst: [st.ssa[ops[0]]] * sf._coopmat_len(sf.mod.types[rty]) if (rty in sf.mod.types and sf.mod.types[rty].kind == "coopmat" and len(ops) == 1) else tuple(st.ssa[a] for a in ops),
    Op.CompositeExtract: lambda sf, ops, rty, st, inst: _composite_extract(st.ssa[ops[0]], ops[1:]),
    Op.CompositeInsert: lambda sf, ops, rty, st, inst: _composite_insert(st.ssa[ops[0]], st.ssa[ops[1]], ops[2]),
    Op.VectorShuffle: lambda sf, ops, rty, st, inst: tuple(st.ssa[ops[0]][i] if i < len(st.ssa[ops[0]]) else st.ssa[ops[1]][i - len(st.ssa[ops[0]])] for i in ops[2:]),
    Op.VectorExtractDynamic: lambda sf, ops, rty, st, inst: sf._read_nested(st.ssa[ops[0]], (st.ssa[ops[1]],)),
    Op.UConvert: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: sf._conv_int(x, sf._int_width(rty), False), st.ssa[ops[0]]),
    Op.SConvert: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: sf._conv_int(x, sf._int_width(rty), True), st.ssa[ops[0]]),
    Op.ConvertFToS: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: z3.fpToSBV(fsmt.rne(), x, z3.BitVecSort(sf._int_width(rty))), st.ssa[ops[0]]),
    Op.ConvertFToU: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: z3.fpToUBV(fsmt.rne(), x, z3.BitVecSort(sf._int_width(rty))), st.ssa[ops[0]]),
    Op.UMulExtended: lambda sf, ops, rty, st, inst: _umul_ext(st.ssa[ops[0]], st.ssa[ops[1]]),
    Op.Not: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: ~_as_bv(x, sf._int_width(rty)), st.ssa[ops[0]]),
    Op.SNegate: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: -_as_bv(x, sf._int_width(rty)), st.ssa[ops[0]]),
    Op.BitCount: lambda sf, ops, rty, st, inst: fsmt.bv32_popcount(_as_bv(st.ssa[ops[0]], 32)),
    Op.LogicalNot: lambda sf, ops, rty, st, inst: (not cb) if (cb := _try_concrete_bool(st.ssa[ops[0]])) is not None else z3.Not(_as_bool(st.ssa[ops[0]])),
    Op.LogicalEqual: lambda sf, ops, rty, st, inst: z3.simplify(_as_bool(st.ssa[ops[0]]) == _as_bool(st.ssa[ops[1]])),
    Op.LogicalNotEqual: lambda sf, ops, rty, st, inst: z3.simplify(_as_bool(st.ssa[ops[0]]) != _as_bool(st.ssa[ops[1]])),
    Op.Select: lambda sf, ops, rty, st, inst: sf._exec_select(st.ssa[ops[0]], st.ssa[ops[1]], st.ssa[ops[2]]),
    Op.FNegate: lambda sf, ops, rty, st, inst: sf._map_typed(rty, lambda x: -x, st.ssa[ops[0]], fp_conv=True),
    Op.VectorTimesScalar: lambda sf, ops, rty, st, inst: tuple(sf._to_fp(v, sf._fp_width(rty)) * sf._to_fp(st.ssa[ops[1]], sf._fp_width(rty)) for v in st.ssa[ops[0]]),
    Op.IsNan: lambda sf, ops, rty, st, inst: z3.fpIsNaN(st.ssa[ops[0]]),
    Op.IsInf: lambda sf, ops, rty, st, inst: z3.fpIsInf(st.ssa[ops[0]]),
    Op.CooperativeMatrixLengthKHR: lambda sf, ops, rty, st, inst: sf._coopmat_len(sf.mod.types[ops[0]]),
    Op.CooperativeMatrixMulAddKHR: lambda sf, ops, rty, st, inst: st.ssa[ops[2]],
}
_GLSL_OPS = {
    GLSLstd450.UnpackHalf2x16: lambda sf, rty, a: fsmt.unpack_half2x16(_as_bv(a[0], 32)),
    GLSLstd450.PackHalf2x16: lambda sf, rty, a: fsmt.pack_half2x16_bv(sf._to_fp(a[0][0], 16), sf._to_fp(a[0][1], 16)),
    GLSLstd450.Fma: lambda sf, rty, a: sf._map_typed(rty, fsmt.fp16_fma if sf._fp_width(rty) == 16 else fsmt.fp32_fma, a[0], a[1], a[2], fp_conv=True),
    GLSLstd450.FAbs: lambda sf, rty, a: sf._map_typed(rty, z3.fpAbs, a[0], fp_conv=True),
    GLSLstd450.Round: lambda sf, rty, a: z3.fpRoundToIntegral(fsmt.rne(), sf._to_fp(a[0], sf._fp_width(rty))),
    GLSLstd450.RoundEven: lambda sf, rty, a: z3.fpRoundToIntegral(fsmt.rne(), sf._to_fp(a[0], sf._fp_width(rty))),
    GLSLstd450.FMax: lambda sf, rty, a: sf._map_typed(rty, lambda x, y: _fp_minmax_1(True, x, y), a[0], a[1], fp_conv=True),
    GLSLstd450.FMin: lambda sf, rty, a: sf._map_typed(rty, lambda x, y: _fp_minmax_1(False, x, y), a[0], a[1], fp_conv=True),
    GLSLstd450.FClamp: lambda sf, rty, a: sf._map_typed(rty, lambda x, lo, hi: _fp_minmax_1(False, _fp_minmax_1(True, x, lo), hi), a[0], a[1], a[2], fp_conv=True),
    GLSLstd450.UMin: lambda sf, rty, a: z3.If(z3.ULT(_as_bv(a[0], sf._int_width(rty)), _as_bv(a[1], sf._int_width(rty))), _as_bv(a[0], sf._int_width(rty)), _as_bv(a[1], sf._int_width(rty))),
    GLSLstd450.UMax: lambda sf, rty, a: z3.If(z3.UGT(_as_bv(a[0], sf._int_width(rty)), _as_bv(a[1], sf._int_width(rty))), _as_bv(a[0], sf._int_width(rty)), _as_bv(a[1], sf._int_width(rty))),
    GLSLstd450.SClamp: lambda sf, rty, a: z3.If(_as_sbv(a[0], sf._int_width(rty)) < _as_sbv(a[1], sf._int_width(rty)), _as_sbv(a[1], sf._int_width(rty)), z3.If(_as_sbv(a[0], sf._int_width(rty)) > _as_sbv(a[2], sf._int_width(rty)), _as_sbv(a[2], sf._int_width(rty)), _as_sbv(a[0], sf._int_width(rty)))),
}

def _fp_minmax_1(is_max: bool, x: z3.FPRef, y: z3.FPRef) -> z3.FPRef:
    ca, cb = (z3.fpGT, z3.fpLT) if is_max else (z3.fpLT, z3.fpGT)
    sfn = z3.fpIsPositive if is_max else z3.fpIsNegative
    return z3.If(z3.fpIsNaN(x), y, z3.If(z3.fpIsNaN(y), x, z3.If(ca(x, y), x, z3.If(cb(x, y), y, z3.If(sfn(x), x, y)))))

class SpvSymbolicLifter:
    """Symbolic executor / SMT lifter over compiled SPIR-V `SpvModule`s."""

    def __init__(self, module: SpvModule, spec_values: dict[int, int] | None = None, env: SymbolicEnv | None = None):
        self.mod = module
        self.spec_values = spec_values or {}
        self.env = env or SymbolicEnv()
        self.const_env = self.mod.specialize(self.spec_values)
        self.binding_arrays: dict[int, z3.ArrayRef] = {}
        self.push_const_cache: dict[tuple[int, int], Any] = {}
        self.trace = LiftTrace(module=self.mod, spec_values=self.spec_values, const_env=self.const_env)
        self._local_size = self._resolve_local_size()
        self._next_write_id = 0

    def _resolve_local_size(self) -> tuple[int, int, int]:
        for mapping in (self.mod.global_vars, self.mod.constants):
            for oid in mapping:
                if self.mod.get_builtin(oid) == BuiltIn.WorkgroupSize and oid in self.const_env:
                    val = self.const_env[oid]
                    if isinstance(val, tuple) and len(val) == 3:
                        return (int(val[0]), int(val[1]), int(val[2]))
        return self.mod.local_size

    def _binding_mem(self, binding: int) -> z3.ArrayRef:
        if binding in self.env.symbolic_bindings:
            return self.env.symbolic_bindings[binding]
        return self.binding_arrays.setdefault(binding, z3.Array(f"mem_b{binding}", z3.BitVecSort(32), z3.BitVecSort(8)))

    def _coopmat_len(self, ty: Any) -> int:
        return max(1, (int(self.const_env[ty.rows_id]) * int(self.const_env[ty.cols_id])) // (_try_concrete_int(self.env.subgroup_size) or 32))

    def _python_const_to_val(self, type_id: int, val: Any) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "float":
            return fsmt.fp16_from_float(float(val)) if ty.width == 16 else fsmt.fp32_from_float(float(val))
        if ty.kind == "vector":
            return tuple(self._python_const_to_val(ty.elem_type, x) for x in val)
        if ty.kind == "array":
            return [self._python_const_to_val(ty.elem_type, x) for x in val]
        if ty.kind == "struct":
            return [self._python_const_to_val(mt, x) for mt, x in zip(ty.member_types, val)]
        if ty.kind == "coopmat":
            n = self._coopmat_len(ty)
            if isinstance(val, (list, tuple)) and len(val) == 1:
                return [self._python_const_to_val(ty.elem_type, val[0])] * n
            if isinstance(val, (list, tuple)) and len(val) == n:
                return [self._python_const_to_val(ty.elem_type, x) for x in val]
            return [self._default_val_for_type(ty.elem_type) for _ in range(n)]
        return val

    def _default_val_for_type(self, type_id: int) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "bool":
            return False
        if ty.kind == "float":
            return fsmt.fp16_from_float(0.0) if ty.width == 16 else fsmt.fp32_from_float(0.0)
        if ty.kind in ("vector", "matrix"):
            return tuple(self._default_val_for_type(ty.elem_type) for _ in range(ty.count))
        if ty.kind == "array":
            return [self._default_val_for_type(ty.elem_type) for _ in range(int(self.const_env[ty.length_id]))]
        if ty.kind == "struct":
            return [self._default_val_for_type(mt) for mt in ty.member_types]
        if ty.kind == "coopmat":
            return [self._default_val_for_type(ty.elem_type) for _ in range(self._coopmat_len(ty))]
        return 0

    def _init_exec_state(self) -> ExecState:
        ssa: dict[int, Any] = {cid: self._python_const_to_val(self.mod.constants[cid].type_id, self.const_env[cid]) for cid in self.mod.constants}
        wg_mem, wg_sym_arrays, local_mem = {}, {}, {}
        for vid, v in self.mod.global_vars.items():
            vname = self.mod.names.get(vid, f"g_{vid}")
            ssa[vid] = PointerRef(v.storage_class, vid, vname, v.pointee_type_id, self.mod.get_binding(vid))
            if v.storage_class == StorageClass.Workgroup:
                wg_mem[vid] = {}
                elem_tid, _ = self._wg_leaf_type_and_dims(v.pointee_type_id)
                wg_sym_arrays[vid] = z3.Array(f"wg_{vname}_{vid}", z3.BitVecSort(32), z3.BitVecSort(max(8, self.mod.type_byte_size(elem_tid, self.const_env) * 8)))
            elif v.storage_class == StorageClass.Private and v.initializer_id is not None:
                local_mem[vid] = self._python_const_to_val(self.mod.constants[v.initializer_id].type_id, self.const_env[v.initializer_id])
        return ExecState(ssa, local_mem, wg_mem, wg_sym_arrays, {}, z3.BoolVal(True))

    def lift_entry(self, entry_name: str = "main") -> LiftTrace:
        self.trace.final_states = self._call_function(self.mod.entry_function(entry_name), [], self._init_exec_state())
        return self.trace

    def lift_function(self, func_name_prefix: str, args: list[Any], exact: bool = False) -> LiftTrace:
        fn = self.mod.find_function_by_name(func_name_prefix, exact=exact)
        if fn is None:
            raise KeyError(f"Function starting with {func_name_prefix!r} not found")
        self.trace.final_states = self._call_function(fn, args, self._init_exec_state())
        return self.trace

    def _call_function(self, fn: SpvFunction, args: list[Any], state: ExecState) -> list[tuple[ExecState, Any]]:
        saved_ssa, saved_locals = dict(state.ssa), copy.deepcopy(state.local_mem)
        for (pid, pty_id), arg in zip(fn.params, args):
            pty = self.mod.types[pty_id]
            if pty.kind == "pointer" and pty.storage_class == StorageClass.Function and not isinstance(arg, PointerRef):
                syn_id = -abs(pid) - 100000
                state.local_mem[syn_id] = arg
                state.ssa[pid] = PointerRef(StorageClass.Function, syn_id, f"param_{pid}", pty.pointee_type)
            else:
                state.ssa[pid] = arg
        for lv in fn.local_vars:
            state.ssa[lv.var_id] = PointerRef(StorageClass.Function, lv.var_id, self.mod.names.get(lv.var_id, f"loc_{lv.var_id}"), lv.pointee_type_id)
            state.local_mem[lv.var_id] = (
                self._python_const_to_val(self.mod.constants[lv.initializer_id].type_id, self.const_env[lv.initializer_id])
                if lv.initializer_id is not None else self._default_val_for_type(lv.pointee_type_id)
            )
        if not fn.blocks:
            return [(state, None)]
        results: list[tuple[ExecState, Any]] = []
        for reason, _target, _pred, st, ret_val in self._exec_region(fn, fn.blocks[0].label_id, None, set(), state, None):
            if reason == "return":
                out_st = st.clone()
                if saved_locals:
                    out_st.local_mem = dict(saved_locals)
                    out_st.ssa = {**saved_ssa, **{k: v for k, v in st.ssa.items() if k in self.mod.global_vars}}
                results.append((out_st, ret_val))
        return results

    @staticmethod
    def _eval_phis(blk: Any, pred_id: int | None, ssa: dict[int, Any]) -> None:
        if not blk.phis or pred_id is None:
            return
        ssa.update({
            phi.result_id: next((ssa[phi.operands[i]] for i in range(0, len(phi.operands), 2) if phi.operands[i + 1] == pred_id), ssa[phi.operands[0]])
            for phi in blk.phis
        })

    def _exec_region(
        self, fn: SpvFunction, block_id: int, pred_block: int | None, stop_blocks: set[int],
        state: ExecState, loop_ctx: tuple[int, int] | None,
    ) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        cur_id, cur_pred = block_id, pred_block
        while True:
            if cur_id in stop_blocks:
                return [("reached", cur_id, cur_pred, state, None)]
            blk = fn.block_map[cur_id]
            self._eval_phis(blk, cur_pred, state.ssa)
            for inst in blk.instructions:
                self._exec_inst(fn, inst, state)
            term, merge = blk.terminator, blk.merge_inst
            assert term is not None, f"Block %{cur_id} missing terminator"
            if term.opcode == Op.Return:
                return [("return", None, cur_id, state, None)]
            if term.opcode == Op.ReturnValue:
                return [("return", None, cur_id, state, state.ssa[term.operands[0]])]
            if term.opcode in (Op.Unreachable, Op.Kill):
                return []
            if merge is not None and merge.opcode == Op.LoopMerge:
                return self._exec_loop(fn, blk, cur_id, merge.operands[0], merge.operands[1], stop_blocks, state)
            if term.opcode == Op.Branch:
                cur_pred, cur_id = cur_id, term.operands[0]
                continue
            if term.opcode == Op.Switch:
                ci, target_lbl, lps = _try_concrete_int(state.ssa[term.operands[0]]), term.operands[1], term.operands[2:]
                if ci is not None:
                    target_lbl = next((lps[j + 1] for j in range(0, len(lps), 2) if lps[j] == ci), target_lbl)
                if merge is not None and merge.opcode == Op.SelectionMerge:
                    mlbl = merge.operands[0]
                    outs = self._exec_region(fn, target_lbl, cur_id, stop_blocks | {mlbl}, state, loop_ctx)
                    cont = [o for o in outs if o[0] == "reached" and o[1] == mlbl]
                    other = [o for o in outs if not (o[0] == "reached" and o[1] == mlbl)]
                    if len(cont) == 1:
                        cur_pred, state, cur_id = cont[0][2], cont[0][3], mlbl
                        if other:
                            return other + self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                        continue
                    return other
                cur_pred, cur_id = cur_id, target_lbl
                continue
            if term.opcode == Op.BranchConditional:
                cond_val, t_lbl, f_lbl = state.ssa[term.operands[0]], term.operands[1], term.operands[2]
                cb = _try_concrete_bool(cond_val)
                if cb is not None:
                    cur_pred, cur_id = cur_id, (t_lbl if cb else f_lbl)
                    continue
                zcond = _as_bool(cond_val)
                if merge is not None and merge.opcode == Op.SelectionMerge:
                    mlbl = merge.operands[0]
                    sub_stops = stop_blocks | {mlbl}
                    t_out = self._exec_region(fn, t_lbl, cur_id, sub_stops, state.clone(z3.And(state.path_cond, zcond)), loop_ctx)
                    f_out = self._exec_region(fn, f_lbl, cur_id, sub_stops, state.clone(z3.And(state.path_cond, z3.Not(zcond))), loop_ctx)
                    t_cont = [o for o in t_out if o[0] == "reached" and o[1] == mlbl]
                    f_cont = [o for o in f_out if o[0] == "reached" and o[1] == mlbl]
                    exits = [o for o in (t_out + f_out) if not (o[0] == "reached" and o[1] == mlbl)]
                    if len(t_cont) == 1 and len(f_cont) == 1:
                        state = self._merge_states(zcond, state.path_cond, t_cont[0][3], f_cont[0][3], fn.block_map[mlbl], t_cont[0][2], f_cont[0][2])
                        cur_pred, cur_id = None, mlbl
                    elif len(t_cont) == 1 and not f_cont:
                        cur_pred, state, cur_id = t_cont[0][2], t_cont[0][3], mlbl
                    elif len(f_cont) == 1 and not t_cont:
                        cur_pred, state, cur_id = f_cont[0][2], f_cont[0][3], mlbl
                    else:
                        return exits + [r for o in t_cont + f_cont for r in self._exec_region(fn, mlbl, o[2], stop_blocks, o[3], loop_ctx)]
                    if exits:
                        return exits + self._exec_region(fn, cur_id, cur_pred, stop_blocks, state, loop_ctx)
                    continue
                return (
                    self._exec_region(fn, t_lbl, cur_id, stop_blocks, state.clone(z3.And(state.path_cond, zcond)), loop_ctx)
                    + self._exec_region(fn, f_lbl, cur_id, stop_blocks, state.clone(z3.And(state.path_cond, z3.Not(zcond))), loop_ctx)
                )
            raise NotImplementedError(f"Unsupported terminator {term.opname} at word {term.word_offset}")

    def _is_feasible(self, cond: z3.BoolRef) -> bool:
        cb = _try_concrete_bool(cond)
        if cb is not None:
            return cb
        if not self.env.env_constraints:
            return True
        s = z3.Solver()
        s.set("timeout", 500)
        s.add(*self.env.env_constraints, _as_bool(cond))
        return s.check() != z3.unsat

    def _exec_loop(
        self, fn: SpvFunction, header_blk: Any, header_id: int, merge_id: int, cont_id: int,
        outer_stops: set[int], state: ExecState,
    ) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        term, exits, sub_stops = header_blk.terminator, [], outer_stops | {merge_id, cont_id, header_id}
        iters = dynamic_iters = 0
        while True:
            if term.opcode == Op.BranchConditional:
                cond_val, t_lbl, f_lbl = state.ssa[term.operands[0]], term.operands[1], term.operands[2]
                cb = _try_concrete_bool(cond_val)
                if cb is not None:
                    next_lbl = t_lbl if cb else f_lbl
                    if next_lbl == merge_id:
                        break
                    if iters >= self.env.max_unroll_iters:
                        self.trace.loop_truncated.append((header_id, iters, "max_unroll_iters"))
                        break
                    iters += 1
                    body_out = self._exec_region(fn, next_lbl, header_id, sub_stops, state, (merge_id, cont_id))
                else:
                    zcond = _as_bool(cond_val)
                    if f_lbl == merge_id:
                        cont_arm, cont_cond, exit_cond = t_lbl, z3.And(state.path_cond, zcond), z3.And(state.path_cond, z3.Not(zcond))
                    elif t_lbl == merge_id:
                        cont_arm, cont_cond, exit_cond = f_lbl, z3.And(state.path_cond, z3.Not(zcond)), z3.And(state.path_cond, zcond)
                    else:
                        self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "noncanonical_header"))
                        break
                    if self.env.env_constraints and not self._is_feasible(cont_cond):
                        exits.append(("reached", merge_id, header_id, state.clone(exit_cond), None))
                        return self._continue_after_loop(fn, merge_id, outer_stops, exits)
                    if dynamic_iters >= self.env.max_dynamic_iters:
                        self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "max_dynamic_iters"))
                        break
                    if self.env.env_constraints and not self._is_feasible(exit_cond):
                        iters += 1
                    else:
                        dynamic_iters += 1
                        exits.append(("reached", merge_id, header_id, state.clone(exit_cond), None))
                    body_out = self._exec_region(fn, cont_arm, header_id, sub_stops, state.clone(cont_cond), (merge_id, cont_id))
            elif term.opcode == Op.Branch:
                next_lbl = term.operands[0]
                if next_lbl == merge_id:
                    break
                if iters >= self.env.max_unroll_iters or dynamic_iters >= self.env.max_dynamic_iters:
                    self.trace.loop_truncated.append((header_id, iters + dynamic_iters, "max_unroll_iters" if iters >= self.env.max_unroll_iters else "max_dynamic_iters"))
                    break
                iters += 1
                body_out = self._exec_region(fn, next_lbl, header_id, sub_stops, state, (merge_id, cont_id))
                feas = lambda st: (not self.env.env_constraints) or self._is_feasible(st.path_cond)
                if any(r == "reached" and t == merge_id and feas(st) for r, t, _p, st, _rv in body_out) and any(r == "reached" and t in (cont_id, header_id) and feas(st) for r, t, _p, st, _rv in body_out):
                    dynamic_iters += 1
            else:
                break

            cont_states: list[tuple[int | None, ExecState]] = []
            for reason, target, pred, st, rv in body_out:
                if self.env.env_constraints and not self._is_feasible(st.path_cond):
                    continue
                if reason == "reached" and target == cont_id:
                    for cr, ct, cp, cst, crv in self._exec_region(fn, cont_id, pred, outer_stops | {merge_id, header_id}, st, (merge_id, cont_id)):
                        if self.env.env_constraints and not self._is_feasible(cst.path_cond):
                            continue
                        (cont_states.append((cp, cst)) if (cr == "reached" and ct == header_id) else exits.append((cr, ct, cp, cst, crv)))
                elif reason == "reached" and target == header_id:
                    cont_states.append((pred, st))
                else:
                    exits.append((reason, target, pred, st, rv))
            if not cont_states:
                return self._continue_after_loop(fn, merge_id, outer_stops, exits)
            back_pred, state = cont_states[0]
            self._eval_phis(header_blk, back_pred, state.ssa)
            for inst in header_blk.instructions:
                self._exec_inst(fn, inst, state)

        exits.append(("reached", merge_id, header_id, state, None))
        return self._continue_after_loop(fn, merge_id, outer_stops, exits)

    def _continue_after_loop(self, fn: SpvFunction, merge_id: int, outer_stops: set[int], exits: list[tuple[str, int | None, int | None, ExecState, Any]]) -> list[tuple[str, int | None, int | None, ExecState, Any]]:
        merge_out = [o for o in exits if o[0] == "reached" and o[1] == merge_id and (not self.env.env_constraints or self._is_feasible(o[3].path_cond))]
        other = [o for o in exits if not (o[0] == "reached" and o[1] == merge_id)]
        return other + [r for _r, _t, mp, ms, _rv in merge_out for r in self._exec_region(fn, merge_id, mp, outer_stops, ms, None)]

    def _merge_states(self, cond: z3.BoolRef, parent_cond: z3.BoolRef, st_t: ExecState, st_f: ExecState, merge_blk: Any, pred_t: int | None, pred_f: int | None) -> ExecState:
        out = st_t.clone(parent_cond)
        for k in set(st_t.ssa) | set(st_f.ssa):
            vt, vf = st_t.ssa.get(k), st_f.ssa.get(k)
            if vt is not None and vf is not None and vt is not vf and not isinstance(vt, PointerRef) and not isinstance(vf, PointerRef):
                out.ssa[k] = _ite_merge(cond, vt, vf)
            elif vf is not None and vt is None:
                out.ssa[k] = vf
        for phi in merge_blk.phis:
            ops = phi.operands
            vt = next((st_t.ssa.get(ops[i]) for i in range(0, len(ops), 2) if ops[i + 1] == pred_t), None)
            vf = next((st_f.ssa.get(ops[i]) for i in range(0, len(ops), 2) if ops[i + 1] == pred_f), None)
            if vt is not None and vf is not None:
                out.ssa[phi.result_id] = _ite_merge(cond, vt, vf)
            elif vt is not None or vf is not None:
                out.ssa[phi.result_id] = vt if vt is not None else vf
        for k in set(st_t.local_mem) & set(st_f.local_mem):
            out.local_mem[k] = _ite_merge(cond, st_t.local_mem[k], st_f.local_mem[k])
        for k in st_t.wg_sym_arrays:
            if st_t.wg_sym_arrays[k] is not st_f.wg_sym_arrays[k]:
                out.wg_sym_arrays[k] = z3.If(cond, st_t.wg_sym_arrays[k], st_f.wg_sym_arrays[k])
        for k in st_t.wg_mem:
            out.wg_mem[k] = {**st_t.wg_mem[k], **{ik: _ite_merge(cond, st_t.wg_mem[k][ik], vf) if ik in st_t.wg_mem[k] else vf for ik, vf in st_f.wg_mem[k].items()}}
        for b, ws in st_f.binding_writes.items():
            lst = out.binding_writes.setdefault(b, [])
            seen = {w.write_id for w in lst}
            lst.extend(w for w in ws if w.write_id not in seen and not seen.add(w.write_id))
        out.shuffle_xor_occ = {k: max(st_t.shuffle_xor_occ.get(k, 0), st_f.shuffle_xor_occ.get(k, 0)) for k in set(st_t.shuffle_xor_occ) | set(st_f.shuffle_xor_occ)}
        return out

    def _access_chain(self, base_ptr: PointerRef, idx_vals: list[Any], state: ExecState, inst: SpvInstruction) -> PointerRef:
        cur_ty_id, byte_off, idx_path = base_ptr.pointee_type_id, base_ptr.byte_offset, list(base_ptr.index_path)
        for idx_val in idx_vals:
            ty, ci = self.mod.types[cur_ty_id], _try_concrete_int(idx_val)
            if ty.kind == "struct":
                assert ci is not None, f"Struct member index must be constant at %{inst.result_id}"
                byte_off = self._add_off(byte_off, self.mod.get_member_offset(cur_ty_id, ci))
                idx_path.append(ci)
                cur_ty_id = ty.member_types[ci]
            elif ty.kind in ("array", "runtime_array", "vector", "matrix", "coopmat"):
                stride = self.mod.get_array_stride(cur_ty_id) if ty.kind in ("array", "runtime_array") else None
                if stride is None:
                    stride = 0 if (ty.kind in ("array", "runtime_array") and self.mod.types[ty.elem_type].kind == "coopmat") else self.mod.type_byte_size(ty.elem_type, self.const_env)
                if base_ptr.storage_class == StorageClass.Workgroup and ty.kind == "array":
                    self.trace.wg_accesses.append(MemAccess("index", "Workgroup", base_ptr.var_name, None, byte_off, stride, (idx_val,), (int(self.const_env[ty.length_id]),), None, state.path_cond, inst.word_offset, inst.result_id))
                byte_off = self._add_off(byte_off, ci * stride if ci is not None else (_as_bv(idx_val, 32) * z3.BitVecVal(stride, 32)))
                idx_path.append(ci if ci is not None else idx_val)
                cur_ty_id = ty.elem_type
            else:
                raise NotImplementedError(f"AccessChain through {ty.kind} at word {inst.word_offset}")
        return PointerRef(base_ptr.storage_class, base_ptr.var_id, base_ptr.var_name, cur_ty_id, base_ptr.binding, byte_off, tuple(idx_path))

    @staticmethod
    def _add_off(a: Any, b: Any) -> Any:
        ca, cb = _try_concrete_int(a), _try_concrete_int(b)
        return ((ca + cb) & 0xFFFFFFFF) if (ca is not None and cb is not None) else (_as_bv(a, 32) + _as_bv(b, 32))

    def _read_bytes_as_type(self, mem_arr: z3.ArrayRef, byte_off: Any, type_id: int) -> Any:
        ty, off_bv = self.mod.types[type_id], _as_bv(byte_off, 32)
        if ty.kind in ("int", "float"):
            nbytes = ty.width // 8
            bv = z3.Select(mem_arr, off_bv) if nbytes == 1 else z3.Concat(*(z3.Select(mem_arr, off_bv + z3.BitVecVal(k, 32)) for k in range(nbytes - 1, -1, -1)))
            return bv if ty.kind == "int" else (fsmt.bv16_to_fp16(bv) if ty.width == 16 else fsmt.bv32_to_fp32(bv))
        if ty.kind in ("vector", "matrix"):
            esz = self.mod.type_byte_size(ty.elem_type, self.const_env)
            return tuple(self._read_bytes_as_type(mem_arr, off_bv + z3.BitVecVal(i * esz, 32), ty.elem_type) for i in range(ty.count))
        if ty.kind == "struct":
            return [self._read_bytes_as_type(mem_arr, off_bv + z3.BitVecVal(self.mod.get_member_offset(type_id, i), 32), mt) for i, mt in enumerate(ty.member_types)]
        raise NotImplementedError(f"StorageBuffer load for type kind {ty.kind}")

    def _load_ptr(self, ptr: PointerRef, state: ExecState, inst: SpvInstruction) -> Any:
        sc = ptr.storage_class
        if sc == StorageClass.Input:
            val = self.env.builtin_value(self.mod.get_builtin(ptr.var_id), self._local_size)
            for idx in ptr.index_path:
                val = val[idx]
            return val
        if sc == StorageClass.PushConstant:
            off_int = _try_concrete_int(ptr.byte_offset)
            assert off_int is not None
            key = (off_int, ptr.pointee_type_id)
            if key not in self.push_const_cache:
                fname = self._push_constant_name(off_int)
                sname = fname[2:] if fname.startswith("p.") else fname
                self.push_const_cache[key] = next(
                    (self.env.push_constants[k] for k in (off_int, fname, sname) if k in self.env.push_constants),
                    z3.BitVec(fname, self.mod.types[ptr.pointee_type_id].width or 32),
                )
            return self.push_const_cache[key]
        if sc == StorageClass.StorageBuffer:
            assert ptr.binding is not None
            val = self._read_bytes_as_type(self._binding_mem(ptr.binding), ptr.byte_offset, ptr.pointee_type_id)
            self.trace.mem_accesses.append(MemAccess("load", "StorageBuffer", ptr.var_name, ptr.binding, ptr.byte_offset, self.mod.type_byte_size(ptr.pointee_type_id, self.const_env), ptr.index_path, (), val, state.path_cond, inst.word_offset, inst.result_id))
            return val
        if sc == StorageClass.Workgroup:
            ci_path = tuple(_try_concrete_int(x) for x in ptr.index_path)
            leaf_tid, dims = self._wg_leaf_type_and_dims(self.mod.global_vars[ptr.var_id].pointee_type_id)
            epoch_ov = self.env.wg_barrier_mem_overrides.get(state.barrier_epoch, {})
            all_c = all(x is not None for x in ci_path)
            if all_c and ci_path in state.wg_mem[ptr.var_id]:
                val = state.wg_mem[ptr.var_id][ci_path]  # type: ignore[index]
            elif all_c and (ptr.var_name, ci_path) in epoch_ov:
                val = epoch_ov[(ptr.var_name, ci_path)]
            elif len(ptr.index_path) >= len(dims) and dims and ptr.var_id in state.wg_sym_arrays:
                val = self._unpack_bv_to_type(z3.Select(state.wg_sym_arrays[ptr.var_id], self._wg_linear_index(ptr.index_path[: len(dims)], dims)), leaf_tid)
                for rem_idx in ptr.index_path[len(dims) :]:
                    rci = _try_concrete_int(rem_idx)
                    val = val[rci] if rci is not None else val[0]
            else:
                val = self._default_val_for_type(ptr.pointee_type_id)
            self.trace.wg_accesses.append(MemAccess("load", "Workgroup", ptr.var_name, None, ptr.byte_offset, self.mod.type_byte_size(ptr.pointee_type_id, self.const_env), ptr.index_path, (), val, state.path_cond, inst.word_offset, inst.result_id, barrier_epoch=state.barrier_epoch))
            return val
        if sc in (StorageClass.Function, StorageClass.Private):
            return self._read_nested(state.local_mem[ptr.var_id], ptr.index_path)
        raise NotImplementedError(f"Load from storage class {sc}")

    def _wg_leaf_type_and_dims(self, type_id: int) -> tuple[int, tuple[int, ...]]:
        dims, cur = [], type_id
        while self.mod.types[cur].kind == "array":
            dims.append(int(self.const_env[self.mod.types[cur].length_id]))
            cur = self.mod.types[cur].elem_type
        return cur, tuple(dims)

    @staticmethod
    def _wg_linear_index(indices: tuple[Any, ...], dims: tuple[int, ...]) -> z3.BitVecRef:
        lin = _as_bv(indices[0], 32)
        for idx, dim in zip(indices[1:], dims[1:]):
            lin = lin * z3.BitVecVal(dim, 32) + _as_bv(idx, 32)
        return lin

    def _pack_wg_bits(self, type_id: int, val: Any) -> z3.BitVecRef | None:
        ty = self.mod.types[type_id]
        if ty.kind == "vector":
            parts = [self._pack_wg_bits(ty.elem_type, v) for v in val]
            return None if any(p is None for p in parts) else z3.Concat(*reversed(parts))  # type: ignore[arg-type]
        if ty.kind == "float":
            return fsmt.fp16_to_bv16(self._to_fp(val, 16)) if ty.width == 16 else fsmt.fp32_to_bv32(self._to_fp(val, 32))
        return _as_bv(val, ty.width) if ty.kind == "int" else None

    def _store_ptr(self, ptr: PointerRef, val: Any, state: ExecState, inst: SpvInstruction) -> None:
        sc = ptr.storage_class
        if sc in (StorageClass.Function, StorageClass.Private):
            if not ptr.index_path:
                state.local_mem[ptr.var_id] = val
            else:
                self._write_nested(state.local_mem[ptr.var_id], ptr.index_path, val)
        elif sc == StorageClass.Workgroup:
            ci_path = tuple(_try_concrete_int(x) for x in ptr.index_path)
            leaf_tid, dims = self._wg_leaf_type_and_dims(self.mod.global_vars[ptr.var_id].pointee_type_id)
            if all(x is not None for x in ci_path):
                state.wg_mem[ptr.var_id][ci_path] = val  # type: ignore[index]
            if len(ptr.index_path) == len(dims) and dims and ptr.var_id in state.wg_sym_arrays:
                packed = self._pack_wg_bits(leaf_tid, val)
                if packed is not None:
                    state.wg_sym_arrays[ptr.var_id] = z3.Store(state.wg_sym_arrays[ptr.var_id], self._wg_linear_index(ptr.index_path, dims), packed)
            self.trace.wg_accesses.append(MemAccess("store", "Workgroup", ptr.var_name, None, ptr.byte_offset, self.mod.type_byte_size(ptr.pointee_type_id, self.const_env), ptr.index_path, (), val, state.path_cond, inst.word_offset, None, barrier_epoch=state.barrier_epoch))
        elif sc == StorageClass.StorageBuffer:
            assert ptr.binding is not None
            wid = self._next_write_id
            self._next_write_id += 1
            ma = MemAccess("store", "StorageBuffer", ptr.var_name, ptr.binding, ptr.byte_offset, self.mod.type_byte_size(ptr.pointee_type_id, self.const_env), ptr.index_path, (), val, state.path_cond, inst.word_offset, None, write_id=wid)
            state.binding_writes.setdefault(ptr.binding, []).append(ma)
            self.trace.mem_accesses.append(ma)
        else:
            raise NotImplementedError(f"Store to storage class {sc}")

    def _read_nested(self, container: Any, path: tuple[Any, ...]) -> Any:
        cur = container
        for idx in path:
            ci = _try_concrete_int(idx)
            if ci is not None:
                cur = cur[ci]
            else:
                zbv, acc = _as_bv(idx, 32), cur[0]
                for i in range(1, len(cur)):
                    acc = _ite_merge(zbv == i, cur[i], acc)
                cur = acc
        return cur

    def _write_nested(self, container: Any, path: tuple[Any, ...], val: Any) -> None:
        ci0 = _try_concrete_int(path[0])
        if len(path) == 1:
            if ci0 is not None:
                container[ci0] = val
            else:
                zbv = _as_bv(path[0], 32)
                for i in range(len(container)):
                    container[i] = _ite_merge(zbv == i, val, container[i])
            return
        indices = [ci0] if ci0 is not None else list(range(len(container)))
        zbv = None if ci0 is not None else _as_bv(path[0], 32)
        for i in indices:
            cur = container[i] if ci0 is not None else copy.deepcopy(container[i])
            is_tup = isinstance(cur, tuple)
            sub = list(cur) if is_tup else cur
            self._write_nested(sub, path[1:], val)
            updated = tuple(sub) if is_tup else sub
            container[i] = updated if ci0 is not None else _ite_merge(zbv == i, updated, container[i])

    def _push_constant_name(self, byte_off: int) -> str:
        idx_guess = byte_off // 4
        if self.env.pc_fields and 0 <= idx_guess < len(self.env.pc_fields) and byte_off % 4 == 0:
            return f"p.{self.env.pc_fields[idx_guess]}"
        for v in self.mod.global_vars.values():
            if v.storage_class == StorageClass.PushConstant:
                for idx in range(len(self.mod.types[v.pointee_type_id].member_types)):
                    if self.mod.get_member_offset(v.pointee_type_id, idx) == byte_off:
                        mname = self.mod.member_names.get((v.pointee_type_id, idx))
                        if mname:
                            return f"p.{mname}"
        return f"p.off_{byte_off}"

    def _to_fp(self, v: Any, width: int) -> z3.FPRef:
        if isinstance(v, z3.FPRef):
            want = z3.Float16() if width == 16 else z3.Float32()
            return v if v.sort() == want else (fsmt.fp32_to_fp16(v) if width == 16 else fsmt.fp16_to_fp32(v))
        return fsmt.fp16_from_float(float(v)) if width == 16 else fsmt.fp32_from_float(float(v))

    def _scalar_type(self, type_id: int) -> SpvType:
        ty = self.mod.types[type_id]
        return self.mod.types[ty.elem_type] if ty.kind in ("vector", "coopmat") else ty

    def _fp_width(self, type_id: int) -> int:
        st = self._scalar_type(type_id)
        return st.width if st.kind == "float" else 32

    def _int_width(self, type_id: int) -> int:
        st = self._scalar_type(type_id)
        return st.width if st.kind == "int" else 32

    def _map_typed(self, rty: int, fn_op: Any, *args: Any, fp_conv: bool = False) -> Any:
        ty = self.mod.types[rty]
        if fp_conv:
            w = self._fp_width(rty)
            apply = lambda *xs: fn_op(*(self._to_fp(x, w) for x in xs))
        else:
            apply = fn_op
        if ty.kind == "vector":
            return tuple(apply(*xs) for xs in zip(*args))
        return [apply(*xs) for xs in zip(*args)] if ty.kind == "coopmat" else apply(*args)

    def _handle_control_barrier(self, inst: SpvInstruction, state: ExecState) -> None:
        self.trace.barrier_events.append((state.barrier_epoch, inst.word_offset))
        state.barrier_epoch += 1
        if not self.env.wg_barrier_mem_overrides:
            return
        for wk in state.wg_mem:
            state.wg_mem[wk].clear()
        epoch_ov = self.env.wg_barrier_mem_overrides.get(state.barrier_epoch, {})
        for wk, base_var in self.mod.global_vars.items():
            if not epoch_ov or wk not in state.wg_sym_arrays:
                continue
            vname = self.mod.names.get(wk, f"g_{wk}")
            leaf_tid, dims = self._wg_leaf_type_and_dims(base_var.pointee_type_id)
            if not dims:
                continue
            arr = state.wg_sym_arrays[wk]
            for (ov_vname, ov_idx), ov_val in epoch_ov.items():
                if ov_vname == vname and len(ov_idx) == len(dims):
                    packed = self._pack_wg_bits(leaf_tid, ov_val)
                    if packed is not None:
                        arr = z3.Store(arr, self._wg_linear_index(ov_idx, dims), packed)
            state.wg_sym_arrays[wk] = arr

    def _exec_bitfield(self, op: int, ops: tuple[int, ...], ssa: dict[int, Any]) -> Any:
        base, offset, count = _as_bv(ssa[ops[0]], 32), _as_bv(ssa[ops[1]], 32), _as_bv(ssa[ops[2]], 32)
        co, cc = _try_concrete_int(offset), _try_concrete_int(count)
        if co is not None and cc is not None:
            return z3.BitVecVal(0, 32) if cc == 0 else (z3.SignExt if op == Op.BitFieldSExtract else z3.ZeroExt)(32 - cc, z3.Extract(co + cc - 1, co, base))
        ext = z3.LShR(base, offset) & ((z3.BitVecVal(1, 32) << count) - z3.BitVecVal(1, 32))
        if op == Op.BitFieldSExtract:
            z0 = z3.BitVecVal(0, 32)
            sb = z3.If(count == z0, z0, z3.BitVecVal(1, 32) << (count - z3.BitVecVal(1, 32)))
            ext = z3.If(count == z0, z0, (ext ^ sb) - sb)
        return ext

    def _exec_select(self, c: Any, vt: Any, vf: Any) -> Any:
        if isinstance(c, tuple):
            return tuple(_ite_merge(_as_bool(ci), x, y) for ci, x, y in zip(c, vt, vf))
        cb = _try_concrete_bool(c)
        return (vt if cb else vf) if cb is not None else _ite_merge(_as_bool(c), vt, vf)

    def _exec_inst(self, fn: SpvFunction, inst: SpvInstruction, state: ExecState) -> None:
        op, ops, res, rty, ssa = inst.opcode, inst.operands, inst.result_id, inst.type_id, state.ssa
        if op in (Op.MemoryBarrier, Op.Nop, Op.Line, Op.NoLine):
            return
        if op == Op.ControlBarrier:
            self._handle_control_barrier(inst, state)
        elif op == Op.Store:
            self._store_ptr(ssa[ops[0]], ssa[ops[1]], state, inst)
        elif op == Op.FunctionCall:
            outcomes = self._call_function(self.mod.functions[ops[0]], [ssa[a] for a in ops[1:]], state)
            assert outcomes, f"FunctionCall %{ops[0]} returned 0 paths"
            mst, mrv = outcomes[0]
            if len(outcomes) == 1:
                state.local_mem, state.path_cond = mst.local_mem, mst.path_cond
            else:
                for sk, rk in outcomes[1:]:
                    for b, ws in sk.binding_writes.items():
                        mst.binding_writes.setdefault(b, []).extend(ws)
                    if mrv is not None and rk is not None:
                        mrv = _ite_merge(sk.path_cond, rk, mrv)
            state.wg_mem, state.wg_sym_arrays, state.binding_writes, state.barrier_epoch = mst.wg_mem, mst.wg_sym_arrays, mst.binding_writes, mst.barrier_epoch
            if res is not None:
                ssa[res] = mrv
        elif op in _SIMPLE_OP_DISPATCH:
            ssa[res] = _SIMPLE_OP_DISPATCH[op](self, ops, rty, state, inst)
        elif op in _INT_BINOP_Z3:
            ssa[res] = self._eval_int_binop(op, rty, ssa[ops[0]], ssa[ops[1]])
        elif op in _INT_CMP_Z3:
            ssa[res] = self._eval_int_cmp(op, ops[0], ops[1], ssa[ops[0]], ssa[ops[1]])
        elif op in _FP_BINOP_SPEC:
            ev_name, fn_op = _FP_BINOP_SPEC[op]
            val = self._map_typed(rty, fn_op, ssa[ops[0]], ssa[ops[1]], fp_conv=True)
            if ev_name is not None:
                self.trace.float_ops.append(FloatOpEvent(ev_name, inst.word_offset, res, self._fp_width(rty), (ssa[ops[0]], ssa[ops[1]]), val, state.path_cond))
            ssa[res] = val
        elif op in _FP_ORD_CMP:
            w = self._fp_width(self.mod.inst_by_id[ops[0]].type_id) if ops[0] in self.mod.inst_by_id else 32
            ssa[res] = _FP_ORD_CMP[op](self._to_fp(ssa[ops[0]], w), self._to_fp(ssa[ops[1]], w))
        elif op == Op.Bitcast:
            src, dst_ty = ssa[ops[0]], self.mod.types[rty]
            src_ty_id = self.mod.inst_by_id[ops[0]].type_id if ops[0] in self.mod.inst_by_id else None
            if dst_ty.kind == "vector" and dst_ty.count == 2 and self.mod.types[dst_ty.elem_type].kind == "float" and self.mod.types[dst_ty.elem_type].width == 16:
                bv32 = self._pack_any_to_bv(src, src_ty_id, 32)
                val = fsmt.unpack_float2x16(bv32)
                self.trace.bitcasts.append(BitcastEvent(inst.word_offset, res, bv32, "v2half", val, state.path_cond))
            else:
                bv = self._pack_any_to_bv(src, src_ty_id, self.mod.type_byte_size(rty, self.const_env) * 8)
                val = self._unpack_bv_to_type(bv, rty)
                if dst_ty.kind == "float":
                    self.trace.bitcasts.append(BitcastEvent(inst.word_offset, res, bv, f"f{dst_ty.width}", val, state.path_cond))
            ssa[res] = val
        elif op == Op.FConvert:
            val = self._map_typed(rty, lambda x: x, ssa[ops[0]], fp_conv=True)
            self.trace.float_ops.append(FloatOpEvent("FConvert", inst.word_offset, res, self._fp_width(rty), (ssa[ops[0]],), val, state.path_cond))
            ssa[res] = val
        elif op in (Op.ConvertSToF, Op.ConvertUToF):
            fsort = z3.Float16() if self._fp_width(rty) == 16 else z3.Float32()
            src_w, is_s = (self._int_width(self.mod.inst_by_id[ops[0]].type_id) if ops[0] in self.mod.inst_by_id else 32), (op == Op.ConvertSToF)
            val = self._map_typed(rty, lambda x: (z3.fpSignedToFP if is_s else z3.fpUnsignedToFP)(fsmt.rne(), _as_bv(x, src_w, signed=is_s), fsort), ssa[ops[0]])
            self.trace.i2f_ops.append(IntToFloatEvent(is_s, inst.word_offset, res, ssa[ops[0]], val, state.path_cond))
            ssa[res] = val
        elif op == Op.ExtInst:
            ext_op, args = ops[1], [ssa[a] for a in ops[2:]]
            val = self._eval_glsl_ext(ext_op, rty, args)
            if ext_op == GLSLstd450.Fma:
                self.trace.float_ops.append(FloatOpEvent("Fma", inst.word_offset, res, self._fp_width(rty), tuple(args), val, state.path_cond))
            ssa[res] = val
        elif op in (Op.BitFieldUExtract, Op.BitFieldSExtract):
            ssa[res] = self._exec_bitfield(op, ops, ssa)
        elif op in (Op.LogicalAnd, Op.LogicalOr):
            a, b = ssa[ops[0]], ssa[ops[1]]
            ca, cb, sv = _try_concrete_bool(a), _try_concrete_bool(b), op != Op.LogicalAnd
            ssa[res] = sv if (ca is sv or cb is sv) else ((not sv) if (ca is (not sv) and cb is (not sv)) else z3.simplify((z3.Or if sv else z3.And)(_as_bool(a), _as_bool(b))))
        elif op == Op.GroupNonUniformBallot:
            self.trace.subgroup_events.append(("ballot", (res, _as_bool(ssa[ops[1]])), state.path_cond))
            ov = self.env.subgroup_ballot_overrides.get(res, z3.BitVec(f"ballot_{res}", 32))
            ssa[res] = ov if (isinstance(ov, tuple) and len(ov) == 4) else (ov, z3.BitVecVal(0, 32), z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))
        elif op == Op.GroupNonUniformShuffleXor:
            occ = state.shuffle_xor_occ.get(res, 0)
            state.shuffle_xor_occ[res] = occ + 1
            self.trace.subgroup_events.append((inst.opname, (res, ssa[ops[1]], ssa[ops[2]]), state.path_cond))
            ovs = self.env.subgroup_shuffle_xor_overrides
            ssa[res] = ovs[(res, occ)] if (res, occ) in ovs else (ovs[res] if res in ovs else self._fresh_symbolic_for_type(rty, f"shuffle_xor_{res}_{occ}"))
        elif op in (Op.GroupNonUniformFAdd, Op.GroupNonUniformIAdd, Op.GroupNonUniformFMax):
            val = ssa[ops[2]]
            self.trace.subgroup_events.append((inst.opname, (res, val), state.path_cond))
            ovs = self.env.subgroup_fmax_overrides if op == Op.GroupNonUniformFMax else (self.env.subgroup_iadd_overrides if op == Op.GroupNonUniformIAdd else {})
            ssa[res] = ovs.get(res, val)
        elif op in (Op.CooperativeMatrixLoadKHR, Op.CooperativeMatrixStoreKHR):
            is_load, ptr = op == Op.CooperativeMatrixLoadKHR, ssa[ops[0]]
            cm_ty = self.mod.types[rty if is_load else self.mod.inst_by_id[ops[1]].type_id]
            base_var = self.mod.global_vars.get(ptr.var_id)
            bty = self.mod.types[base_var.pointee_type_id] if base_var is not None else None
            arr_len = int(self.const_env[bty.length_id]) if (bty is not None and bty.kind == "array") else None
            self.trace.coopmat_events.append(CoopMatEvent(
                "load" if is_load else "store", ptr.var_name, "Workgroup" if ptr.storage_class == StorageClass.Workgroup else "StorageBuffer",
                ptr.index_path[0] if ptr.index_path else 0, ssa[ops[2 if is_load else 3]], _try_concrete_int(ssa[ops[1 if is_load else 2]]) or 0,
                int(self.const_env[cm_ty.rows_id]), int(self.const_env[cm_ty.cols_id]),
                self.mod.type_byte_size(cm_ty.elem_type, self.const_env), arr_len, state.path_cond, inst.word_offset,
            ))
            if is_load:
                ssa[res] = [self._to_fp(0.0, self.mod.types[cm_ty.elem_type].width)] * self._coopmat_len(cm_ty)
        else:
            raise NotImplementedError(f"Unsupported SPIR-V opcode {inst.opname} (#{op}) at word {inst.word_offset}")

    def _fresh_symbolic_for_type(self, type_id: int, prefix: str) -> Any:
        ty = self.mod.types[type_id]
        if ty.kind == "vector":
            return tuple(self._fresh_symbolic_for_type(ty.elem_type, f"{prefix}_{i}") for i in range(ty.count))
        if ty.kind == "float":
            return z3.FP(prefix, z3.Float16() if ty.width == 16 else z3.Float32())
        if ty.kind == "int":
            return z3.BitVec(prefix, ty.width)
        return z3.Bool(prefix) if ty.kind == "bool" else z3.BitVec(prefix, 32)

    def _pack_any_to_bv(self, val: Any, src_ty_id: int | None, expected_bits: int) -> z3.BitVecRef:
        if isinstance(val, tuple):
            elem_tid = self.mod.types[src_ty_id].elem_type if (src_ty_id is not None and self.mod.types[src_ty_id].kind == "vector") else None
            ebits = expected_bits // max(1, len(val))
            return z3.Concat(*reversed([self._pack_any_to_bv(v, elem_tid, ebits) for v in val]))
        if isinstance(val, z3.FPRef):
            return fsmt.fp16_to_bv16(val) if val.sort() == z3.Float16() else fsmt.fp32_to_bv32(val)
        if isinstance(val, float):
            return fsmt.bv16_from_float(val) if expected_bits == 16 else z3.BitVecVal(struct.unpack("<I", struct.pack("<f", val))[0], 32)
        return _as_bv(val, expected_bits)

    def _unpack_bv_to_type(self, bv: z3.BitVecRef, dst_ty_id: int) -> Any:
        dst_ty = self.mod.types[dst_ty_id]
        if dst_ty.kind == "vector":
            ebits = self.mod.type_byte_size(dst_ty.elem_type, self.const_env) * 8
            return tuple(self._unpack_bv_to_type(z3.Extract((i + 1) * ebits - 1, i * ebits, bv), dst_ty.elem_type) for i in range(dst_ty.count))
        if dst_ty.kind == "float":
            return fsmt.bv16_to_fp16(z3.Extract(15, 0, bv)) if dst_ty.width == 16 else fsmt.bv32_to_fp32(z3.Extract(31, 0, bv))
        if dst_ty.kind == "int":
            return bv if bv.size() == dst_ty.width else _as_bv(bv, dst_ty.width)
        return bv

    def _conv_int(self, val: Any, width: int, signed: bool) -> Any:
        ci = _try_concrete_int(val)
        if ci is not None:
            v = ci & ((1 << width) - 1)
            return v - (1 << width) if (signed and (v & (1 << (width - 1)))) else v
        return _as_bv(val, width, signed=signed)

    def _eval_int_binop(self, op: int, rty: int, a: Any, b: Any) -> Any:
        w = self._int_width(rty)
        mask = (1 << w) - 1

        def scalar(x: Any, y: Any) -> Any:
            cx, cy = _try_concrete_int(x), _try_concrete_int(y)
            if cx is not None and cy is not None and op in _INT_BINOP_CONCRETE:
                return _INT_BINOP_CONCRETE[op](cx & mask, cy & mask, w, mask)
            return _INT_BINOP_Z3[op](_as_bv(x, w), _as_bv(y, w))

        return self._map_typed(rty, scalar, a, b)

    def _eval_int_cmp(self, op: int, id0: int, id1: int, a: Any, b: Any) -> Any:
        t0 = self.mod.inst_by_id[id0].type_id if id0 in self.mod.inst_by_id else None
        w = self._int_width(t0) if t0 else 32
        ca, cb = _try_concrete_int(a), _try_concrete_int(b)
        if ca is not None and cb is not None:
            mask, sign = (1 << w) - 1, 1 << (w - 1)
            ua, ub = ca & mask, cb & mask
            return _INT_CMP_CONCRETE[op](ua, ub, ua - (1 << w) if (ua & sign) else ua, ub - (1 << w) if (ub & sign) else ub)
        return z3.simplify(_INT_CMP_Z3[op](_as_bv(a, w), _as_bv(b, w)))

    def _eval_glsl_ext(self, ext_op: int, rty: int, args: list[Any]) -> Any:
        if ext_op in _GLSL_OPS:
            return _GLSL_OPS[ext_op](self, rty, args)
        raise NotImplementedError(f"Unsupported GLSL.std.450 ExtInst #{ext_op}")
