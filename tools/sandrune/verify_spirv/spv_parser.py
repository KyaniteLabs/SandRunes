"""Pure-stdlib SPIR-V binary parser, spec-constant evaluator, type resolver, and ALU counter."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field, make_dataclass
from typing import Any

from .spv_constants import (
    BRANCH_TERMINATORS, BUILTIN_NAMES, Decoration, GLSLstd450, OP_NAMES,
    OPS_WITH_RESULT_ONLY, OPS_WITH_TYPE_AND_RESULT, Op, SPIRV_MAGIC, STORAGE_CLASS_NAMES,
)

def _decode_string(words: tuple[int, ...]) -> str:
    raw = struct.pack(f"<{len(words)}I", *words)
    nul = raw.find(b"\x00")
    return (raw[:nul] if nul >= 0 else raw).decode("utf-8", errors="replace")

def _mask_n(bits: int) -> int:
    return (1 << bits) - 1

def _to_signed(val: int, bits: int) -> int:
    val &= _mask_n(bits)
    return val - (1 << bits) if (val & (1 << (bits - 1))) else val

@dataclass(frozen=True)
class SpvInstruction:
    word_offset: int
    opcode: int
    words: tuple[int, ...]
    type_id: int | None = None
    result_id: int | None = None

    @property
    def opname(self) -> str:
        return OP_NAMES.get(self.opcode, f"Op#{self.opcode}")

    @property
    def operands(self) -> tuple[int, ...]:
        return self.words[3:] if (self.type_id is not None and self.result_id is not None) else (self.words[2:] if self.result_id is not None else self.words[1:])

SpvType = make_dataclass("SpvType", [
    ("type_id", int), ("kind", str), ("width", int, 0), ("signed", bool, False),
    ("elem_type", int, 0), ("count", int, 0), ("length_id", int, 0), ("member_types", tuple[int, ...], ()),
    ("storage_class", int, 0), ("pointee_type", int, 0), ("return_type", int, 0), ("param_types", tuple[int, ...], ()),
    ("scope_id", int, 0), ("rows_id", int, 0), ("cols_id", int, 0), ("use_id", int, 0),
], frozen=True)
SpvConstantDef = make_dataclass("SpvConstantDef", [
    ("result_id", int), ("type_id", int), ("kind", str), ("value", Any, None),
    ("constituents", tuple[int, ...], ()), ("sub_opcode", int, 0), ("sub_operands", tuple[int, ...], ()), ("is_spec", bool, False),
], frozen=True)
SpvVariable = make_dataclass("SpvVariable", [
    ("var_id", int), ("ptr_type_id", int), ("pointee_type_id", int), ("storage_class", int), ("initializer_id", int | None, None),
], frozen=True)
SpvBlock = make_dataclass("SpvBlock", [
    ("label_id", int), ("phis", list[SpvInstruction], field(default_factory=list)),
    ("instructions", list[SpvInstruction], field(default_factory=list)),
    ("merge_inst", SpvInstruction | None, None), ("terminator", SpvInstruction | None, None),
])
SpvFunction = make_dataclass("SpvFunction", [
    ("func_id", int), ("return_type_id", int), ("func_type_id", int), ("name", str, ""),
    ("params", list[tuple[int, int]], field(default_factory=list)), ("local_vars", list[SpvVariable], field(default_factory=list)),
    ("blocks", list[SpvBlock], field(default_factory=list)), ("block_map", dict[int, SpvBlock], field(default_factory=dict)),
])
SpvEntryPoint = make_dataclass("SpvEntryPoint", [("exec_model", int), ("func_id", int), ("name", str), ("interfaces", tuple[int, ...])])

_SPEC_INT_BINOPS = {
    Op.IAdd: lambda a, b: a + b, Op.ISub: lambda a, b: a - b, Op.IMul: lambda a, b: a * b,
    Op.ShiftLeftLogical: lambda a, b: a << b, Op.ShiftRightArithmetic: lambda a, b: a >> b,
    Op.BitwiseAnd: lambda a, b: a & b, Op.BitwiseOr: lambda a, b: a | b, Op.BitwiseXor: lambda a, b: a ^ b,
}
_SPEC_UNOPS = {Op.Not: lambda a: ~a, Op.SNegate: lambda a: -a, Op.UConvert: lambda a: a, Op.SConvert: lambda a: a}
_SPEC_BOOL_OPS = {
    Op.LogicalNot: lambda v: not bool(v[0]), Op.LogicalAnd: lambda v: bool(v[0]) and bool(v[1]),
    Op.LogicalOr: lambda v: bool(v[0]) or bool(v[1]), Op.IEqual: lambda v: v[0] == v[1],
    Op.INotEqual: lambda v: v[0] != v[1], Op.Select: lambda v: v[1] if v[0] else v[2],
}
_SPEC_CMP_OPS = {
    Op.UGreaterThan: (False, lambda a, b: a > b), Op.UGreaterThanEqual: (False, lambda a, b: a >= b),
    Op.ULessThan: (False, lambda a, b: a < b), Op.ULessThanEqual: (False, lambda a, b: a <= b),
    Op.SGreaterThan: (True, lambda a, b: a > b), Op.SGreaterThanEqual: (True, lambda a, b: a >= b),
    Op.SLessThan: (True, lambda a, b: a < b), Op.SLessThanEqual: (True, lambda a, b: a <= b),
}

@dataclass
class SpvModule:
    version: int
    generator: int
    bound: int
    capabilities: list[int] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    ext_inst_imports: dict[int, str] = field(default_factory=dict)
    entry_points: list[SpvEntryPoint] = field(default_factory=list)
    local_size: tuple[int, int, int] = (1, 1, 1)
    names: dict[int, str] = field(default_factory=dict)
    member_names: dict[tuple[int, int], str] = field(default_factory=dict)
    decorations: dict[int, dict[int, list[int]]] = field(default_factory=dict)
    member_decorations: dict[tuple[int, int], dict[int, list[int]]] = field(default_factory=dict)
    types: dict[int, SpvType] = field(default_factory=dict)
    constants: dict[int, SpvConstantDef] = field(default_factory=dict)
    global_vars: dict[int, SpvVariable] = field(default_factory=dict)
    functions: dict[int, SpvFunction] = field(default_factory=dict)
    instructions: list[SpvInstruction] = field(default_factory=list)
    inst_by_id: dict[int, SpvInstruction] = field(default_factory=dict)

    def _dec0(self, target_id: int, dec: int) -> int | None:
        decs = self.decorations.get(target_id)
        return decs[dec][0] if decs and dec in decs else None

    def spec_id_map(self) -> dict[int, int]:
        return {decs[Decoration.SpecId][0]: tid for tid, decs in self.decorations.items() if Decoration.SpecId in decs}

    def spec_id_for_var(self, res_id: int) -> int | None:
        return self._dec0(res_id, Decoration.SpecId)

    def get_binding(self, var_id: int) -> int | None:
        return self._dec0(var_id, Decoration.Binding)

    def get_builtin(self, var_id: int) -> int | None:
        return self._dec0(var_id, Decoration.BuiltIn)

    def get_builtin_name(self, var_id: int) -> str | None:
        b = self.get_builtin(var_id)
        return BUILTIN_NAMES.get(b) if b is not None else None

    def get_array_stride(self, type_id: int) -> int | None:
        return self._dec0(type_id, Decoration.ArrayStride)

    def get_member_offset(self, struct_type_id: int, member_idx: int) -> int:
        decs = self.member_decorations.get((struct_type_id, member_idx))
        if decs and Decoration.Offset in decs:
            return decs[Decoration.Offset][0]
        raise KeyError(f"Missing Offset decoration on struct %{struct_type_id} member {member_idx}")

    def type_byte_size(self, type_id: int, const_env: dict[int, Any] | None = None) -> int:
        t = self.types[type_id]
        if t.kind == "bool":
            return 4
        if t.kind in ("int", "float"):
            return t.width // 8
        if t.kind in ("vector", "matrix"):
            return t.count * self.type_byte_size(t.elem_type, const_env)
        if t.kind == "array":
            stride = self.get_array_stride(type_id)
            env = self.specialize({}) if const_env is None else const_env
            return int(env[t.length_id]) * (stride if stride is not None else self.type_byte_size(t.elem_type, env))
        if t.kind == "struct":
            return 0 if not t.member_types else self.get_member_offset(type_id, len(t.member_types) - 1) + self.type_byte_size(t.member_types[-1], const_env)
        raise ValueError(f"Cannot compute byte size for type kind {t.kind} (%{type_id})")

    def struct_field_offsets(self, struct_type_id: int) -> list[int]:
        assert self.types[struct_type_id].kind == "struct"
        return [self.get_member_offset(struct_type_id, i) for i in range(len(self.types[struct_type_id].member_types))]

    def specialize(self, spec_values: dict[int, int] | None = None) -> dict[int, Any]:
        spec_values, env = spec_values or {}, {}
        for cid, c in self.constants.items():
            ty = self.types[c.type_id]
            sid = self.spec_id_for_var(cid) if c.is_spec else None
            if c.kind == "bool":
                env[cid] = bool(spec_values[sid]) if (sid is not None and sid in spec_values) else bool(c.value)
            elif c.kind == "int":
                env[cid] = (_to_signed(int(spec_values[sid]), ty.width) if ty.signed else (int(spec_values[sid]) & _mask_n(ty.width))) if (sid is not None and sid in spec_values) else c.value
            elif c.kind == "float":
                env[cid] = c.value
            elif c.kind == "null":
                env[cid] = self._null_value(c.type_id)
            elif c.kind == "composite":
                env[cid] = tuple(env[el] for el in c.constituents)
            elif c.kind == "spec_op":
                env[cid] = self._eval_spec_op(c.type_id, c.sub_opcode, c.sub_operands, env)
        return env

    def _null_value(self, type_id: int) -> Any:
        t = self.types[type_id]
        if t.kind == "bool":
            return False
        if t.kind == "float":
            return 0.0
        if t.kind in ("vector", "matrix"):
            return tuple(self._null_value(t.elem_type) for _ in range(t.count))
        return tuple(self._null_value(mt) for mt in t.member_types) if t.kind == "struct" else 0

    def _eval_spec_op(self, type_id: int, sub_op: int, args: tuple[int, ...], env: dict[int, Any]) -> Any:
        ty = self.types[type_id]
        if sub_op == Op.CompositeExtract:
            cur = env[args[0]]
            for idx in args[1:]:
                cur = cur[idx]
            return cur
        if sub_op == Op.CompositeInsert:
            comp = list(env[args[1]])
            if len(args) == 3:
                comp[args[2]] = env[args[0]]
            return tuple(comp)
        if sub_op == Op.VectorShuffle:
            v1, v2 = env[args[0]], env[args[1]]
            return tuple(v1[idx] if idx < len(v1) else v2[idx - len(v1)] for idx in args[2:])
        vals = [env[a] for a in args]
        wrap = lambda v: _to_signed(v, ty.width) if ty.signed else (v & _mask_n(ty.width))
        if sub_op in _SPEC_INT_BINOPS:
            return wrap(_SPEC_INT_BINOPS[sub_op](vals[0], vals[1]))
        if sub_op in _SPEC_UNOPS:
            return wrap(_SPEC_UNOPS[sub_op](vals[0]))
        if sub_op in _SPEC_BOOL_OPS:
            return _SPEC_BOOL_OPS[sub_op](vals)
        if sub_op in (Op.UDiv, Op.UMod):
            m = _mask_n(ty.width)
            a0, a1 = vals[0] & m, vals[1] & m
            return 0 if a1 == 0 else wrap((a0 // a1) if sub_op == Op.UDiv else (a0 % a1))
        if sub_op == Op.SDiv:
            a0, a1 = _to_signed(vals[0], ty.width), _to_signed(vals[1], ty.width)
            return 0 if a1 == 0 else wrap(-(abs(a0) // abs(a1)) if (a0 < 0) ^ (a1 < 0) else (abs(a0) // abs(a1)))
        if sub_op == Op.ShiftRightLogical:
            arg_ty = self.types[self.constants[args[0]].type_id] if args[0] in self.constants else ty
            return wrap((vals[0] & _mask_n(arg_ty.width)) >> vals[1])
        if sub_op in _SPEC_CMP_OPS:
            is_s, fn = _SPEC_CMP_OPS[sub_op]
            w = self.types[self.constants[args[0]].type_id].width
            return fn(_to_signed(vals[0], w) if is_s else (vals[0] & _mask_n(w)), _to_signed(vals[1], w) if is_s else (vals[1] & _mask_n(w)))
        raise NotImplementedError(f"Unsupported OpSpecConstantOp sub-opcode {OP_NAMES.get(sub_op, sub_op)}")

    def find_function_by_name(self, prefix: str, exact: bool = False) -> SpvFunction | None:
        return next((fn for fn in self.functions.values() if ((fn.name == prefix) if exact else fn.name.startswith(prefix))), None)

    def entry_function(self, name: str = "main") -> SpvFunction:
        for ep in self.entry_points:
            if ep.name == name:
                return self.functions[ep.func_id]
        raise KeyError(f"Entry point {name!r} not found")

    def workgroup_memory_bytes(self, spec_values: dict[int, int] | None = None) -> tuple[int, dict[str, int]]:
        env = self.specialize(spec_values)
        bd = {self.names.get(vid, f"wg_{vid}"): self.type_byte_size(v.pointee_type_id, env) for vid, v in self.global_vars.items() if STORAGE_CLASS_NAMES.get(v.storage_class) == "Workgroup"}
        return sum(bd.values()), bd

def _decode_float_constant(width: int, words: tuple[int, ...]) -> float:
    if width == 16:
        return float(struct.unpack("<e", struct.pack("<H", words[0] & 0xFFFF))[0])
    if width == 32:
        return float(struct.unpack("<f", struct.pack("<I", words[0]))[0])
    if width == 64:
        return float(struct.unpack("<d", struct.pack("<II", words[0], words[1]))[0])
    raise ValueError(f"Unsupported float width {width}")

_TYPE_PARSERS = {
    Op.TypeVoid: lambda w: SpvType(w[1], "void"), Op.TypeBool: lambda w: SpvType(w[1], "bool"),
    Op.TypeInt: lambda w: SpvType(w[1], "int", width=w[2], signed=bool(w[3])),
    Op.TypeFloat: lambda w: SpvType(w[1], "float", width=w[2]),
    Op.TypeVector: lambda w: SpvType(w[1], "vector", elem_type=w[2], count=w[3]),
    Op.TypeMatrix: lambda w: SpvType(w[1], "matrix", elem_type=w[2], count=w[3]),
    Op.TypeArray: lambda w: SpvType(w[1], "array", elem_type=w[2], length_id=w[3]),
    Op.TypeRuntimeArray: lambda w: SpvType(w[1], "runtime_array", elem_type=w[2]),
    Op.TypeStruct: lambda w: SpvType(w[1], "struct", member_types=w[2:]),
    Op.TypePointer: lambda w: SpvType(w[1], "pointer", storage_class=w[2], pointee_type=w[3]),
    Op.TypeFunction: lambda w: SpvType(w[1], "function", return_type=w[2], param_types=w[3:]),
    Op.TypeCooperativeMatrixKHR: lambda w: SpvType(w[1], "coopmat", elem_type=w[2], scope_id=w[3], rows_id=w[4], cols_id=w[5], use_id=w[6]),
}

def parse_spirv_bytes(data: bytes) -> SpvModule:
    """Parse raw SPIR-V binary bytes into a structured SpvModule."""
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError(f"Invalid SPIR-V byte length: {len(data)}")
    words = struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] != SPIRV_MAGIC:
        raise ValueError(f"Bad SPIR-V magic: 0x{words[0]:08x}")
    mod = SpvModule(words[1], words[2], words[3])
    cur_func = cur_block = pending_merge = None
    pos, nwords = 5, len(words)
    while pos < nwords:
        wc, op = words[pos] >> 16, words[pos] & 0xFFFF
        if wc == 0 or pos + wc > nwords:
            raise ValueError(f"Corrupt instruction at word {pos}: wc={wc}")
        iw = words[pos : pos + wc]
        type_id = iw[1] if op in OPS_WITH_TYPE_AND_RESULT and wc >= 3 else None
        result_id = iw[2] if (op in OPS_WITH_TYPE_AND_RESULT and wc >= 3) else (iw[1] if (op in OPS_WITH_RESULT_ONLY and wc >= 2) else None)
        inst = SpvInstruction(pos, op, iw, type_id, result_id)
        mod.instructions.append(inst)
        if result_id is not None:
            mod.inst_by_id[result_id] = inst
        if op in _TYPE_PARSERS:
            mod.types[iw[1]] = _TYPE_PARSERS[op](iw)
        elif op == Op.Capability:
            mod.capabilities.append(iw[1])
        elif op == Op.Extension:
            mod.extensions.append(_decode_string(iw[1:]))
        elif op == Op.ExtInstImport:
            mod.ext_inst_imports[iw[1]] = _decode_string(iw[2:])
        elif op == Op.EntryPoint:
            raw_b = struct.pack(f"<{wc - 3}I", *iw[3:])
            nul = raw_b.find(b"\x00")
            mod.entry_points.append(SpvEntryPoint(iw[1], iw[2], raw_b[:nul].decode("utf-8", errors="replace"), iw[3 + (nul + 4) // 4 :]))
        elif op == Op.ExecutionMode and len(iw) >= 6 and iw[2] == 17:
            mod.local_size = (iw[3], iw[4], iw[5])
        elif op == Op.Name:
            mod.names[iw[1]] = _decode_string(iw[2:])
        elif op == Op.MemberName:
            mod.member_names[(iw[1], iw[2])] = _decode_string(iw[3:])
        elif op == Op.Decorate:
            mod.decorations.setdefault(iw[1], {})[iw[2]] = list(iw[3:])
        elif op == Op.MemberDecorate:
            mod.member_decorations.setdefault((iw[1], iw[2]), {})[iw[3]] = list(iw[4:])
        elif op in (Op.ConstantTrue, Op.SpecConstantTrue, Op.ConstantFalse, Op.SpecConstantFalse):
            mod.constants[iw[2]] = SpvConstantDef(iw[2], iw[1], "bool", value=op in (Op.ConstantTrue, Op.SpecConstantTrue), is_spec=op in (Op.SpecConstantTrue, Op.SpecConstantFalse))
        elif op in (Op.Constant, Op.SpecConstant):
            ty = mod.types[iw[1]]
            if ty.kind == "int":
                ri = iw[3] if ty.width <= 32 else (iw[3] | (iw[4] << 32))
                val, kind = (_to_signed(ri, ty.width) if ty.signed else (ri & _mask_n(ty.width))), "int"
            elif ty.kind == "float":
                val, kind = _decode_float_constant(ty.width, iw[3:]), "float"
            else:
                val, kind = iw[3], "int"
            mod.constants[iw[2]] = SpvConstantDef(iw[2], iw[1], kind, value=val, is_spec=(op == Op.SpecConstant))
        elif op in (Op.ConstantComposite, Op.SpecConstantComposite):
            mod.constants[iw[2]] = SpvConstantDef(iw[2], iw[1], "composite", constituents=iw[3:], is_spec=(op == Op.SpecConstantComposite))
        elif op == Op.ConstantNull:
            mod.constants[iw[2]] = SpvConstantDef(iw[2], iw[1], "null")
        elif op == Op.SpecConstantOp:
            mod.constants[iw[2]] = SpvConstantDef(iw[2], iw[1], "spec_op", sub_opcode=iw[3], sub_operands=iw[4:], is_spec=True)
        elif op == Op.Variable:
            var = SpvVariable(iw[2], iw[1], mod.types[iw[1]].pointee_type, iw[3], iw[4] if wc >= 5 else None)
            (cur_func.local_vars.append(var) if cur_func is not None else mod.global_vars.__setitem__(var.var_id, var))
        elif op == Op.Function:
            cur_func, cur_block = SpvFunction(iw[2], iw[1], iw[4], name=mod.names.get(iw[2], "")), None
            mod.functions[cur_func.func_id] = cur_func
        elif op == Op.FunctionParameter:
            assert cur_func is not None
            cur_func.params.append((iw[2], iw[1]))
        elif op == Op.FunctionEnd:
            cur_func = cur_block = pending_merge = None
        elif cur_func is not None:
            if op == Op.Label:
                cur_block, pending_merge = SpvBlock(label_id=iw[1]), None
                cur_func.blocks.append(cur_block)
                cur_func.block_map[cur_block.label_id] = cur_block
            elif cur_block is not None:
                if op == Op.Phi:
                    cur_block.phis.append(inst)
                elif op in (Op.SelectionMerge, Op.LoopMerge):
                    pending_merge = inst
                elif op in BRANCH_TERMINATORS:
                    cur_block.merge_inst, cur_block.terminator, pending_merge = pending_merge, inst, None
                else:
                    cur_block.instructions.append(inst)
        pos += wc
    for fid, fn in mod.functions.items():
        if not fn.name and fid in mod.names:
            fn.name = mod.names[fid]
    return mod

_ALU_SKIP_OPS = frozenset({Op.FunctionEnd, Op.Label, Op.Branch, Op.SelectionMerge, Op.LoopMerge, Op.Variable})
_ALU_FP_OPS = frozenset({Op.FAdd, Op.FSub, Op.FMul, Op.FNegate, Op.VectorTimesScalar, Op.FDiv})
_ALU_CAT_MAP: dict[int, str] = {
    op: cat for cat, ops in (
        ("bitwise", (Op.BitwiseAnd, Op.BitwiseOr, Op.BitwiseXor, Op.Not)),
        ("shift", (Op.ShiftLeftLogical, Op.ShiftRightLogical, Op.ShiftRightArithmetic, Op.BitFieldUExtract, Op.BitFieldSExtract)),
        ("int_add_sub", (Op.IAdd, Op.ISub, Op.SNegate)), ("int_mul", (Op.IMul, Op.UMulExtended, Op.SMulExtended)),
        ("bitcount", (Op.BitCount,)), ("i2f_f2i", (Op.ConvertSToF, Op.ConvertUToF, Op.ConvertFToS, Op.ConvertFToU)),
        ("bitcast", (Op.Bitcast,)), ("select", (Op.Select,)), ("mem_load", (Op.Load,)), ("mem_store", (Op.Store,)),
        ("subgroup", (Op.GroupNonUniformBallot, Op.GroupNonUniformFAdd, Op.GroupNonUniformIAdd, Op.GroupNonUniformFMax, Op.GroupNonUniformElect)),
        ("coopmat", (Op.CooperativeMatrixLoadKHR, Op.CooperativeMatrixStoreKHR, Op.CooperativeMatrixMulAddKHR, Op.CooperativeMatrixLengthKHR)),
    ) for op in ops
}

def count_spirv_alu_stats(module: SpvModule) -> dict[str, int]:
    """Count compiled executable SPIR-V instructions by ALU/memory/conversion category."""
    cats = dict.fromkeys(("bitwise", "shift", "int_add_sub", "int_mul", "bitcount", "i2f_f2i", "f16_arith", "f32_arith", "fma", "bitcast", "select", "mem_load", "mem_store", "subgroup", "coopmat", "total_exec_ops"), 0)
    in_exec = False
    for inst in module.instructions:
        op = inst.opcode
        if op == Op.Function:
            in_exec = True
            continue
        if not in_exec or op in _ALU_SKIP_OPS:
            continue
        cats["total_exec_ops"] += 1
        if (cat := _ALU_CAT_MAP.get(op)) is not None:
            cats[cat] += 1
        elif op == Op.ExtInst:
            ext_op = inst.words[4]
            if ext_op == GLSLstd450.Fma:
                cats["fma"] += 1
            elif ext_op in (GLSLstd450.UnpackHalf2x16, GLSLstd450.PackHalf2x16):
                cats["bitcast"] += 1
        elif op in _ALU_FP_OPS:
            ty = module.types.get(inst.type_id) if inst.type_id else None
            ety = module.types.get(ty.elem_type) if (ty and ty.kind == "vector") else ty
            cats["f16_arith" if (ety and ety.kind == "float" and ety.width == 16) else "f32_arith"] += 1
    return cats
