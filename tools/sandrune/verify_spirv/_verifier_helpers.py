"""Shared Z3, SPIR-V lifter, FP16 DAG, Q1_0, and subgroup verification helpers."""

from __future__ import annotations

import re
import struct
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

import z3

from . import fp16_smt as fsmt
from .compiler import PC_DEQUANT, PC_MUL_MAT_VEC, PC_QUANTIZE_Q1_0_PLANES
from .lifter import LiftTrace, SpvSymbolicLifter, SymbolicEnv, _as_bool, _as_bv, _try_concrete_int
from .spv_parser import SpvModule

Z3_TIMEOUT_MS = 20000
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_FP_ARITH_KINDS = {z3.Z3_OP_FPA_ADD, z3.Z3_OP_FPA_SUB, z3.Z3_OP_FPA_MUL, z3.Z3_OP_FPA_FMA, z3.Z3_OP_FPA_DIV}
_QUICK_FP16_BVS = tuple(
    struct.unpack("<H", struct.pack("<e", qv))[0] & 0x7FFF
    for qv in (
        0.0, 0.25, 0.5, 0.9375, 1.0, 1.9375, 3.0, 4.0, 7.9375, 15.0, 31.0, 32.0, 63.0, 64.0,
        79.0, 113.0, 127.0, 128.0, 256.0, 512.0, 1008.0, 1024.0, 1028.0, 1055.0, 1056.0, 2016.0, 4064.0,
    )
)


@dataclass
class CheckResult:
    name: str
    category: str  # "decode" | "bounds" | "subgroup" | "numeric"
    shader: str
    status: str  # "PASS" | "HOST-GUARDED" | "FAIL"
    details: str
    counterexample: dict[str, Any] = field(default_factory=dict)
    host_guard: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "category": self.category, "shader": self.shader,
            "status": self.status, "details": self.details, "counterexample": self.counterexample,
            "host_guard": self.host_guard, "elapsed_ms": round(self.elapsed_ms, 2),
        }


class _CheckFail(Exception):
    def __init__(self, cex: dict[str, Any], msg: str = "", guard: str = "") -> None:
        super().__init__(msg)
        self.cex, self.msg, self.guard = cex, msg, guard


def mk_result(
    name: str, category: str, shader: str, status: str, details: str, t0: float,
    cex: dict[str, Any] | None = None, host_guard: str = "",
) -> CheckResult:
    return CheckResult(name, category, shader, status, details, cex or {}, host_guard, (time.monotonic() - t0) * 1000.0)


def run_check(name: str, category: str, shader: str, fn: Callable[[], str], fail_msg: str, guard: str = "") -> CheckResult:
    t0 = time.monotonic()
    try:
        return mk_result(name, category, shader, "PASS", fn(), t0, host_guard=guard)
    except _CheckFail as exc:
        return mk_result(name, category, shader, "FAIL", exc.msg or fail_msg, t0, exc.cex, exc.guard or guard)


def require(cond: bool, **cex: Any) -> None:
    if not cond:
        raise _CheckFail({k: str(v) if not isinstance(v, (dict, list)) else v for k, v in cex.items()})


def _new_solver(timeout_ms: int = Z3_TIMEOUT_MS) -> z3.Solver:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    return s


def _model_dict(m: z3.ModelRef, limit: int = 8) -> dict[str, str]:
    return {d.name(): str(m[d]) for d in list(m.decls())[:limit]}


def _prove_unsat(constraints: list[z3.BoolRef], timeout_ms: int = Z3_TIMEOUT_MS) -> tuple[bool, dict[str, str]]:
    s = _new_solver(timeout_ms)
    s.add(*constraints)
    res = s.check()
    if res == z3.unsat:
        return True, {}
    if res == z3.sat:
        return False, (_model_dict(s.model()) or {"sat": "unconditional"})
    return False, {"z3_status": str(res)}


def prove_or_fail(constraints: list[z3.BoolRef], timeout_ms: int = Z3_TIMEOUT_MS, **ctx: Any) -> None:
    ok, c = _prove_unsat(constraints, timeout_ms=timeout_ms)
    if not ok:
        raise _CheckFail({**{k: str(v) for k, v in ctx.items()}, **c})


def _is_explicit_sat(ok: bool, cex: dict[str, Any]) -> bool:
    return (not ok) and bool(cex) and ("z3_status" not in cex)


def iter_z3_ast(root: Any):
    seen, stack = set(), list(root) if isinstance(root, (tuple, list)) else [root]
    while stack:
        node = stack.pop()
        if not isinstance(node, z3.AstRef) or node.get_id() in seen:
            continue
        seen.add(node.get_id())
        yield node
        stack.extend(reversed(node.children()))


def _has_array_prefix(expr: Any, array_prefix: str) -> bool:
    return any(z3.is_array(n) and n.num_args() == 0 and str(n).startswith(array_prefix) for n in iter_z3_ast(expr))


def find_wg_root_sym(expr: Any) -> Any:
    return next((n for n in iter_z3_ast(expr) if z3.is_array(n) and n.num_args() == 0 and str(n).startswith("wg_")), None)


def _fp_mismatch(got: z3.FPRef, ref: z3.FPRef) -> z3.BoolRef:
    return z3.If(z3.fpIsNaN(ref), z3.Not(z3.fpIsNaN(got)), z3.fpNEQ(got, ref))


def _collect_select_offsets(expr: Any, array_prefix: str) -> list[int]:
    return [
        ci for n in iter_z3_ast(expr)
        if z3.is_select(n) and str(n.arg(0)).startswith(array_prefix)
        for ci in [_try_concrete_int(n.arg(1))] if ci is not None
    ]


def mem_arrays(a: str = "mem_b0", b: str = "mem_b1") -> tuple[z3.ArrayRef, z3.ArrayRef]:
    return z3.Array(a, z3.BitVecSort(32), z3.BitVecSort(8)), z3.Array(b, z3.BitVecSort(32), z3.BitVecSort(8))


def _bv8_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Select(mem, z3.BitVecVal(byte_off, 32))


def _bv16_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Concat(_bv8_read(mem, byte_off + 1), _bv8_read(mem, byte_off))


def _bv32_read(mem: z3.ArrayRef, byte_off: int) -> z3.BitVecRef:
    return z3.Concat(_bv8_read(mem, byte_off + 3), _bv8_read(mem, byte_off + 2), _bv8_read(mem, byte_off + 1), _bv8_read(mem, byte_off))


def bv32_subs(mem: z3.ArrayRef, byte_off: int, bv32: z3.BitVecRef) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
    return [(_bv8_read(mem, byte_off + bi), z3.Extract(bi * 8 + 7, bi * 8, bv32)) for bi in range(4)]


def bytes_subs(mem: z3.ArrayRef, byte_off: int, raw: bytes) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
    return [(_bv8_read(mem, byte_off + bi), z3.BitVecVal(raw[bi], 8)) for bi in range(len(raw))]


def store_bv32(arr: z3.ArrayRef, byte_off: int, bv32: z3.BitVecRef) -> z3.ArrayRef:
    for bi in range(4):
        arr = z3.Store(arr, z3.BitVecVal(byte_off + bi, 32), z3.Extract(bi * 8 + 7, bi * 8, bv32))
    return arr


def store_f32(arr: z3.ArrayRef, byte_off: int, val: float) -> z3.ArrayRef:
    raw = struct.pack("<f", val)
    for bi in range(4):
        arr = z3.Store(arr, z3.BitVecVal(byte_off + bi, 32), z3.BitVecVal(raw[bi], 8))
    return arr


def store_f16_one(arr: z3.ArrayRef, byte_off: int) -> z3.ArrayRef:
    return z3.Store(z3.Store(arr, z3.BitVecVal(byte_off, 32), z3.BitVecVal(0x00, 8)), z3.BitVecVal(byte_off + 1, 32), z3.BitVecVal(0x3C, 8))


def b_load_elems(tr: LiftTrace, b_stride: int, *, limit: int | None = None) -> set[int]:
    return {
        bo // b_stride for ld in tr.ssbo_loads(1)
        for bo in range(ld.byte_offset, ld.byte_offset + ld.elem_bytes, b_stride)
        if limit is None or (bo // b_stride) < limit
    }


def _ggml_q4k_scale_min(mem_scales_base: int, mem: z3.ArrayRef, j: int) -> tuple[z3.BitVecRef, z3.BitVecRef]:
    s = [z3.ZeroExt(24, _bv8_read(mem, mem_scales_base + k)) for k in range(12)]
    if j < 4:
        return s[j] & 63, s[j + 4] & 63
    return (s[j + 4] & 0xF) | (z3.LShR(s[j - 4], 6) << 4), z3.LShR(s[j + 4], 4) | (z3.LShR(s[j], 6) << 4)


def _ggml_q3k_scale(mem_scales_base: int, mem: z3.ArrayRef, is_idx: int) -> z3.BitVecRef:
    s = [z3.ZeroExt(24, _bv8_read(mem, mem_scales_base + k)) for k in range(12)]
    return ((z3.LShR(s[is_idx % 8], 4 * (is_idx // 8)) & 0xF) | ((z3.LShR(s[8 + (is_idx % 4)], 2 * (is_idx // 4)) & 3) << 4)) - z3.BitVecVal(32, 32)


def _ggml_iq4xs_scale(mem_block_base: int, mem: z3.ArrayRef, ib32: int) -> z3.BitVecRef:
    sl = z3.LShR(z3.ZeroExt(24, _bv8_read(mem, mem_block_base + 4 + ib32 // 2)), 4 * (ib32 & 1)) & 0xF
    sh = z3.LShR(z3.ZeroExt(16, _bv16_read(mem, mem_block_base + 2)), 2 * ib32) & 3
    return (sl | (sh << 4)) - z3.BitVecVal(32, 32)


def _find_host_guard_line(cpp_text: str, pattern: str) -> str:
    return next((f"ggml/src/ggml-vulkan/ggml-vulkan.cpp:{i}: {ln.strip()}" for i, ln in enumerate(cpp_text.splitlines(), 1) if re.search(pattern, ln)), "")


def _fp_ast_equiv(a: Any, b: Any, memo: dict[tuple[int, int], bool] | None = None) -> bool:
    memo = {} if memo is None else memo
    key = (a.get_id(), b.get_id())
    if key[0] == key[1]:
        return True
    if key in memo:
        return memo[key]
    if not (z3.is_app(a) and z3.is_app(b)):
        memo[key] = bool(a.eq(b))
        return memo[key]
    da, db, ca, cb = a.decl(), b.decl(), a.children(), b.children()
    if da.kind() != db.kind() or da.name() != db.name() or len(ca) != len(cb):
        memo[key] = False
        return False
    if da.kind() == z3.Z3_OP_FPA_ADD and len(ca) == 3:
        res = _fp_ast_equiv(ca[0], cb[0], memo) and ((_fp_ast_equiv(ca[1], cb[1], memo) and _fp_ast_equiv(ca[2], cb[2], memo)) or (_fp_ast_equiv(ca[1], cb[2], memo) and _fp_ast_equiv(ca[2], cb[1], memo)))
    else:
        res = all(_fp_ast_equiv(x, y, memo) for x, y in zip(ca, cb))
    memo[key] = res
    return res


def _decompose_fp16_of_fp32_mul(expr: Any) -> tuple[Any, Any] | None:
    s = z3.simplify(expr)
    if not (z3.is_app(s) and s.decl().kind() == z3.Z3_OP_FPA_TO_FP and len(s.children()) == 2):
        return None
    inner = s.children()[1]
    if not (z3.is_app(inner) and inner.decl().kind() == z3.Z3_OP_FPA_MUL and len(inner.children()) == 3):
        return None
    rm, op0, op1 = inner.children()
    return (op0, op1) if rm.decl().kind() == z3.Z3_OP_FPA_RM_NEAREST_TIES_TO_EVEN else None


def _alpha_canon_mem_b0(expr: Any, mem_a: Any) -> Any:
    ordered = list(dict.fromkeys(n.arg(1).as_long() for n in iter_z3_ast(expr) if n.decl().name() == "select" and n.num_args() == 2 and "mem_b0" in n.arg(0).sexpr() and z3.is_bv_value(n.arg(1))))
    if not ordered:
        return expr
    return z3.simplify(z3.substitute(expr, *[(z3.Select(mem_a, z3.BitVecVal(ov, 32)), z3.BitVec(f"ca_{i}", 8)) for i, ov in enumerate(ordered)]))


def z3_fp32_max(a: z3.FPRef, b: z3.FPRef) -> z3.FPRef:
    return z3.If(z3.fpIsNaN(a), b, z3.If(z3.fpIsNaN(b), a, z3.If(z3.fpGT(a, b), a, z3.If(z3.fpLT(a, b), b, z3.If(z3.fpIsPositive(a), a, b)))))


def fold_fp32_max(vals: list[z3.FPRef]) -> z3.FPRef:
    cur = list(vals)
    while len(cur) > 1:
        cur = [z3.simplify(z3_fp32_max(cur[i], cur[i + 1])) if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
    return cur[0]


def bv_sum_tree(terms: list[z3.BitVecRef]) -> z3.BitVecRef:
    cur = list(terms)
    while len(cur) > 1:
        cur = [cur[i] + cur[i + 1] if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
    return cur[0]


def lift_spv(mod: SpvModule, spec: dict[int, int], **env_kw: Any) -> LiftTrace:
    return SpvSymbolicLifter(mod, spec, SymbolicEnv(**{k: v for k, v in env_kw.items() if v is not None})).lift_entry()


def lift_mmv(
    mod: SpvModule, spec: dict[int, int], ncols: Any, *, tid: Any = 0, sg_size: int = 32, num_sg: int = 2,
    sg_id: Any = 0, lid: Any = None, stride_d: Any = 1024, batch_b: Any = 0, bindings: dict[int, Any] | None = None,
    wgx: Any = 0, wgz: Any = 0, max_iters: int | None = None, cs: list[z3.BoolRef] | None = None,
    pc_override: dict[str, Any] | None = None, pc_fields: tuple[str, ...] = PC_MUL_MAT_VEC,
) -> LiftTrace:
    pcs = pc_override if pc_override is not None else {"p.ncols": ncols, "p.stride_d": stride_d, "p.batch_stride_a": 0, "p.batch_stride_b": batch_b, "p.batch_stride_d": 0, "p.fusion_flags": 0, "p.base_work_group_y": 0}
    return lift_spv(
        mod, spec, push_constants=pcs, pc_fields=pc_fields, subgroup_size=sg_size, num_subgroups=num_sg,
        subgroup_id=sg_id, subgroup_local_invocation_id=tid, workgroup_id=(wgx, 0, wgz),
        local_invocation_id=(tid if lid is None else lid, 0, 0), symbolic_bindings=bindings or {},
        max_dynamic_iters=max_iters, env_constraints=cs or None,
    )


def lift_dequant(
    mod: SpvModule, nel: int, lid: Any, *, bindings: dict[int, Any] | None = None,
    max_iters: int | None = None, cs: list[z3.BoolRef] | None = None, wg_ov: dict[int, Any] | None = None, full_pcs: bool = False,
) -> LiftTrace:
    pcs = {"p.M": 0, "p.K": 0, "p.stride_a": 0, "p.stride_b": 0, "p.nel": nel} if full_pcs else {"p.nel": nel}
    return lift_spv(mod, {}, push_constants=pcs, pc_fields=PC_DEQUANT, workgroup_id=(0, 0, 0), local_invocation_id=(lid, 0, 0), symbolic_bindings=bindings or {}, max_dynamic_iters=max_iters, env_constraints=cs or None, wg_barrier_mem_overrides=wg_ov or None)


def lift_qp(
    mod: SpvModule, spec: dict[int, int], lane: Any, *, sg_size: int = 32, bindings: dict[int, Any] | None = None,
    fmax_ov: dict[int, Any] | None = None, iadd_ov: dict[int, Any] | None = None, bal_ov: dict[int, Any] | None = None,
    num_wg: tuple[int, int, int] | None = None, lid: Any = None, max_iters: int | None = None, cs: list[z3.BoolRef] | None = None,
) -> LiftTrace:
    return lift_spv(
        mod, spec, push_constants={"p.ne": 128, "p.n_blocks": 1}, pc_fields=PC_QUANTIZE_Q1_0_PLANES,
        subgroup_size=sg_size, subgroup_local_invocation_id=lane, workgroup_id=(0, 0, 0), symbolic_bindings=bindings or {},
        num_workgroups=num_wg, num_subgroups=(1 if lid is not None else None), subgroup_id=(0 if lid is not None else None),
        local_invocation_id=((lid, 0, 0) if lid is not None else None),
        subgroup_fmax_overrides=fmax_ov or None, subgroup_iadd_overrides=iadd_ov or None,
        subgroup_ballot_overrides=bal_ov or None, max_dynamic_iters=max_iters, env_constraints=cs or None,
    )


def lift_qp_multilane_collect(
    qp_mod: SpvModule, spec: dict[int, int], sg_size: int, bindings: dict[int, Any], *,
    lsubs: list[tuple[z3.ExprRef, z3.ExprRef]] | None = None, num_wg: tuple[int, int, int] | None = None,
    use_lid: bool = False, p1_cache: list[tuple[int, z3.FPRef]] | None = None, amax_ov: z3.FPRef | None = None,
) -> tuple[list[tuple[int, z3.FPRef]], int, z3.FPRef, int, z3.BitVecRef, dict[int, Any]]:
    """Run Pass 1 (FMax) and Pass 2 (IAdd + Ballots) across all `sg_size` lanes of quantize_q1_0_planes."""
    sub = (lambda e: z3.simplify(z3.substitute(z3.simplify(e), *lsubs))) if lsubs else z3.simplify
    if p1_cache is None:
        p1 = [(fm[0][1][0], fm[0][1][1]) for l in range(sg_size) for fm in [[e for e in lift_qp(qp_mod, spec, l, sg_size=sg_size, bindings=bindings, num_wg=num_wg, lid=l if use_lid else None).subgroup_events if e[0] == "OpGroupNonUniformFMax"]] if len(fm) == 1]
        assert len(p1) == sg_size
    else:
        p1 = p1_cache
    fmax_rid, amax = p1[0][0], fold_fp32_max([sub(v) for _, v in p1])
    fmax_ov = {fmax_rid: amax_ov if amax_ov is not None else amax}
    iadd_rid, iadd_terms, bal_preds = None, [], {}
    for l in range(sg_size):
        tr2 = lift_qp(qp_mod, spec, l, sg_size=sg_size, bindings=bindings, num_wg=num_wg, lid=l if use_lid else None, fmax_ov=fmax_ov)
        ias = [e for e in tr2.subgroup_events if e[0] == "OpGroupNonUniformIAdd"]
        assert len(ias) == 1
        iadd_rid = ias[0][1][0]
        iadd_terms.append(sub(_as_bv(ias[0][1][1], 32)))
        for ev in tr2.subgroup_events:
            if ev[0] == "ballot":
                bal_preds.setdefault(ev[1][0], []).append(sub(_as_bool(ev[1][1])))
    assert iadd_rid is not None
    bal_ov: dict[int, Any] = {}
    for br, pl in bal_preds.items():
        if sg_size <= 32:
            pad_hi = [z3.BitVecVal(0, 32 - sg_size)] if sg_size < 32 else []
            bal_ov[br] = z3.simplify(z3.Concat(*pad_hi, *[z3.If(pl[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(sg_size - 1, -1, -1)]))
        else:
            lo32 = z3.simplify(z3.Concat(*[z3.If(pl[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(31, -1, -1)]))
            hi32 = z3.simplify(z3.Concat(*[z3.If(pl[l], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)) for l in range(63, 31, -1)]))
            bal_ov[br] = (lo32, hi32, z3.BitVecVal(0, 32), z3.BitVecVal(0, 32))
    return p1, fmax_rid, amax, iadd_rid, z3.simplify(bv_sum_tree(iadd_terms)), bal_ov


def _check_wg_bounds(tr: LiftTrace, env_constraints: list[z3.BoolRef]) -> tuple[bool, dict[str, str], int]:
    checked = 0
    for ma in tr.wg_accesses:
        if ma.kind != "index" or not ma.array_dims:
            continue
        checked += 1
        ok, cex = _prove_unsat([z3.And(*env_constraints, ma.path_cond, z3.UGE(_as_bv(ma.indices[0], 32), z3.BitVecVal(ma.array_dims[0], 32)))])
        if not ok:
            return False, {"var": ma.var_name, "dim": str(ma.array_dims[0]), "word_offset": str(ma.word_offset), **cex}, checked
    return True, {}, checked


def _concrete_mm_pcs(m: int, n: int, k: int, is_id: bool = False) -> dict[str, int]:
    pcs: dict[str, int] = {"p.M": m, "p.N": n, "p.K": k, "p.stride_a": k, "p.stride_b": k, "p.stride_d": m, "p.batch_stride_a": 0, "p.batch_stride_b": 0, "p.batch_stride_d": 0, "p.k_split": k, "p.ne02": 1, "p.ne12": 1, "p.broadcast2": 1, "p.broadcast3": 1, "p.padded_N": n}
    extra = (
        {"p.nei0": 1, "p.nei1": 1, "p.nbi1": 1, "p.ne11": 1, "p.n_experts": 8, "p.row_ids_offset": 0} if is_id
        else {"p.base_work_group_z": 0, "p.num_batches": 1, "p.k_units_per_tile": 1, "p.work_units_per_group": 1, "p.groups_with_extra_unit": 0, "p.k_units_mp": 1, "p.blocks_m_mp": 1, "p.blocks_n_mp": 1, "p.ne12_mp": 1, "p.broadcast2_mp": 1, "p.broadcast3_mp": 1, "p.div_Ls0": 0, "p.div_Ls1": 0}
    )
    return {**pcs, **extra}


def split_ab_mul_operands(arg0: Any, arg1: Any, b_stride: int) -> tuple[Any, int, int]:
    a0, b0, a1, b1 = _collect_select_offsets(arg0, "mem_b0"), _collect_select_offsets(arg0, "mem_b1"), _collect_select_offsets(arg1, "mem_b0"), _collect_select_offsets(arg1, "mem_b1")
    if a0 and b1 and not b0 and not a1:
        w_expr, a_offs, b_offs = arg0, a0, b1
    elif a1 and b0 and not b1 and not a0:
        w_expr, a_offs, b_offs = arg1, a1, b0
    else:
        raise _CheckFail({"a0": str(a0), "b0": str(b0), "a1": str(a1), "b1": str(b1)})
    a_u, b_u = sorted(set(a_offs)), sorted({bo // b_stride for bo in b_offs})
    require(len(a_u) == 1 and len(b_u) == 1, a_u=a_u, b_u=b_u)
    return w_expr, a_u[0], b_u[0]


def check_iq4xs_lut_inits(dq_mod: SpvModule, nel: int, mem_a: z3.ArrayRef, mem_b: z3.ArrayRef, *, full_pcs: bool = False) -> None:
    """Verify all 16 workgroup sh_kvals[0..15] writes equal KVALUES_IQ4NL[0..15]."""
    cov: set[int] = set()
    for ti in range(16):
        ws = [w for w in lift_dequant(dq_mod, nel, ti, bindings={0: mem_a, 1: mem_b}, full_pcs=full_pcs).wg_accesses if w.kind == "store"]
        require(len(ws) == 1, tid_init=ti, wg_stores=len(ws))
        widx = _try_concrete_int(ws[0].indices[0])
        require(widx is not None and 0 <= widx < 16, tid_init=ti, bad_lut_idx=ws[0].indices[0])
        prove_or_fail([_fp_mismatch(ws[0].value, fsmt.fp32_from_float(float(KVALUES_IQ4NL[widx])))], tid_init=ti, lut_idx=widx)  # type: ignore[index]
        cov.add(widx)  # type: ignore[arg-type]
    require(cov == set(range(16)), wg_lut_covered=len(cov))


def check_unique_sg_writer(
    sts: list[Any], sg_id: z3.BitVecRef, lane_a: z3.BitVecRef, lane_b: z3.BitVecRef, sg_size: int,
    test_sgs: range | tuple[int, ...], *, require_writer: bool = False, check_distinct_sgs: bool = False,
) -> dict[str, Any] | None:
    for test_sg in test_sgs:
        cond_w = z3.Or(*[z3.simplify(z3.substitute(st.path_cond, (sg_id, z3.BitVecVal(test_sg, 32)))) for st in sts])
        if require_writer:
            s_has = _new_solver()
            s_has.add(z3.ULT(lane_a, sg_size), cond_w)
            if s_has.check() != z3.sat:
                return {"issue": f"No lane in subgroup {test_sg} writes output (dropped row!)", "sg_id": test_sg}
        ok_u, c_u = _prove_unsat([z3.ULT(lane_a, sg_size), z3.ULT(lane_b, sg_size), lane_a != lane_b, cond_w, z3.substitute(cond_w, (lane_a, lane_b))])
        if not ok_u:
            return {"issue": f"Multiple lanes in subgroup {test_sg} write output!", "sg_id": str(test_sg), **c_u}
        if check_distinct_sgs and test_sg == 1:
            ok_d, c_d = _prove_unsat([z3.substitute(sts[0].byte_offset, (sg_id, z3.BitVecVal(0, 32))) == z3.substitute(sts[0].byte_offset, (sg_id, z3.BitVecVal(1, 32)))])
            if not ok_d:
                return {"issue": "Subgroup 0 and Subgroup 1 collide on same output row!", **c_d}
    return None


def check_v2half_bitcasts_no_nan(
    mods: dict[str, SpvModule], specs: list[tuple[str, str, dict[int, int], int]],
    mem_a: z3.ArrayRef, mem_b: z3.ArrayRef, *, constrain_b1_finite: bool = False,
) -> int:
    checked = 0
    for sname, tag, spec, ncols_v in specs:
        nc = spec.get(2, 1)
        tr = lift_mmv(mods[sname], spec, ncols_v, batch_b=(ncols_v if nc > 1 and constrain_b1_finite else 0), bindings={0: mem_a, 1: mem_b})
        for bc in tr.bitcasts:
            if bc.dst_type_desc != "v2half":
                continue
            if not constrain_b1_finite:
                checked += 1
                prove_or_fail([bc.path_cond, z3.Or(fsmt.bv16_is_nan_or_inf(z3.Extract(15, 0, bc.src_bv32)), fsmt.bv16_is_nan_or_inf(z3.Extract(31, 16, bc.src_bv32)))], shader=sname, quant=tag, word_offset=bc.word_offset)
            elif isinstance(bc.result_val, tuple):
                xcs: list[z3.BoolRef] = [bc.path_cond]
                if _has_array_prefix(bc.result_val, "mem_b1"):
                    for ld in tr.ssbo_loads(1):
                        if ld.elem_bytes == 4 and _has_array_prefix(bc.src_bv32, "mem_b1"):
                            xcs.extend(fsmt.fp16_is_finite(fv) if fv.sort() == z3.Float16() else fsmt.fp32_is_finite(fv) for fv in (ld.value if isinstance(ld.value, tuple) else (ld.value,)) if isinstance(fv, z3.FPRef))
                for lc, v in enumerate(bc.result_val[:2]):
                    if isinstance(v, z3.FPRef):
                        prove_or_fail([*xcs, z3.Or(z3.fpIsNaN(v), z3.fpIsInf(v))], shader=sname, nc=nc, word=bc.word_offset, lane_c=lc)
                        checked += 1
    return checked


def prove_dequant_bv_mul(got: z3.FPRef, d_fp32: z3.FPRef, ref_bv: z3.BitVecRef, bv_bits: int, **ctx: Any) -> None:
    dec = _decompose_fp16_of_fp32_mul(got)
    if dec is not None:
        op0, op1 = dec
        d_got, q_got = (op0, op1) if (op0.eq(d_fp32) or ("mem_b0" in op1.sexpr() and z3.is_app(op1) and op1.decl().kind() == z3.Z3_OP_FPA_TO_FP and isinstance(op1.children()[1], z3.BitVecRef))) else (op1, op0)
        if z3.is_app(q_got) and q_got.decl().kind() == z3.Z3_OP_FPA_TO_FP and len(q_got.children()) == 2 and isinstance(q_got.children()[1], z3.BitVecRef) and (d_got.eq(d_fp32) or _prove_unsat([_fp_mismatch(d_got, d_fp32)])[0]):
            prove_or_fail([_as_bv(q_got.children()[1], bv_bits) != ref_bv], **ctx)
            return
    prove_or_fail([_fp_mismatch(got, fsmt.fp32_to_fp16(d_fp32 * z3.fpSignedToFP(fsmt.rne(), ref_bv, z3.Float32())))], **ctx)


class Fp16DagProver:
    """Compositional IEEE-754 binary16 DAG bound prover with cached 1-step Z3 lemmas."""

    def __init__(self, mem_a: z3.ArrayRef, *, alpha_cache: bool = True) -> None:
        self.mem_a, self.alpha_cache = mem_a, alpha_cache
        self.pure_cache: dict[tuple[bool, str], int | None] = {}
        self.lemma_cache: dict[tuple[str, tuple[int, ...]], int | None] = {}

    @staticmethod
    def bv16_to_fp16(bv: int) -> z3.FPRef:
        return fsmt.bv16_to_fp16(z3.BitVecVal(bv & 0xFFFF, 16))

    @staticmethod
    def bv16_to_f64(bv: int) -> float:
        return float(struct.unpack("<e", struct.pack("<H", bv & 0xFFFF))[0])

    @staticmethod
    def contains_fp_arith(expr: Any) -> bool:
        return any(n.decl().kind() in _FP_ARITH_KINDS for n in iter_z3_ast(expr))

    @staticmethod
    def apply_z3(op: str, vals: list[z3.FPRef]) -> z3.FPRef:
        return {"FMul": lambda: vals[0] * vals[1], "FAdd": lambda: vals[0] + vals[1], "FSub": lambda: vals[0] - vals[1], "Fma": lambda: fsmt.fp16_fma(vals[0], vals[1], vals[2])}[op]()

    def apply_dec(self, op: str, bvs: list[int]) -> int:
        ds = [Decimal.from_float(self.bv16_to_f64(bv)) for bv in bvs]
        val = ds[0] * ds[1] if op == "FMul" else ((ds[0] + ds[1]) if op in ("FAdd", "FSub") else ds[0] * ds[1] + ds[2])
        try:
            return struct.unpack("<H", struct.pack("<e", float(abs(val))))[0] & 0x7FFF
        except OverflowError:
            return 0x7C00

    def prove_pure_weight_max_bv16(self, expr: z3.FPRef, extra_cs: tuple[z3.BoolRef, ...] = ()) -> int | None:
        ec = _alpha_canon_mem_b0(expr, self.mem_a) if (self.alpha_cache and not extra_cs) else expr
        key = (bool(extra_cs), ec.sexpr()) if self.alpha_cache else None
        if key is not None and key in self.pure_cache:
            return self.pure_cache[key]
        ci = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(ec)))
        if ci is not None:
            res = None if (ci & 0x7FFF) >= 0x7C00 else (ci & 0x7FFF)
            if key is not None:
                self.pure_cache[key] = res
            return res
        holds = lambda cbv: _prove_unsat([*extra_cs, z3.Or(z3.Not(fsmt.fp16_is_finite(ec)), z3.fpGT(z3.fpAbs(ec), self.bv16_to_fp16(cbv)))])[0]
        hi = next((qbv for qbv in _QUICK_FP16_BVS if holds(qbv)), None)
        if hi is None:
            if not holds(0x7BFF):
                if key is not None:
                    self.pure_cache[key] = None
                return None
            hi = 0x7BFF
        if hi == 0 or holds(0):
            hi = 0
        elif holds(hi - 1):
            lo = 0
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if holds(mid):
                    hi = mid
                else:
                    lo = mid
        if key is not None:
            self.pure_cache[key] = hi
        return hi

    def prove_1step_lemma(self, op: str, child_bvs: tuple[int, ...]) -> tuple[int | None, dict[str, str]]:
        key = (op, child_bvs)
        if key in self.lemma_cache:
            v = self.lemma_cache[key]
            return v, ({} if v is not None else {"issue": "fp16_overflow_at_compiled_dag_node"})
        top = [self.bv16_to_fp16(child_bvs[0]), z3.fpNeg(self.bv16_to_fp16(child_bvs[1]))] if op == "FSub" else [self.bv16_to_fp16(c) for c in child_bvs]
        cbv = _try_concrete_int(z3.simplify(fsmt.fp16_to_bv16(self.apply_z3(op, top))))
        if cbv is None or (cbv & 0x7FFF) >= 0x7C00:
            self.lemma_cache[key] = None
            return None, {"child_bounds": str([self.bv16_to_f64(c) for c in child_bvs]), "issue": "fp16_overflow_at_compiled_dag_node"}
        cabs, vs = cbv & 0x7FFF, [z3.FP(f"lv_{op}_{i}_{c}", z3.Float16()) for i, c in enumerate(child_bvs)]
        rexp = self.apply_z3(op, vs)
        ok_n, c_n = _prove_unsat([*[z3.fpLEQ(z3.fpAbs(v), self.bv16_to_fp16(c)) for v, c in zip(vs, child_bvs)], z3.Or(z3.Not(fsmt.fp16_is_finite(rexp)), z3.fpGT(z3.fpAbs(rexp), self.bv16_to_fp16(cabs)))])
        self.lemma_cache[key] = cabs if ok_n else None
        return (cabs, {}) if ok_n else (None, c_n)

    def resolve_child(
        self, ce: Any, cur: dict[int, int], b_bv: int, *,
        pure_map: dict[int, int] | None = None, allow_iq4xs: bool = False, wg_iq4xs_bv: int = 0, extra_cs: tuple[z3.BoolRef, ...] = (),
    ) -> int | None:
        if not isinstance(ce, z3.FPRef):
            return None
        eid = ce.get_id()
        if eid in cur:
            return cur[eid]
        if ce.decl().kind() == z3.Z3_OP_FPA_NEG:
            return self.resolve_child(ce.arg(0), cur, b_bv, pure_map=pure_map, allow_iq4xs=allow_iq4xs, wg_iq4xs_bv=wg_iq4xs_bv, extra_cs=extra_cs)
        hb, hw = _has_array_prefix(ce, "mem_b1"), _has_array_prefix(ce, "wg_")
        if not hb and not hw:
            wb = self.prove_pure_weight_max_bv16(ce, extra_cs=extra_cs)
            if wb is not None:
                cur[eid] = wb
                if pure_map is not None:
                    pure_map[eid] = wb
            return wb
        if hw and not hb and allow_iq4xs and not self.contains_fp_arith(ce):
            cur[eid] = wg_iq4xs_bv
            return wg_iq4xs_bv
        if hb and not self.contains_fp_arith(ce):
            cur[eid] = b_bv
            return b_bv
        return None

    def check_tight_dag(self, tr: LiftTrace, chk_name: str, sname: str, t0: float, *, wg_iq_bv: int, exp_min_safe: float | None) -> CheckResult:
        if tr.loop_truncated:
            return mk_result(chk_name, "numeric", sname, "FAIL", f"{chk_name}: loop_truncated", t0, {"loops": str(tr.loop_truncated)})
        pure_b, mixed, pcnt = {}, [], 0
        for ei, ev in enumerate(tr.float_ops):
            if ev.width != 16 or ev.op not in ("FMul", "FAdd", "FSub", "Fma"):
                continue
            rl, al = (list(ev.result_val) if isinstance(ev.result_val, tuple) else [ev.result_val]), [list(a) if isinstance(a, tuple) else [a] for a in ev.args]
            for lc, rc in enumerate(rl):
                if not isinstance(rc, z3.FPRef) or rc.sort() != z3.Float16():
                    continue
                if not _has_array_prefix(rc, "mem_b1") and not _has_array_prefix(rc, "wg_"):
                    wb = self.prove_pure_weight_max_bv16(rc)
                    if wb is None:
                        return mk_result(chk_name, "numeric", sname, "FAIL", f"{chk_name}: pure weight Inf/NaN before accumulation", t0, {"node": str(ei), "op": ev.op, "word_offset": str(ev.word_offset), "issue": "pure_weight_inf_or_nan"})
                    pure_b[rc.get_id()], pcnt = wb, pcnt + 1
                else:
                    mixed.append((ei, ev.op, rc, [a[lc] for a in al]))
        if not mixed:
            return mk_result(chk_name, "numeric", sname, "PASS", f"{chk_name}: 0 FP16 B-accumulation ops in compiled SPIR-V DAG (pure_weights={pcnt}, FP32 accum)", t0)

        def _eval(bbv: int, use_z3: bool) -> tuple[bool, int, int, dict[str, str]]:
            cur, pk, cnt = dict(pure_b), 0, 0
            for ei, op, rc, ces in mixed:
                cbvs = [self.resolve_child(ce, cur, bbv, pure_map=pure_b, allow_iq4xs=("iq4_xs" in sname), wg_iq4xs_bv=wg_iq_bv) for ce in ces]
                if any(c is None for c in cbvs):
                    return False, 0x7C00, cnt, {"node": str(ei), "issue": "unresolved_child_bound"}
                ob = self.prove_1step_lemma(op, tuple(cbvs))[0] if use_z3 else self.apply_dec(op, cbvs)  # type: ignore[arg-type]
                if ob is None or ob >= 0x7C00:
                    return False, 0x7C00, cnt, {"node": str(ei), "op": op, "b_bv16": hex(bbv), "issue": "z3_1step_overflow"}
                cur[rc.get_id()], cnt, pk = ob, cnt + 1, max(pk, ob)
            return True, pk, cnt, {}

        lo, hi = 0, 0x7BFF
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _eval(mid, False)[0]:
                lo = mid
            else:
                hi = mid - 1
        z3_ok, acnt, pval, cex = False, 0, 0.0, {}
        while True:
            ok_s, pbv, acnt, cex = _eval(lo, True)
            if ok_s:
                z3_ok, pval = True, self.bv16_to_f64(pbv)
                break
            if lo == 0 or cex.get("issue") == "unresolved_child_bound":
                break
            lo -= 1
        tight = (not _eval(lo + 1, True)[0]) if (z3_ok and lo < 0x7BFF) else True
        ostr = f"{self.bv16_to_f64(lo + 1):g}" if (z3_ok and lo < 0x7BFF) else "max_finite(65504.0)"
        bsafe = self.bv16_to_f64(lo)
        passed = z3_ok and tight and acnt > 0 and (exp_min_safe is None or bsafe >= exp_min_safe)
        return mk_result(
            chk_name, "numeric", sname, "PASS" if passed else "FAIL",
            f"{chk_name}: compositional 1-step DAG ceiling |b|<={bsafe:g} UNSAT across {acnt} nodes (peak={pval:.0f}, pure_w={pcnt}, next_fp16={ostr} overflows)" if passed else f"{chk_name}: FP16 ceiling violation (|b|<={bsafe:g}, exp_min={exp_min_safe})",
            t0, {} if passed else {"b_safe": str(bsafe), **cex},
        )


def prove_q1_popcount_1_and_2_lane(
    tot_raw: z3.BitVecRef, mem_a: z3.ArrayRef, lo: int, hi: int, shift: int,
    make_plane_subs: Callable[[list[z3.BitVecRef]], list[tuple[z3.ExprRef, z3.ExprRef]]],
    extra_subs: list[tuple[z3.ExprRef, z3.ExprRef]] | None = None, prefix: str = "q1",
) -> None:
    ex = list(extra_subs) if extra_subs else []
    k, q8, w = z3.BitVec(f"{prefix}_k", 32), z3.BitVec(f"{prefix}_q", 8), z3.BitVec(f"{prefix}_w", 1)
    q = z3.SignExt(24, q8) << shift
    w32 = z3.If(w == 1, z3.BitVecVal(1, 32) << k, z3.BitVecVal(0, 32))
    p1 = [z3.If(z3.Extract(b, b, q) == 1, z3.BitVecVal(1, 32) << k, z3.BitVecVal(0, 32)) for b in range(8)]
    t1 = z3.simplify(z3.substitute(tot_raw, *(ex + bv32_subs(mem_a, 0, w32) + make_plane_subs(p1))))
    prove_or_fail([z3.ULT(k, 32), q8 >= lo, q8 <= hi, (2 * t1 - q) != z3.If(w == 1, q, -q)])
    k2, q1_8, q2_8, w1, w2 = z3.BitVec(f"{prefix}_k2", 32), z3.BitVec(f"{prefix}_q1", 8), z3.BitVec(f"{prefix}_q2", 8), z3.BitVec(f"{prefix}_w1", 1), z3.BitVec(f"{prefix}_w2", 1)
    q1, q2 = z3.SignExt(24, q1_8) << shift, z3.SignExt(24, q2_8) << shift
    w32_2 = z3.If(w1 == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) | z3.If(w2 == 1, z3.BitVecVal(1, 32) << k2, z3.BitVecVal(0, 32))
    p2 = [z3.If(z3.Extract(b, b, q1) == 1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)) | z3.If(z3.Extract(b, b, q2) == 1, z3.BitVecVal(1, 32) << k2, z3.BitVecVal(0, 32)) for b in range(8)]
    t2 = z3.simplify(z3.substitute(tot_raw, *(ex + bv32_subs(mem_a, 0, w32_2) + make_plane_subs(p2))))
    prove_or_fail([k2 >= 1, z3.ULT(k2, 32), q1_8 >= lo, q1_8 <= hi, q2_8 >= lo, q2_8 <= hi, (2 * t2 - (q1 + q2)) != (z3.If(w1 == 1, q1, -q1) + z3.If(w2 == 1, q2, -q2))])
