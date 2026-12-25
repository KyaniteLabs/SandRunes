"""
Independent, Zero-Search Proof-Record / Certificate Checker for Sandrune.

Strictly independent of Z3, CEGIS synthesis, lifter search, and GF(2) inverse
search: validates serialized `sandrune.proof_cert.v1` certificates against
artifact bytes/hashes, bit-domain partition witnesses, GF(2) matrix/rank
witnesses, GPU arithmetic contracts, and exact symbolic/concrete CEGIS checks.

Usage:
  python3 -m tools.sandrune.verify_spirv.cert_checker <cert.json> [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any

SCHEMA_VERSION = "sandrune.proof_cert.v1"
SPIRV_MAGIC = 0x07230203
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_MASK_RE = re.compile(r"^0x[0-9a-f]+$")

ALLOWED_STATUSES = frozenset({"proved", "host_guarded", "unresolved", "failed"})
ALLOWED_PARTITION_STATUSES = frozenset({"verified", "host_guarded", "unresolved", "failed"})
ALLOWED_WITNESS_KINDS = frozenset({"cegis", "gf2_layout", "combined"})
ALLOWED_GF2_KINDS = frozenset({"cute_swizzle", "general_shear", "warp_lane_perm", "identity"})

ALLOWED_FP16_OVERFLOW = frozenset({"saturate", "inf_nan"})
ALLOWED_SUBNORMALS = frozenset({"preserved", "ftz"})
ALLOWED_SIGNED_ZERO = frozenset({"preserved", "ignored"})
ALLOWED_FMA_CONTRACTION = frozenset({"allowed", "strict"})
ALLOWED_ROUNDING_MODES = frozenset({"rte", "rtz", "gpu_relaxed"})

FORBIDDEN_FORGERY_KEYS = frozenset({
    "axioms", "axiom", "admit", "sorry", "trust_me", "skip_checks", "skip_verification",
    "bypass", "override_verdict", "override_status", "unchecked", "unchecked_assumptions", "assume_valid", "oracle",
})
ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "schema_version", "cert_id", "target_profile", "witness_kind", "status",
    "artifacts", "gf2_layout", "bit_domain", "arithmetic_contract", "witnesses", "metadata",
})
ALLOWED_ARTIFACT_KEYS = frozenset({
    "spec_id", "candidate_spv_sha256", "baseline_spv_sha256", "canonical_spec_sha256",
    "candidate_spv_size_bytes", "baseline_spv_size_bytes", "source_commit",
})
ALLOWED_GF2_KEYS = frozenset({"kind", "n_bits", "rows", "inv_rows", "claimed_rank", "rank_witness", "xor_gate_cost", "params"})
ALLOWED_RANK_WITNESS_KEYS = frozenset({"pivot_cols", "row_transform_u", "row_transform_u_inv", "rref_rows"})
ALLOWED_BIT_DOMAIN_KEYS = frozenset({"domain_lo", "domain_hi", "declared_demanded_mask", "partitions"})
ALLOWED_PARTITION_KEYS = frozenset({"id", "lo", "hi", "bitmask", "demanded", "role", "status", "witness_ref"})
ALLOWED_ARITH_KEYS = frozenset({"fp16_overflow", "subnormals", "signed_zero", "fma_contraction", "rounding_mode", "input_bounds"})
ALLOWED_INPUT_BOUNDS_KEYS = frozenset({
    "exponent_min", "exponent_max", "max_abs_fp16", "min_positive_subnormal_exp", "input_mask", "disallow_nan_inf",
})
ALLOWED_WITNESSES_KEYS = frozenset({"unresolved_items", "host_guards", "failure_reasons", "gf2_witness_ref", "cegis_witness"})

# Mirror CEGIS & SPIR-V opcode IDs purely as integer constants (no z3/search import).
_CEGIS_OP_AND_IMM, _CEGIS_OP_OR_IMM, _CEGIS_OP_XOR_IMM = 0, 1, 2
_CEGIS_OP_SHL_IMM, _CEGIS_OP_LSHR_IMM, _CEGIS_OP_ADD_IMM, _CEGIS_OP_MUL_IMM = 3, 4, 5, 6
_CEGIS_OP_OR_REG, _CEGIS_OP_AND_REG, _CEGIS_OP_XOR_REG = 7, 8, 9
_CEGIS_REG_OPS = frozenset({_CEGIS_OP_OR_REG, _CEGIS_OP_AND_REG, _CEGIS_OP_XOR_REG})
_CEGIS_ALL_OPS = frozenset(range(10))

_SPV_OP_TYPE_INT, _SPV_OP_CONSTANT, _SPV_OP_FUNCTION, _SPV_OP_FUNCTION_END = 21, 43, 54, 56
_CEGIS_TO_SPV_OP: dict[int, int] = {0: 199, 1: 197, 2: 198, 3: 196, 4: 194, 5: 128, 6: 132, 7: 197, 8: 199, 9: 198}
_SPV_CEGIS_ALU_OPS = frozenset(_CEGIS_TO_SPV_OP.values())

_MAX_SYM_SUPPORT = 12
_BF_ZERO: tuple[tuple[int, ...], int] = ((), 0)
_BF_ONE: tuple[tuple[int, ...], int] = ((), 1)
_SCHEMA_ERROR_CODES = frozenset({"ERR_SCHEMA_TYPE", "ERR_MISSING_FIELD", "ERR_UNKNOWN_FIELD", "ERR_SCHEMA_VERSION", "ERR_AXIOM_FORGERY"})


class _SymSupportExceeded(Exception):
    """Raised when a symbolic output bit exceeds the tractable variable support bound."""


@dataclass(frozen=True)
class ArithmeticProfileSpec:
    name: str
    fp16_overflow: str
    subnormals: str
    signed_zero: str
    fma_contraction: str
    rounding_mode: str
    min_exponent: int
    max_exponent: int
    max_abs_fp16_limit: float
    require_disallow_nan_inf: bool = True


def _make_profile(name: str, fma: str = "allowed", min_exp: int = -24, max_exp: int = 15) -> ArithmeticProfileSpec:
    return ArithmeticProfileSpec(name, "inf_nan", "preserved", "preserved", fma, "rte", min_exp, max_exp, 65504.0, True)


TARGET_PROFILE_CONTRACTS: dict[str, ArithmeticProfileSpec] = {
    "apple_agx_0x6f_coopmat": _make_profile("apple_agx_0x6f_coopmat"),
    "vulkan_fp16_strict_ieee": _make_profile("vulkan_fp16_strict_ieee", fma="strict"),
    "nvidia_turing_vulkan": _make_profile("nvidia_turing_vulkan"),
    "intel_uhd_gen9_anv": _make_profile("intel_uhd_gen9_anv"),
    "vulkan_bv32_exact": _make_profile("vulkan_bv32_exact", fma="strict", min_exp=0, max_exp=31),
}


@dataclass(frozen=True)
class ArtifactBindings:
    """External authoritative artifact hashes / raw bytes supplied by caller."""

    spec_id: str | None = None
    target_profile: str | None = None
    candidate_spv_sha256: str | None = None
    baseline_spv_sha256: str | None = None
    canonical_spec_sha256: str | None = None
    candidate_spv_bytes: bytes | None = None
    baseline_spv_bytes: bytes | None = None
    canonical_spec_bytes: bytes | None = None


@dataclass(frozen=True)
class RejectionDetail:
    code: str
    message: str
    witness_index: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "witness_index": self.witness_index}


@dataclass(frozen=True)
class CheckVerdict:
    ok: bool
    well_formed: bool
    cert_id: str
    status: str
    target_profile: str
    rejection_codes: tuple[str, ...]
    failures: tuple[RejectionDetail, ...]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "well_formed": self.well_formed, "cert_id": self.cert_id,
            "status": self.status, "target_profile": self.target_profile,
            "rejection_codes": list(self.rejection_codes),
            "failures": [f.to_dict() for f in self.failures], "summary": self.summary,
        }


def _fail(failures: list[RejectionDetail], code: str, message: str, **witness_index: Any) -> None:
    failures.append(RejectionDetail(code=code, message=message, witness_index=witness_index))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _parse_bitmask(val: Any) -> int | None:
    if _is_strict_int(val):
        return int(val) if val >= 0 else None
    return int(val, 16) if isinstance(val, str) and _HEX_MASK_RE.match(val) else None


# --- Pure-Stdlib Exact Symbolic Boolean Evaluator for CEGIS Specs ---


def _bf_reduce(vars_t: tuple[int, ...], tt: int) -> tuple[tuple[int, ...], int]:
    for pos in range(len(vars_t) - 1, -1, -1):
        stride = 1 << pos
        period, chunk_mask, redundant, new_tt = stride << 1, (1 << stride) - 1, True, 0
        for c in range(1 << (len(vars_t) - 1 - pos)):
            base = c * period
            lo = (tt >> base) & chunk_mask
            if lo != ((tt >> (base + stride)) & chunk_mask):
                redundant = False
                break
            new_tt |= lo << (c * stride)
        if redundant:
            vars_t, tt = vars_t[:pos] + vars_t[pos + 1:], new_tt
    return (vars_t, tt)


def _bf_lift(bf: tuple[tuple[int, ...], int], target_vars: tuple[int, ...]) -> int:
    src_vars, tt = bf
    if src_vars == target_vars:
        return tt
    src_idx, n_active = 0, len(src_vars)
    for pos, v in enumerate(target_vars):
        if src_idx < len(src_vars) and src_vars[src_idx] == v:
            src_idx += 1
            continue
        stride, expanded = 1 << pos, 0
        chunk_mask = (1 << stride) - 1
        for c in range(1 << (n_active - pos)):
            ch = (tt >> (c * stride)) & chunk_mask
            expanded |= (ch | (ch << stride)) << (c * (stride << 1))
        tt, n_active = expanded, n_active + 1
    return tt


def _bf_not(bf: tuple[tuple[int, ...], int]) -> tuple[tuple[int, ...], int]:
    return (bf[0], bf[1] ^ ((1 << (1 << len(bf[0]))) - 1))


def _bf_binop(a: tuple[tuple[int, ...], int], b: tuple[tuple[int, ...], int], op_kind: str) -> tuple[tuple[int, ...], int]:
    if a == _BF_ZERO or b == _BF_ZERO:
        return _BF_ZERO if op_kind == "and" else (b if a == _BF_ZERO else a)
    if a == _BF_ONE or b == _BF_ONE:
        other = b if a == _BF_ONE else a
        return other if op_kind == "and" else (_BF_ONE if op_kind == "or" else _bf_not(other))
    if a[0] == b[0]:
        merged, ta, tb = a[0], a[1], b[1]
    else:
        merged = tuple(sorted(set(a[0]) | set(b[0])))
        if len(merged) > _MAX_SYM_SUPPORT:
            raise _SymSupportExceeded(f"Symbolic bit support {len(merged)} > {_MAX_SYM_SUPPORT}")
        ta, tb = _bf_lift(a, merged), _bf_lift(b, merged)
    return _bf_reduce(merged, (ta & tb) if op_kind == "and" else ((ta | tb) if op_kind == "or" else (ta ^ tb)))


def _bf_eval(bf: tuple[tuple[int, ...], int], x: int) -> int:
    return (bf[1] >> sum((1 << pos) for pos, v in enumerate(bf[0]) if (x >> v) & 1)) & 1


def _bf_extract_cex(a: tuple[tuple[int, ...], int], b: tuple[tuple[int, ...], int]) -> int | None:
    if a == b:
        return 0
    if len(set(a[0]) | set(b[0])) <= _MAX_SYM_SUPPORT:
        diff_vars, diff_tt = _bf_binop(a, b, "xor")
        if diff_tt == 0:
            return 0
        idx = (diff_tt & -diff_tt).bit_length() - 1
        return sum((1 << v) for pos, v in enumerate(diff_vars) if (idx >> pos) & 1)
    diff_a, diff_b = sorted(set(a[0]) - set(b[0])), sorted(set(b[0]) - set(a[0]))
    if not diff_a and not diff_b:
        return None
    (p_vars, p_tt), target_v = (a, diff_a[0]) if diff_a else (b, diff_b[0])
    pos = p_vars.index(target_v)
    stride = 1 << pos
    period, chunk_mask = stride << 1, (1 << stride) - 1
    for c in range(1 << (len(p_vars) - 1 - pos)):
        base = c * period
        xor_val = ((p_tt >> base) & chunk_mask) ^ ((p_tt >> (base + stride)) & chunk_mask)
        if xor_val:
            idx0 = base + (xor_val & -xor_val).bit_length() - 1
            x0 = sum((1 << pv) for p_i, pv in enumerate(p_vars) if (idx0 >> p_i) & 1)
            return x0 if _bf_eval(a, x0) != _bf_eval(b, x0) else (x0 | (1 << target_v))
    return None


def _sym_add_vec(a_vec: list[tuple[tuple[int, ...], int]], b_vec: list[tuple[tuple[int, ...], int]]) -> list[tuple[tuple[int, ...], int]]:
    out, carry = [], _BF_ZERO
    for j in range(32):
        axb = _bf_binop(a_vec[j], b_vec[j], "xor")
        out.append(_bf_binop(axb, carry, "xor"))
        if j < 31:
            carry = _bf_binop(_bf_binop(a_vec[j], b_vec[j], "and"), _bf_binop(carry, axb, "and"), "or")
    return out


def _sym_mul_imm_vec(a_vec: list[tuple[tuple[int, ...], int]], imm: int) -> list[tuple[tuple[int, ...], int]]:
    imm_u32, acc = imm & 0xFFFFFFFF, None
    for shift in range(32):
        if (imm_u32 >> shift) & 1:
            term = ([_BF_ZERO] * shift + a_vec)[:32]
            acc = term if acc is None else _sym_add_vec(acc, term)
    return acc if acc is not None else [_BF_ZERO] * 32


_SYM_IMM_OPS: dict[int, Any] = {
    0: lambda a, v: [a[j] if ((v >> j) & 1) else _BF_ZERO for j in range(32)],
    1: lambda a, v: [_BF_ONE if ((v >> j) & 1) else a[j] for j in range(32)],
    2: lambda a, v: [_bf_not(a[j]) if ((v >> j) & 1) else a[j] for j in range(32)],
    3: lambda a, v: ([_BF_ZERO] * (v & 31) + a)[:32],
    4: lambda a, v: (a[v & 31:] + [_BF_ZERO] * (v & 31))[:32],
    5: lambda a, v: _sym_add_vec(a, [_BF_ONE if ((v >> j) & 1) else _BF_ZERO for j in range(32)]),
    6: lambda a, v: _sym_mul_imm_vec(a, v),
}
_SYM_REG_KIND: dict[int, str] = {7: "or", 8: "and", 9: "xor"}


def _eval_cegis_symbolic(insns: list[dict[str, Any]], zero_mask: int) -> list[tuple[tuple[int, ...], int]]:
    regs = [[_BF_ZERO if ((zero_mask >> i) & 1) else ((i,), 0b10) for i in range(32)]]
    for ins in insns:
        op, a_vec, arg2 = ins["op"], regs[ins["src1"]], ins["src2_or_imm"]
        if op in _SYM_IMM_OPS:
            regs.append(_SYM_IMM_OPS[op](a_vec, arg2))
        else:
            b_vec, kind = regs[arg2], _SYM_REG_KIND[op]
            regs.append([_bf_binop(a_vec[j], b_vec[j], kind) for j in range(32)])
    return regs[-1]


def _sym_f16_pair(lo_mant: list[tuple[tuple[int, ...], int]], hi_mant: list[tuple[tuple[int, ...], int]], exp_byte: int) -> list[tuple[tuple[int, ...], int]]:
    eb = [_BF_ONE if ((exp_byte >> j) & 1) else _BF_ZERO for j in range(8)]
    return lo_mant + eb + hi_mant + eb


def _build_q1_sign_pair_spec_sym() -> list[tuple[tuple[int, ...], int]]:
    vec = [_BF_ZERO] * 32
    for base, bit_idx in ((0, 0), (16, 1)):
        vec[base + 10:base + 14] = [_BF_ONE] * 4
        vec[base + 15] = ((bit_idx,), 0b01)
    return vec


_CEGIS_SPEC_ORACLES: dict[str, dict[str, Any]] = {
    "q8_0_matvec_unpack": {
        "kind": "u32", "zero_mask": 0xFFFF0000, "precond": lambda x: (x & 0xFFFF0000) == 0,
        "spec": lambda x: ((((0x48 << 8) | (((x >> 8) & 0xFF) ^ 0x80)) << 16) | ((0x48 << 8) | ((x & 0xFF) ^ 0x80))),
        "sym_spec": lambda: _sym_f16_pair([((j,), 0b10) for j in range(7)] + [((7,), 0b01)], [((8 + j,), 0b10) for j in range(7)] + [((15,), 0b01)], 0x48),
    },
    "q8_0_mm_unpack": {
        "kind": "u32", "zero_mask": 0xFFFF0000, "precond": lambda x: (x & 0xFFFF0000) == 0,
        "spec": lambda x: ((((0x64 << 8) | (((x >> 8) & 0xFF) ^ 0x80)) << 16) | ((0x64 << 8) | ((x & 0xFF) ^ 0x80))),
        "sym_spec": lambda: _sym_f16_pair([((j,), 0b10) for j in range(7)] + [((7,), 0b01)], [((8 + j,), 0b10) for j in range(7)] + [((15,), 0b01)], 0x64),
    },
    "q4_k_hi_nibble_fp16": {
        "kind": "fp16_pair", "zero_mask": 0, "precond": lambda _x: True,
        "spec": lambda x: (struct.unpack("<H", struct.pack("<e", float((x >> 4) & 0xF)))[0], struct.unpack("<H", struct.pack("<e", float((x >> 20) & 0xF)))[0]),
    },
    "q4_k_mm_q23_pair": {
        "kind": "u32", "zero_mask": 0xC0C0C0C0, "precond": lambda x: (x & 0xC0C0C0C0) == 0,
        "spec": lambda x: ((((0x64 << 8) | ((x >> 24) & 0xFF)) << 16) | ((0x64 << 8) | ((x >> 16) & 0xFF))),
        "sym_spec": lambda: _sym_f16_pair([((16 + j,), 0b10) for j in range(6)] + [_BF_ZERO, _BF_ZERO], [((24 + j,), 0b10) for j in range(6)] + [_BF_ZERO, _BF_ZERO], 0x64),
    },
    "q5_0_qh_scatter": {
        "kind": "u32", "zero_mask": 0, "precond": lambda _x: True,
        "spec": lambda x: ((x & 1) << 4) | ((x & 2) << 11) | ((x & 4) << 18) | ((x & 8) << 25),
        "sym_spec": lambda: [((i // 8,), 0b10) if (i % 8 == 4) else _BF_ZERO for i in range(32)],
    },
    "q1_0_sign_pair_branchless": {
        "kind": "u32", "zero_mask": 0, "precond": lambda _x: True,
        "spec": lambda x: ((0x3C00 if (x & 2) else 0xBC00) << 16) | (0x3C00 if (x & 1) else 0xBC00),
        "sym_spec": _build_q1_sign_pair_spec_sym,
    },
}

_CEGIS_CONCRETE_OPS: dict[int, Any] = {
    0: lambda a, b, _r: a & b, 1: lambda a, b, _r: a | b, 2: lambda a, b, _r: a ^ b,
    3: lambda a, b, _r: a << (b & 31), 4: lambda a, b, _r: (a & 0xFFFFFFFF) >> (b & 31),
    5: lambda a, b, _r: a + b, 6: lambda a, b, _r: a * b,
    7: lambda a, b, r: a | r[b], 8: lambda a, b, r: a & r[b], 9: lambda a, b, r: a ^ r[b],
}


def _eval_cegis_concrete(insns: list[dict[str, Any]], x_val: int) -> int:
    regs = [x_val & 0xFFFFFFFF]
    for ins in insns:
        fn = _CEGIS_CONCRETE_OPS.get(ins["op"])
        if fn is None:
            raise ValueError(f"Unknown op {ins['op']}")
        regs.append(fn(regs[ins["src1"]], ins["src2_or_imm"], regs) & 0xFFFFFFFF)
    return regs[-1]


def _fp16_add_bv16(a_bv16: int, b_bv16: int) -> int:
    fa = struct.unpack("<e", struct.pack("<H", a_bv16 & 0xFFFF))[0]
    fb = struct.unpack("<e", struct.pack("<H", b_bv16 & 0xFFFF))[0]
    return struct.unpack("<H", struct.pack("<e", fa + fb))[0]


def _verify_cegis_symbolic_equiv(
    target_name: str, spec_oracle: dict[str, Any], insns: list[dict[str, Any]],
    bias_bv16: int | None, failures: list[RejectionDetail],
) -> None:
    """Prove exact bit-vector equivalence across the full legal domain or fail closed."""
    def sfail(code: str, msg: str, fld: str = "cegis_witness.instructions") -> None:
        _fail(failures, code, msg, section="witnesses", field=fld)

    try:
        out_vec = _eval_cegis_symbolic(insns, int(spec_oracle["zero_mask"]))
    except _SymSupportExceeded as exc:
        sfail("ERR_CEGIS_EQUIV_UNPROVEN", f"Symbolic equivalence unproven for {target_name!r}: {exc}")
        return

    if spec_oracle["kind"] == "u32":
        spec_vec = spec_oracle["sym_spec"]()
        for j in range(32):
            if out_vec[j] != spec_vec[j]:
                try:
                    cex_x = _bf_extract_cex(out_vec[j], spec_vec[j])
                except _SymSupportExceeded:
                    cex_x = None
                msg = (
                    f"Symbolic bit {j} mismatch for {target_name!r} at x=0x{cex_x:08x}: program=0x{_eval_cegis_concrete(insns, cex_x):08x}, oracle=0x{spec_oracle['spec'](cex_x) & 0xFFFFFFFF:08x}"
                    if cex_x is not None
                    else f"Symbolic bit {j} mismatch for {target_name!r}: canonical Boolean functions differ"
                )
                sfail("ERR_CEGIS_SPEC_MISMATCH", msg)
                return
        return

    if bias_bv16 is None:
        sfail("ERR_CEGIS_SPEC_MISMATCH", f"Spec {target_name!r} requires bias_bv16", "cegis_witness.bias_bv16")
        return
    for lane_name, bit_range, allowed_vars in (("lo16", range(0, 16), frozenset({4, 5, 6, 7})), ("hi16", range(16, 32), frozenset({20, 21, 22, 23}))):
        for j in bit_range:
            leaked = sorted(set(out_vec[j][0]) - allowed_vars)
            if leaked:
                sfail("ERR_CEGIS_SPEC_MISMATCH", f"Symbolic support leak in {target_name!r} {lane_name} bit {j}: non-nibble input bit {leaked[0]} affects output (cex x=0x{1 << leaked[0]:08x})")
                return
    for nib in range(16):
        probe_x = (nib << 4) | (nib << 20)
        got_u32 = _eval_cegis_concrete(insns, probe_x)
        gp = (_fp16_add_bv16(got_u32 & 0xFFFF, bias_bv16), _fp16_add_bv16((got_u32 >> 16) & 0xFFFF, bias_bv16))
        op_pair = spec_oracle["spec"](probe_x)
        if gp != op_pair:
            sfail("ERR_CEGIS_SPEC_MISMATCH", f"Exhaustive nibble check failed {target_name!r} at x=0x{probe_x:08x}: got ({gp[0]:#x},{gp[1]:#x}), oracle ({op_pair[0]:#x},{op_pair[1]:#x})")
            return


# --- Schema, Artifact, GF(2), Bit-Domain, Arithmetic & Witness Verifiers ---


def _scan_forbidden_keys(obj: Any, path: str, out: list[RejectionDetail]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.lower() in FORBIDDEN_FORGERY_KEYS:
                _fail(out, "ERR_AXIOM_FORGERY", f"Forbidden axiom/bypass key {k!r} at {cur}", path=cur, key=k)
            _scan_forbidden_keys(v, cur, out)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_forbidden_keys(item, f"{path}[{idx}]", out)


def _check_dict_keys(obj: Any, required: frozenset[str], allowed: frozenset[str], section: str, failures: list[RejectionDetail]) -> bool:
    if not isinstance(obj, dict):
        _fail(failures, "ERR_SCHEMA_TYPE", f"Section {section} must be a dict", section=section)
        return False
    missing, extra = sorted(required - set(obj.keys())), sorted(set(obj.keys()) - allowed)
    if missing:
        _fail(failures, "ERR_MISSING_FIELD", f"Section {section} missing required fields: {missing}", section=section, missing_fields=missing)
    if extra:
        _fail(failures, "ERR_UNKNOWN_FIELD", f"Section {section} has unexpected fields: {extra}", section=section, extra_fields=extra)
    return not missing and not extra


def _verify_spirv_binary(raw: bytes, expected_sha256: str, expected_size: int, role: str, failures: list[RejectionDetail]) -> None:
    if not isinstance(raw, (bytes, bytearray)):
        _fail(failures, "ERR_ARTIFACT_FORMAT", f"{role} SPIR-V payload must be bytes", section="artifacts", artifact=role)
        return
    if len(raw) < 20 or (len(raw) % 4) != 0:
        _fail(failures, "ERR_SPV_INVALID_HEADER", f"{role} SPIR-V size {len(raw)} invalid (must be >= 20 and multiple of 4)", section="artifacts", artifact=role, actual_size=len(raw))
    else:
        magic, _ver, _gen, bound, schema = struct.unpack("<5I", raw[:20])
        if magic != SPIRV_MAGIC or bound <= 0 or schema != 0:
            _fail(failures, "ERR_SPV_INVALID_HEADER", f"{role} SPIR-V header invalid (magic=0x{magic:08x}, bound={bound}, schema={schema})", section="artifacts", artifact=role, magic=hex(magic))
    if len(raw) != expected_size:
        _fail(failures, "ERR_SPV_SIZE_MISMATCH", f"{role} SPIR-V byte size {len(raw)} != declared {expected_size}", section="artifacts", artifact=role, actual=len(raw), declared=expected_size)
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        _fail(failures, "ERR_CANDIDATE_SPV_SHA256" if role == "candidate" else "ERR_BASELINE_SPV_SHA256",
              f"{role} SPIR-V SHA-256 mismatch: actual {actual_sha} != cert {expected_sha256}", section="artifacts", artifact=role)


def _verify_artifacts(artifacts: Any, bindings: ArtifactBindings | None, failures: list[RejectionDetail]) -> None:
    if not _check_dict_keys(artifacts, ALLOWED_ARTIFACT_KEYS - {"source_commit"}, ALLOWED_ARTIFACT_KEYS, "artifacts", failures) and not isinstance(artifacts, dict):
        return
    def afail(code: str, msg: str, fld: str) -> None:
        _fail(failures, code, msg, section="artifacts", field=fld)
    spec_id = artifacts.get("spec_id")
    if not _nonempty_str(spec_id):
        afail("ERR_ARTIFACT_FORMAT", "artifacts.spec_id must be a non-empty string", "spec_id")
    for fname in ("candidate_spv_sha256", "baseline_spv_sha256", "canonical_spec_sha256"):
        if not (isinstance(artifacts.get(fname), str) and bool(_SHA256_RE.match(artifacts[fname]))):
            afail("ERR_ARTIFACT_FORMAT", f"artifacts.{fname} must be 64-char lowercase hex SHA-256", fname)
    for sfield in ("candidate_spv_size_bytes", "baseline_spv_size_bytes"):
        sz = artifacts.get(sfield)
        if not _is_strict_int(sz) or sz < 20 or (sz % 4) != 0:
            afail("ERR_SPV_SIZE_MISMATCH", f"artifacts.{sfield} must be int >= 20 and multiple of 4, got {sz!r}", sfield)
    if "source_commit" in artifacts and not isinstance(artifacts["source_commit"], str):
        afail("ERR_ARTIFACT_FORMAT", "artifacts.source_commit must be a string", "source_commit")
    if bindings is None:
        return
    if bindings.spec_id is not None and spec_id != bindings.spec_id:
        afail("ERR_SPEC_ID_MISMATCH", f"artifacts.spec_id {spec_id!r} != expected {bindings.spec_id!r}", "spec_id")
    for fname, code, expected in (
        ("candidate_spv_sha256", "ERR_CANDIDATE_SPV_SHA256", bindings.candidate_spv_sha256),
        ("baseline_spv_sha256", "ERR_BASELINE_SPV_SHA256", bindings.baseline_spv_sha256),
        ("canonical_spec_sha256", "ERR_CANONICAL_SPEC_SHA256", bindings.canonical_spec_sha256),
    ):
        if expected is not None and artifacts.get(fname, "") != expected:
            afail(code, f"{fname} {artifacts.get(fname, '')} != expected {expected}", fname)
    for role, raw, sha_f, sz_f in (
        ("candidate", bindings.candidate_spv_bytes, "candidate_spv_sha256", "candidate_spv_size_bytes"),
        ("baseline", bindings.baseline_spv_bytes, "baseline_spv_sha256", "baseline_spv_size_bytes"),
    ):
        if raw is not None:
            sz = artifacts.get(sz_f)
            _verify_spirv_binary(raw, artifacts.get(sha_f, ""), sz if _is_strict_int(sz) else -1, role, failures)
    if bindings.canonical_spec_bytes is not None:
        spec_sha, actual_sha = artifacts.get("canonical_spec_sha256", ""), hashlib.sha256(bindings.canonical_spec_bytes).hexdigest()
        if actual_sha != spec_sha:
            afail("ERR_CANONICAL_SPEC_SHA256", f"canonical_spec_bytes SHA-256 {actual_sha} != cert {spec_sha}", "canonical_spec_sha256")


def _gf2_matmul(a_rows: list[int], b_rows: list[int], n_bits: int) -> list[int]:
    out: list[int] = []
    for r in a_rows:
        acc = 0
        for j in range(n_bits):
            if (r >> j) & 1:
                acc ^= b_rows[j]
        out.append(acc)
    return out


def _validate_gf2_matrix_list(raw: Any, n_bits: int, field_name: str, failures: list[RejectionDetail]) -> list[int] | None:
    if not isinstance(raw, list) or len(raw) != n_bits:
        _fail(failures, "ERR_GF2_DIMENSIONS", f"gf2_layout.{field_name} must be a list of {n_bits} integers", section="gf2_layout", field=field_name)
        return None
    width_mask, out = (1 << n_bits) - 1, []
    for idx, val in enumerate(raw):
        if not _is_strict_int(val) or val < 0 or (val & ~width_mask) != 0:
            _fail(failures, "ERR_GF2_ROW_OUT_OF_RANGE", f"gf2_layout.{field_name}[{idx}]={val!r} out of range for {n_bits}-bit GF(2) row",
                  section="gf2_layout", field=field_name, row_index=idx)
            return None
        out.append(val)
    return out


def _check_gf2_rows_eq(actual: list[int], expected: list[int], code: str, label: str, failures: list[RejectionDetail], **extra_idx: Any) -> None:
    for i, (got, exp) in enumerate(zip(actual, expected)):
        if got != exp:
            _fail(failures, code, f"{label} at row {i}: got 0x{got:x}, expected 0x{exp:x}", section="gf2_layout", row_index=i, **extra_idx)
            return


def _verify_gf2_params(kind: str, n_bits: int, rows: list[int], params: Any, failures: list[RejectionDetail]) -> None:
    def gfail(code: str, msg: str, **kw: Any) -> None:
        _fail(failures, code, msg, section="gf2_layout", **kw)

    if not isinstance(params, dict):
        gfail("ERR_GF2_PARAM_MISMATCH", "gf2_layout.params must be a dict", field="params")
        return
    if kind == "identity":
        _check_gf2_rows_eq(rows, [1 << i for i in range(n_bits)], "ERR_GF2_PARAM_MISMATCH", "identity matrix mismatch", failures)
        return
    if kind == "warp_lane_perm":
        lane_bits, warp_size = params.get("lane_bits"), params.get("warp_size")
        if not _is_strict_int(lane_bits) or not _is_strict_int(warp_size):
            gfail("ERR_GF2_PARAM_MISMATCH", "warp_lane_perm requires int lane_bits and warp_size", field="params")
        elif lane_bits != n_bits or warp_size < 1 or warp_size > (1 << lane_bits):
            gfail("ERR_GF2_DIMENSIONS", f"warp_lane_perm lane_bits={lane_bits}, warp_size={warp_size} incompatible with n_bits={n_bits}", field="params")
        return

    req_k = ("row_bits", "col_bits", "max_rows", "max_cols", "min_contiguous_elems") + (("b_bits", "m_base", "s_shift") if kind == "cute_swizzle" else ())
    if any(k not in params or not _is_strict_int(params[k]) for k in req_k):
        gfail("ERR_GF2_PARAM_MISMATCH", f"{kind} params missing or non-int required fields", field="params")
        return
    row_bits, col_bits, max_rows, max_cols, min_contig = (params[k] for k in ("row_bits", "col_bits", "max_rows", "max_cols", "min_contiguous_elems"))
    if row_bits < 0 or col_bits <= 0 or (row_bits + col_bits) != n_bits:
        gfail("ERR_GF2_DIMENSIONS", f"{kind} row_bits({row_bits})+col_bits({col_bits}) != n_bits({n_bits})", field="params")
        return
    dim_oob = max_rows < 1 or max_rows > (1 << row_bits) or max_cols < 1 or max_cols > (1 << col_bits)

    expected = [1 << i for i in range(n_bits)]
    if kind == "cute_swizzle":
        b_bits, m_base, s_shift = params["b_bits"], params["m_base"], params["s_shift"]
        if b_bits < 0 or m_base < 0 or s_shift < 0 or min_contig < 1:
            gfail("ERR_GF2_PARAM_MISMATCH", "cute_swizzle negative parameter or invalid min_contiguous_elems", field="params")
            return
        if dim_oob:
            gfail("ERR_GF2_DIMENSIONS", "cute_swizzle max_rows/max_cols exceed row_bits/col_bits domain", field="params")
            return
        if b_bits > 0:
            if m_base + b_bits > col_bits or s_shift + b_bits > row_bits:
                gfail("ERR_GF2_PARAM_MISMATCH", "cute_swizzle bit slice exceeds row_bits or col_bits", field="params")
                return
            if (1 << m_base) < min_contig:
                gfail("ERR_GF2_FRAG_CONTIGUITY", f"Coopmat fragment contiguity violated: 2^{m_base}={1 << m_base} < {min_contig}", m_base=m_base, min_contiguous_elems=min_contig)
                return
            align_unit = 1 << (m_base + b_bits)
            if (max_cols % align_unit) != 0:
                gfail("ERR_GF2_DIMENSIONS", f"cute_swizzle max_cols={max_cols} not aligned to swizzle span {align_unit} (OOB risk)", max_cols=max_cols, align_unit=align_unit)
                return
        for k in range(b_bits):
            expected[m_base + k] |= 1 << (col_bits + s_shift + k)
    else:
        masks = params.get("col_shear_masks")
        if not isinstance(masks, list) or len(masks) != col_bits or any(not _is_strict_int(m) for m in masks):
            gfail("ERR_GF2_PARAM_MISMATCH", "general_shear col_shear_masks invalid", field="col_shear_masks")
            return
        if dim_oob:
            gfail("ERR_GF2_DIMENSIONS", "general_shear max_rows/max_cols exceed bounds", field="params")
            return
        rmask = (1 << row_bits) - 1
        for c, rm in enumerate(masks):
            if rm < 0 or (rm & ~rmask) != 0:
                gfail("ERR_GF2_PARAM_MISMATCH", f"general_shear col_shear_masks[{c}]={rm} exceeds row_bits", col_index=c)
                return
            if rm != 0:
                if (1 << c) < min_contig:
                    gfail("ERR_GF2_FRAG_CONTIGUITY", f"general_shear column bit {c} violates min_contiguous_elems={min_contig}", col_index=c)
                    return
                if (max_cols % (1 << (c + 1))) != 0:
                    gfail("ERR_GF2_DIMENSIONS", f"general_shear col bit {c} risks OOB for max_cols={max_cols}", col_index=c)
                    return
            expected[c] |= rm << col_bits
    _check_gf2_rows_eq(rows, expected, "ERR_GF2_PARAM_MISMATCH", f"{kind} matrix mismatch", failures)


def _verify_gf2_layout(gf2: Any, require_full_rank: bool, failures: list[RejectionDetail]) -> None:
    if not _check_dict_keys(gf2, ALLOWED_GF2_KEYS, ALLOWED_GF2_KEYS, "gf2_layout", failures) and not isinstance(gf2, dict):
        return
    def rfail(msg: str, **kw: Any) -> None:
        _fail(failures, "ERR_GF2_RANK_WITNESS", msg, section="gf2_layout", **kw)

    kind, n_bits = gf2.get("kind"), gf2.get("n_bits")
    if kind not in ALLOWED_GF2_KINDS:
        _fail(failures, "ERR_GF2_PARAM_MISMATCH", f"Invalid gf2_layout.kind {kind!r}", section="gf2_layout", field="kind")
    if not _is_strict_int(n_bits) or n_bits < 1 or n_bits > 32:
        _fail(failures, "ERR_GF2_DIMENSIONS", f"gf2_layout.n_bits must be int in 1..32, got {n_bits!r}", section="gf2_layout", field="n_bits")
        return
    rows = _validate_gf2_matrix_list(gf2.get("rows"), n_bits, "rows", failures)
    inv_rows = _validate_gf2_matrix_list(gf2.get("inv_rows"), n_bits, "inv_rows", failures)
    if rows is None or inv_rows is None:
        return
    ident = [1 << i for i in range(n_bits)]
    _check_gf2_rows_eq(_gf2_matmul(rows, inv_rows, n_bits), ident, "ERR_GF2_RIGHT_INVERSE", "M * M_inv != I", failures)
    _check_gf2_rows_eq(_gf2_matmul(inv_rows, rows, n_bits), ident, "ERR_GF2_LEFT_INVERSE", "M_inv * M != I", failures)

    claimed_rank = gf2.get("claimed_rank")
    if not _is_strict_int(claimed_rank) or claimed_rank < 0 or claimed_rank > n_bits:
        rfail(f"gf2_layout.claimed_rank {claimed_rank!r} invalid for n_bits={n_bits}", field="claimed_rank")
        return
    if require_full_rank and claimed_rank != n_bits:
        rfail(f"Full rank {n_bits} required for proved layout, got claimed_rank={claimed_rank}", field="claimed_rank")

    rw = gf2.get("rank_witness")
    if _check_dict_keys(rw, ALLOWED_RANK_WITNESS_KEYS, ALLOWED_RANK_WITNESS_KEYS, "gf2_layout.rank_witness", failures):
        u_rows = _validate_gf2_matrix_list(rw.get("row_transform_u"), n_bits, "rank_witness.row_transform_u", failures)
        u_inv = _validate_gf2_matrix_list(rw.get("row_transform_u_inv"), n_bits, "rank_witness.row_transform_u_inv", failures)
        rref = _validate_gf2_matrix_list(rw.get("rref_rows"), n_bits, "rank_witness.rref_rows", failures)
        pivot_cols = rw.get("pivot_cols")
        if u_rows is not None and u_inv is not None and rref is not None:
            uu_inv, u_invu = _gf2_matmul(u_rows, u_inv, n_bits), _gf2_matmul(u_inv, u_rows, n_bits)
            bad_u = next((i for i in range(n_bits) if uu_inv[i] != ident[i] or u_invu[i] != ident[i]), None)
            if bad_u is not None:
                rfail(f"rank_witness transform U is not invertible at row {bad_u}", field="row_transform_u", row_index=bad_u)
            _check_gf2_rows_eq(_gf2_matmul(u_rows, rows, n_bits), rref, "ERR_GF2_RANK_WITNESS", "U * M != rref_rows", failures, field="rref_rows")
            if not isinstance(pivot_cols, list) or len(pivot_cols) != claimed_rank:
                rfail(f"pivot_cols length must equal claimed_rank={claimed_rank}", field="pivot_cols")
            else:
                bad_p = next(((k, p) for k, p in enumerate(pivot_cols) if not _is_strict_int(p) or p < 0 or p >= n_bits or (k > 0 and p <= pivot_cols[k - 1])), None)
                if bad_p is not None:
                    rfail(f"pivot_cols[{bad_p[0]}]={bad_p[1]!r} not strictly increasing in [0, {n_bits})", field="pivot_cols", col_index=bad_p[0])
                else:
                    for k, p in enumerate(pivot_cols):
                        if (rref[k] & ((1 << (p + 1)) - 1)) != (1 << p):
                            rfail(f"rref_rows[{k}] does not have leading pivot at col {p}", row_index=k, col_index=p)
                            break
                        bad_r = next((r_idx for r_idx in range(n_bits) if r_idx != k and ((rref[r_idx] >> p) & 1) != 0), None)
                        if bad_r is not None:
                            rfail(f"rref_rows[{bad_r}] has non-zero entry in pivot col {p}", row_index=bad_r, col_index=p)
                            break
                    bad_z = next((k for k in range(claimed_rank, n_bits) if rref[k] != 0), None)
                    if bad_z is not None:
                        rfail(f"rref_rows[{bad_z}] must be 0 beyond claimed_rank={claimed_rank}", row_index=bad_z)

    xor_cost, expected_xor = gf2.get("xor_gate_cost"), sum((rows[i] & ~(1 << i)).bit_count() for i in range(n_bits))
    if not _is_strict_int(xor_cost) or xor_cost != expected_xor:
        _fail(failures, "ERR_GF2_XOR_COST_MISMATCH", f"gf2_layout.xor_gate_cost={xor_cost!r} != exact {expected_xor}", section="gf2_layout", field="xor_gate_cost")
    if kind in ALLOWED_GF2_KINDS:
        _verify_gf2_params(kind, n_bits, rows, gf2.get("params"), failures)


def _verify_bit_domain(bit_domain: Any, failures: list[RejectionDetail]) -> tuple[int | None, int | None, int | None, dict[str, int]]:
    counts = {"total": 0, "verified": 0, "host_guarded": 0, "unresolved": 0, "failed": 0}
    if not _check_dict_keys(bit_domain, ALLOWED_BIT_DOMAIN_KEYS, ALLOWED_BIT_DOMAIN_KEYS, "bit_domain", failures) and not isinstance(bit_domain, dict):
        return None, None, None, counts
    def bfail(code: str, msg: str, **kw: Any) -> None:
        _fail(failures, code, msg, section="bit_domain", **kw)

    d_lo, d_hi = bit_domain.get("domain_lo"), bit_domain.get("domain_hi")
    if not _is_strict_int(d_lo) or not _is_strict_int(d_hi) or d_lo < 0 or d_hi > 63 or d_lo > d_hi:
        bfail("ERR_DOMAIN_BOUNDS", f"Invalid bit_domain bounds [{d_lo!r}, {d_hi!r}]")
        return None, None, None, counts
    declared_demanded = _parse_bitmask(bit_domain.get("declared_demanded_mask"))
    if declared_demanded is None:
        bfail("ERR_DEMANDED_MASK_MISMATCH", "bit_domain.declared_demanded_mask must be non-negative int or 0x... hex string", field="declared_demanded_mask")
    parts = bit_domain.get("partitions")
    if not isinstance(parts, list) or not parts:
        bfail("ERR_PARTITION_EMPTY", "bit_domain.partitions must be a non-empty list", field="partitions")
        return d_lo, d_hi, declared_demanded, counts

    full_mask, bit_owner, covered_mask, demanded_union, seen_ids = ((1 << (d_hi - d_lo + 1)) - 1) << d_lo, {}, 0, 0, set()
    for idx, part in enumerate(parts):
        counts["total"] += 1
        if not _check_dict_keys(part, ALLOWED_PARTITION_KEYS, ALLOWED_PARTITION_KEYS, f"bit_domain.partitions[{idx}]", failures) and not isinstance(part, dict):
            continue
        pid = part.get("id")
        if not _nonempty_str(pid):
            bfail("ERR_PARTITION_INVALID_ID", f"Partition {idx} id must be non-empty string", partition_index=idx)
        elif pid in seen_ids:
            bfail("ERR_PARTITION_DUPLICATE_ID", f"Duplicate partition id {pid!r} at index {idx}", partition_index=idx, partition_id=pid)
        else:
            seen_ids.add(pid)
        p_lo, p_hi = part.get("lo"), part.get("hi")
        if not _is_strict_int(p_lo) or not _is_strict_int(p_hi) or p_lo > p_hi or p_lo < d_lo or p_hi > d_hi:
            bfail("ERR_PARTITION_OUT_OF_DOMAIN", f"Partition {idx} [{p_lo!r}, {p_hi!r}] invalid or outside domain [{d_lo}, {d_hi}]", partition_index=idx)
            continue
        expected_mask = ((1 << (p_hi - p_lo + 1)) - 1) << p_lo
        if _parse_bitmask(part.get("bitmask")) != expected_mask:
            bfail("ERR_PARTITION_BITMASK_MISMATCH", f"Partition {idx} bitmask {part.get('bitmask')!r} != expected 0x{expected_mask:x} for [{p_lo}, {p_hi}]", partition_index=idx)
        p_demanded = part.get("demanded")
        if not isinstance(p_demanded, bool):
            bfail("ERR_SCHEMA_TYPE", f"Partition {idx} demanded must be bool", partition_index=idx)
        elif p_demanded:
            demanded_union |= expected_mask
        for fld in ("role", "witness_ref"):
            if not _nonempty_str(part.get(fld)):
                bfail("ERR_SCHEMA_TYPE", f"Partition {idx} {fld} must be non-empty string", partition_index=idx, field=fld)
        p_status = part.get("status")
        if p_status not in ALLOWED_PARTITION_STATUSES:
            bfail("ERR_PARTITION_INVALID_STATUS", f"Partition {idx} invalid status {p_status!r}", partition_index=idx)
        else:
            counts[p_status] += 1
        for bit in range(p_lo, p_hi + 1):
            if bit in bit_owner:
                bfail("ERR_PARTITION_OVERLAP", f"Bit {bit} covered by both partition {bit_owner[bit]} and partition {idx}",
                      partition_index=idx, conflicting_partition_index=bit_owner[bit], bit_index=bit)
                break
            bit_owner[bit] = idx
        covered_mask |= expected_mask

    missing_mask = full_mask & ~covered_mask
    if missing_mask != 0:
        missing_bits = [b for b in range(d_lo, d_hi + 1) if (missing_mask >> b) & 1]
        bfail("ERR_PARTITION_GAP", f"Bit domain [{d_lo}, {d_hi}] has uncovered bits: {missing_bits}", missing_bits=missing_bits, bit_index=missing_bits[0])
    if declared_demanded is not None and ((declared_demanded & ~full_mask) != 0 or declared_demanded != demanded_union):
        bfail("ERR_DEMANDED_MASK_MISMATCH", f"declared_demanded_mask 0x{declared_demanded:x} != demanded partition union 0x{demanded_union:x}", field="declared_demanded_mask")
    return d_lo, d_hi, declared_demanded, counts


def _verify_arithmetic_contract(
    arith: Any, target_profile: str, domain_lo: int | None, domain_hi: int | None,
    declared_demanded_mask: int | None, failures: list[RejectionDetail],
) -> None:
    prof = TARGET_PROFILE_CONTRACTS.get(target_profile)
    if prof is None:
        _fail(failures, "ERR_UNKNOWN_TARGET_PROFILE", f"Unknown target_profile {target_profile!r}", section="target_profile")
        return
    if not _check_dict_keys(arith, ALLOWED_ARITH_KEYS, ALLOWED_ARITH_KEYS, "arithmetic_contract", failures) and not isinstance(arith, dict):
        return
    def afail(code: str, msg: str, cf: str) -> None:
        _fail(failures, code, msg, section="arithmetic_contract", contract_field=cf)

    for fld, allowed_set, req_val in (
        ("fp16_overflow", ALLOWED_FP16_OVERFLOW, prof.fp16_overflow), ("subnormals", ALLOWED_SUBNORMALS, prof.subnormals),
        ("signed_zero", ALLOWED_SIGNED_ZERO, prof.signed_zero), ("fma_contraction", ALLOWED_FMA_CONTRACTION, prof.fma_contraction),
        ("rounding_mode", ALLOWED_ROUNDING_MODES, prof.rounding_mode),
    ):
        val = arith.get(fld)
        if not isinstance(val, str) or val not in allowed_set:
            afail("ERR_ARITH_INVALID_ENUM", f"arithmetic_contract.{fld}={val!r} not in {sorted(allowed_set)}", fld)
        elif val != req_val:
            afail("ERR_ARITH_CONTRACT_MISMATCH", f"arithmetic_contract.{fld}={val!r} mismatches profile {target_profile!r} requirement {req_val!r}", fld)

    ib = arith.get("input_bounds")
    if not _check_dict_keys(ib, ALLOWED_INPUT_BOUNDS_KEYS, ALLOWED_INPUT_BOUNDS_KEYS, "arithmetic_contract.input_bounds", failures) and not isinstance(ib, dict):
        return
    exp_min, exp_max = ib.get("exponent_min"), ib.get("exponent_max")
    if not _is_strict_int(exp_min) or not _is_strict_int(exp_max):
        afail("ERR_EXPONENT_BOUNDS_OUT_OF_RANGE", "input_bounds exponent_min and exponent_max must be strict integers", "input_bounds")
    else:
        if exp_min > exp_max or exp_min < prof.min_exponent or exp_max > prof.max_exponent:
            afail("ERR_EXPONENT_BOUNDS_OUT_OF_RANGE", f"Exponent bounds [{exp_min}, {exp_max}] violate profile {target_profile!r} limits [{prof.min_exponent}, {prof.max_exponent}]", "exponent_bounds")
        if arith.get("subnormals") == "ftz" and exp_min < -14 and prof.max_exponent <= 15:
            afail("ERR_ARITH_CONTRACT_INCONSISTENT", f"subnormals='ftz' cannot claim FP16 subnormal exponent_min={exp_min} < -14", "subnormals")

    min_sub, max_abs, dis_nan = ib.get("min_positive_subnormal_exp"), ib.get("max_abs_fp16"), ib.get("disallow_nan_inf")
    if min_sub is not None and (not _is_strict_int(min_sub) or min_sub < prof.min_exponent or (_is_strict_int(exp_max) and min_sub > exp_max)):
        afail("ERR_EXPONENT_BOUNDS_OUT_OF_RANGE", f"min_positive_subnormal_exp={min_sub!r} out of allowed bounds", "min_positive_subnormal_exp")
    if max_abs is not None and (isinstance(max_abs, bool) or not isinstance(max_abs, (int, float)) or not math.isfinite(float(max_abs)) or float(max_abs) < 0.0 or float(max_abs) > prof.max_abs_fp16_limit):
        afail("ERR_EXPONENT_BOUNDS_OUT_OF_RANGE", f"max_abs_fp16={max_abs!r} out of finite [0.0, {prof.max_abs_fp16_limit}]", "max_abs_fp16")
    if not isinstance(dis_nan, bool):
        afail("ERR_SCHEMA_TYPE", "input_bounds.disallow_nan_inf must be bool", "disallow_nan_inf")
    elif prof.require_disallow_nan_inf and not dis_nan:
        afail("ERR_ARITH_CONTRACT_MISMATCH", f"Profile {target_profile!r} requires disallow_nan_inf=True", "disallow_nan_inf")

    in_mask = _parse_bitmask(ib.get("input_mask"))
    if in_mask is None:
        afail("ERR_INPUT_MASK_INCONSISTENT", "input_bounds.input_mask must be non-negative int or 0x... hex string", "input_mask")
    elif domain_lo is not None and domain_hi is not None:
        full_mask = ((1 << (domain_hi - domain_lo + 1)) - 1) << domain_lo
        if (in_mask & ~full_mask) != 0:
            afail("ERR_INPUT_MASK_INCONSISTENT", f"input_mask 0x{in_mask:x} exceeds bit domain [{domain_lo}, {domain_hi}]", "input_mask")
        elif declared_demanded_mask is not None and (declared_demanded_mask & ~in_mask) != 0:
            afail("ERR_INPUT_MASK_INCONSISTENT", f"demanded bits 0x{declared_demanded_mask:x} not covered by input_bounds.input_mask 0x{in_mask:x}", "input_mask")


def _verify_cegis_against_spv(insns: list[dict[str, Any]], spv_bytes: bytes, failures: list[RejectionDetail]) -> None:
    """Verify serialized CEGIS instructions match ALU ops and constants in bound SPIR-V binary."""
    if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
        return
    n_words = len(spv_bytes) // 4
    words = struct.unpack(f"<{n_words}I", spv_bytes)
    if words[0] != SPIRV_MAGIC:
        return
    def sfail(msg: str, **kw: Any) -> None:
        _fail(failures, "ERR_CEGIS_SPV_MISMATCH", msg, section="witnesses", **kw)

    int32_types, consts, spv_alus, in_func, idx = set(), {}, [], False, 5
    while idx < n_words:
        wc, op = (words[idx] >> 16) & 0xFFFF, words[idx] & 0xFFFF
        if wc < 1 or idx + wc > n_words:
            sfail("Malformed SPIR-V instruction while verifying CEGIS binary binding", field="cegis_witness.instructions")
            return
        if op == _SPV_OP_TYPE_INT and wc == 4 and words[idx + 2] == 32:
            int32_types.add(words[idx + 1])
        elif op == _SPV_OP_CONSTANT and wc == 4 and words[idx + 1] in int32_types:
            consts[words[idx + 2]] = words[idx + 3] & 0xFFFFFFFF
        elif op in (_SPV_OP_FUNCTION, _SPV_OP_FUNCTION_END):
            in_func = (op == _SPV_OP_FUNCTION)
        elif in_func and op in _SPV_CEGIS_ALU_OPS and wc == 5:
            spv_alus.append((op, words[idx + 2], words[idx + 3], words[idx + 4]))
        idx += wc

    if len(spv_alus) != len(insns):
        sfail(f"Bound candidate SPIR-V has {len(spv_alus)} CEGIS ALU ops, expected {len(insns)}", field="cegis_witness.instructions")
        return
    if not insns:
        return
    regs = [spv_alus[0][2]]
    for ins_idx, (ins, (spv_op, rid, op1, op2)) in enumerate(zip(insns, spv_alus)):
        exp_spv_op = _CEGIS_TO_SPV_OP[ins["op"]]
        exp_imm = ins["src2_or_imm"] & 0xFFFFFFFF
        err = (
            f"SPIR-V ALU opcode mismatch at insn[{ins_idx}]: got {spv_op}, expected {exp_spv_op}" if spv_op != exp_spv_op
            else f"SPIR-V SSA src1 mismatch at insn[{ins_idx}]" if op1 != regs[ins["src1"]]
            else f"SPIR-V SSA src2 mismatch at insn[{ins_idx}]" if (ins["op"] in _CEGIS_REG_OPS and op2 != regs[ins["src2_or_imm"]])
            else f"SPIR-V immediate mismatch at insn[{ins_idx}]: got {consts.get(op2)!r}, expected 0x{exp_imm:08x}" if (ins["op"] not in _CEGIS_REG_OPS and (op2 not in consts or consts[op2] != exp_imm))
            else None
        )
        if err is not None:
            sfail(err, insn_index=ins_idx)
            return
        regs.append(rid)


def _verify_cegis_witness(cw: Any, spec_id: Any, bindings: ArtifactBindings | None, failures: list[RejectionDetail]) -> None:
    req = frozenset({"target_name", "cost_model", "allowed_ops", "synthesized_len", "minimal_unsat_len", "instructions", "test_vectors"})
    if not _check_dict_keys(cw, req, req | {"bias_bv16", "cegis_iters"}, "witnesses.cegis_witness", failures) and not isinstance(cw, dict):
        return
    def wfail(code: str, msg: str, **kw: Any) -> None:
        _fail(failures, code, msg, section="witnesses", **kw)

    target_name = cw.get("target_name")
    if not _nonempty_str(target_name):
        wfail("ERR_CEGIS_WITNESS", "cegis_witness.target_name must be a non-empty string", field="cegis_witness.target_name")
        return
    if isinstance(spec_id, str) and target_name != spec_id:
        wfail("ERR_CEGIS_SPEC_MISMATCH", f"cegis_witness.target_name {target_name!r} != artifacts.spec_id {spec_id!r}", field="cegis_witness.target_name")
    if bindings is not None and bindings.canonical_spec_bytes is not None:
        try:
            canon_obj = json.loads(bindings.canonical_spec_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            canon_obj = None
        if isinstance(canon_obj, dict) and isinstance(canon_obj.get("target_name"), str) and canon_obj["target_name"] != target_name:
            wfail("ERR_CEGIS_SPEC_MISMATCH", f"cegis_witness.target_name {target_name!r} != canonical_spec.target_name {canon_obj['target_name']!r}", field="cegis_witness.target_name")

    spec_oracle = _CEGIS_SPEC_ORACLES.get(target_name)
    if spec_oracle is None:
        wfail("ERR_UNKNOWN_CEGIS_SPEC", f"Unknown CEGIS specification target_name={target_name!r}", field="cegis_witness.target_name")
    if cw.get("cost_model") not in ("bitwise_only", "spirv_alu"):
        wfail("ERR_CEGIS_WITNESS", f"Invalid cegis_witness.cost_model={cw.get('cost_model')!r}", field="cegis_witness.cost_model")
    allowed_ops = cw.get("allowed_ops")
    if not isinstance(allowed_ops, list) or not allowed_ops or any(not _is_strict_int(op) or op not in _CEGIS_ALL_OPS for op in allowed_ops):
        wfail("ERR_CEGIS_WITNESS", "cegis_witness.allowed_ops invalid", field="cegis_witness.allowed_ops")
        return
    allowed_set = set(allowed_ops)

    insns, synth_len, min_unsat = cw.get("instructions"), cw.get("synthesized_len"), cw.get("minimal_unsat_len")
    if not isinstance(insns, list) or not _is_strict_int(synth_len) or synth_len <= 0 or len(insns) != synth_len:
        wfail("ERR_CEGIS_WITNESS", f"cegis_witness.instructions length mismatch vs synthesized_len={synth_len!r}", field="cegis_witness.synthesized_len")
        return
    if not _is_strict_int(min_unsat) or min_unsat < 0 or min_unsat >= synth_len:
        wfail("ERR_CEGIS_WITNESS", f"cegis_witness.minimal_unsat_len={min_unsat!r} must be in [0, {synth_len})", field="cegis_witness.minimal_unsat_len")

    for idx, ins in enumerate(insns):
        if not isinstance(ins, dict) or set(ins.keys()) != {"op", "src1", "src2_or_imm"}:
            wfail("ERR_CEGIS_WITNESS", f"cegis_witness.instructions[{idx}] malformed", insn_index=idx)
            return
        op, s1, s2 = ins["op"], ins["src1"], ins["src2_or_imm"]
        err_msg = (
            f"cegis_witness.instructions[{idx}] opcode {op!r} disallowed" if (not _is_strict_int(op) or op not in allowed_set)
            else f"cegis_witness.instructions[{idx}] src1={s1!r} breaks SSA order [0, {idx}]" if (not _is_strict_int(s1) or s1 < 0 or s1 > idx)
            else f"cegis_witness.instructions[{idx}] reg operand src2={s2!r} invalid" if (op in _CEGIS_REG_OPS and (not _is_strict_int(s2) or s2 < 0 or s2 > idx or s1 >= s2))
            else f"cegis_witness.instructions[{idx}] imm={s2!r} out of uint32 range" if (op not in _CEGIS_REG_OPS and (not _is_strict_int(s2) or s2 < 0 or s2 > 0xFFFFFFFF))
            else f"cegis_witness.instructions[{idx}] shift imm={s2} not in 1..31" if (op in (_CEGIS_OP_SHL_IMM, _CEGIS_OP_LSHR_IMM) and (s2 < 1 or s2 > 31))
            else None
        )
        if err_msg is not None:
            wfail("ERR_CEGIS_WITNESS", err_msg, insn_index=idx)
            return

    tvs, bias_bv16 = cw.get("test_vectors"), cw.get("bias_bv16")
    if not isinstance(tvs, list) or not tvs:
        wfail("ERR_CEGIS_WITNESS", "cegis_witness.test_vectors must be a non-empty list", field="cegis_witness.test_vectors")
        return
    if bias_bv16 is not None and (not _is_strict_int(bias_bv16) or bias_bv16 < 0 or bias_bv16 > 0xFFFF):
        wfail("ERR_CEGIS_WITNESS", f"cegis_witness.bias_bv16={bias_bv16!r} invalid", field="cegis_witness.bias_bv16")
        return

    oracle_kind = spec_oracle["kind"] if spec_oracle is not None else None
    for tv_idx, tv in enumerate(tvs):
        if not isinstance(tv, dict) or not _is_strict_int(tv.get("x")):
            wfail("ERR_CEGIS_WITNESS", f"cegis_witness.test_vectors[{tv_idx}] invalid", vector_index=tv_idx)
            return
        x_in, got_u32 = tv["x"] & 0xFFFFFFFF, _eval_cegis_concrete(insns, tv["x"] & 0xFFFFFFFF)
        use_u32 = oracle_kind == "u32" or (oracle_kind is None and "expected_u32" in tv)
        use_fp16 = oracle_kind == "fp16_pair" or (oracle_kind is None and "expected_lo_bv16" in tv and "expected_hi_bv16" in tv and bias_bv16 is not None)
        if use_u32:
            if "expected_u32" not in tv:
                wfail("ERR_CEGIS_WITNESS", f"cegis_witness.test_vectors[{tv_idx}] missing expected_u32", vector_index=tv_idx)
                continue
            exp_m = (tv["expected_u32"] & 0xFFFFFFFF) if _is_strict_int(tv["expected_u32"]) else None
            if exp_m is None or got_u32 != exp_m:
                wfail("ERR_CEGIS_EVAL_MISMATCH", f"CEGIS witness eval mismatch at vector {tv_idx} (x=0x{x_in:08x}): got 0x{got_u32:08x}, expected {tv['expected_u32']!r}", vector_index=tv_idx)
            if spec_oracle is not None and spec_oracle["precond"](x_in):
                o_u32 = spec_oracle["spec"](x_in) & 0xFFFFFFFF
                if got_u32 != o_u32 or exp_m != o_u32:
                    wfail("ERR_CEGIS_SPEC_MISMATCH", f"CEGIS spec oracle mismatch at vector {tv_idx} (x=0x{x_in:08x}): program=0x{got_u32:08x}, claimed={exp_m!r}, oracle=0x{o_u32:08x}", vector_index=tv_idx)
        elif use_fp16:
            if "expected_lo_bv16" not in tv or "expected_hi_bv16" not in tv or bias_bv16 is None:
                wfail("ERR_CEGIS_WITNESS", f"cegis_witness.test_vectors[{tv_idx}] missing expected FP16 output or bias_bv16", vector_index=tv_idx)
                continue
            gp = (_fp16_add_bv16(got_u32 & 0xFFFF, bias_bv16), _fp16_add_bv16((got_u32 >> 16) & 0xFFFF, bias_bv16))
            ep = (tv["expected_lo_bv16"], tv["expected_hi_bv16"])
            if gp != ep:
                wfail("ERR_CEGIS_EVAL_MISMATCH", f"CEGIS FP16 bias eval mismatch at vector {tv_idx}: got ({gp[0]:#x}, {gp[1]:#x}), expected ({ep[0]:#x}, {ep[1]:#x})", vector_index=tv_idx)
            if spec_oracle is not None and spec_oracle["precond"](x_in):
                op_pair = spec_oracle["spec"](x_in)
                if gp != op_pair or ep != op_pair:
                    wfail("ERR_CEGIS_SPEC_MISMATCH", f"CEGIS FP16 spec oracle mismatch at vector {tv_idx} (x=0x{x_in:08x}): program=({gp[0]:#x},{gp[1]:#x}), oracle=({op_pair[0]:#x},{op_pair[1]:#x})", vector_index=tv_idx)
        else:
            wfail("ERR_CEGIS_WITNESS", f"cegis_witness.test_vectors[{tv_idx}] missing expected output", vector_index=tv_idx)

    if spec_oracle is not None:
        _verify_cegis_symbolic_equiv(target_name, spec_oracle, insns, bias_bv16, failures)
    if bindings is not None and bindings.candidate_spv_bytes is not None:
        _verify_cegis_against_spv(insns, bindings.candidate_spv_bytes, failures)


def _verify_status_and_witnesses(
    status: Any, witness_kind: Any, witnesses: Any, partition_counts: dict[str, int],
    spec_id: Any, bindings: ArtifactBindings | None, failures: list[RejectionDetail],
) -> bool:
    """Validate status & witness taxonomy. Returns True iff taxonomy itself is consistent."""
    well_formed = True
    if status not in ALLOWED_STATUSES:
        _fail(failures, "ERR_INVALID_STATUS", f"Invalid certificate status {status!r}; allowed: {sorted(ALLOWED_STATUSES)}", section="status")
        return False
    req_w = frozenset({"unresolved_items", "host_guards", "failure_reasons", "gf2_witness_ref"})
    if not _check_dict_keys(witnesses, req_w, ALLOWED_WITNESSES_KEYS, "witnesses", failures):
        if not isinstance(witnesses, dict):
            return False
        well_formed = False

    def wfail(code: str, msg: str, **kw: Any) -> None:
        _fail(failures, code, msg, section="witnesses", **kw)

    unres, guards, fail_r = witnesses.get("unresolved_items"), witnesses.get("host_guards"), witnesses.get("failure_reasons")
    for name, lst in (("unresolved_items", unres), ("host_guards", guards), ("failure_reasons", fail_r)):
        if not isinstance(lst, list):
            wfail("ERR_SCHEMA_TYPE", f"witnesses.{name} must be a list", field=name)
            return False
    if not _nonempty_str(witnesses.get("gf2_witness_ref")):
        wfail("ERR_MISSING_WITNESS", "witnesses.gf2_witness_ref must be a non-empty string", field="gf2_witness_ref")
        well_formed = False
    cegis_w = witnesses.get("cegis_witness")
    if witness_kind in ("cegis", "combined") and cegis_w is None:
        wfail("ERR_MISSING_WITNESS", f"witness_kind={witness_kind!r} requires witnesses.cegis_witness", field="cegis_witness")
        well_formed = False
    elif cegis_w is not None:
        _verify_cegis_witness(cegis_w, spec_id, bindings, failures)

    n_unres, n_fail, n_guard = partition_counts["unresolved"], partition_counts["failed"], partition_counts["host_guarded"]
    if status == "proved":
        for cond, code, msg, kw in (
            (bool(unres) or n_unres > 0, "ERR_FORGED_PROVED_UNRESOLVED", f"Forged 'proved' status with {len(unres)} unresolved_items and {n_unres} unresolved partitions", {"unresolved_items": len(unres), "unresolved_partitions": n_unres}),
            (n_fail > 0 or bool(fail_r), "ERR_FORGED_PROVED_FAILED", f"Forged 'proved' status with {n_fail} failed partitions / {len(fail_r)} failures", {"failed_partitions": n_fail}),
            (n_guard > 0, "ERR_FORGED_PROVED_HOST_GUARDED", f"Forged 'proved' status with {n_guard} host_guarded partitions", {"host_guarded_partitions": n_guard}),
        ):
            if cond:
                wfail(code, msg, **kw)
                well_formed = False
    elif status == "host_guarded":
        if unres or n_unres > 0 or n_fail > 0 or fail_r:
            wfail("ERR_FORGED_GUARDED_UNRESOLVED", "host_guarded status cannot carry unresolved or failed items/partitions")
            well_formed = False
        if not guards or any(not _nonempty_str(g) for g in guards):
            wfail("ERR_MISSING_HOST_GUARD", "host_guarded status requires at least one non-empty witness in witnesses.host_guards", field="host_guards")
            well_formed = False
    elif status in ("unresolved", "failed"):
        if ((len(unres) + n_unres) if status == "unresolved" else (len(fail_r) + n_fail)) == 0:
            wfail("ERR_STATUS_WITNESS_MISMATCH", f"{status} status must name >= 1 matching item or partition")
            well_formed = False
        _fail(failures, f"ERR_STATUS_{status.upper()}", f"Certificate status is {status!r} (fail-closed rejection)", section="status")
    return well_formed


def verify_certificate(cert: Any, bindings: ArtifactBindings | None = None, expected_profile: str | None = None) -> CheckVerdict:
    """Independently verify a serialized Sandrune proof certificate without Z3 or search."""
    failures: list[RejectionDetail] = []
    if not isinstance(cert, dict):
        _fail(failures, "ERR_SCHEMA_TYPE", f"Certificate root must be a JSON object, got {type(cert).__name__}", section="root")
        return CheckVerdict(False, False, "", "", "", tuple(f.code for f in failures), tuple(failures))

    _scan_forbidden_keys(cert, "", failures)
    _check_dict_keys(cert, ALLOWED_TOP_LEVEL_KEYS - {"metadata"}, ALLOWED_TOP_LEVEL_KEYS, "root", failures)
    if "metadata" in cert and not isinstance(cert["metadata"], dict):
        _fail(failures, "ERR_SCHEMA_TYPE", "metadata must be a dict when present", section="metadata")
    if cert.get("schema_version") != SCHEMA_VERSION:
        _fail(failures, "ERR_SCHEMA_VERSION", f"Unsupported schema_version {cert.get('schema_version')!r}; expected {SCHEMA_VERSION!r}", section="schema_version")
    cert_id = cert.get("cert_id") if _nonempty_str(cert.get("cert_id")) else ""
    if not cert_id:
        _fail(failures, "ERR_SCHEMA_TYPE", "cert_id must be a non-empty string", section="cert_id")
    witness_kind = cert.get("witness_kind")
    if witness_kind not in ALLOWED_WITNESS_KINDS:
        _fail(failures, "ERR_INVALID_WITNESS_KIND", f"Invalid witness_kind {witness_kind!r}", section="witness_kind")
    target_profile = cert.get("target_profile") if isinstance(cert.get("target_profile"), str) else ""
    if not isinstance(cert.get("target_profile"), str):
        _fail(failures, "ERR_UNKNOWN_TARGET_PROFILE", "target_profile must be a string", section="target_profile")
    eff_profile = expected_profile or (bindings.target_profile if bindings else None)
    if eff_profile is not None and target_profile != eff_profile:
        _fail(failures, "ERR_TARGET_PROFILE_MISMATCH", f"target_profile {target_profile!r} != expected {eff_profile!r}", section="target_profile")

    status = cert.get("status")
    status_str = status if isinstance(status, str) else ""
    artifacts_obj = cert.get("artifacts")
    spec_id = artifacts_obj.get("spec_id") if isinstance(artifacts_obj, dict) else None
    _verify_artifacts(artifacts_obj, bindings, failures)
    _verify_gf2_layout(cert.get("gf2_layout"), require_full_rank=(status_str in ("proved", "host_guarded")), failures=failures)
    d_lo, d_hi, demanded_mask, part_counts = _verify_bit_domain(cert.get("bit_domain"), failures)
    _verify_arithmetic_contract(cert.get("arithmetic_contract"), target_profile, d_lo, d_hi, demanded_mask, failures)
    well_formed = _verify_status_and_witnesses(status, witness_kind, cert.get("witnesses"), part_counts, spec_id, bindings, failures)

    return CheckVerdict(
        ok=(len(failures) == 0) and (status_str in ("proved", "host_guarded")),
        well_formed=well_formed and not any(f.code in _SCHEMA_ERROR_CODES for f in failures),
        cert_id=cert_id, status=status_str, target_profile=target_profile,
        rejection_codes=tuple(dict.fromkeys(f.code for f in failures)), failures=tuple(failures),
        summary={"partitions": part_counts, "failure_count": len(failures)},
    )


def verify_certificate_file(cert_path: Path, bindings: ArtifactBindings | None = None, expected_profile: str | None = None) -> CheckVerdict:
    return verify_certificate(json.loads(cert_path.read_text(encoding="utf-8")), bindings=bindings, expected_profile=expected_profile)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent zero-search Sandrune proof certificate checker")
    ap.add_argument("cert_json", type=Path, help="Path to serialized sandrune.proof_cert.v1 JSON file")
    ap.add_argument("--candidate-spv", type=Path, default=None, help="Optional candidate .spv binary to verify against")
    ap.add_argument("--baseline-spv", type=Path, default=None, help="Optional baseline .spv binary to verify against")
    ap.add_argument("--spec-file", type=Path, default=None, help="Optional canonical spec file to hash-verify")
    ap.add_argument("--profile", default=None, help="Expected target profile name")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON verdict")
    args = ap.parse_args(argv)
    bindings = ArtifactBindings(
        target_profile=args.profile,
        candidate_spv_bytes=args.candidate_spv.read_bytes() if args.candidate_spv else None,
        baseline_spv_bytes=args.baseline_spv.read_bytes() if args.baseline_spv else None,
        canonical_spec_bytes=args.spec_file.read_bytes() if args.spec_file else None,
    )
    try:
        verdict = verify_certificate_file(args.cert_json, bindings=bindings, expected_profile=args.profile)
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)})) if args.json else sys.stderr.write(f"Error: {exc}\n")
        return 1
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2))
    else:
        print(f"[{'ACCEPT' if verdict.ok else 'REJECT'}] {verdict.cert_id} status={verdict.status} profile={verdict.target_profile}")
        for f in verdict.failures:
            print(f"  - {f.code}: {f.message} {f.witness_index}")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
