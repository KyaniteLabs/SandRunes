"""
Independent, Zero-Search Proof-Record / Certificate Checker for Sandrune.

Follows challenge/solution separation (comparator / nanoda / lean_kernel_verify
methodology): this module is strictly independent of Z3, CEGIS synthesis,
lifter search, and GF(2) inverse-search code. It trusts ONLY the serialized
mathematical certificate (`sandrune.proof_cert.v1`) and underlying artifact
bytes/hashes, bit-domain partition witnesses, GF(2) matrix/rank witnesses,
GPU arithmetic contract, and concrete witness evaluations.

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
    "axioms",
    "axiom",
    "admit",
    "sorry",
    "trust_me",
    "skip_checks",
    "skip_verification",
    "bypass",
    "override_verdict",
    "override_status",
    "unchecked",
    "unchecked_assumptions",
    "assume_valid",
    "oracle",
})

ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "cert_id",
    "target_profile",
    "witness_kind",
    "status",
    "artifacts",
    "gf2_layout",
    "bit_domain",
    "arithmetic_contract",
    "witnesses",
    "metadata",
})

ALLOWED_ARTIFACT_KEYS = frozenset({
    "spec_id",
    "candidate_spv_sha256",
    "baseline_spv_sha256",
    "canonical_spec_sha256",
    "candidate_spv_size_bytes",
    "baseline_spv_size_bytes",
    "source_commit",
})

ALLOWED_GF2_KEYS = frozenset({
    "kind",
    "n_bits",
    "rows",
    "inv_rows",
    "claimed_rank",
    "rank_witness",
    "xor_gate_cost",
    "params",
})

ALLOWED_RANK_WITNESS_KEYS = frozenset({
    "pivot_cols",
    "row_transform_u",
    "row_transform_u_inv",
    "rref_rows",
})

ALLOWED_BIT_DOMAIN_KEYS = frozenset({
    "domain_lo",
    "domain_hi",
    "declared_demanded_mask",
    "partitions",
})

ALLOWED_PARTITION_KEYS = frozenset({
    "id",
    "lo",
    "hi",
    "bitmask",
    "demanded",
    "role",
    "status",
    "witness_ref",
})

ALLOWED_ARITH_KEYS = frozenset({
    "fp16_overflow",
    "subnormals",
    "signed_zero",
    "fma_contraction",
    "rounding_mode",
    "input_bounds",
})

ALLOWED_INPUT_BOUNDS_KEYS = frozenset({
    "exponent_min",
    "exponent_max",
    "max_abs_fp16",
    "min_positive_subnormal_exp",
    "input_mask",
    "disallow_nan_inf",
})

ALLOWED_WITNESSES_KEYS = frozenset({
    "unresolved_items",
    "host_guards",
    "failure_reasons",
    "gf2_witness_ref",
    "cegis_witness",
})

# Mirror CEGIS opcode IDs purely as data constants (no z3/search import).
_CEGIS_OP_AND_IMM = 0
_CEGIS_OP_OR_IMM = 1
_CEGIS_OP_XOR_IMM = 2
_CEGIS_OP_SHL_IMM = 3
_CEGIS_OP_LSHR_IMM = 4
_CEGIS_OP_ADD_IMM = 5
_CEGIS_OP_MUL_IMM = 6
_CEGIS_OP_OR_REG = 7
_CEGIS_OP_AND_REG = 8
_CEGIS_OP_XOR_REG = 9
_CEGIS_REG_OPS = frozenset({_CEGIS_OP_OR_REG, _CEGIS_OP_AND_REG, _CEGIS_OP_XOR_REG})
_CEGIS_ALL_OPS = frozenset(range(10))

# SPIR-V opcodes mirrored strictly as integer constants for zero-search SPV checking.
_SPV_OP_TYPE_INT = 21
_SPV_OP_CONSTANT = 43
_SPV_OP_FUNCTION = 54
_SPV_OP_FUNCTION_END = 56
_CEGIS_TO_SPV_OP: dict[int, int] = {
    _CEGIS_OP_AND_IMM: 199,
    _CEGIS_OP_OR_IMM: 197,
    _CEGIS_OP_XOR_IMM: 198,
    _CEGIS_OP_SHL_IMM: 196,
    _CEGIS_OP_LSHR_IMM: 194,
    _CEGIS_OP_ADD_IMM: 128,
    _CEGIS_OP_MUL_IMM: 132,
    _CEGIS_OP_OR_REG: 197,
    _CEGIS_OP_AND_REG: 199,
    _CEGIS_OP_XOR_REG: 198,
}
_SPV_CEGIS_ALU_OPS = frozenset(_CEGIS_TO_SPV_OP.values())

# Pure-stdlib exact symbolic Boolean-function equivalence evaluator for CEGIS targets.
_MAX_SYM_SUPPORT = 12
_BF_ZERO: tuple[tuple[int, ...], int] = ((), 0)
_BF_ONE: tuple[tuple[int, ...], int] = ((), 1)


class _SymSupportExceeded(Exception):
    """Raised when a symbolic output bit exceeds the tractable variable support bound."""


def _bf_reduce(vars_t: tuple[int, ...], tt: int) -> tuple[tuple[int, ...], int]:
    for pos in range(len(vars_t) - 1, -1, -1):
        stride = 1 << pos
        period = stride << 1
        n_chunks = 1 << (len(vars_t) - 1 - pos)
        chunk_mask = (1 << stride) - 1
        redundant = True
        new_tt = 0
        for c in range(n_chunks):
            base = c * period
            lo = (tt >> base) & chunk_mask
            hi = (tt >> (base + stride)) & chunk_mask
            if lo != hi:
                redundant = False
                break
            new_tt |= lo << (c * stride)
        if redundant:
            vars_t = vars_t[:pos] + vars_t[pos + 1:]
            tt = new_tt
    return (vars_t, tt)


def _bf_lift(bf: tuple[tuple[int, ...], int], target_vars: tuple[int, ...]) -> int:
    src_vars, tt = bf
    if src_vars == target_vars:
        return tt
    src_idx = 0
    src_len = len(src_vars)
    n_active = src_len
    for pos, v in enumerate(target_vars):
        if src_idx < src_len and src_vars[src_idx] == v:
            src_idx += 1
            continue
        stride = 1 << pos
        chunk_mask = (1 << stride) - 1
        n_chunks = 1 << (n_active - pos)
        expanded = 0
        for c in range(n_chunks):
            ch = (tt >> (c * stride)) & chunk_mask
            expanded |= (ch | (ch << stride)) << (c * (stride << 1))
        tt = expanded
        n_active += 1
    return tt


def _bf_not(bf: tuple[tuple[int, ...], int]) -> tuple[tuple[int, ...], int]:
    vars_t, tt = bf
    mask = (1 << (1 << len(vars_t))) - 1
    return (vars_t, tt ^ mask)


def _bf_binop(
    a: tuple[tuple[int, ...], int],
    b: tuple[tuple[int, ...], int],
    op_kind: str,
) -> tuple[tuple[int, ...], int]:
    if a == _BF_ZERO:
        if op_kind == "and":
            return _BF_ZERO
        return b
    if b == _BF_ZERO:
        if op_kind == "and":
            return _BF_ZERO
        return a
    if a == _BF_ONE:
        if op_kind == "and":
            return b
        if op_kind == "or":
            return _BF_ONE
        return _bf_not(b)
    if b == _BF_ONE:
        if op_kind == "and":
            return a
        if op_kind == "or":
            return _BF_ONE
        return _bf_not(a)
    if a[0] == b[0]:
        merged = a[0]
        ta, tb = a[1], b[1]
    else:
        merged = tuple(sorted(set(a[0]) | set(b[0])))
        if len(merged) > _MAX_SYM_SUPPORT:
            raise _SymSupportExceeded(
                f"Symbolic bit support {len(merged)} > {_MAX_SYM_SUPPORT}"
            )
        ta = _bf_lift(a, merged)
        tb = _bf_lift(b, merged)
    if op_kind == "and":
        res = ta & tb
    elif op_kind == "or":
        res = ta | tb
    else:
        res = ta ^ tb
    return _bf_reduce(merged, res)


def _bf_eval(bf: tuple[tuple[int, ...], int], x: int) -> int:
    vars_t, tt = bf
    idx = 0
    for pos, v in enumerate(vars_t):
        if (x >> v) & 1:
            idx |= 1 << pos
    return (tt >> idx) & 1


def _bf_extract_cex(
    a: tuple[tuple[int, ...], int],
    b: tuple[tuple[int, ...], int],
) -> int | None:
    if a == b:
        return 0
    if len(set(a[0]) | set(b[0])) <= _MAX_SYM_SUPPORT:
        diff_vars, diff_tt = _bf_binop(a, b, "xor")
        if diff_tt == 0:
            return 0
        low_bit = diff_tt & -diff_tt
        idx = low_bit.bit_length() - 1
        x = 0
        for pos, v in enumerate(diff_vars):
            if (idx >> pos) & 1:
                x |= 1 << v
        return x

    # Supports exceed _MAX_SYM_SUPPORT only together; a variable in only one
    # canonical function must affect its output while leaving the other constant.
    diff_a = sorted(set(a[0]) - set(b[0]))
    if diff_a:
        primary, target_v = a, diff_a[0]
    else:
        diff_b = sorted(set(b[0]) - set(a[0]))
        if not diff_b:
            return None
        primary, target_v = b, diff_b[0]

    p_vars, p_tt = primary
    pos = p_vars.index(target_v)
    stride = 1 << pos
    period = stride << 1
    n_chunks = 1 << (len(p_vars) - 1 - pos)
    chunk_mask = (1 << stride) - 1
    for c in range(n_chunks):
        base = c * period
        lo_val = (p_tt >> base) & chunk_mask
        hi_val = (p_tt >> (base + stride)) & chunk_mask
        xor_val = lo_val ^ hi_val
        if xor_val:
            low_off = (xor_val & -xor_val).bit_length() - 1
            idx0 = base + low_off
            x0 = 0
            for p_i, pv in enumerate(p_vars):
                if (idx0 >> p_i) & 1:
                    x0 |= 1 << pv
            if _bf_eval(a, x0) != _bf_eval(b, x0):
                return x0
            return x0 | (1 << target_v)
    return None


def _sym_add_vec(
    a_vec: list[tuple[tuple[int, ...], int]],
    b_vec: list[tuple[tuple[int, ...], int]],
) -> list[tuple[tuple[int, ...], int]]:
    out: list[tuple[tuple[int, ...], int]] = []
    carry = _BF_ZERO
    for j in range(32):
        axb = _bf_binop(a_vec[j], b_vec[j], "xor")
        out.append(_bf_binop(axb, carry, "xor"))
        if j < 31:
            ab = _bf_binop(a_vec[j], b_vec[j], "and")
            c_ab = _bf_binop(carry, axb, "and")
            carry = _bf_binop(ab, c_ab, "or")
    return out


def _sym_mul_imm_vec(
    a_vec: list[tuple[tuple[int, ...], int]],
    imm: int,
) -> list[tuple[tuple[int, ...], int]]:
    imm_u32 = imm & 0xFFFFFFFF
    if imm_u32 == 0:
        return [_BF_ZERO] * 32
    acc: list[tuple[tuple[int, ...], int]] | None = None
    for shift in range(32):
        if (imm_u32 >> shift) & 1:
            term = ([_BF_ZERO] * shift + a_vec)[:32]
            if acc is None:
                acc = term
            else:
                acc = _sym_add_vec(acc, term)
    return acc if acc is not None else [_BF_ZERO] * 32


def _eval_cegis_symbolic(
    insns: list[dict[str, Any]],
    zero_mask: int,
) -> list[tuple[tuple[int, ...], int]]:
    x_vec = [
        _BF_ZERO if ((zero_mask >> i) & 1) else ((i,), 0b10)
        for i in range(32)
    ]
    regs: list[list[tuple[tuple[int, ...], int]]] = [x_vec]
    for ins in insns:
        op = ins["op"]
        a_vec = regs[ins["src1"]]
        arg2 = ins["src2_or_imm"]
        if op == _CEGIS_OP_AND_IMM:
            out_vec = [
                a_vec[j] if ((arg2 >> j) & 1) else _BF_ZERO
                for j in range(32)
            ]
        elif op == _CEGIS_OP_OR_IMM:
            out_vec = [
                _BF_ONE if ((arg2 >> j) & 1) else a_vec[j]
                for j in range(32)
            ]
        elif op == _CEGIS_OP_XOR_IMM:
            out_vec = [
                _bf_not(a_vec[j]) if ((arg2 >> j) & 1) else a_vec[j]
                for j in range(32)
            ]
        elif op == _CEGIS_OP_SHL_IMM:
            s = arg2 & 31
            out_vec = ([_BF_ZERO] * s + a_vec)[:32]
        elif op == _CEGIS_OP_LSHR_IMM:
            s = arg2 & 31
            out_vec = (a_vec[s:] + [_BF_ZERO] * s)[:32]
        elif op == _CEGIS_OP_ADD_IMM:
            imm_vec = [_BF_ONE if ((arg2 >> j) & 1) else _BF_ZERO for j in range(32)]
            out_vec = _sym_add_vec(a_vec, imm_vec)
        elif op == _CEGIS_OP_MUL_IMM:
            out_vec = _sym_mul_imm_vec(a_vec, arg2)
        else:
            b_vec = regs[arg2]
            op_kind = "or" if op == _CEGIS_OP_OR_REG else ("and" if op == _CEGIS_OP_AND_REG else "xor")
            out_vec = [_bf_binop(a_vec[j], b_vec[j], op_kind) for j in range(32)]
        regs.append(out_vec)
    return regs[-1]


def _const_byte_sym(val: int) -> list[tuple[tuple[int, ...], int]]:
    return [_BF_ONE if ((val >> j) & 1) else _BF_ZERO for j in range(8)]


def _build_q8_spec_sym(exp_byte: int) -> list[tuple[tuple[int, ...], int]]:
    exp_bits = _const_byte_sym(exp_byte)
    return (
        [((j,), 0b10) for j in range(7)]
        + [((7,), 0b01)]
        + exp_bits
        + [((8 + j,), 0b10) for j in range(7)]
        + [((15,), 0b01)]
        + exp_bits
    )


def _build_q4k_mm_q23_spec_sym() -> list[tuple[tuple[int, ...], int]]:
    exp_bits = _const_byte_sym(0x64)
    return (
        [((16 + j,), 0b10) for j in range(6)]
        + [_BF_ZERO, _BF_ZERO]
        + exp_bits
        + [((24 + j,), 0b10) for j in range(6)]
        + [_BF_ZERO, _BF_ZERO]
        + exp_bits
    )


def _build_q5_qh_scatter_spec_sym() -> list[tuple[tuple[int, ...], int]]:
    vec = [_BF_ZERO] * 32
    vec[4] = ((0,), 0b10)
    vec[12] = ((1,), 0b10)
    vec[20] = ((2,), 0b10)
    vec[28] = ((3,), 0b10)
    return vec


def _build_q1_sign_pair_spec_sym() -> list[tuple[tuple[int, ...], int]]:
    vec = [_BF_ZERO] * 32
    for base, bit_idx in ((0, 0), (16, 1)):
        for k in range(10, 14):
            vec[base + k] = _BF_ONE
        vec[base + 15] = ((bit_idx,), 0b01)
    return vec


def _verify_cegis_symbolic_equiv(
    target_name: str,
    spec_oracle: dict[str, Any],
    insns: list[dict[str, Any]],
    bias_bv16: int | None,
    failures: list[RejectionDetail],
) -> None:
    """Prove exact bit-vector equivalence across the full legal domain or fail closed."""
    zero_mask = int(spec_oracle["zero_mask"])
    try:
        out_vec = _eval_cegis_symbolic(insns, zero_mask)
    except _SymSupportExceeded as exc:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_EQUIV_UNPROVEN",
            message=f"Symbolic equivalence unproven for {target_name!r}: {exc}",
            witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
        ))
        return

    if spec_oracle["kind"] == "u32":
        spec_vec = spec_oracle["sym_spec"]()
        for j in range(32):
            if out_vec[j] != spec_vec[j]:
                try:
                    cex_x = _bf_extract_cex(out_vec[j], spec_vec[j])
                except _SymSupportExceeded:
                    cex_x = None
                if cex_x is not None:
                    got_u32 = _eval_cegis_concrete(insns, cex_x)
                    oracle_u32 = spec_oracle["spec"](cex_x) & 0xFFFFFFFF
                    msg = (
                        f"Symbolic bit {j} mismatch for {target_name!r} at "
                        f"x=0x{cex_x:08x}: program=0x{got_u32:08x}, oracle=0x{oracle_u32:08x}"
                    )
                else:
                    msg = (
                        f"Symbolic bit {j} mismatch for {target_name!r}: "
                        "canonical Boolean functions differ"
                    )
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_SPEC_MISMATCH",
                    message=msg,
                    witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
                ))
                return
        return

    # fp16_pair (`q4_k_hi_nibble_fp16`): prove non-nibble input independence + exhaustive 4-bit nibbles
    if bias_bv16 is None:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_SPEC_MISMATCH",
            message=f"Spec {target_name!r} requires bias_bv16",
            witness_index={"section": "witnesses", "field": "cegis_witness.bias_bv16"},
        ))
        return

    lo_allowed = frozenset({4, 5, 6, 7})
    hi_allowed = frozenset({20, 21, 22, 23})
    for lane_name, bit_range, allowed_vars in (
        ("lo16", range(0, 16), lo_allowed),
        ("hi16", range(16, 32), hi_allowed),
    ):
        for j in bit_range:
            leaked = sorted(set(out_vec[j][0]) - allowed_vars)
            if leaked:
                cex_x = 1 << leaked[0]
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_SPEC_MISMATCH",
                    message=(
                        f"Symbolic support leak in {target_name!r} {lane_name} bit {j}: "
                        f"non-nibble input bit {leaked[0]} affects output (cex x=0x{cex_x:08x})"
                    ),
                    witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
                ))
                return

    for nib in range(16):
        probe_x = (nib << 4) | (nib << 20)
        got_u32 = _eval_cegis_concrete(insns, probe_x)
        got_lo = _fp16_add_bv16(got_u32 & 0xFFFF, bias_bv16)
        got_hi = _fp16_add_bv16((got_u32 >> 16) & 0xFFFF, bias_bv16)
        oracle_lo, oracle_hi = spec_oracle["spec"](probe_x)
        if (got_lo, got_hi) != (oracle_lo, oracle_hi):
            failures.append(RejectionDetail(
                code="ERR_CEGIS_SPEC_MISMATCH",
                message=(
                    f"Exhaustive nibble check failed {target_name!r} at "
                    f"x=0x{probe_x:08x}: got ({got_lo:#x},{got_hi:#x}), "
                    f"oracle ({oracle_lo:#x},{oracle_hi:#x})"
                ),
                witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
            ))
            return


_CEGIS_SPEC_ORACLES: dict[str, dict[str, Any]] = {
    "q8_0_matvec_unpack": {
        "kind": "u32",
        "zero_mask": 0xFFFF0000,
        "precond": lambda x: (x & 0xFFFF0000) == 0,
        "spec": lambda x: (
            (((0x48 << 8) | (((x >> 8) & 0xFF) ^ 0x80)) << 16)
            | ((0x48 << 8) | ((x & 0xFF) ^ 0x80))
        ),
        "sym_spec": lambda: _build_q8_spec_sym(0x48),
    },
    "q8_0_mm_unpack": {
        "kind": "u32",
        "zero_mask": 0xFFFF0000,
        "precond": lambda x: (x & 0xFFFF0000) == 0,
        "spec": lambda x: (
            (((0x64 << 8) | (((x >> 8) & 0xFF) ^ 0x80)) << 16)
            | ((0x64 << 8) | ((x & 0xFF) ^ 0x80))
        ),
        "sym_spec": lambda: _build_q8_spec_sym(0x64),
    },
    "q4_k_hi_nibble_fp16": {
        "kind": "fp16_pair",
        "zero_mask": 0,
        "precond": lambda _x: True,
        "spec": lambda x: (
            struct.unpack("<H", struct.pack("<e", float((x >> 4) & 0xF)))[0],
            struct.unpack("<H", struct.pack("<e", float((x >> 20) & 0xF)))[0],
        ),
    },
    "q4_k_mm_q23_pair": {
        "kind": "u32",
        "zero_mask": 0xC0C0C0C0,
        "precond": lambda x: (x & 0xC0C0C0C0) == 0,
        "spec": lambda x: (
            (((0x64 << 8) | ((x >> 24) & 0xFF)) << 16)
            | ((0x64 << 8) | ((x >> 16) & 0xFF))
        ),
        "sym_spec": _build_q4k_mm_q23_spec_sym,
    },
    "q5_0_qh_scatter": {
        "kind": "u32",
        "zero_mask": 0,
        "precond": lambda _x: True,
        "spec": lambda x: ((x & 1) << 4) | ((x & 2) << 11) | ((x & 4) << 18) | ((x & 8) << 25),
        "sym_spec": _build_q5_qh_scatter_spec_sym,
    },
    "q1_0_sign_pair_branchless": {
        "kind": "u32",
        "zero_mask": 0,
        "precond": lambda _x: True,
        "spec": lambda x: ((0x3C00 if (x & 2) else 0xBC00) << 16) | (0x3C00 if (x & 1) else 0xBC00),
        "sym_spec": _build_q1_sign_pair_spec_sym,
    },
}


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


TARGET_PROFILE_CONTRACTS: dict[str, ArithmeticProfileSpec] = {
    "apple_agx_0x6f_coopmat": ArithmeticProfileSpec(
        name="apple_agx_0x6f_coopmat",
        fp16_overflow="inf_nan",
        subnormals="preserved",
        signed_zero="preserved",
        fma_contraction="allowed",
        rounding_mode="rte",
        min_exponent=-24,
        max_exponent=15,
        max_abs_fp16_limit=65504.0,
        require_disallow_nan_inf=True,
    ),
    "vulkan_fp16_strict_ieee": ArithmeticProfileSpec(
        name="vulkan_fp16_strict_ieee",
        fp16_overflow="inf_nan",
        subnormals="preserved",
        signed_zero="preserved",
        fma_contraction="strict",
        rounding_mode="rte",
        min_exponent=-24,
        max_exponent=15,
        max_abs_fp16_limit=65504.0,
        require_disallow_nan_inf=True,
    ),
    "nvidia_turing_vulkan": ArithmeticProfileSpec(
        name="nvidia_turing_vulkan",
        fp16_overflow="inf_nan",
        subnormals="preserved",
        signed_zero="preserved",
        fma_contraction="allowed",
        rounding_mode="rte",
        min_exponent=-24,
        max_exponent=15,
        max_abs_fp16_limit=65504.0,
        require_disallow_nan_inf=True,
    ),
    "intel_uhd_gen9_anv": ArithmeticProfileSpec(
        name="intel_uhd_gen9_anv",
        fp16_overflow="inf_nan",
        subnormals="preserved",
        signed_zero="preserved",
        fma_contraction="allowed",
        rounding_mode="rte",
        min_exponent=-24,
        max_exponent=15,
        max_abs_fp16_limit=65504.0,
        require_disallow_nan_inf=True,
    ),
    "vulkan_bv32_exact": ArithmeticProfileSpec(
        name="vulkan_bv32_exact",
        fp16_overflow="inf_nan",
        subnormals="preserved",
        signed_zero="preserved",
        fma_contraction="strict",
        rounding_mode="rte",
        min_exponent=0,
        max_exponent=31,
        max_abs_fp16_limit=65504.0,
        require_disallow_nan_inf=True,
    ),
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
        return {
            "code": self.code,
            "message": self.message,
            "witness_index": self.witness_index,
        }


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
            "ok": self.ok,
            "well_formed": self.well_formed,
            "cert_id": self.cert_id,
            "status": self.status,
            "target_profile": self.target_profile,
            "rejection_codes": list(self.rejection_codes),
            "failures": [f.to_dict() for f in self.failures],
            "summary": self.summary,
        }


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _parse_bitmask(val: Any) -> int | None:
    if _is_strict_int(val):
        return int(val) if val >= 0 else None
    if isinstance(val, str) and _HEX_MASK_RE.match(val):
        return int(val, 16)
    return None


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))


def _scan_forbidden_keys(obj: Any, path: str, out: list[RejectionDetail]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.lower() in FORBIDDEN_FORGERY_KEYS:
                out.append(RejectionDetail(
                    code="ERR_AXIOM_FORGERY",
                    message=f"Forbidden axiom/bypass key {k!r} at {cur}",
                    witness_index={"path": cur, "key": k},
                ))
            _scan_forbidden_keys(v, cur, out)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_forbidden_keys(item, f"{path}[{idx}]", out)


def _check_dict_keys(
    obj: Any,
    required: frozenset[str],
    allowed: frozenset[str],
    section: str,
    failures: list[RejectionDetail],
) -> bool:
    if not isinstance(obj, dict):
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_TYPE",
            message=f"Section {section} must be a dict",
            witness_index={"section": section},
        ))
        return False
    missing = sorted(required - set(obj.keys()))
    if missing:
        failures.append(RejectionDetail(
            code="ERR_MISSING_FIELD",
            message=f"Section {section} missing required fields: {missing}",
            witness_index={"section": section, "missing_fields": missing},
        ))
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        failures.append(RejectionDetail(
            code="ERR_UNKNOWN_FIELD",
            message=f"Section {section} has unexpected fields: {extra}",
            witness_index={"section": section, "extra_fields": extra},
        ))
    return not missing and not extra


def _verify_spirv_binary(
    raw: bytes,
    expected_sha256: str,
    expected_size: int,
    role: str,
    failures: list[RejectionDetail],
) -> None:
    if not isinstance(raw, (bytes, bytearray)):
        failures.append(RejectionDetail(
            code="ERR_ARTIFACT_FORMAT",
            message=f"{role} SPIR-V payload must be bytes",
            witness_index={"section": "artifacts", "artifact": role},
        ))
        return
    if len(raw) < 20 or (len(raw) % 4) != 0:
        failures.append(RejectionDetail(
            code="ERR_SPV_INVALID_HEADER",
            message=f"{role} SPIR-V size {len(raw)} invalid (must be >= 20 and multiple of 4)",
            witness_index={"section": "artifacts", "artifact": role, "actual_size": len(raw)},
        ))
    else:
        magic, _ver, _gen, bound, schema = struct.unpack("<5I", raw[:20])
        if magic != SPIRV_MAGIC or bound <= 0 or schema != 0:
            failures.append(RejectionDetail(
                code="ERR_SPV_INVALID_HEADER",
                message=f"{role} SPIR-V header invalid (magic=0x{magic:08x}, bound={bound}, schema={schema})",
                witness_index={"section": "artifacts", "artifact": role, "magic": hex(magic)},
            ))
    if len(raw) != expected_size:
        failures.append(RejectionDetail(
            code="ERR_SPV_SIZE_MISMATCH",
            message=f"{role} SPIR-V byte size {len(raw)} != declared {expected_size}",
            witness_index={"section": "artifacts", "artifact": role, "actual": len(raw), "declared": expected_size},
        ))
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        code = "ERR_CANDIDATE_SPV_SHA256" if role == "candidate" else "ERR_BASELINE_SPV_SHA256"
        failures.append(RejectionDetail(
            code=code,
            message=f"{role} SPIR-V SHA-256 mismatch: actual {actual_sha} != cert {expected_sha256}",
            witness_index={"section": "artifacts", "artifact": role},
        ))


def _verify_artifacts(
    artifacts: Any,
    bindings: ArtifactBindings | None,
    failures: list[RejectionDetail],
) -> None:
    req = ALLOWED_ARTIFACT_KEYS - {"source_commit"}
    if not _check_dict_keys(artifacts, req, ALLOWED_ARTIFACT_KEYS, "artifacts", failures):
        if not isinstance(artifacts, dict):
            return

    spec_id = artifacts.get("spec_id")
    if not isinstance(spec_id, str) or not spec_id.strip():
        failures.append(RejectionDetail(
            code="ERR_ARTIFACT_FORMAT",
            message="artifacts.spec_id must be a non-empty string",
            witness_index={"section": "artifacts", "field": "spec_id"},
        ))

    for field_name in ("candidate_spv_sha256", "baseline_spv_sha256", "canonical_spec_sha256"):
        if not _is_valid_sha256(artifacts.get(field_name)):
            failures.append(RejectionDetail(
                code="ERR_ARTIFACT_FORMAT",
                message=f"artifacts.{field_name} must be 64-char lowercase hex SHA-256",
                witness_index={"section": "artifacts", "field": field_name},
            ))

    for size_field in ("candidate_spv_size_bytes", "baseline_spv_size_bytes"):
        sz = artifacts.get(size_field)
        if not _is_strict_int(sz) or sz < 20 or (sz % 4) != 0:
            failures.append(RejectionDetail(
                code="ERR_SPV_SIZE_MISMATCH",
                message=f"artifacts.{size_field} must be int >= 20 and multiple of 4, got {sz!r}",
                witness_index={"section": "artifacts", "field": size_field},
            ))

    if "source_commit" in artifacts:
        sc = artifacts["source_commit"]
        if not isinstance(sc, str):
            failures.append(RejectionDetail(
                code="ERR_ARTIFACT_FORMAT",
                message="artifacts.source_commit must be a string",
                witness_index={"section": "artifacts", "field": "source_commit"},
            ))

    if bindings is None:
        return

    if bindings.spec_id is not None and spec_id != bindings.spec_id:
        failures.append(RejectionDetail(
            code="ERR_SPEC_ID_MISMATCH",
            message=f"artifacts.spec_id {spec_id!r} != expected {bindings.spec_id!r}",
            witness_index={"section": "artifacts", "field": "spec_id"},
        ))

    cand_sha = artifacts.get("candidate_spv_sha256", "")
    base_sha = artifacts.get("baseline_spv_sha256", "")
    spec_sha = artifacts.get("canonical_spec_sha256", "")

    if bindings.candidate_spv_sha256 is not None and cand_sha != bindings.candidate_spv_sha256:
        failures.append(RejectionDetail(
            code="ERR_CANDIDATE_SPV_SHA256",
            message=f"candidate_spv_sha256 {cand_sha} != expected {bindings.candidate_spv_sha256}",
            witness_index={"section": "artifacts", "field": "candidate_spv_sha256"},
        ))
    if bindings.baseline_spv_sha256 is not None and base_sha != bindings.baseline_spv_sha256:
        failures.append(RejectionDetail(
            code="ERR_BASELINE_SPV_SHA256",
            message=f"baseline_spv_sha256 {base_sha} != expected {bindings.baseline_spv_sha256}",
            witness_index={"section": "artifacts", "field": "baseline_spv_sha256"},
        ))
    if bindings.canonical_spec_sha256 is not None and spec_sha != bindings.canonical_spec_sha256:
        failures.append(RejectionDetail(
            code="ERR_CANONICAL_SPEC_SHA256",
            message=f"canonical_spec_sha256 {spec_sha} != expected {bindings.canonical_spec_sha256}",
            witness_index={"section": "artifacts", "field": "canonical_spec_sha256"},
        ))

    if bindings.candidate_spv_bytes is not None:
        cand_sz = artifacts.get("candidate_spv_size_bytes")
        _verify_spirv_binary(
            bindings.candidate_spv_bytes,
            cand_sha,
            cand_sz if _is_strict_int(cand_sz) else -1,
            "candidate",
            failures,
        )
    if bindings.baseline_spv_bytes is not None:
        base_sz = artifacts.get("baseline_spv_size_bytes")
        _verify_spirv_binary(
            bindings.baseline_spv_bytes,
            base_sha,
            base_sz if _is_strict_int(base_sz) else -1,
            "baseline",
            failures,
        )
    if bindings.canonical_spec_bytes is not None:
        actual_spec_sha = hashlib.sha256(bindings.canonical_spec_bytes).hexdigest()
        if actual_spec_sha != spec_sha:
            failures.append(RejectionDetail(
                code="ERR_CANONICAL_SPEC_SHA256",
                message=f"canonical_spec_bytes SHA-256 {actual_spec_sha} != cert {spec_sha}",
                witness_index={"section": "artifacts", "field": "canonical_spec_sha256"},
            ))


def _gf2_matmul(a_rows: list[int], b_rows: list[int], n_bits: int) -> list[int]:
    out: list[int] = []
    for r in a_rows:
        acc = 0
        for j in range(n_bits):
            if (r >> j) & 1:
                acc ^= b_rows[j]
        out.append(acc)
    return out


def _validate_gf2_matrix_list(
    raw: Any,
    n_bits: int,
    field_name: str,
    failures: list[RejectionDetail],
) -> list[int] | None:
    if not isinstance(raw, list) or len(raw) != n_bits:
        failures.append(RejectionDetail(
            code="ERR_GF2_DIMENSIONS",
            message=f"gf2_layout.{field_name} must be a list of {n_bits} integers",
            witness_index={"section": "gf2_layout", "field": field_name},
        ))
        return None
    width_mask = (1 << n_bits) - 1
    out: list[int] = []
    for idx, val in enumerate(raw):
        if not _is_strict_int(val) or val < 0 or (val & ~width_mask) != 0:
            failures.append(RejectionDetail(
                code="ERR_GF2_ROW_OUT_OF_RANGE",
                message=f"gf2_layout.{field_name}[{idx}]={val!r} out of range for {n_bits}-bit GF(2) row",
                witness_index={"section": "gf2_layout", "field": field_name, "row_index": idx},
            ))
            return None
        out.append(val)
    return out


def _verify_gf2_params(
    kind: str,
    n_bits: int,
    rows: list[int],
    params: Any,
    failures: list[RejectionDetail],
) -> None:
    if not isinstance(params, dict):
        failures.append(RejectionDetail(
            code="ERR_GF2_PARAM_MISMATCH",
            message="gf2_layout.params must be a dict",
            witness_index={"section": "gf2_layout", "field": "params"},
        ))
        return

    if kind == "identity":
        expected = [1 << i for i in range(n_bits)]
        for i in range(n_bits):
            if rows[i] != expected[i]:
                failures.append(RejectionDetail(
                    code="ERR_GF2_PARAM_MISMATCH",
                    message=f"identity matrix row {i} expected 0x{expected[i]:x}, got 0x{rows[i]:x}",
                    witness_index={"section": "gf2_layout", "row_index": i},
                ))
                break
        return

    if kind == "cute_swizzle":
        req_k = ("b_bits", "m_base", "s_shift", "row_bits", "col_bits", "max_rows", "max_cols", "min_contiguous_elems")
        if any(k not in params or not _is_strict_int(params[k]) for k in req_k):
            failures.append(RejectionDetail(
                code="ERR_GF2_PARAM_MISMATCH",
                message="cute_swizzle params missing or non-int required fields",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        b_bits = params["b_bits"]
        m_base = params["m_base"]
        s_shift = params["s_shift"]
        row_bits = params["row_bits"]
        col_bits = params["col_bits"]
        max_rows = params["max_rows"]
        max_cols = params["max_cols"]
        min_contig = params["min_contiguous_elems"]

        if row_bits < 0 or col_bits <= 0 or (row_bits + col_bits) != n_bits:
            failures.append(RejectionDetail(
                code="ERR_GF2_DIMENSIONS",
                message=f"cute_swizzle row_bits({row_bits})+col_bits({col_bits}) != n_bits({n_bits})",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        if b_bits < 0 or m_base < 0 or s_shift < 0 or min_contig < 1:
            failures.append(RejectionDetail(
                code="ERR_GF2_PARAM_MISMATCH",
                message="cute_swizzle negative parameter or invalid min_contiguous_elems",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        if max_rows < 1 or max_rows > (1 << row_bits) or max_cols < 1 or max_cols > (1 << col_bits):
            failures.append(RejectionDetail(
                code="ERR_GF2_DIMENSIONS",
                message="cute_swizzle max_rows/max_cols exceed row_bits/col_bits domain",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        if b_bits > 0:
            if m_base + b_bits > col_bits or s_shift + b_bits > row_bits:
                failures.append(RejectionDetail(
                    code="ERR_GF2_PARAM_MISMATCH",
                    message="cute_swizzle bit slice exceeds row_bits or col_bits",
                    witness_index={"section": "gf2_layout", "field": "params"},
                ))
                return
            if (1 << m_base) < min_contig:
                failures.append(RejectionDetail(
                    code="ERR_GF2_FRAG_CONTIGUITY",
                    message=f"Coopmat fragment contiguity violated: 2^{m_base}={1 << m_base} < {min_contig}",
                    witness_index={"section": "gf2_layout", "m_base": m_base, "min_contiguous_elems": min_contig},
                ))
                return
            align_unit = 1 << (m_base + b_bits)
            if (max_cols % align_unit) != 0:
                failures.append(RejectionDetail(
                    code="ERR_GF2_DIMENSIONS",
                    message=f"cute_swizzle max_cols={max_cols} not aligned to swizzle span {align_unit} (OOB risk)",
                    witness_index={"section": "gf2_layout", "max_cols": max_cols, "align_unit": align_unit},
                ))
                return

        expected = [1 << i for i in range(n_bits)]
        for k in range(b_bits):
            c_bit = m_base + k
            r_bit = col_bits + s_shift + k
            expected[c_bit] |= 1 << r_bit
        for i in range(n_bits):
            if rows[i] != expected[i]:
                failures.append(RejectionDetail(
                    code="ERR_GF2_PARAM_MISMATCH",
                    message=f"cute_swizzle matrix row {i} mismatch: got 0x{rows[i]:x}, expected 0x{expected[i]:x}",
                    witness_index={"section": "gf2_layout", "row_index": i},
                ))
                break
        return

    if kind == "general_shear":
        req_k = ("row_bits", "col_bits", "max_rows", "max_cols", "min_contiguous_elems")
        if any(k not in params or not _is_strict_int(params[k]) for k in req_k):
            failures.append(RejectionDetail(
                code="ERR_GF2_PARAM_MISMATCH",
                message="general_shear params missing or non-int required fields",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        masks = params.get("col_shear_masks")
        row_bits = params["row_bits"]
        col_bits = params["col_bits"]
        max_rows = params["max_rows"]
        max_cols = params["max_cols"]
        min_contig = params["min_contiguous_elems"]
        if row_bits < 0 or col_bits <= 0 or (row_bits + col_bits) != n_bits:
            failures.append(RejectionDetail(
                code="ERR_GF2_DIMENSIONS",
                message="general_shear row_bits + col_bits != n_bits",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        if not isinstance(masks, list) or len(masks) != col_bits or any(not _is_strict_int(m) for m in masks):
            failures.append(RejectionDetail(
                code="ERR_GF2_PARAM_MISMATCH",
                message="general_shear col_shear_masks invalid",
                witness_index={"section": "gf2_layout", "field": "col_shear_masks"},
            ))
            return
        if max_rows < 1 or max_rows > (1 << row_bits) or max_cols < 1 or max_cols > (1 << col_bits):
            failures.append(RejectionDetail(
                code="ERR_GF2_DIMENSIONS",
                message="general_shear max_rows/max_cols exceed bounds",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        rmask = (1 << row_bits) - 1
        expected = [1 << i for i in range(n_bits)]
        for c, rm in enumerate(masks):
            if rm < 0 or (rm & ~rmask) != 0:
                failures.append(RejectionDetail(
                    code="ERR_GF2_PARAM_MISMATCH",
                    message=f"general_shear col_shear_masks[{c}]={rm} exceeds row_bits",
                    witness_index={"section": "gf2_layout", "col_index": c},
                ))
                return
            if rm != 0:
                if (1 << c) < min_contig:
                    failures.append(RejectionDetail(
                        code="ERR_GF2_FRAG_CONTIGUITY",
                        message=f"general_shear column bit {c} violates min_contiguous_elems={min_contig}",
                        witness_index={"section": "gf2_layout", "col_index": c},
                    ))
                    return
                if (max_cols % (1 << (c + 1))) != 0:
                    failures.append(RejectionDetail(
                        code="ERR_GF2_DIMENSIONS",
                        message=f"general_shear col bit {c} risks OOB for max_cols={max_cols}",
                        witness_index={"section": "gf2_layout", "col_index": c},
                    ))
                    return
            expected[c] |= rm << col_bits
        for i in range(n_bits):
            if rows[i] != expected[i]:
                failures.append(RejectionDetail(
                    code="ERR_GF2_PARAM_MISMATCH",
                    message=f"general_shear matrix row {i} mismatch",
                    witness_index={"section": "gf2_layout", "row_index": i},
                ))
                break
        return

    if kind == "warp_lane_perm":
        lane_bits = params.get("lane_bits")
        warp_size = params.get("warp_size")
        if not _is_strict_int(lane_bits) or not _is_strict_int(warp_size):
            failures.append(RejectionDetail(
                code="ERR_GF2_PARAM_MISMATCH",
                message="warp_lane_perm requires int lane_bits and warp_size",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return
        if lane_bits != n_bits or warp_size < 1 or warp_size > (1 << lane_bits):
            failures.append(RejectionDetail(
                code="ERR_GF2_DIMENSIONS",
                message=f"warp_lane_perm lane_bits={lane_bits}, warp_size={warp_size} incompatible with n_bits={n_bits}",
                witness_index={"section": "gf2_layout", "field": "params"},
            ))
            return


def _verify_gf2_layout(
    gf2: Any,
    require_full_rank: bool,
    failures: list[RejectionDetail],
) -> None:
    if not _check_dict_keys(gf2, ALLOWED_GF2_KEYS, ALLOWED_GF2_KEYS, "gf2_layout", failures):
        if not isinstance(gf2, dict):
            return

    kind = gf2.get("kind")
    if kind not in ALLOWED_GF2_KINDS:
        failures.append(RejectionDetail(
            code="ERR_GF2_PARAM_MISMATCH",
            message=f"Invalid gf2_layout.kind {kind!r}",
            witness_index={"section": "gf2_layout", "field": "kind"},
        ))

    n_bits = gf2.get("n_bits")
    if not _is_strict_int(n_bits) or n_bits < 1 or n_bits > 32:
        failures.append(RejectionDetail(
            code="ERR_GF2_DIMENSIONS",
            message=f"gf2_layout.n_bits must be int in 1..32, got {n_bits!r}",
            witness_index={"section": "gf2_layout", "field": "n_bits"},
        ))
        return

    rows = _validate_gf2_matrix_list(gf2.get("rows"), n_bits, "rows", failures)
    inv_rows = _validate_gf2_matrix_list(gf2.get("inv_rows"), n_bits, "inv_rows", failures)
    if rows is None or inv_rows is None:
        return

    ident = [1 << i for i in range(n_bits)]
    right_prod = _gf2_matmul(rows, inv_rows, n_bits)
    for i in range(n_bits):
        if right_prod[i] != ident[i]:
            failures.append(RejectionDetail(
                code="ERR_GF2_RIGHT_INVERSE",
                message=f"M * M_inv != I at row {i}: got 0x{right_prod[i]:x}, expected 0x{ident[i]:x}",
                witness_index={"section": "gf2_layout", "row_index": i},
            ))
            break

    left_prod = _gf2_matmul(inv_rows, rows, n_bits)
    for i in range(n_bits):
        if left_prod[i] != ident[i]:
            failures.append(RejectionDetail(
                code="ERR_GF2_LEFT_INVERSE",
                message=f"M_inv * M != I at row {i}: got 0x{left_prod[i]:x}, expected 0x{ident[i]:x}",
                witness_index={"section": "gf2_layout", "row_index": i},
            ))
            break

    claimed_rank = gf2.get("claimed_rank")
    if not _is_strict_int(claimed_rank) or claimed_rank < 0 or claimed_rank > n_bits:
        failures.append(RejectionDetail(
            code="ERR_GF2_RANK_WITNESS",
            message=f"gf2_layout.claimed_rank {claimed_rank!r} invalid for n_bits={n_bits}",
            witness_index={"section": "gf2_layout", "field": "claimed_rank"},
        ))
        return
    if require_full_rank and claimed_rank != n_bits:
        failures.append(RejectionDetail(
            code="ERR_GF2_RANK_WITNESS",
            message=f"Full rank {n_bits} required for proved layout, got claimed_rank={claimed_rank}",
            witness_index={"section": "gf2_layout", "field": "claimed_rank"},
        ))

    rw = gf2.get("rank_witness")
    if _check_dict_keys(rw, ALLOWED_RANK_WITNESS_KEYS, ALLOWED_RANK_WITNESS_KEYS, "gf2_layout.rank_witness", failures):
        u_rows = _validate_gf2_matrix_list(rw.get("row_transform_u"), n_bits, "rank_witness.row_transform_u", failures)
        u_inv_rows = _validate_gf2_matrix_list(
            rw.get("row_transform_u_inv"), n_bits, "rank_witness.row_transform_u_inv", failures
        )
        rref_rows = _validate_gf2_matrix_list(rw.get("rref_rows"), n_bits, "rank_witness.rref_rows", failures)
        pivot_cols = rw.get("pivot_cols")

        if u_rows is not None and u_inv_rows is not None and rref_rows is not None:
            uu_inv = _gf2_matmul(u_rows, u_inv_rows, n_bits)
            u_invu = _gf2_matmul(u_inv_rows, u_rows, n_bits)
            for i in range(n_bits):
                if uu_inv[i] != ident[i] or u_invu[i] != ident[i]:
                    failures.append(RejectionDetail(
                        code="ERR_GF2_RANK_WITNESS",
                        message=f"rank_witness transform U is not invertible at row {i}",
                        witness_index={"section": "gf2_layout", "field": "row_transform_u", "row_index": i},
                    ))
                    break

            um = _gf2_matmul(u_rows, rows, n_bits)
            for i in range(n_bits):
                if um[i] != rref_rows[i]:
                    failures.append(RejectionDetail(
                        code="ERR_GF2_RANK_WITNESS",
                        message=f"U * M != rref_rows at row {i}: got 0x{um[i]:x}, expected 0x{rref_rows[i]:x}",
                        witness_index={"section": "gf2_layout", "field": "rref_rows", "row_index": i},
                    ))
                    break

            if not isinstance(pivot_cols, list) or len(pivot_cols) != claimed_rank:
                failures.append(RejectionDetail(
                    code="ERR_GF2_RANK_WITNESS",
                    message=f"pivot_cols length must equal claimed_rank={claimed_rank}",
                    witness_index={"section": "gf2_layout", "field": "pivot_cols"},
                ))
            else:
                prev_p = -1
                pivots_ok = True
                for k, p in enumerate(pivot_cols):
                    if not _is_strict_int(p) or p <= prev_p or p >= n_bits:
                        failures.append(RejectionDetail(
                            code="ERR_GF2_RANK_WITNESS",
                            message=f"pivot_cols[{k}]={p!r} not strictly increasing in [0, {n_bits})",
                            witness_index={"section": "gf2_layout", "field": "pivot_cols", "col_index": k},
                        ))
                        pivots_ok = False
                        break
                    prev_p = p
                if pivots_ok:
                    for k, p in enumerate(pivot_cols):
                        if (rref_rows[k] & ((1 << (p + 1)) - 1)) != (1 << p):
                            failures.append(RejectionDetail(
                                code="ERR_GF2_RANK_WITNESS",
                                message=f"rref_rows[{k}] does not have leading pivot at col {p}",
                                witness_index={"section": "gf2_layout", "row_index": k, "col_index": p},
                            ))
                            break
                        for r_idx in range(n_bits):
                            if r_idx != k and ((rref_rows[r_idx] >> p) & 1) != 0:
                                failures.append(RejectionDetail(
                                    code="ERR_GF2_RANK_WITNESS",
                                    message=f"rref_rows[{r_idx}] has non-zero entry in pivot col {p}",
                                    witness_index={"section": "gf2_layout", "row_index": r_idx, "col_index": p},
                                ))
                                break
                    for k in range(claimed_rank, n_bits):
                        if rref_rows[k] != 0:
                            failures.append(RejectionDetail(
                                code="ERR_GF2_RANK_WITNESS",
                                message=f"rref_rows[{k}] must be 0 beyond claimed_rank={claimed_rank}",
                                witness_index={"section": "gf2_layout", "row_index": k},
                            ))
                            break

    xor_cost = gf2.get("xor_gate_cost")
    expected_xor_cost = sum((rows[i] & ~(1 << i)).bit_count() for i in range(n_bits))
    if not _is_strict_int(xor_cost) or xor_cost != expected_xor_cost:
        failures.append(RejectionDetail(
            code="ERR_GF2_XOR_COST_MISMATCH",
            message=f"gf2_layout.xor_gate_cost={xor_cost!r} != exact {expected_xor_cost}",
            witness_index={"section": "gf2_layout", "field": "xor_gate_cost"},
        ))

    if kind in ALLOWED_GF2_KINDS:
        _verify_gf2_params(kind, n_bits, rows, gf2.get("params"), failures)


def _verify_bit_domain(
    bit_domain: Any,
    failures: list[RejectionDetail],
) -> tuple[int | None, int | None, int | None, dict[str, int]]:
    counts = {"total": 0, "verified": 0, "host_guarded": 0, "unresolved": 0, "failed": 0}
    if not _check_dict_keys(bit_domain, ALLOWED_BIT_DOMAIN_KEYS, ALLOWED_BIT_DOMAIN_KEYS, "bit_domain", failures):
        if not isinstance(bit_domain, dict):
            return None, None, None, counts

    d_lo = bit_domain.get("domain_lo")
    d_hi = bit_domain.get("domain_hi")
    if not _is_strict_int(d_lo) or not _is_strict_int(d_hi) or d_lo < 0 or d_hi > 63 or d_lo > d_hi:
        failures.append(RejectionDetail(
            code="ERR_DOMAIN_BOUNDS",
            message=f"Invalid bit_domain bounds [{d_lo!r}, {d_hi!r}]",
            witness_index={"section": "bit_domain"},
        ))
        return None, None, None, counts

    declared_demanded = _parse_bitmask(bit_domain.get("declared_demanded_mask"))
    if declared_demanded is None:
        failures.append(RejectionDetail(
            code="ERR_DEMANDED_MASK_MISMATCH",
            message="bit_domain.declared_demanded_mask must be non-negative int or 0x... hex string",
            witness_index={"section": "bit_domain", "field": "declared_demanded_mask"},
        ))

    parts = bit_domain.get("partitions")
    if not isinstance(parts, list) or len(parts) == 0:
        failures.append(RejectionDetail(
            code="ERR_PARTITION_EMPTY",
            message="bit_domain.partitions must be a non-empty list",
            witness_index={"section": "bit_domain", "field": "partitions"},
        ))
        return d_lo, d_hi, declared_demanded, counts

    full_mask = ((1 << (d_hi - d_lo + 1)) - 1) << d_lo
    bit_owner: dict[int, int] = {}
    covered_mask = 0
    demanded_union = 0
    seen_ids: set[str] = set()

    for idx, part in enumerate(parts):
        counts["total"] += 1
        if not _check_dict_keys(part, ALLOWED_PARTITION_KEYS, ALLOWED_PARTITION_KEYS, f"bit_domain.partitions[{idx}]", failures):
            if not isinstance(part, dict):
                continue

        pid = part.get("id")
        if not isinstance(pid, str) or not pid.strip():
            failures.append(RejectionDetail(
                code="ERR_PARTITION_INVALID_ID",
                message=f"Partition {idx} id must be non-empty string",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))
        elif pid in seen_ids:
            failures.append(RejectionDetail(
                code="ERR_PARTITION_DUPLICATE_ID",
                message=f"Duplicate partition id {pid!r} at index {idx}",
                witness_index={"section": "bit_domain", "partition_index": idx, "partition_id": pid},
            ))
        else:
            seen_ids.add(pid)

        p_lo = part.get("lo")
        p_hi = part.get("hi")
        if not _is_strict_int(p_lo) or not _is_strict_int(p_hi) or p_lo > p_hi:
            failures.append(RejectionDetail(
                code="ERR_PARTITION_OUT_OF_DOMAIN",
                message=f"Partition {idx} has invalid interval [{p_lo!r}, {p_hi!r}]",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))
            continue

        if p_lo < d_lo or p_hi > d_hi:
            failures.append(RejectionDetail(
                code="ERR_PARTITION_OUT_OF_DOMAIN",
                message=f"Partition {idx} [{p_lo}, {p_hi}] outside domain [{d_lo}, {d_hi}]",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))
            continue

        p_mask = _parse_bitmask(part.get("bitmask"))
        expected_mask = ((1 << (p_hi - p_lo + 1)) - 1) << p_lo
        if p_mask is None or p_mask != expected_mask:
            failures.append(RejectionDetail(
                code="ERR_PARTITION_BITMASK_MISMATCH",
                message=f"Partition {idx} bitmask {part.get('bitmask')!r} != expected 0x{expected_mask:x} for [{p_lo}, {p_hi}]",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))

        p_demanded = part.get("demanded")
        if not _is_strict_bool(p_demanded):
            failures.append(RejectionDetail(
                code="ERR_SCHEMA_TYPE",
                message=f"Partition {idx} demanded must be bool",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))
        elif p_demanded:
            demanded_union |= expected_mask

        for fld in ("role", "witness_ref"):
            v = part.get(fld)
            if not isinstance(v, str) or not v.strip():
                failures.append(RejectionDetail(
                    code="ERR_SCHEMA_TYPE",
                    message=f"Partition {idx} {fld} must be non-empty string",
                    witness_index={"section": "bit_domain", "partition_index": idx, "field": fld},
                ))

        p_status = part.get("status")
        if p_status not in ALLOWED_PARTITION_STATUSES:
            failures.append(RejectionDetail(
                code="ERR_PARTITION_INVALID_STATUS",
                message=f"Partition {idx} invalid status {p_status!r}",
                witness_index={"section": "bit_domain", "partition_index": idx},
            ))
        else:
            counts[p_status] += 1

        for bit in range(p_lo, p_hi + 1):
            if bit in bit_owner:
                failures.append(RejectionDetail(
                    code="ERR_PARTITION_OVERLAP",
                    message=f"Bit {bit} covered by both partition {bit_owner[bit]} and partition {idx}",
                    witness_index={
                        "section": "bit_domain",
                        "partition_index": idx,
                        "conflicting_partition_index": bit_owner[bit],
                        "bit_index": bit,
                    },
                ))
                break
            bit_owner[bit] = idx
        covered_mask |= expected_mask

    missing_mask = full_mask & ~covered_mask
    if missing_mask != 0:
        missing_bits = [b for b in range(d_lo, d_hi + 1) if (missing_mask >> b) & 1]
        failures.append(RejectionDetail(
            code="ERR_PARTITION_GAP",
            message=f"Bit domain [{d_lo}, {d_hi}] has uncovered bits: {missing_bits}",
            witness_index={"section": "bit_domain", "missing_bits": missing_bits, "bit_index": missing_bits[0]},
        ))

    if declared_demanded is not None:
        if (declared_demanded & ~full_mask) != 0 or declared_demanded != demanded_union:
            failures.append(RejectionDetail(
                code="ERR_DEMANDED_MASK_MISMATCH",
                message=(
                    f"declared_demanded_mask 0x{declared_demanded:x} != "
                    f"demanded partition union 0x{demanded_union:x}"
                ),
                witness_index={"section": "bit_domain", "field": "declared_demanded_mask"},
            ))

    return d_lo, d_hi, declared_demanded, counts


def _verify_arithmetic_contract(
    arith: Any,
    target_profile: str,
    domain_lo: int | None,
    domain_hi: int | None,
    declared_demanded_mask: int | None,
    failures: list[RejectionDetail],
) -> None:
    if target_profile not in TARGET_PROFILE_CONTRACTS:
        failures.append(RejectionDetail(
            code="ERR_UNKNOWN_TARGET_PROFILE",
            message=f"Unknown target_profile {target_profile!r}",
            witness_index={"section": "target_profile"},
        ))
        return
    prof = TARGET_PROFILE_CONTRACTS[target_profile]

    if not _check_dict_keys(arith, ALLOWED_ARITH_KEYS, ALLOWED_ARITH_KEYS, "arithmetic_contract", failures):
        if not isinstance(arith, dict):
            return

    enum_checks = (
        ("fp16_overflow", ALLOWED_FP16_OVERFLOW, prof.fp16_overflow),
        ("subnormals", ALLOWED_SUBNORMALS, prof.subnormals),
        ("signed_zero", ALLOWED_SIGNED_ZERO, prof.signed_zero),
        ("fma_contraction", ALLOWED_FMA_CONTRACTION, prof.fma_contraction),
        ("rounding_mode", ALLOWED_ROUNDING_MODES, prof.rounding_mode),
    )
    for fld, allowed_set, required_val in enum_checks:
        val = arith.get(fld)
        if not isinstance(val, str) or val not in allowed_set:
            failures.append(RejectionDetail(
                code="ERR_ARITH_INVALID_ENUM",
                message=f"arithmetic_contract.{fld}={val!r} not in {sorted(allowed_set)}",
                witness_index={"section": "arithmetic_contract", "contract_field": fld},
            ))
        elif val != required_val:
            failures.append(RejectionDetail(
                code="ERR_ARITH_CONTRACT_MISMATCH",
                message=f"arithmetic_contract.{fld}={val!r} mismatches profile {target_profile!r} requirement {required_val!r}",
                witness_index={"section": "arithmetic_contract", "contract_field": fld},
            ))

    ib = arith.get("input_bounds")
    if not _check_dict_keys(ib, ALLOWED_INPUT_BOUNDS_KEYS, ALLOWED_INPUT_BOUNDS_KEYS, "arithmetic_contract.input_bounds", failures):
        if not isinstance(ib, dict):
            return

    exp_min = ib.get("exponent_min")
    exp_max = ib.get("exponent_max")
    if not _is_strict_int(exp_min) or not _is_strict_int(exp_max):
        failures.append(RejectionDetail(
            code="ERR_EXPONENT_BOUNDS_OUT_OF_RANGE",
            message="input_bounds exponent_min and exponent_max must be strict integers",
            witness_index={"section": "arithmetic_contract", "contract_field": "input_bounds"},
        ))
    else:
        if exp_min > exp_max or exp_min < prof.min_exponent or exp_max > prof.max_exponent:
            failures.append(RejectionDetail(
                code="ERR_EXPONENT_BOUNDS_OUT_OF_RANGE",
                message=(
                    f"Exponent bounds [{exp_min}, {exp_max}] violate profile "
                    f"{target_profile!r} limits [{prof.min_exponent}, {prof.max_exponent}]"
                ),
                witness_index={"section": "arithmetic_contract", "contract_field": "exponent_bounds"},
            ))
        if arith.get("subnormals") == "ftz" and exp_min < -14 and prof.max_exponent <= 15:
            failures.append(RejectionDetail(
                code="ERR_ARITH_CONTRACT_INCONSISTENT",
                message=f"subnormals='ftz' cannot claim FP16 subnormal exponent_min={exp_min} < -14",
                witness_index={"section": "arithmetic_contract", "contract_field": "subnormals"},
            ))

    min_sub = ib.get("min_positive_subnormal_exp")
    if min_sub is not None:
        if not _is_strict_int(min_sub) or min_sub < prof.min_exponent or (_is_strict_int(exp_max) and min_sub > exp_max):
            failures.append(RejectionDetail(
                code="ERR_EXPONENT_BOUNDS_OUT_OF_RANGE",
                message=f"min_positive_subnormal_exp={min_sub!r} out of allowed bounds",
                witness_index={"section": "arithmetic_contract", "contract_field": "min_positive_subnormal_exp"},
            ))

    max_abs = ib.get("max_abs_fp16")
    if max_abs is not None:
        if not _is_finite_number(max_abs) or float(max_abs) < 0.0 or float(max_abs) > prof.max_abs_fp16_limit:
            failures.append(RejectionDetail(
                code="ERR_EXPONENT_BOUNDS_OUT_OF_RANGE",
                message=f"max_abs_fp16={max_abs!r} out of finite [0.0, {prof.max_abs_fp16_limit}]",
                witness_index={"section": "arithmetic_contract", "contract_field": "max_abs_fp16"},
            ))

    dis_nan = ib.get("disallow_nan_inf")
    if not _is_strict_bool(dis_nan):
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_TYPE",
            message="input_bounds.disallow_nan_inf must be bool",
            witness_index={"section": "arithmetic_contract", "contract_field": "disallow_nan_inf"},
        ))
    elif prof.require_disallow_nan_inf and not dis_nan:
        failures.append(RejectionDetail(
            code="ERR_ARITH_CONTRACT_MISMATCH",
            message=f"Profile {target_profile!r} requires disallow_nan_inf=True",
            witness_index={"section": "arithmetic_contract", "contract_field": "disallow_nan_inf"},
        ))

    in_mask = _parse_bitmask(ib.get("input_mask"))
    if in_mask is None:
        failures.append(RejectionDetail(
            code="ERR_INPUT_MASK_INCONSISTENT",
            message="input_bounds.input_mask must be non-negative int or 0x... hex string",
            witness_index={"section": "arithmetic_contract", "contract_field": "input_mask"},
        ))
    elif domain_lo is not None and domain_hi is not None:
        full_mask = ((1 << (domain_hi - domain_lo + 1)) - 1) << domain_lo
        if (in_mask & ~full_mask) != 0:
            failures.append(RejectionDetail(
                code="ERR_INPUT_MASK_INCONSISTENT",
                message=f"input_mask 0x{in_mask:x} exceeds bit domain [{domain_lo}, {domain_hi}]",
                witness_index={"section": "arithmetic_contract", "contract_field": "input_mask"},
            ))
        elif declared_demanded_mask is not None and (declared_demanded_mask & ~in_mask) != 0:
            failures.append(RejectionDetail(
                code="ERR_INPUT_MASK_INCONSISTENT",
                message=(
                    f"demanded bits 0x{declared_demanded_mask:x} not covered by "
                    f"input_bounds.input_mask 0x{in_mask:x}"
                ),
                witness_index={"section": "arithmetic_contract", "contract_field": "input_mask"},
            ))


def _eval_cegis_concrete(insns: list[dict[str, Any]], x_val: int) -> int:
    regs = [x_val & 0xFFFFFFFF]
    for ins in insns:
        op = ins["op"]
        a = regs[ins["src1"]]
        arg2 = ins["src2_or_imm"]
        if op == _CEGIS_OP_AND_IMM:
            v = a & arg2
        elif op == _CEGIS_OP_OR_IMM:
            v = a | arg2
        elif op == _CEGIS_OP_XOR_IMM:
            v = a ^ arg2
        elif op == _CEGIS_OP_SHL_IMM:
            v = (a << (arg2 & 31)) & 0xFFFFFFFF
        elif op == _CEGIS_OP_LSHR_IMM:
            v = (a & 0xFFFFFFFF) >> (arg2 & 31)
        elif op == _CEGIS_OP_ADD_IMM:
            v = (a + arg2) & 0xFFFFFFFF
        elif op == _CEGIS_OP_MUL_IMM:
            v = (a * arg2) & 0xFFFFFFFF
        elif op == _CEGIS_OP_OR_REG:
            v = a | regs[arg2]
        elif op == _CEGIS_OP_AND_REG:
            v = a & regs[arg2]
        elif op == _CEGIS_OP_XOR_REG:
            v = a ^ regs[arg2]
        else:
            raise ValueError(f"Unknown op {op}")
        regs.append(v & 0xFFFFFFFF)
    return regs[-1]


def _fp16_add_bv16(a_bv16: int, b_bv16: int) -> int:
    fa = struct.unpack("<e", struct.pack("<H", a_bv16 & 0xFFFF))[0]
    fb = struct.unpack("<e", struct.pack("<H", b_bv16 & 0xFFFF))[0]
    return struct.unpack("<H", struct.pack("<e", fa + fb))[0]


def _verify_cegis_against_spv(
    insns: list[dict[str, Any]],
    spv_bytes: bytes,
    failures: list[RejectionDetail],
) -> None:
    """Verify serialized CEGIS instructions match ALU ops and constants in bound SPIR-V binary."""
    if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
        return
    n_words = len(spv_bytes) // 4
    words = struct.unpack(f"<{n_words}I", spv_bytes)
    if words[0] != SPIRV_MAGIC:
        return

    int32_types: set[int] = set()
    consts: dict[int, int] = {}
    spv_alus: list[tuple[int, int, int, int]] = []
    in_func = False
    idx = 5
    while idx < n_words:
        head = words[idx]
        wc = (head >> 16) & 0xFFFF
        op = head & 0xFFFF
        if wc < 1 or idx + wc > n_words:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_SPV_MISMATCH",
                message="Malformed SPIR-V instruction while verifying CEGIS binary binding",
                witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
            ))
            return
        if op == _SPV_OP_TYPE_INT and wc == 4 and words[idx + 2] == 32:
            int32_types.add(words[idx + 1])
        elif op == _SPV_OP_CONSTANT and wc == 4 and words[idx + 1] in int32_types:
            consts[words[idx + 2]] = words[idx + 3] & 0xFFFFFFFF
        elif op == _SPV_OP_FUNCTION:
            in_func = True
        elif op == _SPV_OP_FUNCTION_END:
            in_func = False
        elif in_func and op in _SPV_CEGIS_ALU_OPS and wc == 5:
            spv_alus.append((op, words[idx + 2], words[idx + 3], words[idx + 4]))
        idx += wc

    if len(spv_alus) != len(insns):
        failures.append(RejectionDetail(
            code="ERR_CEGIS_SPV_MISMATCH",
            message=(
                f"Bound candidate SPIR-V has {len(spv_alus)} CEGIS ALU ops, "
                f"expected {len(insns)}"
            ),
            witness_index={"section": "witnesses", "field": "cegis_witness.instructions"},
        ))
        return

    if not insns:
        return

    regs = [spv_alus[0][2]]
    for ins_idx, (ins, (spv_op, rid, op1, op2)) in enumerate(zip(insns, spv_alus)):
        exp_spv_op = _CEGIS_TO_SPV_OP[ins["op"]]
        if spv_op != exp_spv_op:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_SPV_MISMATCH",
                message=(
                    f"SPIR-V ALU opcode mismatch at insn[{ins_idx}]: "
                    f"got {spv_op}, expected {exp_spv_op}"
                ),
                witness_index={"section": "witnesses", "insn_index": ins_idx},
            ))
            return
        if op1 != regs[ins["src1"]]:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_SPV_MISMATCH",
                message=f"SPIR-V SSA src1 mismatch at insn[{ins_idx}]",
                witness_index={"section": "witnesses", "insn_index": ins_idx},
            ))
            return
        if ins["op"] in _CEGIS_REG_OPS:
            if op2 != regs[ins["src2_or_imm"]]:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_SPV_MISMATCH",
                    message=f"SPIR-V SSA src2 mismatch at insn[{ins_idx}]",
                    witness_index={"section": "witnesses", "insn_index": ins_idx},
                ))
                return
        else:
            exp_imm = ins["src2_or_imm"] & 0xFFFFFFFF
            if op2 not in consts or consts[op2] != exp_imm:
                got_imm = consts.get(op2)
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_SPV_MISMATCH",
                    message=(
                        f"SPIR-V immediate mismatch at insn[{ins_idx}]: "
                        f"got {got_imm!r}, expected 0x{exp_imm:08x}"
                    ),
                    witness_index={"section": "witnesses", "insn_index": ins_idx},
                ))
                return
        regs.append(rid)


def _verify_cegis_witness(
    cw: Any,
    spec_id: Any,
    bindings: ArtifactBindings | None,
    failures: list[RejectionDetail],
) -> None:
    req = {"target_name", "cost_model", "allowed_ops", "synthesized_len", "minimal_unsat_len", "instructions", "test_vectors"}
    allowed = req | {"bias_bv16", "cegis_iters"}
    if not _check_dict_keys(cw, req, allowed, "witnesses.cegis_witness", failures):
        if not isinstance(cw, dict):
            return

    target_name = cw.get("target_name")
    if not isinstance(target_name, str) or not target_name.strip():
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message="cegis_witness.target_name must be a non-empty string",
            witness_index={"section": "witnesses", "field": "cegis_witness.target_name"},
        ))
        return

    if isinstance(spec_id, str) and target_name != spec_id:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_SPEC_MISMATCH",
            message=f"cegis_witness.target_name {target_name!r} != artifacts.spec_id {spec_id!r}",
            witness_index={"section": "witnesses", "field": "cegis_witness.target_name"},
        ))

    if bindings is not None and bindings.canonical_spec_bytes is not None:
        try:
            canon_obj = json.loads(bindings.canonical_spec_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            canon_obj = None
        if isinstance(canon_obj, dict) and isinstance(canon_obj.get("target_name"), str):
            if canon_obj["target_name"] != target_name:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_SPEC_MISMATCH",
                    message=(
                        f"cegis_witness.target_name {target_name!r} != "
                        f"canonical_spec.target_name {canon_obj['target_name']!r}"
                    ),
                    witness_index={"section": "witnesses", "field": "cegis_witness.target_name"},
                ))

    spec_oracle = _CEGIS_SPEC_ORACLES.get(target_name)
    if spec_oracle is None:
        failures.append(RejectionDetail(
            code="ERR_UNKNOWN_CEGIS_SPEC",
            message=f"Unknown CEGIS specification target_name={target_name!r}",
            witness_index={"section": "witnesses", "field": "cegis_witness.target_name"},
        ))

    if cw.get("cost_model") not in ("bitwise_only", "spirv_alu"):
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message=f"Invalid cegis_witness.cost_model={cw.get('cost_model')!r}",
            witness_index={"section": "witnesses", "field": "cegis_witness.cost_model"},
        ))

    allowed_ops = cw.get("allowed_ops")
    if not isinstance(allowed_ops, list) or not allowed_ops or any(
        not _is_strict_int(op) or op not in _CEGIS_ALL_OPS for op in allowed_ops
    ):
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message="cegis_witness.allowed_ops invalid",
            witness_index={"section": "witnesses", "field": "cegis_witness.allowed_ops"},
        ))
        return
    allowed_set = set(allowed_ops)

    insns = cw.get("instructions")
    synth_len = cw.get("synthesized_len")
    min_unsat = cw.get("minimal_unsat_len")
    if not isinstance(insns, list) or not _is_strict_int(synth_len) or synth_len <= 0 or len(insns) != synth_len:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message=f"cegis_witness.instructions length mismatch vs synthesized_len={synth_len!r}",
            witness_index={"section": "witnesses", "field": "cegis_witness.synthesized_len"},
        ))
        return
    if not _is_strict_int(min_unsat) or min_unsat < 0 or min_unsat >= synth_len:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message=f"cegis_witness.minimal_unsat_len={min_unsat!r} must be in [0, {synth_len})",
            witness_index={"section": "witnesses", "field": "cegis_witness.minimal_unsat_len"},
        ))

    for idx, ins in enumerate(insns):
        if not isinstance(ins, dict) or set(ins.keys()) != {"op", "src1", "src2_or_imm"}:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_WITNESS",
                message=f"cegis_witness.instructions[{idx}] malformed",
                witness_index={"section": "witnesses", "insn_index": idx},
            ))
            return
        op = ins["op"]
        s1 = ins["src1"]
        s2 = ins["src2_or_imm"]
        if not _is_strict_int(op) or op not in allowed_set:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_WITNESS",
                message=f"cegis_witness.instructions[{idx}] opcode {op!r} disallowed",
                witness_index={"section": "witnesses", "insn_index": idx},
            ))
            return
        if not _is_strict_int(s1) or s1 < 0 or s1 > idx:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_WITNESS",
                message=f"cegis_witness.instructions[{idx}] src1={s1!r} breaks SSA order [0, {idx}]",
                witness_index={"section": "witnesses", "insn_index": idx},
            ))
            return
        if op in _CEGIS_REG_OPS:
            if not _is_strict_int(s2) or s2 < 0 or s2 > idx or s1 >= s2:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_WITNESS",
                    message=f"cegis_witness.instructions[{idx}] reg operand src2={s2!r} invalid",
                    witness_index={"section": "witnesses", "insn_index": idx},
                ))
                return
        else:
            if not _is_strict_int(s2) or s2 < 0 or s2 > 0xFFFFFFFF:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_WITNESS",
                    message=f"cegis_witness.instructions[{idx}] imm={s2!r} out of uint32 range",
                    witness_index={"section": "witnesses", "insn_index": idx},
                ))
                return
            if op in (_CEGIS_OP_SHL_IMM, _CEGIS_OP_LSHR_IMM) and (s2 < 1 or s2 > 31):
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_WITNESS",
                    message=f"cegis_witness.instructions[{idx}] shift imm={s2} not in 1..31",
                    witness_index={"section": "witnesses", "insn_index": idx},
                ))
                return

    tvs = cw.get("test_vectors")
    if not isinstance(tvs, list) or len(tvs) == 0:
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message="cegis_witness.test_vectors must be a non-empty list",
            witness_index={"section": "witnesses", "field": "cegis_witness.test_vectors"},
        ))
        return

    bias_bv16 = cw.get("bias_bv16")
    if bias_bv16 is not None and (not _is_strict_int(bias_bv16) or bias_bv16 < 0 or bias_bv16 > 0xFFFF):
        failures.append(RejectionDetail(
            code="ERR_CEGIS_WITNESS",
            message=f"cegis_witness.bias_bv16={bias_bv16!r} invalid",
            witness_index={"section": "witnesses", "field": "cegis_witness.bias_bv16"},
        ))
        return

    for tv_idx, tv in enumerate(tvs):
        if not isinstance(tv, dict) or not _is_strict_int(tv.get("x")):
            failures.append(RejectionDetail(
                code="ERR_CEGIS_WITNESS",
                message=f"cegis_witness.test_vectors[{tv_idx}] invalid",
                witness_index={"section": "witnesses", "vector_index": tv_idx},
            ))
            return
        x_in = tv["x"] & 0xFFFFFFFF
        got_u32 = _eval_cegis_concrete(insns, x_in)
        if spec_oracle is not None and spec_oracle["kind"] == "u32":
            if "expected_u32" not in tv:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_WITNESS",
                    message=f"cegis_witness.test_vectors[{tv_idx}] missing expected_u32",
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
                continue
            exp_u32 = tv["expected_u32"]
            if not _is_strict_int(exp_u32) or got_u32 != (exp_u32 & 0xFFFFFFFF):
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_EVAL_MISMATCH",
                    message=(
                        f"CEGIS witness eval mismatch at vector {tv_idx} (x=0x{x_in:08x}): "
                        f"got 0x{got_u32:08x}, expected 0x{exp_u32 & 0xFFFFFFFF:08x}"
                    ),
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
            if spec_oracle["precond"](x_in):
                oracle_u32 = spec_oracle["spec"](x_in) & 0xFFFFFFFF
                if got_u32 != oracle_u32 or (exp_u32 & 0xFFFFFFFF) != oracle_u32:
                    failures.append(RejectionDetail(
                        code="ERR_CEGIS_SPEC_MISMATCH",
                        message=(
                            f"CEGIS spec oracle mismatch at vector {tv_idx} (x=0x{x_in:08x}): "
                            f"program=0x{got_u32:08x}, claimed=0x{exp_u32 & 0xFFFFFFFF:08x}, "
                            f"oracle=0x{oracle_u32:08x}"
                        ),
                        witness_index={"section": "witnesses", "vector_index": tv_idx},
                    ))
        elif spec_oracle is not None and spec_oracle["kind"] == "fp16_pair":
            if "expected_lo_bv16" not in tv or "expected_hi_bv16" not in tv or bias_bv16 is None:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_WITNESS",
                    message=f"cegis_witness.test_vectors[{tv_idx}] missing expected FP16 output or bias_bv16",
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
                continue
            got_lo = _fp16_add_bv16(got_u32 & 0xFFFF, bias_bv16)
            got_hi = _fp16_add_bv16((got_u32 >> 16) & 0xFFFF, bias_bv16)
            exp_lo = tv["expected_lo_bv16"]
            exp_hi = tv["expected_hi_bv16"]
            if got_lo != exp_lo or got_hi != exp_hi:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_EVAL_MISMATCH",
                    message=(
                        f"CEGIS FP16 bias eval mismatch at vector {tv_idx}: "
                        f"got ({got_lo:#x}, {got_hi:#x}), expected ({exp_lo:#x}, {exp_hi:#x})"
                    ),
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
            if spec_oracle["precond"](x_in):
                oracle_lo, oracle_hi = spec_oracle["spec"](x_in)
                if (got_lo, got_hi) != (oracle_lo, oracle_hi) or (exp_lo, exp_hi) != (oracle_lo, oracle_hi):
                    failures.append(RejectionDetail(
                        code="ERR_CEGIS_SPEC_MISMATCH",
                        message=(
                            f"CEGIS FP16 spec oracle mismatch at vector {tv_idx} (x=0x{x_in:08x}): "
                            f"program=({got_lo:#x},{got_hi:#x}), oracle=({oracle_lo:#x},{oracle_hi:#x})"
                        ),
                        witness_index={"section": "witnesses", "vector_index": tv_idx},
                    ))
        elif "expected_u32" in tv:
            exp_u32 = tv["expected_u32"]
            if not _is_strict_int(exp_u32) or got_u32 != (exp_u32 & 0xFFFFFFFF):
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_EVAL_MISMATCH",
                    message=(
                        f"CEGIS witness eval mismatch at vector {tv_idx} (x=0x{x_in:08x}): "
                        f"got 0x{got_u32:08x}, expected 0x{exp_u32 & 0xFFFFFFFF:08x}"
                    ),
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
        elif "expected_lo_bv16" in tv and "expected_hi_bv16" in tv and bias_bv16 is not None:
            got_lo = _fp16_add_bv16(got_u32 & 0xFFFF, bias_bv16)
            got_hi = _fp16_add_bv16((got_u32 >> 16) & 0xFFFF, bias_bv16)
            if got_lo != tv["expected_lo_bv16"] or got_hi != tv["expected_hi_bv16"]:
                failures.append(RejectionDetail(
                    code="ERR_CEGIS_EVAL_MISMATCH",
                    message=(
                        f"CEGIS FP16 bias eval mismatch at vector {tv_idx}: "
                        f"got ({got_lo:#x}, {got_hi:#x}), expected ({tv['expected_lo_bv16']:#x}, {tv['expected_hi_bv16']:#x})"
                    ),
                    witness_index={"section": "witnesses", "vector_index": tv_idx},
                ))
        else:
            failures.append(RejectionDetail(
                code="ERR_CEGIS_WITNESS",
                message=f"cegis_witness.test_vectors[{tv_idx}] missing expected output",
                witness_index={"section": "witnesses", "vector_index": tv_idx},
            ))

    if spec_oracle is not None:
        _verify_cegis_symbolic_equiv(target_name, spec_oracle, insns, bias_bv16, failures)

    if bindings is not None and bindings.candidate_spv_bytes is not None:
        _verify_cegis_against_spv(insns, bindings.candidate_spv_bytes, failures)


def _verify_status_and_witnesses(
    status: Any,
    witness_kind: Any,
    witnesses: Any,
    partition_counts: dict[str, int],
    spec_id: Any,
    bindings: ArtifactBindings | None,
    failures: list[RejectionDetail],
) -> bool:
    """Validate status & witness taxonomy. Returns True iff taxonomy itself is consistent."""
    well_formed = True
    if status not in ALLOWED_STATUSES:
        failures.append(RejectionDetail(
            code="ERR_INVALID_STATUS",
            message=f"Invalid certificate status {status!r}; allowed: {sorted(ALLOWED_STATUSES)}",
            witness_index={"section": "status"},
        ))
        return False

    if not _check_dict_keys(
        witnesses,
        {"unresolved_items", "host_guards", "failure_reasons", "gf2_witness_ref"},
        ALLOWED_WITNESSES_KEYS,
        "witnesses",
        failures,
    ):
        if not isinstance(witnesses, dict):
            return False
        well_formed = False

    unresolved_items = witnesses.get("unresolved_items")
    host_guards = witnesses.get("host_guards")
    failure_reasons = witnesses.get("failure_reasons")
    gf2_ref = witnesses.get("gf2_witness_ref")

    for name, lst in (
        ("unresolved_items", unresolved_items),
        ("host_guards", host_guards),
        ("failure_reasons", failure_reasons),
    ):
        if not isinstance(lst, list):
            failures.append(RejectionDetail(
                code="ERR_SCHEMA_TYPE",
                message=f"witnesses.{name} must be a list",
                witness_index={"section": "witnesses", "field": name},
            ))
            return False

    if not isinstance(gf2_ref, str) or not gf2_ref.strip():
        failures.append(RejectionDetail(
            code="ERR_MISSING_WITNESS",
            message="witnesses.gf2_witness_ref must be a non-empty string",
            witness_index={"section": "witnesses", "field": "gf2_witness_ref"},
        ))
        well_formed = False

    if witness_kind in ("cegis", "combined"):
        if witnesses.get("cegis_witness") is None:
            failures.append(RejectionDetail(
                code="ERR_MISSING_WITNESS",
                message=f"witness_kind={witness_kind!r} requires witnesses.cegis_witness",
                witness_index={"section": "witnesses", "field": "cegis_witness"},
            ))
            well_formed = False
        else:
            _verify_cegis_witness(witnesses.get("cegis_witness"), spec_id, bindings, failures)
    elif witnesses.get("cegis_witness") is not None:
        _verify_cegis_witness(witnesses.get("cegis_witness"), spec_id, bindings, failures)

    n_unres_parts = partition_counts["unresolved"]
    n_fail_parts = partition_counts["failed"]
    n_guard_parts = partition_counts["host_guarded"]

    if status == "proved":
        if len(unresolved_items) > 0 or n_unres_parts > 0:
            failures.append(RejectionDetail(
                code="ERR_FORGED_PROVED_UNRESOLVED",
                message=(
                    f"Forged 'proved' status with {len(unresolved_items)} unresolved_items "
                    f"and {n_unres_parts} unresolved partitions"
                ),
                witness_index={
                    "section": "witnesses",
                    "unresolved_items": len(unresolved_items),
                    "unresolved_partitions": n_unres_parts,
                },
            ))
            well_formed = False
        if n_fail_parts > 0 or len(failure_reasons) > 0:
            failures.append(RejectionDetail(
                code="ERR_FORGED_PROVED_FAILED",
                message=f"Forged 'proved' status with {n_fail_parts} failed partitions / {len(failure_reasons)} failures",
                witness_index={"section": "witnesses", "failed_partitions": n_fail_parts},
            ))
            well_formed = False
        if n_guard_parts > 0:
            failures.append(RejectionDetail(
                code="ERR_FORGED_PROVED_HOST_GUARDED",
                message=f"Forged 'proved' status with {n_guard_parts} host_guarded partitions",
                witness_index={"section": "witnesses", "host_guarded_partitions": n_guard_parts},
            ))
            well_formed = False
    elif status == "host_guarded":
        if len(unresolved_items) > 0 or n_unres_parts > 0 or n_fail_parts > 0 or len(failure_reasons) > 0:
            failures.append(RejectionDetail(
                code="ERR_FORGED_GUARDED_UNRESOLVED",
                message="host_guarded status cannot carry unresolved or failed items/partitions",
                witness_index={"section": "witnesses"},
            ))
            well_formed = False
        if len(host_guards) == 0 or any(not isinstance(g, str) or not g.strip() for g in host_guards):
            failures.append(RejectionDetail(
                code="ERR_MISSING_HOST_GUARD",
                message="host_guarded status requires at least one non-empty witness in witnesses.host_guards",
                witness_index={"section": "witnesses", "field": "host_guards"},
            ))
            well_formed = False
    elif status == "unresolved":
        if len(unresolved_items) + n_unres_parts == 0:
            failures.append(RejectionDetail(
                code="ERR_STATUS_WITNESS_MISMATCH",
                message="unresolved status must name >= 1 unresolved item or partition",
                witness_index={"section": "witnesses"},
            ))
            well_formed = False
        failures.append(RejectionDetail(
            code="ERR_STATUS_UNRESOLVED",
            message="Certificate status is 'unresolved' (fail-closed rejection)",
            witness_index={"section": "status"},
        ))
    elif status == "failed":
        if len(failure_reasons) + n_fail_parts == 0:
            failures.append(RejectionDetail(
                code="ERR_STATUS_WITNESS_MISMATCH",
                message="failed status must name >= 1 failure reason or failed partition",
                witness_index={"section": "witnesses"},
            ))
            well_formed = False
        failures.append(RejectionDetail(
            code="ERR_STATUS_FAILED",
            message="Certificate status is 'failed' (fail-closed rejection)",
            witness_index={"section": "status"},
        ))

    return well_formed


def verify_certificate(
    cert: Any,
    bindings: ArtifactBindings | None = None,
    expected_profile: str | None = None,
) -> CheckVerdict:
    """
    Independently verify a serialized Sandrune proof certificate without Z3 or search.
    Fails closed on any schema, hash, GF(2), bit-partition, arithmetic, or witness flaw.
    """
    failures: list[RejectionDetail] = []
    if not isinstance(cert, dict):
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_TYPE",
            message=f"Certificate root must be a JSON object, got {type(cert).__name__}",
            witness_index={"section": "root"},
        ))
        return CheckVerdict(
            ok=False,
            well_formed=False,
            cert_id="",
            status="",
            target_profile="",
            rejection_codes=tuple(f.code for f in failures),
            failures=tuple(failures),
        )

    _scan_forbidden_keys(cert, "", failures)

    req_top = ALLOWED_TOP_LEVEL_KEYS - {"metadata"}
    _check_dict_keys(cert, req_top, ALLOWED_TOP_LEVEL_KEYS, "root", failures)

    if "metadata" in cert and not isinstance(cert["metadata"], dict):
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_TYPE",
            message="metadata must be a dict when present",
            witness_index={"section": "metadata"},
        ))

    schema_ver = cert.get("schema_version")
    if schema_ver != SCHEMA_VERSION:
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_VERSION",
            message=f"Unsupported schema_version {schema_ver!r}; expected {SCHEMA_VERSION!r}",
            witness_index={"section": "schema_version"},
        ))

    cert_id = cert.get("cert_id")
    if not isinstance(cert_id, str) or not cert_id.strip():
        failures.append(RejectionDetail(
            code="ERR_SCHEMA_TYPE",
            message="cert_id must be a non-empty string",
            witness_index={"section": "cert_id"},
        ))
        cert_id = ""

    witness_kind = cert.get("witness_kind")
    if witness_kind not in ALLOWED_WITNESS_KINDS:
        failures.append(RejectionDetail(
            code="ERR_INVALID_WITNESS_KIND",
            message=f"Invalid witness_kind {witness_kind!r}",
            witness_index={"section": "witness_kind"},
        ))

    target_profile = cert.get("target_profile")
    if not isinstance(target_profile, str):
        failures.append(RejectionDetail(
            code="ERR_UNKNOWN_TARGET_PROFILE",
            message="target_profile must be a string",
            witness_index={"section": "target_profile"},
        ))
        target_profile = ""

    effective_expected_profile = expected_profile or (bindings.target_profile if bindings else None)
    if effective_expected_profile is not None and target_profile != effective_expected_profile:
        failures.append(RejectionDetail(
            code="ERR_TARGET_PROFILE_MISMATCH",
            message=f"target_profile {target_profile!r} != expected {effective_expected_profile!r}",
            witness_index={"section": "target_profile"},
        ))

    status = cert.get("status")
    status_str = status if isinstance(status, str) else ""

    artifacts_obj = cert.get("artifacts")
    spec_id = artifacts_obj.get("spec_id") if isinstance(artifacts_obj, dict) else None
    _verify_artifacts(artifacts_obj, bindings, failures)
    _verify_gf2_layout(
        cert.get("gf2_layout"),
        require_full_rank=(status_str in ("proved", "host_guarded")),
        failures=failures,
    )
    d_lo, d_hi, demanded_mask, part_counts = _verify_bit_domain(cert.get("bit_domain"), failures)
    _verify_arithmetic_contract(
        cert.get("arithmetic_contract"),
        target_profile,
        d_lo,
        d_hi,
        demanded_mask,
        failures,
    )
    well_formed = _verify_status_and_witnesses(
        status,
        witness_kind,
        cert.get("witnesses"),
        part_counts,
        spec_id,
        bindings,
        failures,
    )

    dedup_codes = tuple(dict.fromkeys(f.code for f in failures))
    ok = (len(failures) == 0) and (status_str in ("proved", "host_guarded"))
    return CheckVerdict(
        ok=ok,
        well_formed=well_formed and not any(
            f.code in ("ERR_SCHEMA_TYPE", "ERR_MISSING_FIELD", "ERR_UNKNOWN_FIELD", "ERR_SCHEMA_VERSION", "ERR_AXIOM_FORGERY")
            for f in failures
        ),
        cert_id=cert_id,
        status=status_str,
        target_profile=target_profile,
        rejection_codes=dedup_codes,
        failures=tuple(failures),
        summary={
            "partitions": part_counts,
            "failure_count": len(failures),
        },
    )


def verify_certificate_file(
    cert_path: Path,
    bindings: ArtifactBindings | None = None,
    expected_profile: str | None = None,
) -> CheckVerdict:
    raw = cert_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    return verify_certificate(data, bindings=bindings, expected_profile=expected_profile)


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
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2))
    else:
        tag = "ACCEPT" if verdict.ok else "REJECT"
        print(f"[{tag}] {verdict.cert_id} status={verdict.status} profile={verdict.target_profile}")
        for f in verdict.failures:
            print(f"  - {f.code}: {f.message} {f.witness_index}")
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
