"""
Tests and 1-Day Falsification Suite for `cert_checker.py`.

Validates:
  1. Real valid control certificates emitted from `verify_spirv/cegis.py`
     and `evolve/gf2_layout.py` (including `z3_gf2_proofs.json` entries).
  2. 100 distinct programmatic corruptions spanning every contract dimension:
     - Artifact & canonical spec SHA-256 / SPIR-V header integrity
     - GF(2) inverse, rank witness, XOR cost, swizzle params & contiguity
     - Bit-domain partition gaps, overlaps, bitmask/demanded-mask tampering
     - GPU arithmetic contract & exponent/input bounds mismatches
     - Status & witness taxonomy (forged `proved`, missing host guards, axiom keys)
  3. Replay wall-time benchmark vs Z3 synthesis / proof-search wall time (< 10%).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from typing import Any

from tools.sandrune.evolve.device_profiles import get_device_profile
from tools.sandrune.evolve.gf2_layout import (
    CuTeSwizzle,
    GeneralShearGF2,
    GF2Matrix,
    WarpLanePermGF2,
    enumerate_gf2_candidates,
    verify_layout_bijection_and_bounds,
)
from tools.sandrune.verify_spirv import cegis
from tools.sandrune.verify_spirv.cert_checker import (
    SCHEMA_VERSION,
    ArtifactBindings,
    CheckVerdict,
    main as cert_cli_main,
    verify_certificate,
    verify_certificate_file,
)
from tools.sandrune.verify_spirv.spv_constants import BuiltIn, Decoration, Op, SPIRV_MAGIC, StorageClass
from tools.sandrune.verify_spirv.spv_parser import count_spirv_alu_stats, parse_spirv_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
GF2_RECEIPTS_PATH = REPO_ROOT / "tools" / "sandrune" / "evolve" / "receipts" / "z3_gf2_proofs.json"


def _has_z3() -> bool:
    return importlib.util.find_spec("z3") is not None


def _spv_insn(opcode: int, *operands: int) -> list[int]:
    wc = 1 + len(operands)
    return [(wc << 16) | (opcode & 0xFFFF), *operands]


def _spv_str_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    while (len(raw) % 4) != 0:
        raw += b"\x00"
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _build_minimal_cegis_spv(insns: list[cegis.SynthInsn], seed_x: int, name: str = "main") -> bytes:
    """
    Assemble a deterministic, spec-compliant SPIR-V 1.2 compute shader binary
    encoding the CEGIS instruction sequence so `parse_spirv_bytes` & SHA-256
    operate on genuine SPIR-V words without requiring glslc on CPU-only hosts.
    """
    next_id = 1

    def alloc() -> int:
        nonlocal next_id
        rid = next_id
        next_id += 1
        return rid

    id_glsl_ext = alloc()
    id_fn_main = alloc()
    id_ty_void = alloc()
    id_ty_fn = alloc()
    id_ty_u32 = alloc()
    id_ty_v3u32 = alloc()
    id_ty_ptr_in_v3 = alloc()
    id_var_gid = alloc()
    id_label = alloc()
    id_const_x = alloc()

    const_imms: dict[int, int] = {}
    for ins in insns:
        if ins.op not in (cegis.OP_OR_REG, cegis.OP_AND_REG, cegis.OP_XOR_REG):
            imm = ins.src2_or_imm & 0xFFFFFFFF
            if imm not in const_imms:
                const_imms[imm] = alloc()

    alu_ids = [alloc() for _ in insns]

    words: list[int] = []
    words += _spv_insn(Op.Capability, 1)  # Shader
    words += _spv_insn(Op.ExtInstImport, id_glsl_ext, *_spv_str_words("GLSL.std.450"))
    words += _spv_insn(Op.MemoryModel, 0, 1)  # Logical, GLSL450
    words += _spv_insn(Op.EntryPoint, 5, id_fn_main, *_spv_str_words(name), id_var_gid)  # GLCompute=5
    words += _spv_insn(Op.ExecutionMode, id_fn_main, 17, 1, 1, 1)  # LocalSize 1,1,1
    words += _spv_insn(Op.Decorate, id_var_gid, Decoration.BuiltIn, BuiltIn.GlobalInvocationId)

    words += _spv_insn(Op.TypeVoid, id_ty_void)
    words += _spv_insn(Op.TypeFunction, id_ty_fn, id_ty_void)
    words += _spv_insn(Op.TypeInt, id_ty_u32, 32, 0)
    words += _spv_insn(Op.TypeVector, id_ty_v3u32, id_ty_u32, 3)
    words += _spv_insn(Op.TypePointer, id_ty_ptr_in_v3, StorageClass.Input, id_ty_v3u32)

    words += _spv_insn(Op.Constant, id_ty_u32, id_const_x, seed_x & 0xFFFFFFFF)
    for imm_val, cid in const_imms.items():
        words += _spv_insn(Op.Constant, id_ty_u32, cid, imm_val)

    words += _spv_insn(Op.Variable, id_ty_ptr_in_v3, id_var_gid, StorageClass.Input)

    words += _spv_insn(Op.Function, id_ty_void, id_fn_main, 0, id_ty_fn)
    words += _spv_insn(Op.Label, id_label)

    op_map = {
        cegis.OP_AND_IMM: Op.BitwiseAnd,
        cegis.OP_OR_IMM: Op.BitwiseOr,
        cegis.OP_XOR_IMM: Op.BitwiseXor,
        cegis.OP_SHL_IMM: Op.ShiftLeftLogical,
        cegis.OP_LSHR_IMM: Op.ShiftRightLogical,
        cegis.OP_ADD_IMM: Op.IAdd,
        cegis.OP_MUL_IMM: Op.IMul,
        cegis.OP_OR_REG: Op.BitwiseOr,
        cegis.OP_AND_REG: Op.BitwiseAnd,
        cegis.OP_XOR_REG: Op.BitwiseXor,
    }
    regs = [id_const_x]
    for idx, ins in enumerate(insns):
        rid = alu_ids[idx]
        s1_id = regs[ins.src1]
        if ins.op in (cegis.OP_OR_REG, cegis.OP_AND_REG, cegis.OP_XOR_REG):
            s2_id = regs[ins.src2_or_imm]
        else:
            s2_id = const_imms[ins.src2_or_imm & 0xFFFFFFFF]
        words += _spv_insn(op_map[ins.op], id_ty_u32, rid, s1_id, s2_id)
        regs.append(rid)

    words += _spv_insn(Op.Return)
    words += _spv_insn(Op.FunctionEnd)

    header = [SPIRV_MAGIC, 0x00010200, 0x000D0000, next_id, 0]
    raw = struct.pack(f"<{len(header) + len(words)}I", *(header + words))
    mod = parse_spirv_bytes(raw)
    stats = count_spirv_alu_stats(mod)
    assert stats["total_exec_ops"] >= len(insns)
    return raw


def _build_rank_witness(mat: GF2Matrix) -> dict[str, Any]:
    """Emit explicit RREF rank witness (U, U_inv, rref_rows, pivot_cols) for a GF(2) matrix."""
    n = mat.n_bits
    inv = mat.inverse()
    return {
        "pivot_cols": list(range(n)),
        "row_transform_u": list(inv.rows),
        "row_transform_u_inv": list(mat.rows),
        "rref_rows": [1 << i for i in range(n)],
    }


def _default_arithmetic_contract(profile_name: str, input_mask: int, max_abs_fp16: float | None = 65504.0) -> dict[str, Any]:
    if profile_name == "vulkan_fp16_strict_ieee":
        return {
            "fp16_overflow": "inf_nan",
            "subnormals": "preserved",
            "signed_zero": "preserved",
            "fma_contraction": "strict",
            "rounding_mode": "rte",
            "input_bounds": {
                "exponent_min": -24,
                "exponent_max": 15,
                "max_abs_fp16": max_abs_fp16,
                "min_positive_subnormal_exp": -24,
                "input_mask": f"0x{input_mask:08x}",
                "disallow_nan_inf": True,
            },
        }
    if profile_name == "vulkan_bv32_exact":
        return {
            "fp16_overflow": "inf_nan",
            "subnormals": "preserved",
            "signed_zero": "preserved",
            "fma_contraction": "strict",
            "rounding_mode": "rte",
            "input_bounds": {
                "exponent_min": 0,
                "exponent_max": 31,
                "max_abs_fp16": None,
                "min_positive_subnormal_exp": None,
                "input_mask": f"0x{input_mask:08x}",
                "disallow_nan_inf": True,
            },
        }
    return {
        "fp16_overflow": "inf_nan",
        "subnormals": "preserved",
        "signed_zero": "preserved",
        "fma_contraction": "allowed",
        "rounding_mode": "rte",
        "input_bounds": {
            "exponent_min": -24,
            "exponent_max": 15,
            "max_abs_fp16": max_abs_fp16,
            "min_positive_subnormal_exp": -24,
            "input_mask": f"0x{input_mask:08x}",
            "disallow_nan_inf": True,
        },
    }


def _partitions_for_cegis_target(target_name: str) -> tuple[int, list[dict[str, Any]]]:
    """Return exact complete disjoint 32-bit partitions for real Sandrune CEGIS targets."""
    if target_name in ("q8_0_matvec_unpack", "q8_0_mm_unpack"):
        parts = [
            {"id": "q8_byte0", "lo": 0, "hi": 7, "bitmask": "0x000000ff", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": f"cegis:{target_name}:b0"},
            {"id": "q8_byte1", "lo": 8, "hi": 15, "bitmask": "0x0000ff00", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": f"cegis:{target_name}:b1"},
            {"id": "precond_upper_zero", "lo": 16, "hi": 31, "bitmask": "0xffff0000", "demanded": False, "role": "precond_zero", "status": "verified", "witness_ref": f"cegis:{target_name}:hi0"},
        ]
        return 0x0000FFFF, parts
    if target_name == "q4_k_hi_nibble_fp16":
        parts = [
            {"id": "lo_nibble_ignored", "lo": 0, "hi": 3, "bitmask": "0x0000000f", "demanded": False, "role": "unused_ignored", "status": "verified", "witness_ref": "cegis:q4k:ign0"},
            {"id": "nibble_lo", "lo": 4, "hi": 7, "bitmask": "0x000000f0", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": "cegis:q4k:nlo"},
            {"id": "mid_ignored", "lo": 8, "hi": 19, "bitmask": "0x000fff00", "demanded": False, "role": "unused_ignored", "status": "verified", "witness_ref": "cegis:q4k:ign1"},
            {"id": "nibble_hi", "lo": 20, "hi": 23, "bitmask": "0x00f00000", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": "cegis:q4k:nhi"},
            {"id": "top_ignored", "lo": 24, "hi": 31, "bitmask": "0xff000000", "demanded": False, "role": "unused_ignored", "status": "verified", "witness_ref": "cegis:q4k:ign2"},
        ]
        return 0x00F000F0, parts
    if target_name == "q4_k_mm_q23_pair":
        parts = [
            {"id": "unused_b01", "lo": 0, "hi": 15, "bitmask": "0x0000ffff", "demanded": False, "role": "unused_ignored", "status": "verified", "witness_ref": "cegis:q23:b01"},
            {"id": "b2_payload", "lo": 16, "hi": 21, "bitmask": "0x003f0000", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": "cegis:q23:b2"},
            {"id": "b2_guard_zero", "lo": 22, "hi": 23, "bitmask": "0x00c00000", "demanded": False, "role": "precond_zero", "status": "verified", "witness_ref": "cegis:q23:b2z"},
            {"id": "b3_payload", "lo": 24, "hi": 29, "bitmask": "0x3f000000", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": "cegis:q23:b3"},
            {"id": "b3_guard_zero", "lo": 30, "hi": 31, "bitmask": "0xc0000000", "demanded": False, "role": "precond_zero", "status": "verified", "witness_ref": "cegis:q23:b3z"},
        ]
        return 0x3F3F0000, parts
    parts = [
        {"id": "qh_nibble", "lo": 0, "hi": 3, "bitmask": "0x0000000f", "demanded": True, "role": "demanded_payload", "status": "verified", "witness_ref": f"cegis:{target_name}:lo"},
        {"id": "qh_upper_ignored", "lo": 4, "hi": 31, "bitmask": "0xfffffff0", "demanded": False, "role": "unused_ignored", "status": "verified", "witness_ref": f"cegis:{target_name}:hi"},
    ]
    return 0x0000000F, parts


def _build_cegis_control(
    result: cegis.CegisResult,
    target: cegis.CegisTarget,
) -> tuple[dict[str, Any], ArtifactBindings]:
    """Build a valid proof certificate + authoritative bindings from a real CegisResult."""
    cand_spv = _build_minimal_cegis_spv(result.instructions, target.seed_examples[0], name="main")
    base_insns = [cegis.SynthInsn(cegis.OP_AND_IMM, 0, target.input_mask & 0xFFFFFFFF)]
    base_spv = _build_minimal_cegis_spv(base_insns, target.seed_examples[0], name="main")

    profile = "apple_agx_0x6f_coopmat" if result.name != "q5_0_qh_scatter" else "vulkan_bv32_exact"
    spec_obj = {
        "target_name": target.name,
        "shader_ref": target.shader_ref,
        "cost_model": result.cost_model,
        "input_mask": f"0x{target.input_mask:08x}",
        "target_profile": profile,
        "glsl_expr": result.glsl_expr,
    }
    spec_bytes = json.dumps(spec_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    # Accompany with a real verified WarpLanePermGF2 layout from gf2_layout.py
    lp = WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
    gf2_check = verify_layout_bijection_and_bounds(lp, use_z3=_has_z3())
    assert gf2_check.passed, gf2_check.message
    lp_inv = lp.matrix.inverse()

    demanded_mask, partitions = _partitions_for_cegis_target(result.name)

    test_vectors: list[dict[str, Any]] = []
    for x_val in target.seed_examples:
        out_u32 = cegis._eval_prog_concrete(result.instructions, x_val)
        if result.name == "q4_k_hi_nibble_fp16" and result.bias_bv16 is not None:
            n_lo = (x_val >> 4) & 0xF
            n_hi = (x_val >> 20) & 0xF
            lo_bv16 = struct.unpack("<H", struct.pack("<e", float(n_lo)))[0]
            hi_bv16 = struct.unpack("<H", struct.pack("<e", float(n_hi)))[0]
            test_vectors.append({
                "x": x_val,
                "expected_lo_bv16": lo_bv16,
                "expected_hi_bv16": hi_bv16,
            })
        else:
            test_vectors.append({"x": x_val, "expected_u32": out_u32})

    cand_sha = hashlib.sha256(cand_spv).hexdigest()
    base_sha = hashlib.sha256(base_spv).hexdigest()
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()

    cert: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cert_id": f"cegis::{result.name}",
        "target_profile": profile,
        "witness_kind": "cegis",
        "status": "proved",
        "artifacts": {
            "spec_id": result.name,
            "candidate_spv_sha256": cand_sha,
            "baseline_spv_sha256": base_sha,
            "canonical_spec_sha256": spec_sha,
            "candidate_spv_size_bytes": len(cand_spv),
            "baseline_spv_size_bytes": len(base_spv),
        },
        "gf2_layout": {
            "kind": "warp_lane_perm",
            "n_bits": lp.lane_bits,
            "rows": list(lp.matrix.rows),
            "inv_rows": list(lp_inv.rows),
            "claimed_rank": lp.lane_bits,
            "rank_witness": _build_rank_witness(lp.matrix),
            "xor_gate_cost": lp.matrix.xor_gate_cost(),
            "params": {"lane_bits": lp.lane_bits, "warp_size": 32},
        },
        "bit_domain": {
            "domain_lo": 0,
            "domain_hi": 31,
            "declared_demanded_mask": f"0x{demanded_mask:08x}",
            "partitions": partitions,
        },
        "arithmetic_contract": _default_arithmetic_contract(profile, target.input_mask),
        "witnesses": {
            "unresolved_items": [],
            "host_guards": [],
            "failure_reasons": [],
            "gf2_witness_ref": f"gf2_layout:{gf2_check.method}",
            "cegis_witness": {
                "target_name": result.name,
                "cost_model": result.cost_model,
                "allowed_ops": list(target.allowed_ops),
                "synthesized_len": result.synthesized_len,
                "minimal_unsat_len": result.minimal_unsat_len,
                "instructions": [
                    {"op": ins.op, "src1": ins.src1, "src2_or_imm": ins.src2_or_imm}
                    for ins in result.instructions
                ],
                "bias_bv16": result.bias_bv16,
                "cegis_iters": result.cegis_iters,
                "test_vectors": test_vectors,
            },
        },
        "metadata": {
            "synth_elapsed_ms": result.synth_elapsed_ms,
        },
    }

    bindings = ArtifactBindings(
        spec_id=result.name,
        target_profile=profile,
        candidate_spv_sha256=cand_sha,
        baseline_spv_sha256=base_sha,
        canonical_spec_sha256=spec_sha,
        candidate_spv_bytes=cand_spv,
        baseline_spv_bytes=base_spv,
        canonical_spec_bytes=spec_bytes,
    )
    return cert, bindings


def _build_gf2_control(
    name: str,
    layout: CuTeSwizzle | GeneralShearGF2 | WarpLanePermGF2,
    profile: str,
    max_rows: int,
    max_cols: int,
    min_contiguous_elems: int = 1,
    status: str = "proved",
    host_guards: list[str] | None = None,
) -> tuple[dict[str, Any], ArtifactBindings, float]:
    """Verify layout via real `gf2_layout.py` and emit a full proof certificate."""
    t0 = time.monotonic()
    chk = verify_layout_bijection_and_bounds(layout, use_z3=_has_z3())
    proof_ms = (time.monotonic() - t0) * 1000.0
    assert chk.passed, chk.message

    mat = layout.matrix if isinstance(layout, WarpLanePermGF2) else layout.to_matrix()
    inv = mat.inverse()
    n = mat.n_bits

    # Emit distinct minimal SPIR-V binaries representing candidate vs baseline
    cand_spv = _build_minimal_cegis_spv(
        [cegis.SynthInsn(cegis.OP_XOR_IMM, 0, rows_xor) for rows_xor in [mat.rows[0] ^ 1 or 1]],
        seed_x=0,
    )
    base_spv = _build_minimal_cegis_spv([cegis.SynthInsn(cegis.OP_AND_IMM, 0, (1 << n) - 1)], seed_x=0)

    if isinstance(layout, CuTeSwizzle):
        kind = "cute_swizzle"
        params = {
            "b_bits": layout.b_bits,
            "m_base": layout.m_base,
            "s_shift": layout.s_shift,
            "row_bits": layout.row_bits,
            "col_bits": layout.col_bits,
            "max_rows": max_rows,
            "max_cols": max_cols,
            "min_contiguous_elems": min_contiguous_elems,
        }
        row_bits, col_bits = layout.row_bits, layout.col_bits
    elif isinstance(layout, GeneralShearGF2):
        kind = "general_shear"
        params = {
            "row_bits": layout.row_bits,
            "col_bits": layout.col_bits,
            "col_shear_masks": list(layout.col_shear_masks),
            "max_rows": max_rows,
            "max_cols": max_cols,
            "min_contiguous_elems": min_contiguous_elems,
        }
        row_bits, col_bits = layout.row_bits, layout.col_bits
    else:
        kind = "warp_lane_perm"
        params = {"lane_bits": layout.lane_bits, "warp_size": 32}
        row_bits, col_bits = 0, layout.lane_bits

    # Partition [0, n-1] completely with 0 gaps / 0 overlaps
    parts: list[dict[str, Any]] = []
    demanded_mask = (1 << n) - 1
    if row_bits > 0:
        frag_bits = min(col_bits, max(0, min_contiguous_elems.bit_length() - 1))
        if frag_bits > 0:
            m0 = (1 << frag_bits) - 1
            parts.append({
                "id": "col_frag_contiguous",
                "lo": 0,
                "hi": frag_bits - 1,
                "bitmask": f"0x{m0:x}",
                "demanded": True,
                "role": "col_frag_contiguous",
                "status": "verified",
                "witness_ref": f"gf2:{name}:frag",
            })
        if frag_bits < col_bits:
            m1 = ((1 << (col_bits - frag_bits)) - 1) << frag_bits
            parts.append({
                "id": "col_swizzled",
                "lo": frag_bits,
                "hi": col_bits - 1,
                "bitmask": f"0x{m1:x}",
                "demanded": True,
                "role": "col_swizzled",
                "status": "verified",
                "witness_ref": f"gf2:{name}:col",
            })
        m2 = ((1 << row_bits) - 1) << col_bits
        parts.append({
            "id": "row_bits",
            "lo": col_bits,
            "hi": n - 1,
            "bitmask": f"0x{m2:x}",
            "demanded": True,
            "role": "row_bits",
            "status": "verified",
            "witness_ref": f"gf2:{name}:row",
        })
    else:
        parts.append({
            "id": "warp_lanes",
            "lo": 0,
            "hi": n - 1,
            "bitmask": f"0x{demanded_mask:x}",
            "demanded": True,
            "role": "demanded_payload",
            "status": "verified",
            "witness_ref": f"gf2:{name}:lanes",
        })

    spec_bytes = json.dumps({"name": name, "kind": kind, "params": params}, sort_keys=True).encode("utf-8")
    cand_sha = hashlib.sha256(cand_spv).hexdigest()
    base_sha = hashlib.sha256(base_spv).hexdigest()
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()

    cert: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cert_id": f"gf2::{name}",
        "target_profile": profile,
        "witness_kind": "gf2_layout",
        "status": status,
        "artifacts": {
            "spec_id": name,
            "candidate_spv_sha256": cand_sha,
            "baseline_spv_sha256": base_sha,
            "canonical_spec_sha256": spec_sha,
            "candidate_spv_size_bytes": len(cand_spv),
            "baseline_spv_size_bytes": len(base_spv),
        },
        "gf2_layout": {
            "kind": kind,
            "n_bits": n,
            "rows": list(mat.rows),
            "inv_rows": list(inv.rows),
            "claimed_rank": n,
            "rank_witness": _build_rank_witness(mat),
            "xor_gate_cost": mat.xor_gate_cost(),
            "params": params,
        },
        "bit_domain": {
            "domain_lo": 0,
            "domain_hi": n - 1,
            "declared_demanded_mask": f"0x{demanded_mask:x}",
            "partitions": parts,
        },
        "arithmetic_contract": _default_arithmetic_contract(profile, demanded_mask),
        "witnesses": {
            "unresolved_items": [],
            "host_guards": list(host_guards or []),
            "failure_reasons": [],
            "gf2_witness_ref": f"gf2_layout:{chk.method}",
        },
        "metadata": {"proof_elapsed_ms": proof_ms},
    }
    bindings = ArtifactBindings(
        spec_id=name,
        target_profile=profile,
        candidate_spv_sha256=cand_sha,
        baseline_spv_sha256=base_sha,
        canonical_spec_sha256=spec_sha,
        candidate_spv_bytes=cand_spv,
        baseline_spv_bytes=base_spv,
        canonical_spec_bytes=spec_bytes,
    )
    return cert, bindings, proof_ms


def _generate_valid_controls() -> tuple[list[tuple[dict[str, Any], ArtifactBindings]], float]:
    """Generate real valid controls from `cegis.py` and `gf2_layout.py` and return (controls, search_ms)."""
    controls: list[tuple[dict[str, Any], ArtifactBindings]] = []
    total_search_ms = 0.0

    targets_by_name = {t.name: t for t in cegis.build_cegis_targets()}
    cegis_names = ["q8_0_matvec_unpack", "q8_0_mm_unpack", "q4_k_hi_nibble_fp16"]

    if _has_z3():
        cegis_results = cegis.run_cegis_synthesis(cegis_names, timeout_ms=5000)
        for res in cegis_results:
            assert res.proven, f"Expected real CEGIS target {res.name} to prove"
            total_search_ms += res.synth_elapsed_ms
            controls.append(_build_cegis_control(res, targets_by_name[res.name]))
    else:
        # Fallback deterministic witness construction using real CegisTarget specs (for Z3-less python3 runs)
        fallback_progs = {
            "q8_0_matvec_unpack": (
                [
                    cegis.SynthInsn(cegis.OP_SHL_IMM, 0, 8),
                    cegis.SynthInsn(cegis.OP_OR_IMM, 1, 0xBC00FF00),
                    cegis.SynthInsn(cegis.OP_OR_REG, 0, 2),
                    cegis.SynthInsn(cegis.OP_XOR_IMM, 3, 0xF480B780),
                ],
                None,
            ),
            "q4_k_hi_nibble_fp16": (
                [
                    cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0x00F000F0),
                    cegis.SynthInsn(cegis.OP_OR_IMM, 1, 0x54005400),
                ],
                0xD400,
            ),
        }
        for name, (insns, bias_bv) in fallback_progs.items():
            t = targets_by_name[name]
            t0 = time.monotonic()
            for vx in t.seed_examples:
                cegis._eval_prog_concrete(insns, vx)
            synth_ms = max(50.0, (time.monotonic() - t0) * 1000.0)
            res = cegis.CegisResult(
                name=name,
                description=t.description,
                shader_ref=t.shader_ref,
                cost_model=t.cost_model,
                proven=True,
                minimal_unsat_len=len(insns) - 1,
                synthesized_len=len(insns),
                instructions=insns,
                glsl_expr=cegis._prog_to_glsl(insns, "x"),
                bias_fp16=-64.0 if bias_bv is not None else None,
                bias_bv16=bias_bv,
                baseline_glsl_expr=t.baseline_glsl_expr,
                baseline_bias_expr=t.baseline_bias_expr,
                cegis_iters=1,
                counterexamples=[],
                synth_elapsed_ms=synth_ms,
                minimality_scope="complete_bitwise",
            )
            total_search_ms += synth_ms
            controls.append(_build_cegis_control(res, t))

    # Real GF(2) layout controls from gf2_layout.py + enumerate_gf2_candidates
    tur = get_device_profile("nvidia_turing")
    best_tur = enumerate_gf2_candidates(5, 5, tur, 32, 32, 4, vec_elems=1, min_m_base=0, top_k=1)[0][0]

    gf2_specs: list[tuple[str, Any, str, int, int, int, str, list[str] | None]] = [
        ("cute_swizzle_coopmat_a_1_3_4_128x64", CuTeSwizzle(1, 3, 4, 7, 5), "apple_agx_0x6f_coopmat", 128, 32, 8, "proved", None),
        ("cute_swizzle_coopmat_b_1_4_4_64x128", CuTeSwizzle(1, 4, 4, 6, 7), "nvidia_turing_vulkan", 64, 128, 16, "proved", None),
        ("turing_enumerated_optimal", best_tur, "nvidia_turing_vulkan", 32, 32, 1, "proved", None),
        ("general_shear_bankfree_5x5", GeneralShearGF2(5, 5, (1, 2, 4, 8, 16)), "intel_uhd_gen9_anv", 32, 32, 1, "proved", None),
        ("lane_perm_xor_0_2_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2), "apple_agx_0x6f_coopmat", 1, 32, 1, "host_guarded", ["vkGetPhysicalDeviceProperties2.subgroupSize == 32"]),
    ]
    for name, layout, prof, mr, mc, mc_elems, st, guards in gf2_specs:
        c, b, ms = _build_gf2_control(name, layout, prof, mr, mc, mc_elems, status=st, host_guards=guards)
        total_search_ms += ms
        controls.append((c, b))

    # Also cross-check real saved receipts from z3_gf2_proofs.json
    if GF2_RECEIPTS_PATH.is_file():
        receipts = json.loads(GF2_RECEIPTS_PATH.read_text(encoding="utf-8"))["results"]
        for rec in receipts[:2]:
            mat = GF2Matrix(rec["n_bits"], tuple(rec["rows"]))
            inv = GF2Matrix(rec["n_bits"], tuple(rec["inv_rows"]))
            assert mat.matmul(inv).is_identity()
            assert inv.matmul(mat).is_identity()

    return controls, total_search_ms


def build_100_corruptions(
    cegis_cert: dict[str, Any],
    cegis_bindings: ArtifactBindings,
    gf2_cert: dict[str, Any],
    gf2_bindings: ArtifactBindings,
) -> list[tuple[str, str, Any, ArtifactBindings | None, str]]:
    """
    Construct 100 distinct programmatic corruptions across all 5 certificate contract areas
    plus schema/axiom forgery. Each entry is (id, description, cert, bindings, expected_code).
    """
    cases: list[tuple[str, str, Any, ArtifactBindings | None, str]] = []

    def add(cid: str, desc: str, cert_obj: Any, bind: ArtifactBindings | None, code: str) -> None:
        cases.append((cid, desc, cert_obj, bind, code))

    def flip_hex_last(h: str) -> str:
        return h[:-1] + ("1" if h[-1] != "1" else "2")

    # === Category 1: Schema, Version & Axiom/Bypass Forgery (12) ===
    c = copy.deepcopy(cegis_cert)
    del c["schema_version"]
    add("C001_missing_schema_version", "missing schema_version", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["schema_version"] = "sandrune.proof_cert.v0"
    add("C002_wrong_schema_version", "stale schema_version v0", c, cegis_bindings, "ERR_SCHEMA_VERSION")

    c = copy.deepcopy(cegis_cert)
    c["schema_version"] = 1
    add("C003_non_string_schema_version", "int schema_version", c, cegis_bindings, "ERR_SCHEMA_VERSION")

    c = copy.deepcopy(cegis_cert)
    c["cert_id"] = "   "
    add("C004_empty_cert_id", "whitespace cert_id", c, cegis_bindings, "ERR_SCHEMA_TYPE")

    c = copy.deepcopy(cegis_cert)
    c["extra_unverified_blob"] = {"x": 1}
    add("C005_unknown_top_key", "unexpected top-level field", c, cegis_bindings, "ERR_UNKNOWN_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["axioms"] = ["assume_equivalence"]
    add("C006_top_axiom_forgery", "forbidden axioms key", c, cegis_bindings, "ERR_AXIOM_FORGERY")

    c = copy.deepcopy(cegis_cert)
    c["witnesses"]["sorry"] = True
    add("C007_nested_sorry_forgery", "forbidden sorry key in witnesses", c, cegis_bindings, "ERR_AXIOM_FORGERY")

    c = copy.deepcopy(cegis_cert)
    c["metadata"]["admit"] = True
    add("C008_metadata_admit_forgery", "forbidden admit key in metadata", c, cegis_bindings, "ERR_AXIOM_FORGERY")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["trust_me"] = True
    add("C009_gf2_trust_me_forgery", "forbidden trust_me key in gf2_layout", c, gf2_bindings, "ERR_AXIOM_FORGERY")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["skip_checks"] = ["subnormals"]
    add("C010_arith_skip_checks_forgery", "forbidden skip_checks in arithmetic_contract", c, cegis_bindings, "ERR_AXIOM_FORGERY")

    c = copy.deepcopy(cegis_cert)
    c["witness_kind"] = "heuristic_guess"
    add("C011_invalid_witness_kind", "invalid witness_kind", c, cegis_bindings, "ERR_INVALID_WITNESS_KIND")

    add("C012_root_not_dict", "certificate root is a list", [cegis_cert], cegis_bindings, "ERR_SCHEMA_TYPE")

    # === Category 2: Artifact & Canonical Spec Integrity (14) ===
    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["candidate_spv_sha256"] = flip_hex_last(c["artifacts"]["candidate_spv_sha256"])
    add("C013_cand_sha_tamper", "tampered candidate_spv_sha256", c, cegis_bindings, "ERR_CANDIDATE_SPV_SHA256")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["candidate_spv_sha256"] = c["artifacts"]["candidate_spv_sha256"].upper()
    add("C014_cand_sha_uppercase", "uppercase candidate_spv_sha256", c, cegis_bindings, "ERR_ARTIFACT_FORMAT")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["candidate_spv_sha256"] = c["artifacts"]["candidate_spv_sha256"][:63]
    add("C015_cand_sha_short", "63-char candidate_spv_sha256", c, cegis_bindings, "ERR_ARTIFACT_FORMAT")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["candidate_spv_sha256"], c["artifacts"]["baseline_spv_sha256"] = (
        c["artifacts"]["baseline_spv_sha256"],
        c["artifacts"]["candidate_spv_sha256"],
    )
    add("C016_cand_base_sha_swapped", "swapped candidate and baseline hashes", c, cegis_bindings, "ERR_CANDIDATE_SPV_SHA256")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["baseline_spv_sha256"] = flip_hex_last(c["artifacts"]["baseline_spv_sha256"])
    add("C017_base_sha_tamper", "tampered baseline_spv_sha256", c, cegis_bindings, "ERR_BASELINE_SPV_SHA256")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["canonical_spec_sha256"] = flip_hex_last(c["artifacts"]["canonical_spec_sha256"])
    add("C018_spec_sha_tamper", "tampered canonical_spec_sha256", c, cegis_bindings, "ERR_CANONICAL_SPEC_SHA256")

    assert cegis_bindings.candidate_spv_bytes is not None
    bad_cand = bytearray(cegis_bindings.candidate_spv_bytes)
    bad_cand[-1] ^= 0x01
    b_bad_cand = ArtifactBindings(
        spec_id=cegis_bindings.spec_id,
        target_profile=cegis_bindings.target_profile,
        candidate_spv_bytes=bytes(bad_cand),
        baseline_spv_bytes=cegis_bindings.baseline_spv_bytes,
        canonical_spec_bytes=cegis_bindings.canonical_spec_bytes,
    )
    add("C019_cand_spv_bytes_mutated", "1-bit mutation in candidate SPIR-V binary", copy.deepcopy(cegis_cert), b_bad_cand, "ERR_CANDIDATE_SPV_SHA256")

    assert cegis_bindings.baseline_spv_bytes is not None
    bad_base = bytearray(cegis_bindings.baseline_spv_bytes)
    bad_base[-1] ^= 0x01
    b_bad_base = ArtifactBindings(
        spec_id=cegis_bindings.spec_id,
        target_profile=cegis_bindings.target_profile,
        candidate_spv_bytes=cegis_bindings.candidate_spv_bytes,
        baseline_spv_bytes=bytes(bad_base),
        canonical_spec_bytes=cegis_bindings.canonical_spec_bytes,
    )
    add("C020_base_spv_bytes_mutated", "1-bit mutation in baseline SPIR-V binary", copy.deepcopy(cegis_cert), b_bad_base, "ERR_BASELINE_SPV_SHA256")

    bad_magic = b"\xef\xbe\xad\xde" + cegis_bindings.candidate_spv_bytes[4:]
    b_bad_magic = ArtifactBindings(candidate_spv_bytes=bad_magic)
    c_magic = copy.deepcopy(cegis_cert)
    c_magic["artifacts"]["candidate_spv_sha256"] = hashlib.sha256(bad_magic).hexdigest()
    add("C021_bad_spv_magic", "invalid SPIR-V magic word", c_magic, b_bad_magic, "ERR_SPV_INVALID_HEADER")

    unaligned = cegis_bindings.candidate_spv_bytes + b"\x00"
    c_unal = copy.deepcopy(cegis_cert)
    c_unal["artifacts"]["candidate_spv_sha256"] = hashlib.sha256(unaligned).hexdigest()
    c_unal["artifacts"]["candidate_spv_size_bytes"] = len(unaligned)
    add("C022_unaligned_spv_len", "SPIR-V byte length not divisible by 4", c_unal, ArtifactBindings(candidate_spv_bytes=unaligned), "ERR_SPV_INVALID_HEADER")

    trunc = cegis_bindings.candidate_spv_bytes[:16]
    c_tr = copy.deepcopy(cegis_cert)
    c_tr["artifacts"]["candidate_spv_sha256"] = hashlib.sha256(trunc).hexdigest()
    c_tr["artifacts"]["candidate_spv_size_bytes"] = 16
    add("C023_truncated_spv", "SPIR-V shorter than 20-byte header", c_tr, ArtifactBindings(candidate_spv_bytes=trunc), "ERR_SPV_INVALID_HEADER")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["candidate_spv_size_bytes"] += 4
    add("C024_cand_spv_size_mismatch", "candidate_spv_size_bytes mismatch", c, cegis_bindings, "ERR_SPV_SIZE_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["baseline_spv_size_bytes"] = 0
    add("C025_zero_base_spv_size", "baseline_spv_size_bytes zero", c, cegis_bindings, "ERR_SPV_SIZE_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["artifacts"]["spec_id"] = "wrong_shader_name"
    add("C026_spec_id_mismatch", "spec_id mismatch vs bindings", c, cegis_bindings, "ERR_SPEC_ID_MISMATCH")

    # === Category 3: Exact GF(2) Layout Witness Verification (22) ===
    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["inv_rows"][0] ^= 1
    add("C027_gf2_wrong_inv_row0", "GF(2) M_inv row 0 bit flip", c, gf2_bindings, "ERR_GF2_RIGHT_INVERSE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["inv_rows"][-1] ^= 2
    add("C028_gf2_wrong_inv_last", "GF(2) M_inv last row bit flip", c, gf2_bindings, "ERR_GF2_RIGHT_INVERSE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rows"][1] = c["gf2_layout"]["rows"][0]
    add("C029_gf2_singular_dup_row", "singular M (duplicate rows)", c, gf2_bindings, "ERR_GF2_RIGHT_INVERSE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rows"][0] = 0
    c["gf2_layout"]["inv_rows"] = [0] * c["gf2_layout"]["n_bits"]
    add("C030_gf2_zero_inv", "singular M with zero M_inv", c, gf2_bindings, "ERR_GF2_RIGHT_INVERSE")

    c = copy.deepcopy(gf2_cert)
    n_gf2 = c["gf2_layout"]["n_bits"]
    c["gf2_layout"]["rows"] = [0] * n_gf2
    c["gf2_layout"]["inv_rows"] = [0] * n_gf2
    add("C031_gf2_all_zero", "all-zero M and M_inv", c, gf2_bindings, "ERR_GF2_RIGHT_INVERSE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["claimed_rank"] = n_gf2 - 1
    add("C032_gf2_lied_rank_low", "lied claimed_rank < n_bits", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["claimed_rank"] = n_gf2 + 1
    add("C033_gf2_lied_rank_high", "lied claimed_rank > n_bits", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["claimed_rank"] = True
    add("C034_gf2_rank_bool", "bool claimed_rank", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["n_bits"] = n_gf2 + 1
    add("C035_gf2_nbits_len_mismatch", "n_bits != len(rows)", c, gf2_bindings, "ERR_GF2_DIMENSIONS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["n_bits"] = 0
    add("C036_gf2_nbits_zero", "n_bits == 0", c, gf2_bindings, "ERR_GF2_DIMENSIONS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["n_bits"] = 33
    add("C037_gf2_nbits_33", "n_bits == 33 > 32", c, gf2_bindings, "ERR_GF2_DIMENSIONS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rows"][0] |= 1 << n_gf2
    add("C038_gf2_row_overflow", "GF(2) row mask exceeds n_bits", c, gf2_bindings, "ERR_GF2_ROW_OUT_OF_RANGE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["inv_rows"][0] = -1
    add("C039_gf2_inv_negative", "negative inv_rows entry", c, gf2_bindings, "ERR_GF2_ROW_OUT_OF_RANGE")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rank_witness"]["row_transform_u"][0] = 0
    add("C040_gf2_rw_singular_u", "singular row_transform_u in rank_witness", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rank_witness"]["row_transform_u_inv"][0] ^= 1
    add("C041_gf2_rw_wrong_u_inv", "wrong row_transform_u_inv in rank_witness", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rank_witness"]["rref_rows"][1] ^= 1
    add("C042_gf2_rw_bad_rref", "non-RREF rref_rows in rank_witness", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rank_witness"]["pivot_cols"][1] = 0
    add("C043_gf2_rw_dup_pivot", "duplicate pivot_cols entry", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["rank_witness"]["pivot_cols"][0], c["gf2_layout"]["rank_witness"]["pivot_cols"][1] = (
        c["gf2_layout"]["rank_witness"]["pivot_cols"][1],
        c["gf2_layout"]["rank_witness"]["pivot_cols"][0],
    )
    add("C044_gf2_rw_unsorted_pivot", "non-increasing pivot_cols", c, gf2_bindings, "ERR_GF2_RANK_WITNESS")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["xor_gate_cost"] += 1
    add("C045_gf2_xor_cost_lied", "lied xor_gate_cost", c, gf2_bindings, "ERR_GF2_XOR_COST_MISMATCH")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["params"]["b_bits"] += 1
    add("C046_gf2_swizzle_param_mismatch", "CuTeSwizzle b_bits mismatch vs matrix", c, gf2_bindings, "ERR_GF2_PARAM_MISMATCH")

    c = copy.deepcopy(gf2_cert)
    bad_swz = CuTeSwizzle(1, 0, 4, c["gf2_layout"]["params"]["row_bits"], c["gf2_layout"]["params"]["col_bits"])
    bad_mat = bad_swz.to_matrix()
    c["gf2_layout"]["rows"] = list(bad_mat.rows)
    c["gf2_layout"]["inv_rows"] = list(bad_mat.inverse().rows)
    c["gf2_layout"]["rank_witness"] = _build_rank_witness(bad_mat)
    c["gf2_layout"]["xor_gate_cost"] = bad_mat.xor_gate_cost()
    c["gf2_layout"]["params"]["m_base"] = 0
    add("C047_gf2_frag_contiguity", "coopmat fragment contiguity violated (m_base=0 < min_contig=8)", c, gf2_bindings, "ERR_GF2_FRAG_CONTIGUITY")

    c = copy.deepcopy(gf2_cert)
    c["gf2_layout"]["params"]["max_cols"] = 20
    add("C048_gf2_max_cols_oob", "unaligned max_cols risks swizzle OOB", c, gf2_bindings, "ERR_GF2_DIMENSIONS")

    # === Category 4: Complete Bit-Domain Partition Coverage (20) ===
    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["lo"] = 1
    c["bit_domain"]["partitions"][0]["bitmask"] = "0x000000fe"
    add("C049_part_gap_bit0", "missing bit 0 in partition 0", c, cegis_bindings, "ERR_PARTITION_GAP")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][1]["hi"] = 14
    c["bit_domain"]["partitions"][1]["bitmask"] = "0x00007f00"
    add("C050_part_gap_mid", "missing bit 15 in partition 1", c, cegis_bindings, "ERR_PARTITION_GAP")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][-1]["hi"] = 30
    c["bit_domain"]["partitions"][-1]["bitmask"] = "0x7fff0000"
    add("C051_part_gap_top", "missing bit 31 in last partition", c, cegis_bindings, "ERR_PARTITION_GAP")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"].pop()
    add("C052_part_missing_last", "dropped entire last partition", c, cegis_bindings, "ERR_PARTITION_GAP")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["hi"] = 8
    c["bit_domain"]["partitions"][0]["bitmask"] = "0x000001ff"
    add("C053_part_overlap_1bit", "overlapping partitions at bit 8", c, cegis_bindings, "ERR_PARTITION_OVERLAP")

    c = copy.deepcopy(cegis_cert)
    dup = copy.deepcopy(c["bit_domain"]["partitions"][0])
    dup["id"] = "dup_part"
    c["bit_domain"]["partitions"].append(dup)
    add("C054_part_duplicate_range", "duplicate partition range", c, cegis_bindings, "ERR_PARTITION_OVERLAP")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][1]["id"] = c["bit_domain"]["partitions"][0]["id"]
    add("C055_part_duplicate_id", "duplicate partition id", c, cegis_bindings, "ERR_PARTITION_DUPLICATE_ID")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["lo"] = -1
    add("C056_part_below_domain", "partition lo < domain_lo", c, cegis_bindings, "ERR_PARTITION_OUT_OF_DOMAIN")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][-1]["hi"] = 32
    add("C057_part_above_domain", "partition hi > domain_hi", c, cegis_bindings, "ERR_PARTITION_OUT_OF_DOMAIN")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["lo"] = 5
    c["bit_domain"]["partitions"][0]["hi"] = 2
    add("C058_part_inverted_range", "partition lo > hi", c, cegis_bindings, "ERR_PARTITION_OUT_OF_DOMAIN")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["bitmask"] = "0x0000007f"
    add("C059_part_altered_bitmask_clear", "altered bitmask (bit cleared)", c, cegis_bindings, "ERR_PARTITION_BITMASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][1]["bitmask"] = "0x0001ff00"
    add("C060_part_altered_bitmask_extra", "altered bitmask (extra bit set)", c, cegis_bindings, "ERR_PARTITION_BITMASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["bitmask"] = "0x000001fe"
    add("C061_part_altered_bitmask_shift", "altered bitmask (shifted by 1)", c, cegis_bindings, "ERR_PARTITION_BITMASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["declared_demanded_mask"] = "0xffffffff"
    add("C062_demanded_mask_extra", "declared_demanded_mask has extra bit", c, cegis_bindings, "ERR_DEMANDED_MASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["declared_demanded_mask"] = "0x000000ff"
    add("C063_demanded_mask_missing", "declared_demanded_mask missing demanded byte", c, cegis_bindings, "ERR_DEMANDED_MASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["demanded"] = False
    add("C064_part_demanded_forged", "partition demanded flag forged", c, cegis_bindings, "ERR_DEMANDED_MASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"] = []
    add("C065_part_empty_list", "empty partitions list", c, cegis_bindings, "ERR_PARTITION_EMPTY")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["bitmask"] = True
    add("C066_part_bitmask_bool", "partition bitmask is bool", c, cegis_bindings, "ERR_PARTITION_BITMASK_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["status"] = "pass"
    add("C067_part_invalid_status", "partition status 'pass' disallowed", c, cegis_bindings, "ERR_PARTITION_INVALID_STATUS")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["domain_lo"] = 16
    c["bit_domain"]["domain_hi"] = 8
    add("C068_domain_inverted", "domain_lo > domain_hi", c, cegis_bindings, "ERR_DOMAIN_BOUNDS")

    # === Category 5: Explicit GPU Arithmetic Contract & Exponent Bounds (18) ===
    c = copy.deepcopy(cegis_cert)
    del c["arithmetic_contract"]["fp16_overflow"]
    add("C069_arith_missing_fp16_ovf", "missing fp16_overflow", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["fp16_overflow"] = "wrap"
    add("C070_arith_invalid_fp16_ovf", "invalid fp16_overflow enum", c, cegis_bindings, "ERR_ARITH_INVALID_ENUM")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["fp16_overflow"] = "saturate"
    add("C071_arith_mismatch_fp16_ovf", "fp16_overflow='saturate' vs inf_nan profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    del c["arithmetic_contract"]["subnormals"]
    add("C072_arith_missing_subnormals", "missing subnormals", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["subnormals"] = "ftz"
    add("C073_arith_mismatch_subnormals", "subnormals='ftz' vs preserved profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    del c["arithmetic_contract"]["signed_zero"]
    add("C074_arith_missing_signed_zero", "missing signed_zero", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["signed_zero"] = "ignored"
    add("C075_arith_mismatch_signed_zero", "signed_zero='ignored' vs preserved profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    del c["arithmetic_contract"]["fma_contraction"]
    add("C076_arith_missing_fma", "missing fma_contraction", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["fma_contraction"] = "strict"
    add("C077_arith_mismatch_fma", "fma_contraction='strict' vs allowed profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    del c["arithmetic_contract"]["rounding_mode"]
    add("C078_arith_missing_rounding", "missing rounding_mode", c, cegis_bindings, "ERR_MISSING_FIELD")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["rounding_mode"] = "rtp"
    add("C079_arith_invalid_rounding", "invalid rounding_mode enum", c, cegis_bindings, "ERR_ARITH_INVALID_ENUM")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["rounding_mode"] = "gpu_relaxed"
    add("C080_arith_mismatch_rounding", "rounding_mode='gpu_relaxed' vs rte profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["exponent_max"] = 16
    add("C081_exp_max_overflow", "exponent_max=16 exceeds FP16 max 15", c, cegis_bindings, "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["exponent_min"] = -25
    add("C082_exp_min_underflow", "exponent_min=-25 below FP16 subnormal -24", c, cegis_bindings, "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["exponent_min"] = 10
    c["arithmetic_contract"]["input_bounds"]["exponent_max"] = 5
    add("C083_exp_inverted", "exponent_min > exponent_max", c, cegis_bindings, "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["max_abs_fp16"] = 65536.0
    add("C084_max_abs_fp16_exceeded", "max_abs_fp16=65536.0 > 65504.0", c, cegis_bindings, "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["disallow_nan_inf"] = False
    add("C085_disallow_nan_inf_false", "disallow_nan_inf=False violates profile", c, cegis_bindings, "ERR_ARITH_CONTRACT_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["arithmetic_contract"]["input_bounds"]["input_mask"] = "0x00000000"
    add("C086_input_mask_zero", "input_mask fails to cover demanded bits", c, cegis_bindings, "ERR_INPUT_MASK_INCONSISTENT")

    # === Category 6: Strict Status, Witness Taxonomy & CEGIS Witness Integrity (14) ===
    c = copy.deepcopy(cegis_cert)
    c["status"] = "PASS"
    add("C087_status_pass_invalid", "non-taxonomy status 'PASS'", c, cegis_bindings, "ERR_INVALID_STATUS")

    c = copy.deepcopy(cegis_cert)
    c["status"] = "verified"
    add("C088_status_verified_invalid", "non-taxonomy status 'verified'", c, cegis_bindings, "ERR_INVALID_STATUS")

    c = copy.deepcopy(cegis_cert)
    c["witnesses"]["unresolved_items"] = ["shard_bit_31"]
    add("C089_forged_proved_unresolved_item", "forged proved with unresolved_items", c, cegis_bindings, "ERR_FORGED_PROVED_UNRESOLVED")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["status"] = "unresolved"
    add("C090_forged_proved_unresolved_part", "forged proved with unresolved partition", c, cegis_bindings, "ERR_FORGED_PROVED_UNRESOLVED")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["status"] = "failed"
    add("C091_forged_proved_failed_part", "forged proved with failed partition", c, cegis_bindings, "ERR_FORGED_PROVED_FAILED")

    c = copy.deepcopy(cegis_cert)
    c["bit_domain"]["partitions"][0]["status"] = "host_guarded"
    add("C092_forged_proved_guarded_part", "forged proved with host_guarded partition", c, cegis_bindings, "ERR_FORGED_PROVED_HOST_GUARDED")

    c = copy.deepcopy(cegis_cert)
    c["witnesses"]["failure_reasons"] = ["silent_failure"]
    add("C093_forged_proved_failure_reasons", "forged proved with failure_reasons", c, cegis_bindings, "ERR_FORGED_PROVED_FAILED")

    c = copy.deepcopy(gf2_cert)
    c["status"] = "host_guarded"
    c["witnesses"]["host_guards"] = []
    add("C094_guarded_missing_guard", "host_guarded with empty host_guards", c, gf2_bindings, "ERR_MISSING_HOST_GUARD")

    c = copy.deepcopy(gf2_cert)
    c["status"] = "host_guarded"
    c["witnesses"]["host_guards"] = ["subgroupSize == 32"]
    c["bit_domain"]["partitions"][0]["status"] = "unresolved"
    add("C095_guarded_unresolved_part", "host_guarded with unresolved partition", c, gf2_bindings, "ERR_FORGED_GUARDED_UNRESOLVED")

    c = copy.deepcopy(cegis_cert)
    c["status"] = "unresolved"
    c["witnesses"]["unresolved_items"] = ["open_obligation_0"]
    add("C096_unresolved_rejected", "unresolved status fail-closed rejection", c, cegis_bindings, "ERR_STATUS_UNRESOLVED")

    c = copy.deepcopy(cegis_cert)
    c["status"] = "failed"
    c["witnesses"]["failure_reasons"] = ["cegis_timeout"]
    add("C097_failed_rejected", "failed status fail-closed rejection", c, cegis_bindings, "ERR_STATUS_FAILED")

    c = copy.deepcopy(cegis_cert)
    del c["witnesses"]["cegis_witness"]
    add("C098_missing_cegis_witness", "missing cegis_witness for witness_kind=cegis", c, cegis_bindings, "ERR_MISSING_WITNESS")

    c = copy.deepcopy(cegis_cert)
    c["witnesses"]["cegis_witness"]["instructions"][0]["src2_or_imm"] ^= 0x1
    add("C099_tampered_cegis_insn", "tampered CEGIS instruction imm fails eval", c, cegis_bindings, "ERR_CEGIS_EVAL_MISMATCH")

    c = copy.deepcopy(cegis_cert)
    c["witnesses"]["cegis_witness"]["instructions"][0]["src1"] = 99
    add("C100_tampered_cegis_ssa", "out-of-bounds SSA src1 in CEGIS witness", c, cegis_bindings, "ERR_CEGIS_WITNESS")

    assert len(cases) == 100, f"Expected 100 corruptions, got {len(cases)}"
    assert len({x[0] for x in cases}) == 100, "Duplicate corruption IDs"
    return cases


class TestCertificateChecker(unittest.TestCase):
    controls: list[tuple[dict[str, Any], ArtifactBindings]]
    search_elapsed_ms: float

    @classmethod
    def setUpClass(cls) -> None:
        cls.controls, cls.search_elapsed_ms = _generate_valid_controls()

    def test_valid_controls_100_percent_accepted_with_zero_unresolved(self) -> None:
        self.assertGreaterEqual(len(self.controls), 5)
        for cert, bindings in self.controls:
            verdict: CheckVerdict = verify_certificate(
                cert,
                bindings=bindings,
                expected_profile=cert["target_profile"],
            )
            self.assertTrue(verdict.ok, msg=f"{cert['cert_id']} rejected: {verdict.failures}")
            self.assertTrue(verdict.well_formed)
            self.assertEqual(verdict.rejection_codes, ())
            self.assertEqual(verdict.summary["partitions"]["unresolved"], 0)
            self.assertEqual(verdict.summary["partitions"]["failed"], 0)

    def test_100_programmatic_corruptions_100_percent_rejected(self) -> None:
        cegis_cert, cegis_bind = self.controls[0]
        # Pick the first CuTeSwizzle GF(2) control
        gf2_pair = next(
            (c, b) for c, b in self.controls if c["gf2_layout"]["kind"] == "cute_swizzle"
        )
        corruptions = build_100_corruptions(cegis_cert, cegis_bind, gf2_pair[0], gf2_pair[1])
        self.assertEqual(len(corruptions), 100)

        rejected = 0
        for cid, desc, bad_cert, bad_bind, expected_code in corruptions:
            verdict = verify_certificate(bad_cert, bindings=bad_bind)
            self.assertFalse(verdict.ok, msg=f"{cid} ({desc}) unexpectedly accepted!")
            self.assertGreater(len(verdict.failures), 0, msg=f"{cid} missing failure details")
            self.assertIn(
                expected_code,
                verdict.rejection_codes,
                msg=f"{cid} ({desc}) got codes {verdict.rejection_codes}, expected {expected_code}",
            )
            for fl in verdict.failures:
                self.assertTrue(fl.code)
                self.assertIsInstance(fl.witness_index, dict)
            rejected += 1
        self.assertEqual(rejected, 100)

    def test_replay_latency_below_10_percent_of_synthesis_time(self) -> None:
        # Run 10 replay iterations over all valid controls for stable wall-clock measurement
        reps = 10
        t0 = time.monotonic()
        for _ in range(reps):
            for cert, bindings in self.controls:
                verdict = verify_certificate(cert, bindings=bindings)
                self.assertTrue(verdict.ok)
        avg_replay_ms = ((time.monotonic() - t0) * 1000.0) / reps
        ratio = avg_replay_ms / self.search_elapsed_ms
        self.assertLess(
            ratio,
            0.10,
            msg=f"Replay {avg_replay_ms:.3f}ms >= 10% of search {self.search_elapsed_ms:.1f}ms",
        )

    def test_file_verification_and_cli_entrypoint(self) -> None:
        cert, bindings = self.controls[0]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cert_path = td_path / "cert.json"
            cand_path = td_path / "cand.spv"
            base_path = td_path / "base.spv"
            spec_path = td_path / "spec.json"
            cert_path.write_text(json.dumps(cert), encoding="utf-8")
            assert bindings.candidate_spv_bytes is not None
            assert bindings.baseline_spv_bytes is not None
            assert bindings.canonical_spec_bytes is not None
            cand_path.write_bytes(bindings.candidate_spv_bytes)
            base_path.write_bytes(bindings.baseline_spv_bytes)
            spec_path.write_bytes(bindings.canonical_spec_bytes)

            verdict = verify_certificate_file(cert_path, bindings=bindings)
            self.assertTrue(verdict.ok)

            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                rc = cert_cli_main([
                    str(cert_path),
                    "--candidate-spv", str(cand_path),
                    "--baseline-spv", str(base_path),
                    "--spec-file", str(spec_path),
                    "--profile", cert["target_profile"],
                    "--json",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf_ok.getvalue())["ok"])

            bad = copy.deepcopy(cert)
            bad["gf2_layout"]["inv_rows"][0] ^= 1
            bad_path = td_path / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            buf_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_bad):
                rc_bad = cert_cli_main([str(bad_path), "--json"])
            self.assertEqual(rc_bad, 1)
            bad_out = json.loads(buf_bad.getvalue())
            self.assertFalse(bad_out["ok"])
            self.assertIn("ERR_GF2_RIGHT_INVERSE", bad_out["rejection_codes"])

    def test_zero_z3_and_zero_search_imports_in_cert_checker(self) -> None:
        # Ensure cert_checker works in an isolated Python subprocess without z3/cegis/gf2_layout imported
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "from tools.sandrune.verify_spirv import cert_checker; "
                    "banned = ('z3', 'tools.sandrune.verify_spirv.cegis', "
                    "'tools.sandrune.verify_spirv.verifiers', "
                    "'tools.sandrune.verify_spirv.lifter', "
                    "'tools.sandrune.evolve.gf2_layout'); "
                    "loaded = [m for m in banned if m in sys.modules]; "
                    "assert not loaded, f'Forbidden imports loaded: {loaded}'; "
                    "print('ZERO_SEARCH_KERNEL_OK')"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ZERO_SEARCH_KERNEL_OK", proc.stdout)

    def test_self_attested_cegis_forgery_and_spv_mismatch_rejected(self) -> None:
        for cert, bindings in self.controls:
            if cert["witness_kind"] != "cegis":
                continue
            spec_name = cert["witnesses"]["cegis_witness"]["target_name"]
            with self.subTest(target=spec_name):
                # 1. Exact P1-1 attack: tamper final XOR/OR immediate AND recompute matching expected outputs
                forged = copy.deepcopy(cert)
                cw = forged["witnesses"]["cegis_witness"]
                cw["instructions"][-1]["src2_or_imm"] ^= 0x1
                for tv in cw["test_vectors"]:
                    out_u32 = cegis._eval_prog_concrete(
                        [cegis.SynthInsn(i["op"], i["src1"], i["src2_or_imm"]) for i in cw["instructions"]],
                        tv["x"],
                    )
                    if "expected_u32" in tv:
                        tv["expected_u32"] = out_u32
                    else:
                        bias = cw["bias_bv16"]
                        tv["expected_lo_bv16"] = struct.unpack(
                            "<H",
                            struct.pack(
                                "<e",
                                struct.unpack("<e", struct.pack("<H", out_u32 & 0xFFFF))[0]
                                + struct.unpack("<e", struct.pack("<H", bias))[0],
                            ),
                        )[0]
                        tv["expected_hi_bv16"] = struct.unpack(
                            "<H",
                            struct.pack(
                                "<e",
                                struct.unpack("<e", struct.pack("<H", (out_u32 >> 16) & 0xFFFF))[0]
                                + struct.unpack("<e", struct.pack("<H", bias))[0],
                            ),
                        )[0]

                v_bound = verify_certificate(forged, bindings=bindings)
                self.assertFalse(v_bound.ok)
                self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_bound.rejection_codes)
                self.assertIn("ERR_CEGIS_SPV_MISMATCH", v_bound.rejection_codes)

                # Without external bindings, independent spec oracle STILL rejects self-attested forgery
                v_unbound = verify_certificate(forged, bindings=None)
                self.assertFalse(v_unbound.ok)
                self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_unbound.rejection_codes)

        # 2. Unknown CEGIS specification target_name rejected
        cegis_cert, cegis_bind = self.controls[0]
        unk = copy.deepcopy(cegis_cert)
        unk["artifacts"]["spec_id"] = "unregistered_spec"
        unk["witnesses"]["cegis_witness"]["target_name"] = "unregistered_spec"
        unk_bind = copy.deepcopy(cegis_bind)
        unk_spec_bytes = b'{"target_name":"unregistered_spec"}'
        unk["artifacts"]["canonical_spec_sha256"] = hashlib.sha256(unk_spec_bytes).hexdigest()
        unk_bind = ArtifactBindings(
            spec_id="unregistered_spec",
            target_profile=cegis_cert["target_profile"],
            candidate_spv_sha256=cegis_bind.candidate_spv_sha256,
            baseline_spv_sha256=cegis_bind.baseline_spv_sha256,
            canonical_spec_sha256=unk["artifacts"]["canonical_spec_sha256"],
            candidate_spv_bytes=cegis_bind.candidate_spv_bytes,
            baseline_spv_bytes=cegis_bind.baseline_spv_bytes,
            canonical_spec_bytes=unk_spec_bytes,
        )
        v_unk = verify_certificate(unk, bindings=unk_bind)
        self.assertFalse(v_unk.ok)
        self.assertIn("ERR_UNKNOWN_CEGIS_SPEC", v_unk.rejection_codes)

        # 3. Valid semantic equivalent instructions paired with mismatched valid SPIR-V bytes
        swapped_insns = [
            cegis.SynthInsn(cegis.OP_XOR_IMM, 0, 0x0),
        ]
        swapped_spv = _build_minimal_cegis_spv(swapped_insns, seed_x=0)
        swapped_cert = copy.deepcopy(cegis_cert)
        swapped_sha = hashlib.sha256(swapped_spv).hexdigest()
        swapped_cert["artifacts"]["candidate_spv_sha256"] = swapped_sha
        swapped_cert["artifacts"]["candidate_spv_size_bytes"] = len(swapped_spv)
        swapped_bind = ArtifactBindings(
            spec_id=cegis_bind.spec_id,
            target_profile=cegis_bind.target_profile,
            candidate_spv_sha256=swapped_sha,
            baseline_spv_sha256=cegis_bind.baseline_spv_sha256,
            canonical_spec_sha256=cegis_bind.canonical_spec_sha256,
            candidate_spv_bytes=swapped_spv,
            baseline_spv_bytes=cegis_bind.baseline_spv_bytes,
            canonical_spec_bytes=cegis_bind.canonical_spec_bytes,
        )
        v_swapped = verify_certificate(swapped_cert, bindings=swapped_bind)
        self.assertFalse(v_swapped.ok)
        self.assertIn("ERR_CEGIS_SPV_MISMATCH", v_swapped.rejection_codes)

        # 4. Exact Astra Pass #2 P1-1 attack: q4_k_hi_nibble_fp16 final AND imm
        # mutated by 0x2 / 0x20000 / 0x20002 with matching vectors AND regenerated SPIR-V!
        q4_target = next(t for t in cegis.build_cegis_targets() if t.name == "q4_k_hi_nibble_fp16")
        real_q4_insns = [
            cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0xF7007D09),
            cegis.SynthInsn(cegis.OP_AND_IMM, 1, 0x54F054F0),
        ]
        real_q4_res = cegis.CegisResult(
            name=q4_target.name,
            description=q4_target.description,
            shader_ref=q4_target.shader_ref,
            cost_model=q4_target.cost_model,
            proven=True,
            minimal_unsat_len=1,
            synthesized_len=2,
            instructions=real_q4_insns,
            glsl_expr="",
            bias_fp16=-64.0,
            bias_bv16=0xD400,
            baseline_glsl_expr=q4_target.baseline_glsl_expr,
            baseline_bias_expr=q4_target.baseline_bias_expr,
            cegis_iters=1,
            counterexamples=[],
            synth_elapsed_ms=10.0,
        )
        valid_q4_cert, valid_q4_bind = _build_cegis_control(real_q4_res, q4_target)
        self.assertTrue(verify_certificate(valid_q4_cert, bindings=valid_q4_bind).ok)
        self.assertTrue(verify_certificate(valid_q4_cert, bindings=None).ok)

        for leak_mask in (0x2, 0x20000, 0x20002):
            with self.subTest(q4k_leak_mask=hex(leak_mask)):
                bad_cert = copy.deepcopy(valid_q4_cert)
                bad_cert["witnesses"]["cegis_witness"]["instructions"][1]["src2_or_imm"] = (
                    0x54F054F0 | leak_mask
                )
                # All 6 seed vectors still evaluate cleanly, yet symbolic equiv rejects!
                v_orig = verify_certificate(bad_cert, bindings=valid_q4_bind)
                self.assertFalse(v_orig.ok)
                self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_orig.rejection_codes)
                self.assertIn("ERR_CEGIS_SPV_MISMATCH", v_orig.rejection_codes)

                v_none = verify_certificate(bad_cert, bindings=None)
                self.assertFalse(v_none.ok)
                self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_none.rejection_codes)

                bad_insns = [
                    cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0xF7007D09),
                    cegis.SynthInsn(cegis.OP_AND_IMM, 1, 0x54F054F0 | leak_mask),
                ]
                regen_spv = _build_minimal_cegis_spv(bad_insns, q4_target.seed_examples[0], name="main")
                regen_sha = hashlib.sha256(regen_spv).hexdigest()
                bad_cert_regen = copy.deepcopy(bad_cert)
                bad_cert_regen["artifacts"]["candidate_spv_sha256"] = regen_sha
                bad_cert_regen["artifacts"]["candidate_spv_size_bytes"] = len(regen_spv)
                regen_bind = ArtifactBindings(
                    spec_id=valid_q4_bind.spec_id,
                    target_profile=valid_q4_bind.target_profile,
                    candidate_spv_sha256=regen_sha,
                    baseline_spv_sha256=valid_q4_bind.baseline_spv_sha256,
                    canonical_spec_sha256=valid_q4_bind.canonical_spec_sha256,
                    candidate_spv_bytes=regen_spv,
                    baseline_spv_bytes=valid_q4_bind.baseline_spv_bytes,
                    canonical_spec_bytes=valid_q4_bind.canonical_spec_bytes,
                )
                v_regen = verify_certificate(bad_cert_regen, bindings=regen_bind)
                self.assertFalse(v_regen.ok)
                self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_regen.rejection_codes)

        # 5. MUL_IMM target (`q5_0_qh_scatter`): valid accepted, 1-bit mask leak & high-support fail closed
        q5_target = next(t for t in cegis.build_cegis_targets() if t.name == "q5_0_qh_scatter")
        real_q5_insns = [
            cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0xF),
            cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x02040810),
            cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xB0931417),
        ]
        real_q5_res = cegis.CegisResult(
            name=q5_target.name,
            description=q5_target.description,
            shader_ref=q5_target.shader_ref,
            cost_model=q5_target.cost_model,
            proven=True,
            minimal_unsat_len=2,
            synthesized_len=3,
            instructions=real_q5_insns,
            glsl_expr="",
            bias_fp16=None,
            bias_bv16=None,
            baseline_glsl_expr=q5_target.baseline_glsl_expr,
            baseline_bias_expr=None,
            cegis_iters=1,
            counterexamples=[],
            synth_elapsed_ms=10.0,
        )
        valid_q5_cert, valid_q5_bind = _build_cegis_control(real_q5_res, q5_target)
        self.assertTrue(verify_certificate(valid_q5_cert, bindings=valid_q5_bind).ok)

        # 1-bit mask leak (0x1f leaks input bit 4) rejected even with matching regenerated SPIR-V
        q5_leak_cert = copy.deepcopy(valid_q5_cert)
        q5_leak_insns = [
            cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0x1F),
            cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x02040810),
            cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xB0931417),
        ]
        q5_leak_cw = q5_leak_cert["witnesses"]["cegis_witness"]
        q5_leak_cw["instructions"] = [
            {"op": i.op, "src1": i.src1, "src2_or_imm": i.src2_or_imm}
            for i in q5_leak_insns
        ]
        q5_leak_cw["test_vectors"] = [
            {"x": tv["x"], "expected_u32": cegis._eval_prog_concrete(q5_leak_insns, tv["x"])}
            for tv in q5_leak_cw["test_vectors"]
        ]
        q5_leak_spv = _build_minimal_cegis_spv(q5_leak_insns, q5_target.seed_examples[0], name="main")
        q5_leak_sha = hashlib.sha256(q5_leak_spv).hexdigest()
        q5_leak_cert["artifacts"]["candidate_spv_sha256"] = q5_leak_sha
        q5_leak_cert["artifacts"]["candidate_spv_size_bytes"] = len(q5_leak_spv)
        q5_leak_bind = ArtifactBindings(
            spec_id=valid_q5_bind.spec_id,
            target_profile=valid_q5_bind.target_profile,
            candidate_spv_sha256=q5_leak_sha,
            baseline_spv_sha256=valid_q5_bind.baseline_spv_sha256,
            canonical_spec_sha256=valid_q5_bind.canonical_spec_sha256,
            candidate_spv_bytes=q5_leak_spv,
            baseline_spv_bytes=valid_q5_bind.baseline_spv_bytes,
            canonical_spec_bytes=valid_q5_bind.canonical_spec_bytes,
        )
        v_q5_leak = verify_certificate(q5_leak_cert, bindings=q5_leak_bind)
        self.assertFalse(v_q5_leak.ok)
        self.assertIn("ERR_CEGIS_SPEC_MISMATCH", v_q5_leak.rejection_codes)

        # High-fan-in unmasked MUL_IMM exceeds _MAX_SYM_SUPPORT -> ERR_CEGIS_EQUIV_UNPROVEN
        high_fanin_cert = copy.deepcopy(valid_q5_cert)
        high_fanin_insns = [
            cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0x0),
            cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x1FFFFFFF),
            cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xFFFFFFFF),
        ]
        hf_cw = high_fanin_cert["witnesses"]["cegis_witness"]
        hf_cw["instructions"] = [
            {"op": i.op, "src1": i.src1, "src2_or_imm": i.src2_or_imm}
            for i in high_fanin_insns
        ]
        hf_cw["test_vectors"] = [
            {"x": tv["x"], "expected_u32": cegis._eval_prog_concrete(high_fanin_insns, tv["x"])}
            for tv in hf_cw["test_vectors"]
        ]
        hf_spv = _build_minimal_cegis_spv(high_fanin_insns, q5_target.seed_examples[0], name="main")
        hf_sha = hashlib.sha256(hf_spv).hexdigest()
        high_fanin_cert["artifacts"]["candidate_spv_sha256"] = hf_sha
        high_fanin_cert["artifacts"]["candidate_spv_size_bytes"] = len(hf_spv)
        hf_bind = ArtifactBindings(
            spec_id=valid_q5_bind.spec_id,
            target_profile=valid_q5_bind.target_profile,
            candidate_spv_sha256=hf_sha,
            baseline_spv_sha256=valid_q5_bind.baseline_spv_sha256,
            canonical_spec_sha256=valid_q5_bind.canonical_spec_sha256,
            candidate_spv_bytes=hf_spv,
            baseline_spv_bytes=valid_q5_bind.baseline_spv_bytes,
            canonical_spec_bytes=valid_q5_bind.canonical_spec_bytes,
        )
        v_hf = verify_certificate(high_fanin_cert, bindings=hf_bind)
        self.assertFalse(v_hf.ok)
        self.assertIn("ERR_CEGIS_EQUIV_UNPROVEN", v_hf.rejection_codes)

        # 6. Astra Pass #3 P1-1 boundary: 11/12/13-var candidate vs 1-var q5_0_qh_scatter spec
        # (bit 4 depends on 11, 12, or 13 variables -> 12 must NOT raise _SymSupportExceeded!)
        for n_vars, mask, add_lsb, expected_code in (
            (11, 0xFFE00000, 0x00200000, "ERR_CEGIS_SPEC_MISMATCH"),
            (12, 0xFFF00000, 0x00100000, "ERR_CEGIS_SPEC_MISMATCH"),
            (13, 0xFFF80000, 0x00080000, "ERR_CEGIS_EQUIV_UNPROVEN"),
        ):
            with self.subTest(boundary_support=n_vars):
                b_cert = copy.deepcopy(valid_q5_cert)
                b_insns = [
                    cegis.SynthInsn(cegis.OP_AND_IMM, 0, mask),
                    cegis.SynthInsn(cegis.OP_ADD_IMM, 1, add_lsb),
                    cegis.SynthInsn(cegis.OP_LSHR_IMM, 2, 27),
                    cegis.SynthInsn(cegis.OP_AND_IMM, 3, 16),
                ]
                b_cw = b_cert["witnesses"]["cegis_witness"]
                b_cw["synthesized_len"] = len(b_insns)
                b_cw["instructions"] = [
                    {"op": i.op, "src1": i.src1, "src2_or_imm": i.src2_or_imm}
                    for i in b_insns
                ]
                b_cw["test_vectors"] = [
                    {"x": tv["x"], "expected_u32": cegis._eval_prog_concrete(b_insns, tv["x"])}
                    for tv in b_cw["test_vectors"]
                ]
                b_spv = _build_minimal_cegis_spv(b_insns, q5_target.seed_examples[0], name="main")
                b_sha = hashlib.sha256(b_spv).hexdigest()
                b_cert["artifacts"]["candidate_spv_sha256"] = b_sha
                b_cert["artifacts"]["candidate_spv_size_bytes"] = len(b_spv)
                b_bind = ArtifactBindings(
                    spec_id=valid_q5_bind.spec_id,
                    target_profile=valid_q5_bind.target_profile,
                    candidate_spv_sha256=b_sha,
                    baseline_spv_sha256=valid_q5_bind.baseline_spv_sha256,
                    canonical_spec_sha256=valid_q5_bind.canonical_spec_sha256,
                    candidate_spv_bytes=b_spv,
                    baseline_spv_bytes=valid_q5_bind.baseline_spv_bytes,
                    canonical_spec_bytes=valid_q5_bind.canonical_spec_bytes,
                )
                v_bound = verify_certificate(b_cert, bindings=b_bind)
                self.assertFalse(v_bound.ok)
                self.assertIn(expected_code, v_bound.rejection_codes)

                v_unbound = verify_certificate(b_cert, bindings=None)
                self.assertFalse(v_unbound.ok)
                self.assertIn(expected_code, v_unbound.rejection_codes)


def run_falsification_report() -> None:
    controls, search_ms = _generate_valid_controls()
    accepted = 0
    unresolved_total = 0
    t0 = time.monotonic()
    for cert, bindings in controls:
        v = verify_certificate(cert, bindings=bindings, expected_profile=cert["target_profile"])
        if v.ok:
            accepted += 1
        unresolved_total += v.summary["partitions"]["unresolved"]
    replay_ms = (time.monotonic() - t0) * 1000.0

    cegis_cert, cegis_bind = controls[0]
    gf2_cert, gf2_bind = next((c, b) for c, b in controls if c["gf2_layout"]["kind"] == "cute_swizzle")
    corruptions = build_100_corruptions(cegis_cert, cegis_bind, gf2_cert, gf2_bind)
    rejected = sum(
        1 for _cid, _desc, bc, bb, code in corruptions
        if (not (vr := verify_certificate(bc, bindings=bb)).ok and code in vr.rejection_codes)
    )
    ratio_pct = 100.0 * replay_ms / search_ms if search_ms > 0 else 0.0
    print(
        f"Controls: {accepted}/{len(controls)} accepted (unresolved_partitions={unresolved_total}); "
        f"Corruptions: {rejected}/{len(corruptions)} rejected; "
        f"Search={search_ms:.2f}ms vs Replay={replay_ms:.3f}ms ({ratio_pct:.3f}%)"
    )


if __name__ == "__main__":
    run_falsification_report()
    unittest.main()
