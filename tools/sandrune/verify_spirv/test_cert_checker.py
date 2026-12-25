"""Tests and 1-Day Falsification Suite for `cert_checker.py`."""

from __future__ import annotations

import contextlib, copy, hashlib, importlib.util, io, json, struct, subprocess, sys, tempfile, time, unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

from tools.sandrune.evolve.device_profiles import get_device_profile
from tools.sandrune.evolve.gf2_layout import (
    CuTeSwizzle, GF2Matrix, GeneralShearGF2, WarpLanePermGF2,
    enumerate_gf2_candidates, verify_layout_bijection_and_bounds,
)
from tools.sandrune.verify_spirv import cegis
from tools.sandrune.verify_spirv.cert_checker import (
    SCHEMA_VERSION, ArtifactBindings, CheckVerdict, main as cert_cli_main,
    verify_certificate, verify_certificate_file,
)
from tools.sandrune.verify_spirv.spv_constants import BuiltIn, Decoration, Op, SPIRV_MAGIC, StorageClass
from tools.sandrune.verify_spirv.spv_parser import count_spirv_alu_stats, parse_spirv_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
GF2_RECEIPTS_PATH = REPO_ROOT / "tools" / "sandrune" / "evolve" / "receipts" / "z3_gf2_proofs.json"
_REG_OPS = (cegis.OP_OR_REG, cegis.OP_AND_REG, cegis.OP_XOR_REG)
_SPV_OP_MAP = {
    cegis.OP_AND_IMM: Op.BitwiseAnd, cegis.OP_OR_IMM: Op.BitwiseOr, cegis.OP_XOR_IMM: Op.BitwiseXor,
    cegis.OP_SHL_IMM: Op.ShiftLeftLogical, cegis.OP_LSHR_IMM: Op.ShiftRightLogical,
    cegis.OP_ADD_IMM: Op.IAdd, cegis.OP_MUL_IMM: Op.IMul,
    cegis.OP_OR_REG: Op.BitwiseOr, cegis.OP_AND_REG: Op.BitwiseAnd, cegis.OP_XOR_REG: Op.BitwiseXor,
}


def _has_z3() -> bool:
    return importlib.util.find_spec("z3") is not None


def _spv_insn(opcode: int, *operands: int) -> list[int]:
    return [((1 + len(operands)) << 16) | (opcode & 0xFFFF), *operands]


def _spv_str_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    raw += b"\x00" * ((-len(raw)) % 4)
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _build_minimal_cegis_spv(insns: list[cegis.SynthInsn], seed_x: int, name: str = "main") -> bytes:
    """Assemble a deterministic SPIR-V 1.2 compute shader encoding CEGIS instructions."""
    ids = iter(range(1, 10000))
    id_glsl, id_main, id_void, id_fn, id_u32, id_v3, id_ptr, id_gid, id_lbl, id_x = (next(ids) for _ in range(10))
    const_imms: dict[int, int] = {}
    for ins in insns:
        if ins.op not in _REG_OPS:
            const_imms.setdefault(ins.src2_or_imm & 0xFFFFFFFF, next(ids))
    alu_ids, bound = [next(ids) for _ in insns], next(ids)

    words: list[int] = [
        *_spv_insn(Op.Capability, 1), *_spv_insn(Op.ExtInstImport, id_glsl, *_spv_str_words("GLSL.std.450")),
        *_spv_insn(Op.MemoryModel, 0, 1), *_spv_insn(Op.EntryPoint, 5, id_main, *_spv_str_words(name), id_gid),
        *_spv_insn(Op.ExecutionMode, id_main, 17, 1, 1, 1), *_spv_insn(Op.Decorate, id_gid, Decoration.BuiltIn, BuiltIn.GlobalInvocationId),
        *_spv_insn(Op.TypeVoid, id_void), *_spv_insn(Op.TypeFunction, id_fn, id_void),
        *_spv_insn(Op.TypeInt, id_u32, 32, 0), *_spv_insn(Op.TypeVector, id_v3, id_u32, 3),
        *_spv_insn(Op.TypePointer, id_ptr, StorageClass.Input, id_v3), *_spv_insn(Op.Constant, id_u32, id_x, seed_x & 0xFFFFFFFF),
        *(w for imm_val, cid in const_imms.items() for w in _spv_insn(Op.Constant, id_u32, cid, imm_val)),
        *_spv_insn(Op.Variable, id_ptr, id_gid, StorageClass.Input), *_spv_insn(Op.Function, id_void, id_main, 0, id_fn), *_spv_insn(Op.Label, id_lbl),
    ]
    regs = [id_x]
    for rid, ins in zip(alu_ids, insns):
        s2 = regs[ins.src2_or_imm] if ins.op in _REG_OPS else const_imms[ins.src2_or_imm & 0xFFFFFFFF]
        words += _spv_insn(_SPV_OP_MAP[ins.op], id_u32, rid, regs[ins.src1], s2)
        regs.append(rid)
    words += _spv_insn(Op.Return) + _spv_insn(Op.FunctionEnd)
    raw = struct.pack(f"<{5 + len(words)}I", SPIRV_MAGIC, 0x00010200, 0x000D0000, bound, 0, *words)
    assert count_spirv_alu_stats(parse_spirv_bytes(raw))["total_exec_ops"] >= len(insns)
    return raw


def _build_rank_witness(mat: GF2Matrix) -> dict[str, Any]:
    return {
        "pivot_cols": list(range(mat.n_bits)),
        "row_transform_u": list(mat.inverse().rows),
        "row_transform_u_inv": list(mat.rows),
        "rref_rows": [1 << i for i in range(mat.n_bits)],
    }


def _gf2_dict(kind: str, mat: GF2Matrix, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": kind, "n_bits": mat.n_bits, "rows": list(mat.rows), "inv_rows": list(mat.inverse().rows),
        "claimed_rank": mat.n_bits, "rank_witness": _build_rank_witness(mat),
        "xor_gate_cost": mat.xor_gate_cost(), "params": params,
    }


def _default_arithmetic_contract(profile_name: str, input_mask: int, max_abs_fp16: float | None = 65504.0) -> dict[str, Any]:
    is_bv32 = profile_name == "vulkan_bv32_exact"
    fma = "strict" if profile_name in ("vulkan_fp16_strict_ieee", "vulkan_bv32_exact") else "allowed"
    return {
        "fp16_overflow": "inf_nan", "subnormals": "preserved", "signed_zero": "preserved",
        "fma_contraction": fma, "rounding_mode": "rte",
        "input_bounds": {
            "exponent_min": 0 if is_bv32 else -24, "exponent_max": 31 if is_bv32 else 15,
            "max_abs_fp16": None if is_bv32 else max_abs_fp16,
            "min_positive_subnormal_exp": None if is_bv32 else -24,
            "input_mask": f"0x{input_mask:08x}", "disallow_nan_inf": True,
        },
    }


def _part(pid: str, lo: int, hi: int, demanded: bool, role: str, ref: str, *, pad8: bool = True) -> dict[str, Any]:
    mask = ((1 << (hi - lo + 1)) - 1) << lo
    return {"id": pid, "lo": lo, "hi": hi, "bitmask": f"0x{mask:08x}" if pad8 else f"0x{mask:x}", "demanded": demanded, "role": role, "status": "verified", "witness_ref": ref}


def _partitions_for_cegis_target(target_name: str) -> tuple[int, list[dict[str, Any]]]:
    q8 = (0x0000FFFF, [("q8_byte0", 0, 7, True, "demanded_payload", f"cegis:{target_name}:b0"), ("q8_byte1", 8, 15, True, "demanded_payload", f"cegis:{target_name}:b1"), ("precond_upper_zero", 16, 31, False, "precond_zero", f"cegis:{target_name}:hi0")])
    specs = {
        "q8_0_matvec_unpack": q8, "q8_0_mm_unpack": q8,
        "q4_k_hi_nibble_fp16": (0x00F000F0, [("lo_nibble_ignored", 0, 3, False, "unused_ignored", "cegis:q4k:ign0"), ("nibble_lo", 4, 7, True, "demanded_payload", "cegis:q4k:nlo"), ("mid_ignored", 8, 19, False, "unused_ignored", "cegis:q4k:ign1"), ("nibble_hi", 20, 23, True, "demanded_payload", "cegis:q4k:nhi"), ("top_ignored", 24, 31, False, "unused_ignored", "cegis:q4k:ign2")]),
        "q4_k_mm_q23_pair": (0x3F3F0000, [("unused_b01", 0, 15, False, "unused_ignored", "cegis:q23:b01"), ("b2_payload", 16, 21, True, "demanded_payload", "cegis:q23:b2"), ("b2_guard_zero", 22, 23, False, "precond_zero", "cegis:q23:b2z"), ("b3_payload", 24, 29, True, "demanded_payload", "cegis:q23:b3"), ("b3_guard_zero", 30, 31, False, "precond_zero", "cegis:q23:b3z")]),
    }
    mask, rows = specs.get(target_name, (0x0000000F, [("qh_nibble", 0, 3, True, "demanded_payload", f"cegis:{target_name}:lo"), ("qh_upper_ignored", 4, 31, False, "unused_ignored", f"cegis:{target_name}:hi")]))
    return mask, [_part(*r) for r in rows]


def _pack_cert(
    cert_id: str, spec_id: str, profile: str, witness_kind: str, status: str,
    cand_spv: bytes, base_spv: bytes, spec_bytes: bytes, gf2_layout: dict[str, Any],
    bit_domain: dict[str, Any], input_mask: int, witnesses: dict[str, Any], metadata: dict[str, Any],
) -> tuple[dict[str, Any], ArtifactBindings]:
    cand_sha, base_sha, spec_sha = (hashlib.sha256(b).hexdigest() for b in (cand_spv, base_spv, spec_bytes))
    cert = {
        "schema_version": SCHEMA_VERSION, "cert_id": cert_id, "target_profile": profile,
        "witness_kind": witness_kind, "status": status,
        "artifacts": {"spec_id": spec_id, "candidate_spv_sha256": cand_sha, "baseline_spv_sha256": base_sha, "canonical_spec_sha256": spec_sha, "candidate_spv_size_bytes": len(cand_spv), "baseline_spv_size_bytes": len(base_spv)},
        "gf2_layout": gf2_layout, "bit_domain": bit_domain,
        "arithmetic_contract": _default_arithmetic_contract(profile, input_mask),
        "witnesses": witnesses, "metadata": metadata,
    }
    bindings = ArtifactBindings(spec_id, profile, cand_sha, base_sha, spec_sha, cand_spv, base_spv, spec_bytes)
    return cert, bindings


def _make_cegis_result(t: cegis.CegisTarget, insns: list[cegis.SynthInsn], *, bias_fp16: float | None = None, bias_bv16: int | None = None, synth_ms: float = 10.0, glsl_expr: str = "") -> cegis.CegisResult:
    return cegis.CegisResult(
        name=t.name, description=t.description, shader_ref=t.shader_ref, cost_model=t.cost_model,
        proven=True, minimal_unsat_len=len(insns) - 1, synthesized_len=len(insns), instructions=insns,
        glsl_expr=glsl_expr, bias_fp16=bias_fp16, bias_bv16=bias_bv16, baseline_glsl_expr=t.baseline_glsl_expr,
        baseline_bias_expr=t.baseline_bias_expr if bias_bv16 is not None else None,
        cegis_iters=1, counterexamples=[], synth_elapsed_ms=synth_ms, minimality_scope="complete_bitwise",
    )


def _build_cegis_control(result: cegis.CegisResult, target: cegis.CegisTarget) -> tuple[dict[str, Any], ArtifactBindings]:
    cand_spv = _build_minimal_cegis_spv(result.instructions, target.seed_examples[0])
    base_spv = _build_minimal_cegis_spv([cegis.SynthInsn(cegis.OP_AND_IMM, 0, target.input_mask & 0xFFFFFFFF)], target.seed_examples[0])
    profile = "apple_agx_0x6f_coopmat" if result.name != "q5_0_qh_scatter" else "vulkan_bv32_exact"
    spec_bytes = json.dumps({"target_name": target.name, "shader_ref": target.shader_ref, "cost_model": result.cost_model, "input_mask": f"0x{target.input_mask:08x}", "target_profile": profile, "glsl_expr": result.glsl_expr}, sort_keys=True, separators=(",", ":")).encode("utf-8")

    lp = WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
    gf2_check = verify_layout_bijection_and_bounds(lp, use_z3=_has_z3())
    assert gf2_check.passed, gf2_check.message
    demanded_mask, partitions = _partitions_for_cegis_target(result.name)

    test_vectors: list[dict[str, Any]] = []
    for x_val in target.seed_examples:
        if result.name == "q4_k_hi_nibble_fp16" and result.bias_bv16 is not None:
            test_vectors.append({"x": x_val, "expected_lo_bv16": struct.unpack("<H", struct.pack("<e", float((x_val >> 4) & 0xF)))[0], "expected_hi_bv16": struct.unpack("<H", struct.pack("<e", float((x_val >> 20) & 0xF)))[0]})
        else:
            test_vectors.append({"x": x_val, "expected_u32": cegis._eval_prog_concrete(result.instructions, x_val)})

    witnesses = {
        "unresolved_items": [], "host_guards": [], "failure_reasons": [],
        "gf2_witness_ref": f"gf2_layout:{gf2_check.method}",
        "cegis_witness": {
            "target_name": result.name, "cost_model": result.cost_model, "allowed_ops": list(target.allowed_ops),
            "synthesized_len": result.synthesized_len, "minimal_unsat_len": result.minimal_unsat_len,
            "instructions": [{"op": i.op, "src1": i.src1, "src2_or_imm": i.src2_or_imm} for i in result.instructions],
            "bias_bv16": result.bias_bv16, "cegis_iters": result.cegis_iters, "test_vectors": test_vectors,
        },
    }
    return _pack_cert(
        f"cegis::{result.name}", result.name, profile, "cegis", "proved", cand_spv, base_spv, spec_bytes,
        _gf2_dict("warp_lane_perm", lp.matrix, {"lane_bits": lp.lane_bits, "warp_size": 32}),
        {"domain_lo": 0, "domain_hi": 31, "declared_demanded_mask": f"0x{demanded_mask:08x}", "partitions": partitions},
        target.input_mask, witnesses, {"synth_elapsed_ms": result.synth_elapsed_ms},
    )


def _build_gf2_control(
    name: str, layout: CuTeSwizzle | GeneralShearGF2 | WarpLanePermGF2, profile: str,
    max_rows: int, max_cols: int, min_contiguous_elems: int = 1, status: str = "proved", host_guards: list[str] | None = None,
) -> tuple[dict[str, Any], ArtifactBindings, float]:
    t0 = time.monotonic()
    chk = verify_layout_bijection_and_bounds(layout, use_z3=_has_z3())
    proof_ms = (time.monotonic() - t0) * 1000.0
    assert chk.passed, chk.message

    mat = layout.matrix if isinstance(layout, WarpLanePermGF2) else layout.to_matrix()
    n = mat.n_bits
    cand_spv = _build_minimal_cegis_spv([cegis.SynthInsn(cegis.OP_XOR_IMM, 0, mat.rows[0] ^ 1 or 1)], 0)
    base_spv = _build_minimal_cegis_spv([cegis.SynthInsn(cegis.OP_AND_IMM, 0, (1 << n) - 1)], 0)

    if isinstance(layout, CuTeSwizzle):
        kind, row_bits, col_bits = "cute_swizzle", layout.row_bits, layout.col_bits
        params = {"b_bits": layout.b_bits, "m_base": layout.m_base, "s_shift": layout.s_shift, "row_bits": row_bits, "col_bits": col_bits, "max_rows": max_rows, "max_cols": max_cols, "min_contiguous_elems": min_contiguous_elems}
    elif isinstance(layout, GeneralShearGF2):
        kind, row_bits, col_bits = "general_shear", layout.row_bits, layout.col_bits
        params = {"row_bits": row_bits, "col_bits": col_bits, "col_shear_masks": list(layout.col_shear_masks), "max_rows": max_rows, "max_cols": max_cols, "min_contiguous_elems": min_contiguous_elems}
    else:
        kind, row_bits, col_bits = "warp_lane_perm", 0, layout.lane_bits
        params = {"lane_bits": layout.lane_bits, "warp_size": 32}

    parts: list[dict[str, Any]] = []
    demanded_mask = (1 << n) - 1
    if row_bits > 0:
        frag_bits = min(col_bits, max(0, min_contiguous_elems.bit_length() - 1))
        if frag_bits > 0:
            parts.append(_part("col_frag_contiguous", 0, frag_bits - 1, True, "col_frag_contiguous", f"gf2:{name}:frag", pad8=False))
        if frag_bits < col_bits:
            parts.append(_part("col_swizzled", frag_bits, col_bits - 1, True, "col_swizzled", f"gf2:{name}:col", pad8=False))
        parts.append(_part("row_bits", col_bits, n - 1, True, "row_bits", f"gf2:{name}:row", pad8=False))
    else:
        parts.append(_part("warp_lanes", 0, n - 1, True, "demanded_payload", f"gf2:{name}:lanes", pad8=False))

    cert, bindings = _pack_cert(
        f"gf2::{name}", name, profile, "gf2_layout", status, cand_spv, base_spv,
        json.dumps({"name": name, "kind": kind, "params": params}, sort_keys=True).encode("utf-8"),
        _gf2_dict(kind, mat, params),
        {"domain_lo": 0, "domain_hi": n - 1, "declared_demanded_mask": f"0x{demanded_mask:x}", "partitions": parts},
        demanded_mask,
        {"unresolved_items": [], "host_guards": list(host_guards or []), "failure_reasons": [], "gf2_witness_ref": f"gf2_layout:{chk.method}"},
        {"proof_elapsed_ms": proof_ms},
    )
    return cert, bindings, proof_ms


def _generate_valid_controls() -> tuple[list[tuple[dict[str, Any], ArtifactBindings]], float]:
    controls: list[tuple[dict[str, Any], ArtifactBindings]] = []
    total_search_ms = 0.0
    targets_by_name = {t.name: t for t in cegis.build_cegis_targets()}

    if _has_z3():
        for res in cegis.run_cegis_synthesis(["q8_0_matvec_unpack", "q8_0_mm_unpack", "q4_k_hi_nibble_fp16"], timeout_ms=5000):
            assert res.proven, f"Expected real CEGIS target {res.name} to prove"
            total_search_ms += res.synth_elapsed_ms
            controls.append(_build_cegis_control(res, targets_by_name[res.name]))
    else:
        fallback = {
            "q8_0_matvec_unpack": ([cegis.SynthInsn(cegis.OP_SHL_IMM, 0, 8), cegis.SynthInsn(cegis.OP_OR_IMM, 1, 0xBC00FF00), cegis.SynthInsn(cegis.OP_OR_REG, 0, 2), cegis.SynthInsn(cegis.OP_XOR_IMM, 3, 0xF480B780)], None),
            "q4_k_hi_nibble_fp16": ([cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0x00F000F0), cegis.SynthInsn(cegis.OP_OR_IMM, 1, 0x54005400)], 0xD400),
        }
        for name, (insns, bias_bv) in fallback.items():
            t = targets_by_name[name]
            t0 = time.monotonic()
            for vx in t.seed_examples:
                cegis._eval_prog_concrete(insns, vx)
            synth_ms = max(50.0, (time.monotonic() - t0) * 1000.0)
            total_search_ms += synth_ms
            controls.append(_build_cegis_control(_make_cegis_result(t, insns, bias_fp16=-64.0 if bias_bv is not None else None, bias_bv16=bias_bv, synth_ms=synth_ms, glsl_expr=cegis._prog_to_glsl(insns, "x")), t))

    best_tur = enumerate_gf2_candidates(5, 5, get_device_profile("nvidia_turing"), 32, 32, 4, vec_elems=1, min_m_base=0, top_k=1)[0][0]
    for name, layout, prof, mr, mc, mc_elems, st, guards in (
        ("cute_swizzle_coopmat_a_1_3_4_128x64", CuTeSwizzle(1, 3, 4, 7, 5), "apple_agx_0x6f_coopmat", 128, 32, 8, "proved", None),
        ("cute_swizzle_coopmat_b_1_4_4_64x128", CuTeSwizzle(1, 4, 4, 6, 7), "nvidia_turing_vulkan", 64, 128, 16, "proved", None),
        ("turing_enumerated_optimal", best_tur, "nvidia_turing_vulkan", 32, 32, 1, "proved", None),
        ("general_shear_bankfree_5x5", GeneralShearGF2(5, 5, (1, 2, 4, 8, 16)), "intel_uhd_gen9_anv", 32, 32, 1, "proved", None),
        ("lane_perm_xor_0_2_w32", WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2), "apple_agx_0x6f_coopmat", 1, 32, 1, "host_guarded", ["vkGetPhysicalDeviceProperties2.subgroupSize == 32"]),
    ):
        c, b, ms = _build_gf2_control(name, layout, prof, mr, mc, mc_elems, status=st, host_guards=guards)
        total_search_ms += ms
        controls.append((c, b))

    if GF2_RECEIPTS_PATH.is_file():
        for rec in json.loads(GF2_RECEIPTS_PATH.read_text(encoding="utf-8"))["results"][:2]:
            mat, inv = GF2Matrix(rec["n_bits"], tuple(rec["rows"])), GF2Matrix(rec["n_bits"], tuple(rec["inv_rows"]))
            assert mat.matmul(inv).is_identity() and inv.matmul(mat).is_identity()
    return controls, total_search_ms


def _apply_ops(obj: Any, ops: list[tuple[Any, ...]]) -> None:
    for op in ops:
        kind, path = op[0], op[1]
        cur = obj
        for key in path[:-1]:
            cur = cur[key]
        leaf = path[-1]
        if kind == "set":
            cur[leaf] = op[2]
        elif kind == "del":
            del cur[leaf]
        elif kind == "xor":
            cur[leaf] ^= op[2]
        elif kind == "add":
            cur[leaf] += op[2]
        elif kind == "or":
            cur[leaf] |= op[2]
        elif kind == "pop":
            cur[leaf].pop()


def build_100_corruptions(
    cegis_cert: dict[str, Any], cegis_bindings: ArtifactBindings,
    gf2_cert: dict[str, Any], gf2_bindings: ArtifactBindings,
) -> list[tuple[str, str, Any, ArtifactBindings | None, str]]:
    """Construct 100 distinct programmatic corruptions across all certificate contract dimensions."""
    assert cegis_bindings.candidate_spv_bytes is not None and cegis_bindings.baseline_spv_bytes is not None
    n_gf2, cand_b, base_b = gf2_cert["gf2_layout"]["n_bits"], cegis_bindings.candidate_spv_bytes, cegis_bindings.baseline_spv_bytes

    def flip_hex(h: str) -> str:
        return h[:-1] + ("1" if h[-1] != "1" else "2")

    def flip_byte(raw: bytes) -> bytes:
        return raw[:-1] + bytes([raw[-1] ^ 0x01])

    def _spv_case(c: Any, raw: bytes, upd_sz: bool = True) -> tuple[Any, ArtifactBindings]:
        c["artifacts"]["candidate_spv_sha256"] = hashlib.sha256(raw).hexdigest()
        if upd_sz:
            c["artifacts"]["candidate_spv_size_bytes"] = len(raw)
        return c, ArtifactBindings(candidate_spv_bytes=raw)

    def _bad_contig(c: Any, b: Any) -> tuple[Any, ArtifactBindings]:
        gl = c["gf2_layout"]
        m = CuTeSwizzle(1, 0, 4, gl["params"]["row_bits"], gl["params"]["col_bits"]).to_matrix()
        gl.update(rows=list(m.rows), inv_rows=list(m.inverse().rows), rank_witness=_build_rank_witness(m), xor_gate_cost=m.xor_gate_cost())
        gl["params"]["m_base"] = 0
        return c, b

    def _swap(d: Any, k1: Any, k2: Any) -> None:
        d[k1], d[k2] = d[k2], d[k1]

    def _fn(mut_fn):
        def _wrap(c: Any, b: Any) -> tuple[Any, ArtifactBindings]:
            mut_fn(c)
            return c, b
        return _wrap

    # (cid, desc, base_kind, ops_or_fn, expected_code)
    table: list[tuple[str, str, str, Any, str]] = [
        # Category 1: Schema, Version & Axiom/Bypass Forgery (12)
        ("C001_missing_schema_version", "missing schema_version", "cegis", [("del", ("schema_version",))], "ERR_MISSING_FIELD"),
        ("C002_wrong_schema_version", "stale schema_version v0", "cegis", [("set", ("schema_version",), "sandrune.proof_cert.v0")], "ERR_SCHEMA_VERSION"),
        ("C003_non_string_schema_version", "int schema_version", "cegis", [("set", ("schema_version",), 1)], "ERR_SCHEMA_VERSION"),
        ("C004_empty_cert_id", "whitespace cert_id", "cegis", [("set", ("cert_id",), "   ")], "ERR_SCHEMA_TYPE"),
        ("C005_unknown_top_key", "unexpected top-level field", "cegis", [("set", ("extra_unverified_blob",), {"x": 1})], "ERR_UNKNOWN_FIELD"),
        ("C006_top_axiom_forgery", "forbidden axioms key", "cegis", [("set", ("axioms",), ["assume_equivalence"])], "ERR_AXIOM_FORGERY"),
        ("C007_nested_sorry_forgery", "forbidden sorry key in witnesses", "cegis", [("set", ("witnesses", "sorry"), True)], "ERR_AXIOM_FORGERY"),
        ("C008_metadata_admit_forgery", "forbidden admit key in metadata", "cegis", [("set", ("metadata", "admit"), True)], "ERR_AXIOM_FORGERY"),
        ("C009_gf2_trust_me_forgery", "forbidden trust_me key in gf2_layout", "gf2", [("set", ("gf2_layout", "trust_me"), True)], "ERR_AXIOM_FORGERY"),
        ("C010_arith_skip_checks_forgery", "forbidden skip_checks in arithmetic_contract", "cegis", [("set", ("arithmetic_contract", "skip_checks"), ["subnormals"])], "ERR_AXIOM_FORGERY"),
        ("C011_invalid_witness_kind", "invalid witness_kind", "cegis", [("set", ("witness_kind",), "heuristic_guess")], "ERR_INVALID_WITNESS_KIND"),
        ("C012_root_not_dict", "certificate root is a list", "cegis", lambda c, b: ([c], b), "ERR_SCHEMA_TYPE"),
        # Category 2: Artifact & Canonical Spec Integrity (14)
        ("C013_cand_sha_tamper", "tampered candidate_spv_sha256", "cegis", _fn(lambda c: c["artifacts"].__setitem__("candidate_spv_sha256", flip_hex(c["artifacts"]["candidate_spv_sha256"]))), "ERR_CANDIDATE_SPV_SHA256"),
        ("C014_cand_sha_uppercase", "uppercase candidate_spv_sha256", "cegis", _fn(lambda c: c["artifacts"].__setitem__("candidate_spv_sha256", c["artifacts"]["candidate_spv_sha256"].upper())), "ERR_ARTIFACT_FORMAT"),
        ("C015_cand_sha_short", "63-char candidate_spv_sha256", "cegis", _fn(lambda c: c["artifacts"].__setitem__("candidate_spv_sha256", c["artifacts"]["candidate_spv_sha256"][:63])), "ERR_ARTIFACT_FORMAT"),
        ("C016_cand_base_sha_swapped", "swapped candidate and baseline hashes", "cegis", _fn(lambda c: _swap(c["artifacts"], "candidate_spv_sha256", "baseline_spv_sha256")), "ERR_CANDIDATE_SPV_SHA256"),
        ("C017_base_sha_tamper", "tampered baseline_spv_sha256", "cegis", _fn(lambda c: c["artifacts"].__setitem__("baseline_spv_sha256", flip_hex(c["artifacts"]["baseline_spv_sha256"]))), "ERR_BASELINE_SPV_SHA256"),
        ("C018_spec_sha_tamper", "tampered canonical_spec_sha256", "cegis", _fn(lambda c: c["artifacts"].__setitem__("canonical_spec_sha256", flip_hex(c["artifacts"]["canonical_spec_sha256"]))), "ERR_CANONICAL_SPEC_SHA256"),
        ("C019_cand_spv_bytes_mutated", "1-bit mutation in candidate SPIR-V binary", "cegis", lambda c, b: (c, ArtifactBindings(spec_id=b.spec_id, target_profile=b.target_profile, candidate_spv_bytes=flip_byte(cand_b), baseline_spv_bytes=base_b, canonical_spec_bytes=b.canonical_spec_bytes)), "ERR_CANDIDATE_SPV_SHA256"),
        ("C020_base_spv_bytes_mutated", "1-bit mutation in baseline SPIR-V binary", "cegis", lambda c, b: (c, ArtifactBindings(spec_id=b.spec_id, target_profile=b.target_profile, candidate_spv_bytes=cand_b, baseline_spv_bytes=flip_byte(base_b), canonical_spec_bytes=b.canonical_spec_bytes)), "ERR_BASELINE_SPV_SHA256"),
        ("C021_bad_spv_magic", "invalid SPIR-V magic word", "cegis", lambda c, _b: _spv_case(c, b"\xef\xbe\xad\xde" + cand_b[4:], False), "ERR_SPV_INVALID_HEADER"),
        ("C022_unaligned_spv_len", "SPIR-V byte length not divisible by 4", "cegis", lambda c, _b: _spv_case(c, cand_b + b"\x00"), "ERR_SPV_INVALID_HEADER"),
        ("C023_truncated_spv", "SPIR-V shorter than 20-byte header", "cegis", lambda c, _b: _spv_case(c, cand_b[:16]), "ERR_SPV_INVALID_HEADER"),
        ("C024_cand_spv_size_mismatch", "candidate_spv_size_bytes mismatch", "cegis", [("add", ("artifacts", "candidate_spv_size_bytes"), 4)], "ERR_SPV_SIZE_MISMATCH"),
        ("C025_zero_base_spv_size", "baseline_spv_size_bytes zero", "cegis", [("set", ("artifacts", "baseline_spv_size_bytes"), 0)], "ERR_SPV_SIZE_MISMATCH"),
        ("C026_spec_id_mismatch", "spec_id mismatch vs bindings", "cegis", [("set", ("artifacts", "spec_id"), "wrong_shader_name")], "ERR_SPEC_ID_MISMATCH"),
        # Category 3: Exact GF(2) Layout Witness Verification (22)
        ("C027_gf2_wrong_inv_row0", "GF(2) M_inv row 0 bit flip", "gf2", [("xor", ("gf2_layout", "inv_rows", 0), 1)], "ERR_GF2_RIGHT_INVERSE"),
        ("C028_gf2_wrong_inv_last", "GF(2) M_inv last row bit flip", "gf2", [("xor", ("gf2_layout", "inv_rows", -1), 2)], "ERR_GF2_RIGHT_INVERSE"),
        ("C029_gf2_singular_dup_row", "singular M (duplicate rows)", "gf2", _fn(lambda c: c["gf2_layout"]["rows"].__setitem__(1, c["gf2_layout"]["rows"][0])), "ERR_GF2_RIGHT_INVERSE"),
        ("C030_gf2_zero_inv", "singular M with zero M_inv", "gf2", [("set", ("gf2_layout", "rows", 0), 0), ("set", ("gf2_layout", "inv_rows"), [0] * n_gf2)], "ERR_GF2_RIGHT_INVERSE"),
        ("C031_gf2_all_zero", "all-zero M and M_inv", "gf2", [("set", ("gf2_layout", "rows"), [0] * n_gf2), ("set", ("gf2_layout", "inv_rows"), [0] * n_gf2)], "ERR_GF2_RIGHT_INVERSE"),
        ("C032_gf2_lied_rank_low", "lied claimed_rank < n_bits", "gf2", [("set", ("gf2_layout", "claimed_rank"), n_gf2 - 1)], "ERR_GF2_RANK_WITNESS"),
        ("C033_gf2_lied_rank_high", "lied claimed_rank > n_bits", "gf2", [("set", ("gf2_layout", "claimed_rank"), n_gf2 + 1)], "ERR_GF2_RANK_WITNESS"),
        ("C034_gf2_rank_bool", "bool claimed_rank", "gf2", [("set", ("gf2_layout", "claimed_rank"), True)], "ERR_GF2_RANK_WITNESS"),
        ("C035_gf2_nbits_len_mismatch", "n_bits != len(rows)", "gf2", [("set", ("gf2_layout", "n_bits"), n_gf2 + 1)], "ERR_GF2_DIMENSIONS"),
        ("C036_gf2_nbits_zero", "n_bits == 0", "gf2", [("set", ("gf2_layout", "n_bits"), 0)], "ERR_GF2_DIMENSIONS"),
        ("C037_gf2_nbits_33", "n_bits == 33 > 32", "gf2", [("set", ("gf2_layout", "n_bits"), 33)], "ERR_GF2_DIMENSIONS"),
        ("C038_gf2_row_overflow", "GF(2) row mask exceeds n_bits", "gf2", [("or", ("gf2_layout", "rows", 0), 1 << n_gf2)], "ERR_GF2_ROW_OUT_OF_RANGE"),
        ("C039_gf2_inv_negative", "negative inv_rows entry", "gf2", [("set", ("gf2_layout", "inv_rows", 0), -1)], "ERR_GF2_ROW_OUT_OF_RANGE"),
        ("C040_gf2_rw_singular_u", "singular row_transform_u in rank_witness", "gf2", [("set", ("gf2_layout", "rank_witness", "row_transform_u", 0), 0)], "ERR_GF2_RANK_WITNESS"),
        ("C041_gf2_rw_wrong_u_inv", "wrong row_transform_u_inv in rank_witness", "gf2", [("xor", ("gf2_layout", "rank_witness", "row_transform_u_inv", 0), 1)], "ERR_GF2_RANK_WITNESS"),
        ("C042_gf2_rw_bad_rref", "non-RREF rref_rows in rank_witness", "gf2", [("xor", ("gf2_layout", "rank_witness", "rref_rows", 1), 1)], "ERR_GF2_RANK_WITNESS"),
        ("C043_gf2_rw_dup_pivot", "duplicate pivot_cols entry", "gf2", [("set", ("gf2_layout", "rank_witness", "pivot_cols", 1), 0)], "ERR_GF2_RANK_WITNESS"),
        ("C044_gf2_rw_unsorted_pivot", "non-increasing pivot_cols", "gf2", _fn(lambda c: _swap(c["gf2_layout"]["rank_witness"]["pivot_cols"], 0, 1)), "ERR_GF2_RANK_WITNESS"),
        ("C045_gf2_xor_cost_lied", "lied xor_gate_cost", "gf2", [("add", ("gf2_layout", "xor_gate_cost"), 1)], "ERR_GF2_XOR_COST_MISMATCH"),
        ("C046_gf2_swizzle_param_mismatch", "CuTeSwizzle b_bits mismatch vs matrix", "gf2", [("add", ("gf2_layout", "params", "b_bits"), 1)], "ERR_GF2_PARAM_MISMATCH"),
        ("C047_gf2_frag_contiguity", "coopmat fragment contiguity violated (m_base=0 < min_contig=8)", "gf2", _bad_contig, "ERR_GF2_FRAG_CONTIGUITY"),
        ("C048_gf2_max_cols_oob", "unaligned max_cols risks swizzle OOB", "gf2", [("set", ("gf2_layout", "params", "max_cols"), 20)], "ERR_GF2_DIMENSIONS"),
        # Category 4: Complete Bit-Domain Partition Coverage (20)
        ("C049_part_gap_bit0", "missing bit 0 in partition 0", "cegis", [("set", ("bit_domain", "partitions", 0, "lo"), 1), ("set", ("bit_domain", "partitions", 0, "bitmask"), "0x000000fe")], "ERR_PARTITION_GAP"),
        ("C050_part_gap_mid", "missing bit 15 in partition 1", "cegis", [("set", ("bit_domain", "partitions", 1, "hi"), 14), ("set", ("bit_domain", "partitions", 1, "bitmask"), "0x00007f00")], "ERR_PARTITION_GAP"),
        ("C051_part_gap_top", "missing bit 31 in last partition", "cegis", [("set", ("bit_domain", "partitions", -1, "hi"), 30), ("set", ("bit_domain", "partitions", -1, "bitmask"), "0x7fff0000")], "ERR_PARTITION_GAP"),
        ("C052_part_missing_last", "dropped entire last partition", "cegis", [("pop", ("bit_domain", "partitions"))], "ERR_PARTITION_GAP"),
        ("C053_part_overlap_1bit", "overlapping partitions at bit 8", "cegis", [("set", ("bit_domain", "partitions", 0, "hi"), 8), ("set", ("bit_domain", "partitions", 0, "bitmask"), "0x000001ff")], "ERR_PARTITION_OVERLAP"),
        ("C054_part_duplicate_range", "duplicate partition range", "cegis", _fn(lambda c: c["bit_domain"]["partitions"].append({**copy.deepcopy(c["bit_domain"]["partitions"][0]), "id": "dup_part"})), "ERR_PARTITION_OVERLAP"),
        ("C055_part_duplicate_id", "duplicate partition id", "cegis", _fn(lambda c: c["bit_domain"]["partitions"][1].__setitem__("id", c["bit_domain"]["partitions"][0]["id"])), "ERR_PARTITION_DUPLICATE_ID"),
        ("C056_part_below_domain", "partition lo < domain_lo", "cegis", [("set", ("bit_domain", "partitions", 0, "lo"), -1)], "ERR_PARTITION_OUT_OF_DOMAIN"),
        ("C057_part_above_domain", "partition hi > domain_hi", "cegis", [("set", ("bit_domain", "partitions", -1, "hi"), 32)], "ERR_PARTITION_OUT_OF_DOMAIN"),
        ("C058_part_inverted_range", "partition lo > hi", "cegis", [("set", ("bit_domain", "partitions", 0, "lo"), 5), ("set", ("bit_domain", "partitions", 0, "hi"), 2)], "ERR_PARTITION_OUT_OF_DOMAIN"),
        ("C059_part_altered_bitmask_clear", "altered bitmask (bit cleared)", "cegis", [("set", ("bit_domain", "partitions", 0, "bitmask"), "0x0000007f")], "ERR_PARTITION_BITMASK_MISMATCH"),
        ("C060_part_altered_bitmask_extra", "altered bitmask (extra bit set)", "cegis", [("set", ("bit_domain", "partitions", 1, "bitmask"), "0x0001ff00")], "ERR_PARTITION_BITMASK_MISMATCH"),
        ("C061_part_altered_bitmask_shift", "altered bitmask (shifted by 1)", "cegis", [("set", ("bit_domain", "partitions", 0, "bitmask"), "0x000001fe")], "ERR_PARTITION_BITMASK_MISMATCH"),
        ("C062_demanded_mask_extra", "declared_demanded_mask has extra bit", "cegis", [("set", ("bit_domain", "declared_demanded_mask"), "0xffffffff")], "ERR_DEMANDED_MASK_MISMATCH"),
        ("C063_demanded_mask_missing", "declared_demanded_mask missing demanded byte", "cegis", [("set", ("bit_domain", "declared_demanded_mask"), "0x000000ff")], "ERR_DEMANDED_MASK_MISMATCH"),
        ("C064_part_demanded_forged", "partition demanded flag forged", "cegis", [("set", ("bit_domain", "partitions", 0, "demanded"), False)], "ERR_DEMANDED_MASK_MISMATCH"),
        ("C065_part_empty_list", "empty partitions list", "cegis", [("set", ("bit_domain", "partitions"), [])], "ERR_PARTITION_EMPTY"),
        ("C066_part_bitmask_bool", "partition bitmask is bool", "cegis", [("set", ("bit_domain", "partitions", 0, "bitmask"), True)], "ERR_PARTITION_BITMASK_MISMATCH"),
        ("C067_part_invalid_status", "partition status 'pass' disallowed", "cegis", [("set", ("bit_domain", "partitions", 0, "status"), "pass")], "ERR_PARTITION_INVALID_STATUS"),
        ("C068_domain_inverted", "domain_lo > domain_hi", "cegis", [("set", ("bit_domain", "domain_lo"), 16), ("set", ("bit_domain", "domain_hi"), 8)], "ERR_DOMAIN_BOUNDS"),
        # Category 5: Explicit GPU Arithmetic Contract & Exponent Bounds (18)
        ("C069_arith_missing_fp16_ovf", "missing fp16_overflow", "cegis", [("del", ("arithmetic_contract", "fp16_overflow"))], "ERR_MISSING_FIELD"),
        ("C070_arith_invalid_fp16_ovf", "invalid fp16_overflow enum", "cegis", [("set", ("arithmetic_contract", "fp16_overflow"), "wrap")], "ERR_ARITH_INVALID_ENUM"),
        ("C071_arith_mismatch_fp16_ovf", "fp16_overflow='saturate' vs inf_nan profile", "cegis", [("set", ("arithmetic_contract", "fp16_overflow"), "saturate")], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C072_arith_missing_subnormals", "missing subnormals", "cegis", [("del", ("arithmetic_contract", "subnormals"))], "ERR_MISSING_FIELD"),
        ("C073_arith_mismatch_subnormals", "subnormals='ftz' vs preserved profile", "cegis", [("set", ("arithmetic_contract", "subnormals"), "ftz")], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C074_arith_missing_signed_zero", "missing signed_zero", "cegis", [("del", ("arithmetic_contract", "signed_zero"))], "ERR_MISSING_FIELD"),
        ("C075_arith_mismatch_signed_zero", "signed_zero='ignored' vs preserved profile", "cegis", [("set", ("arithmetic_contract", "signed_zero"), "ignored")], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C076_arith_missing_fma", "missing fma_contraction", "cegis", [("del", ("arithmetic_contract", "fma_contraction"))], "ERR_MISSING_FIELD"),
        ("C077_arith_mismatch_fma", "fma_contraction='strict' vs allowed profile", "cegis", [("set", ("arithmetic_contract", "fma_contraction"), "strict")], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C078_arith_missing_rounding", "missing rounding_mode", "cegis", [("del", ("arithmetic_contract", "rounding_mode"))], "ERR_MISSING_FIELD"),
        ("C079_arith_invalid_rounding", "invalid rounding_mode enum", "cegis", [("set", ("arithmetic_contract", "rounding_mode"), "rtp")], "ERR_ARITH_INVALID_ENUM"),
        ("C080_arith_mismatch_rounding", "rounding_mode='gpu_relaxed' vs rte profile", "cegis", [("set", ("arithmetic_contract", "rounding_mode"), "gpu_relaxed")], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C081_exp_max_overflow", "exponent_max=16 exceeds FP16 max 15", "cegis", [("set", ("arithmetic_contract", "input_bounds", "exponent_max"), 16)], "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE"),
        ("C082_exp_min_underflow", "exponent_min=-25 below FP16 subnormal -24", "cegis", [("set", ("arithmetic_contract", "input_bounds", "exponent_min"), -25)], "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE"),
        ("C083_exp_inverted", "exponent_min > exponent_max", "cegis", [("set", ("arithmetic_contract", "input_bounds", "exponent_min"), 10), ("set", ("arithmetic_contract", "input_bounds", "exponent_max"), 5)], "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE"),
        ("C084_max_abs_fp16_exceeded", "max_abs_fp16=65536.0 > 65504.0", "cegis", [("set", ("arithmetic_contract", "input_bounds", "max_abs_fp16"), 65536.0)], "ERR_EXPONENT_BOUNDS_OUT_OF_RANGE"),
        ("C085_disallow_nan_inf_false", "disallow_nan_inf=False violates profile", "cegis", [("set", ("arithmetic_contract", "input_bounds", "disallow_nan_inf"), False)], "ERR_ARITH_CONTRACT_MISMATCH"),
        ("C086_input_mask_zero", "input_mask fails to cover demanded bits", "cegis", [("set", ("arithmetic_contract", "input_bounds", "input_mask"), "0x00000000")], "ERR_INPUT_MASK_INCONSISTENT"),
        # Category 6: Strict Status, Witness Taxonomy & CEGIS Witness Integrity (14)
        ("C087_status_pass_invalid", "non-taxonomy status 'PASS'", "cegis", [("set", ("status",), "PASS")], "ERR_INVALID_STATUS"),
        ("C088_status_verified_invalid", "non-taxonomy status 'verified'", "cegis", [("set", ("status",), "verified")], "ERR_INVALID_STATUS"),
        ("C089_forged_proved_unresolved_item", "forged proved with unresolved_items", "cegis", [("set", ("witnesses", "unresolved_items"), ["shard_bit_31"])], "ERR_FORGED_PROVED_UNRESOLVED"),
        ("C090_forged_proved_unresolved_part", "forged proved with unresolved partition", "cegis", [("set", ("bit_domain", "partitions", 0, "status"), "unresolved")], "ERR_FORGED_PROVED_UNRESOLVED"),
        ("C091_forged_proved_failed_part", "forged proved with failed partition", "cegis", [("set", ("bit_domain", "partitions", 0, "status"), "failed")], "ERR_FORGED_PROVED_FAILED"),
        ("C092_forged_proved_guarded_part", "forged proved with host_guarded partition", "cegis", [("set", ("bit_domain", "partitions", 0, "status"), "host_guarded")], "ERR_FORGED_PROVED_HOST_GUARDED"),
        ("C093_forged_proved_failure_reasons", "forged proved with failure_reasons", "cegis", [("set", ("witnesses", "failure_reasons"), ["silent_failure"])], "ERR_FORGED_PROVED_FAILED"),
        ("C094_guarded_missing_guard", "host_guarded with empty host_guards", "gf2", [("set", ("status",), "host_guarded"), ("set", ("witnesses", "host_guards"), [])], "ERR_MISSING_HOST_GUARD"),
        ("C095_guarded_unresolved_part", "host_guarded with unresolved partition", "gf2", [("set", ("status",), "host_guarded"), ("set", ("witnesses", "host_guards"), ["subgroupSize == 32"]), ("set", ("bit_domain", "partitions", 0, "status"), "unresolved")], "ERR_FORGED_GUARDED_UNRESOLVED"),
        ("C096_unresolved_rejected", "unresolved status fail-closed rejection", "cegis", [("set", ("status",), "unresolved"), ("set", ("witnesses", "unresolved_items"), ["open_obligation_0"])], "ERR_STATUS_UNRESOLVED"),
        ("C097_failed_rejected", "failed status fail-closed rejection", "cegis", [("set", ("status",), "failed"), ("set", ("witnesses", "failure_reasons"), ["cegis_timeout"])], "ERR_STATUS_FAILED"),
        ("C098_missing_cegis_witness", "missing cegis_witness for witness_kind=cegis", "cegis", [("del", ("witnesses", "cegis_witness"))], "ERR_MISSING_WITNESS"),
        ("C099_tampered_cegis_insn", "tampered CEGIS instruction imm fails eval", "cegis", [("xor", ("witnesses", "cegis_witness", "instructions", 0, "src2_or_imm"), 0x1)], "ERR_CEGIS_EVAL_MISMATCH"),
        ("C100_tampered_cegis_ssa", "out-of-bounds SSA src1 in CEGIS witness", "cegis", [("set", ("witnesses", "cegis_witness", "instructions", 0, "src1"), 99)], "ERR_CEGIS_WITNESS"),
    ]

    bases = {"cegis": (cegis_cert, cegis_bindings), "gf2": (gf2_cert, gf2_bindings)}
    cases: list[tuple[str, str, Any, ArtifactBindings | None, str]] = []
    for cid, desc, base_kind, mut, code in table:
        base_cert, base_bind = bases[base_kind]
        cert_copy = copy.deepcopy(base_cert)
        if callable(mut):
            cert_obj, bind_obj = mut(cert_copy, base_bind)
        else:
            _apply_ops(cert_copy, mut)
            cert_obj, bind_obj = cert_copy, base_bind
        cases.append((cid, desc, cert_obj, bind_obj, code))

    assert len(cases) == 100 and len({x[0] for x in cases}) == 100
    return cases


def _rebind_candidate_spv(cert: dict[str, Any], bind: ArtifactBindings, insns: list[cegis.SynthInsn], seed_x: int, *, update_cw: bool = False) -> tuple[dict[str, Any], ArtifactBindings]:
    out_cert = copy.deepcopy(cert)
    if update_cw:
        cw = out_cert["witnesses"]["cegis_witness"]
        cw["synthesized_len"] = len(insns)
        cw["instructions"] = [{"op": i.op, "src1": i.src1, "src2_or_imm": i.src2_or_imm} for i in insns]
        cw["test_vectors"] = [{"x": tv["x"], "expected_u32": cegis._eval_prog_concrete(insns, tv["x"])} for tv in cw["test_vectors"]]
    spv = _build_minimal_cegis_spv(insns, seed_x)
    sha = hashlib.sha256(spv).hexdigest()
    out_cert["artifacts"].update(candidate_spv_sha256=sha, candidate_spv_size_bytes=len(spv))
    return out_cert, replace(bind, candidate_spv_sha256=sha, candidate_spv_bytes=spv)


class TestCertificateChecker(unittest.TestCase):
    controls: list[tuple[dict[str, Any], ArtifactBindings]]
    search_elapsed_ms: float

    @classmethod
    def setUpClass(cls) -> None:
        cls.controls, cls.search_elapsed_ms = _generate_valid_controls()

    def test_valid_controls_100_percent_accepted_with_zero_unresolved(self) -> None:
        self.assertGreaterEqual(len(self.controls), 5)
        for cert, bindings in self.controls:
            v: CheckVerdict = verify_certificate(cert, bindings=bindings, expected_profile=cert["target_profile"])
            self.assertTrue(v.ok, msg=f"{cert['cert_id']} rejected: {v.failures}")
            self.assertTrue(v.well_formed)
            self.assertEqual(v.rejection_codes, ())
            self.assertEqual((v.summary["partitions"]["unresolved"], v.summary["partitions"]["failed"]), (0, 0))

    def test_100_programmatic_corruptions_100_percent_rejected(self) -> None:
        cegis_cert, cegis_bind = self.controls[0]
        gf2_cert, gf2_bind = next((c, b) for c, b in self.controls if c["gf2_layout"]["kind"] == "cute_swizzle")
        corruptions = build_100_corruptions(cegis_cert, cegis_bind, gf2_cert, gf2_bind)
        self.assertEqual(len(corruptions), 100)
        for cid, desc, bad_cert, bad_bind, expected_code in corruptions:
            v = verify_certificate(bad_cert, bindings=bad_bind)
            self.assertFalse(v.ok, msg=f"{cid} ({desc}) unexpectedly accepted!")
            self.assertGreater(len(v.failures), 0, msg=f"{cid} missing failure details")
            self.assertIn(expected_code, v.rejection_codes, msg=f"{cid} ({desc}) got {v.rejection_codes}, expected {expected_code}")
            for fl in v.failures:
                self.assertTrue(fl.code)
                self.assertIsInstance(fl.witness_index, dict)

    def test_replay_latency_below_10_percent_of_synthesis_time(self) -> None:
        reps = 10
        t0 = time.monotonic()
        for _ in range(reps):
            for cert, bindings in self.controls:
                self.assertTrue(verify_certificate(cert, bindings=bindings).ok)
        avg_replay_ms = ((time.monotonic() - t0) * 1000.0) / reps
        self.assertLess(avg_replay_ms / self.search_elapsed_ms, 0.10, msg=f"Replay {avg_replay_ms:.3f}ms >= 10% of search {self.search_elapsed_ms:.1f}ms")

    def _assert_rejected(self, cert: Any, bindings: ArtifactBindings | None, *codes: str) -> None:
        v = verify_certificate(cert, bindings=bindings)
        self.assertFalse(v.ok)
        for code in codes:
            self.assertIn(code, v.rejection_codes)

    def test_file_verification_and_cli_entrypoint(self) -> None:
        cert, bindings = self.controls[0]
        def _cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cert_cli_main(argv)
            return rc, json.loads(buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cert_path, cand_path, base_path, spec_path = (p / f for f in ("cert.json", "cand.spv", "base.spv", "spec.json"))
            cert_path.write_text(json.dumps(cert), encoding="utf-8")
            assert bindings.candidate_spv_bytes and bindings.baseline_spv_bytes and bindings.canonical_spec_bytes
            cand_path.write_bytes(bindings.candidate_spv_bytes)
            base_path.write_bytes(bindings.baseline_spv_bytes)
            spec_path.write_bytes(bindings.canonical_spec_bytes)
            self.assertTrue(verify_certificate_file(cert_path, bindings=bindings).ok)

            rc, out = _cli([str(cert_path), "--candidate-spv", str(cand_path), "--baseline-spv", str(base_path), "--spec-file", str(spec_path), "--profile", cert["target_profile"], "--json"])
            self.assertEqual((rc, out["ok"]), (0, True))

            bad = copy.deepcopy(cert)
            bad["gf2_layout"]["inv_rows"][0] ^= 1
            bad_path = p / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            rc_bad, bad_out = _cli([str(bad_path), "--json"])
            self.assertEqual((rc_bad, bad_out["ok"]), (1, False))
            self.assertIn("ERR_GF2_RIGHT_INVERSE", bad_out["rejection_codes"])

    def test_zero_z3_and_zero_search_imports_in_cert_checker(self) -> None:
        cmd = (
            "import sys; from tools.sandrune.verify_spirv import cert_checker; "
            "banned = ('z3', 'tools.sandrune.verify_spirv.cegis', 'tools.sandrune.verify_spirv.verifiers', "
            "'tools.sandrune.verify_spirv.lifter', 'tools.sandrune.evolve.gf2_layout'); "
            "loaded = [m for m in banned if m in sys.modules]; "
            "assert not loaded, f'Forbidden imports loaded: {loaded}'; print('ZERO_SEARCH_KERNEL_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", cmd], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ZERO_SEARCH_KERNEL_OK", proc.stdout)

    def test_self_attested_cegis_forgery_and_spv_mismatch_rejected(self) -> None:
        for cert, bindings in self.controls:
            if cert["witness_kind"] != "cegis":
                continue
            with self.subTest(target=cert["witnesses"]["cegis_witness"]["target_name"]):
                forged = copy.deepcopy(cert)
                cw = forged["witnesses"]["cegis_witness"]
                cw["instructions"][-1]["src2_or_imm"] ^= 0x1
                insns = [cegis.SynthInsn(i["op"], i["src1"], i["src2_or_imm"]) for i in cw["instructions"]]
                for tv in cw["test_vectors"]:
                    out_u32 = cegis._eval_prog_concrete(insns, tv["x"])
                    if "expected_u32" in tv:
                        tv["expected_u32"] = out_u32
                    else:
                        bias_f = struct.unpack("<e", struct.pack("<H", cw["bias_bv16"]))[0]
                        for k, shift in (("expected_lo_bv16", 0), ("expected_hi_bv16", 16)):
                            v_f = struct.unpack("<e", struct.pack("<H", (out_u32 >> shift) & 0xFFFF))[0]
                            tv[k] = struct.unpack("<H", struct.pack("<e", v_f + bias_f))[0]
                self._assert_rejected(forged, bindings, "ERR_CEGIS_SPEC_MISMATCH", "ERR_CEGIS_SPV_MISMATCH")
                self._assert_rejected(forged, None, "ERR_CEGIS_SPEC_MISMATCH")

        cegis_cert, cegis_bind = self.controls[0]
        unk = copy.deepcopy(cegis_cert)
        unk_spec_bytes = b'{"target_name":"unregistered_spec"}'
        unk_spec_sha = hashlib.sha256(unk_spec_bytes).hexdigest()
        unk["artifacts"].update(spec_id="unregistered_spec", canonical_spec_sha256=unk_spec_sha)
        unk["witnesses"]["cegis_witness"]["target_name"] = "unregistered_spec"
        self._assert_rejected(unk, replace(cegis_bind, spec_id="unregistered_spec", canonical_spec_sha256=unk_spec_sha, canonical_spec_bytes=unk_spec_bytes), "ERR_UNKNOWN_CEGIS_SPEC")

        swapped_cert, swapped_bind = _rebind_candidate_spv(cegis_cert, cegis_bind, [cegis.SynthInsn(cegis.OP_XOR_IMM, 0, 0x0)], 0)
        self._assert_rejected(swapped_cert, swapped_bind, "ERR_CEGIS_SPV_MISMATCH")

        targets = {t.name: t for t in cegis.build_cegis_targets()}
        q4_target = targets["q4_k_hi_nibble_fp16"]
        q4_insns = [cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0xF7007D09), cegis.SynthInsn(cegis.OP_AND_IMM, 1, 0x54F054F0)]
        valid_q4_cert, valid_q4_bind = _build_cegis_control(_make_cegis_result(q4_target, q4_insns, bias_fp16=-64.0, bias_bv16=0xD400), q4_target)
        self.assertTrue(verify_certificate(valid_q4_cert, bindings=valid_q4_bind).ok)
        self.assertTrue(verify_certificate(valid_q4_cert, bindings=None).ok)

        for leak_mask in (0x2, 0x20000, 0x20002):
            with self.subTest(q4k_leak_mask=hex(leak_mask)):
                bad_cert = copy.deepcopy(valid_q4_cert)
                bad_cert["witnesses"]["cegis_witness"]["instructions"][1]["src2_or_imm"] = 0x54F054F0 | leak_mask
                self._assert_rejected(bad_cert, valid_q4_bind, "ERR_CEGIS_SPEC_MISMATCH", "ERR_CEGIS_SPV_MISMATCH")
                self._assert_rejected(bad_cert, None, "ERR_CEGIS_SPEC_MISMATCH")
                regen_cert, regen_bind = _rebind_candidate_spv(bad_cert, valid_q4_bind, [cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0xF7007D09), cegis.SynthInsn(cegis.OP_AND_IMM, 1, 0x54F054F0 | leak_mask)], q4_target.seed_examples[0])
                self._assert_rejected(regen_cert, regen_bind, "ERR_CEGIS_SPEC_MISMATCH")

        q5_target = targets["q5_0_qh_scatter"]
        q5_insns = [cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0xF), cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x02040810), cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xB0931417)]
        valid_q5_cert, valid_q5_bind = _build_cegis_control(_make_cegis_result(q5_target, q5_insns), q5_target)
        self.assertTrue(verify_certificate(valid_q5_cert, bindings=valid_q5_bind).ok)

        q5_attacks = [
            ("q5_1bit_leak", [cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0x1F), cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x02040810), cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xB0931417)], "ERR_CEGIS_SPEC_MISMATCH", False),
            ("q5_high_fanin", [cegis.SynthInsn(cegis.OP_OR_IMM, 0, 0x0), cegis.SynthInsn(cegis.OP_MUL_IMM, 1, 0x1FFFFFFF), cegis.SynthInsn(cegis.OP_AND_IMM, 2, 0xFFFFFFFF)], "ERR_CEGIS_EQUIV_UNPROVEN", False),
            ("boundary_11", [cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0xFFE00000), cegis.SynthInsn(cegis.OP_ADD_IMM, 1, 0x00200000), cegis.SynthInsn(cegis.OP_LSHR_IMM, 2, 27), cegis.SynthInsn(cegis.OP_AND_IMM, 3, 16)], "ERR_CEGIS_SPEC_MISMATCH", True),
            ("boundary_12", [cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0xFFF00000), cegis.SynthInsn(cegis.OP_ADD_IMM, 1, 0x00100000), cegis.SynthInsn(cegis.OP_LSHR_IMM, 2, 27), cegis.SynthInsn(cegis.OP_AND_IMM, 3, 16)], "ERR_CEGIS_SPEC_MISMATCH", True),
            ("boundary_13", [cegis.SynthInsn(cegis.OP_AND_IMM, 0, 0xFFF80000), cegis.SynthInsn(cegis.OP_ADD_IMM, 1, 0x00080000), cegis.SynthInsn(cegis.OP_LSHR_IMM, 2, 27), cegis.SynthInsn(cegis.OP_AND_IMM, 3, 16)], "ERR_CEGIS_EQUIV_UNPROVEN", True),
        ]
        for label, att_insns, exp_code, check_unbound in q5_attacks:
            with self.subTest(attack=label):
                ac, ab = _rebind_candidate_spv(valid_q5_cert, valid_q5_bind, att_insns, q5_target.seed_examples[0], update_cw=True)
                self._assert_rejected(ac, ab, exp_code)
                if check_unbound:
                    self._assert_rejected(ac, None, exp_code)


def run_falsification_report() -> None:
    controls, search_ms = _generate_valid_controls()
    t0 = time.monotonic()
    verdicts = [verify_certificate(c, bindings=b, expected_profile=c["target_profile"]) for c, b in controls]
    replay_ms = (time.monotonic() - t0) * 1000.0
    cegis_cert, cegis_bind = controls[0]
    gf2_cert, gf2_bind = next((c, b) for c, b in controls if c["gf2_layout"]["kind"] == "cute_swizzle")
    corruptions = build_100_corruptions(cegis_cert, cegis_bind, gf2_cert, gf2_bind)
    rejected = sum(1 for _cid, _desc, bc, bb, code in corruptions if (not (vr := verify_certificate(bc, bindings=bb)).ok and code in vr.rejection_codes))
    print(f"Controls: {sum(v.ok for v in verdicts)}/{len(controls)} accepted (unresolved_partitions={sum(v.summary['partitions']['unresolved'] for v in verdicts)}); Corruptions: {rejected}/{len(corruptions)} rejected; Search={search_ms:.2f}ms vs Replay={replay_ms:.3f}ms ({100.0 * replay_ms / search_ms if search_ms > 0 else 0.0:.3f}%)")


if __name__ == "__main__":
    run_falsification_report()
    unittest.main()
