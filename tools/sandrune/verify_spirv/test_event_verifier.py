"""Falsification & Dual-Path Parity Test Suite for `event_verifier.py`."""

from __future__ import annotations

import json, random, subprocess, tempfile, unittest
from pathlib import Path
from unittest import mock

from tools.sandrune.verify_spirv.event_verifier import (
    BarrierEvent, BufferBinding, CERT_SCHEMA_V1, KernelLaunchConfig, KernelTrace,
    MemoryEvent, SharedMemRegion, SourceLocation, UnknownOpEvent, VerifierDiscrepancyError,
    build_certificate, verify_certificate, verify_trace, verify_trace_fast, verify_trace_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _loc(fname: str, line: int, col: int = 4, spv_id: int = 100) -> SourceLocation:
    return SourceLocation(file=fname, line=line, col=col, spv_id=spv_id)


def _mem(
    op: str, space: str, byte_offset: int, access_bytes: int, align_bytes: int, line: int, *,
    wg: tuple[int, int, int] = (0, 0, 0), sg: int = 0, lane: int = 0,
    binding: int | None = None, view_name: str = "", region_name: str | None = None,
    phase: int = 0, predicate: bool = True, fname: str = "kernel.comp", spv_id: int = 200,
    logical_coords: dict[str, int] | None = None, owner_lane_id: int | None = None,
) -> MemoryEvent:
    return MemoryEvent(op, space, wg, sg, lane, binding, view_name, region_name, byte_offset, access_bytes, align_bytes, phase, predicate, _loc(fname, line, 8, spv_id + line), logical_coords, owner_lane_id)


def _bar(before: int, after: int, line: int, *, wg: tuple[int, int, int] = (0, 0, 0), semantics: str = "workgroup_acquire_release", fname: str = "kernel.comp") -> BarrierEvent:
    return BarrierEvent(wg, before, after, semantics, _loc(fname, line, 4, 900 + line))


def _tr(
    kname: str, kcls: str, events: list, *, grid: tuple[int, int, int] = (1, 1, 1), wg_x: int = 32,
    bindings: list[BufferBinding] | None = None, shared: list[SharedMemRegion] | None = None,
    params: dict | None = None, spv_sha256: str = "",
) -> KernelTrace:
    kw: dict = {"launch": KernelLaunchConfig(kname, kcls, grid, (wg_x, 1, 1), 32), "bindings": list(bindings or []), "shared_regions": list(shared or []), "events": events}
    if params is not None:
        kw["params"] = params
    if spv_sha256:
        kw["spv_sha256"] = spv_sha256
    return KernelTrace(**kw)


def _b_q1(n: int = 1, view: str = "block_q1_0_sb8", stride: int = 144) -> BufferBinding:
    return BufferBinding(0, "data_a_sb8", view, stride, stride, stride * n)


def _b_mx(n: int = 1) -> BufferBinding:
    return BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 272 * n)


def _b_iq(n: int = 4) -> BufferBinding:
    return BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * n)


_AGX_L_PARAMS = {"BM": 128, "BN": 128, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 16, "TM": 8, "TN": 8, "elem_bytes": 4, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True}
_AGX_L_SHORT = {k: v for k, v in _AGX_L_PARAMS.items() if k not in ("BN", "elem_bytes")}
_AGX_M_PARAMS = {"BM": 64, "BN": 64, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True}
_AGX_M_SHORT = {k: v for k, v in _AGX_M_PARAMS.items() if k != "BN"}
_XE_PARAMS = {"BM": 128, "BN": 128, "BK": 16, "SHMEM_STRIDE": 8, "NUM_WARPS": 32, "TM": 8, "TN": 16, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True}
_SHM_A16 = SharedMemRegion("buf_a", 0, 16384, alias_group="buf_a_stage", elem_align=4)
_SHM_S16 = SharedMemRegion("coopmat_stage", 0, 16384, alias_group="buf_a_stage", elem_align=4)
_SHM_A8 = SharedMemRegion("buf_a", 0, 8192, alias_group="buf_a_stage", elem_align=4)


def build_valid_traces() -> dict[str, KernelTrace]:
    return {
        "valid_q1_0_sb8_matvec_uvec4": _tr(
            "mul_mat_vec_q1_0_pc", "q1_0_sb8",
            [_mem("load", "storage", o, 16, 16, ln, wg=wg, lane=la, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp", logical_coords={"sb": sb}) for o, ln, wg, la, sb in ((0, 41, (0, 0, 0), 0, 0), (112, 42, (0, 0, 0), 7, 0), (128, 44, (0, 0, 0), 0, 0), (272, 45, (1, 0, 0), 1, 1))]
            + [_mem("store", "storage", 0, 4, 4, 88, binding=2, view_name="data_d", fname="mul_mat_vec_q1_0_pc.comp", owner_lane_id=0)],
            grid=(4, 1, 1), bindings=[_b_q1(4), BufferBinding(1, "data_b_planes", "uint32", 4, 4, 1024), BufferBinding(2, "data_d", "float", 4, 4, 256)], spv_sha256="a" * 64,
        ),
        "valid_q1_0_sb8_mul_mm_multi_sb": _tr(
            "mul_mm_q1_0_pc", "q1_0_sb8",
            [_mem("load", "storage", 144 * 3 + 32, 16, 16, 62, lane=2, binding=0, view_name="data_a_sb8", fname="mul_mm_q1_0_pc.comp", logical_coords={"sb": 3}),
             _mem("store", "shared", 0, 4, 4, 70, sg=0, region_name="sh_p", fname="mul_mm_q1_0_pc.comp", owner_lane_id=0),
             _mem("store", "shared", 4, 4, 4, 70, sg=1, region_name="sh_p", fname="mul_mm_q1_0_pc.comp", owner_lane_id=0),
             _bar(0, 1, 75, fname="mul_mm_q1_0_pc.comp"),
             _mem("load", "shared", 4, 4, 4, 82, sg=0, region_name="sh_p", phase=1, fname="mul_mm_q1_0_pc.comp"),
             _mem("load", "shared", 0, 4, 4, 82, sg=1, region_name="sh_p", phase=1, fname="mul_mm_q1_0_pc.comp")],
            grid=(2, 1, 1), wg_x=64, bindings=[_b_q1(8, "block_q1_0_sb8_v4"), BufferBinding(2, "data_d", "float", 4, 4, 512)], shared=[SharedMemRegion("sh_p", 0, 4096, elem_align=4)],
        ),
        "valid_q1_0_sb8_predicated_off_tail": _tr("mul_mat_vec_q1_0_pc", "q1_0_sb8", [_mem("load", "storage", 0, 16, 16, 51, binding=0, view_name="data_a_sb8"), _mem("load", "storage", 144, 16, 16, 51, lane=31, binding=0, view_name="data_a_sb8", predicate=False)], bindings=[_b_q1(1)]),
        "valid_mxfp4_sb16_uvec2_and_u8": _tr(
            "mul_mm_mxfp4_sb16", "mxfp4_sb16",
            [_mem("load", "storage", o, sz, sz, ln, lane=la, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl", logical_coords={"blk": la}) for o, sz, ln, la in ((88, 8, 529, 5), (261, 1, 530, 5), (512, 8, 529, 15), (543, 1, 530, 15))],
            bindings=[_b_mx(4), BufferBinding(1, "data_b", "float16_t", 2, 2, 2048)],
        ),
        "valid_mxfp4_sb16_uvec4_qs_and_e": _tr("dequant_mxfp4_sb16", "mxfp4_sb16", [_mem("load", "storage", 0, 16, 16, 704, binding=0, view_name="a_mxfp4_sb16", logical_coords={"blk": 0}), _mem("load", "storage", 256, 16, 16, 708, lane=1, binding=0, view_name="a_mxfp4_sb16"), _mem("load", "storage", 512, 16, 16, 704, wg=(1, 0, 0), lane=2, binding=0, view_name="a_mxfp4_sb16", logical_coords={"blk": 15})], grid=(2, 1, 1), bindings=[_b_mx(2)]),
        "valid_iq_packed_view_single_binding0": _tr(
            "mul_mat_vec_iq2_xs", "iq_packed_view",
            [_mem("load", "storage", 0, 16, 16, 89, binding=0, view_name="data_a_packed16", fname="mul_mat_vec_iq2_xs.comp"),
             _mem("load", "storage", 66, 16, 2, 89, lane=1, binding=0, view_name="data_a_packed16", fname="mul_mat_vec_iq2_xs.comp"),
             _mem("store", "storage", 0, 4, 4, 150, binding=2, view_name="data_d", owner_lane_id=0),
             _mem("store", "storage", 4, 4, 4, 150, lane=1, binding=2, view_name="data_d", owner_lane_id=1)],
            bindings=[_b_iq(8), BufferBinding(1, "data_b_v4", "vec4", 16, 16, 4096), BufferBinding(2, "data_d", "float", 4, 4, 128)],
        ),
        "valid_iq_packed_view_shared_barrier": _tr(
            "mul_mat_vec_iq2_xs", "iq_packed_view",
            [_mem("store", "shared", 0, 16, 16, 21, region_name="sh_smask", owner_lane_id=0), _mem("store", "shared", 16, 16, 16, 21, lane=1, region_name="sh_smask", owner_lane_id=1),
             _bar(0, 1, 28, fname="mul_mat_vec_iq2_xs.comp"),
             _mem("load", "shared", 0, 16, 16, 95, sg=1, lane=5, region_name="sh_smask", phase=1), _mem("load", "shared", 16, 16, 16, 95, region_name="sh_smask", phase=1)],
            wg_x=64, bindings=[_b_iq(4)], shared=[SharedMemRegion("sh_smask", 0, 2048, elem_align=16)],
        ),
        "valid_mul_mm_tail_n_tail_guarded": _tr(
            "mul_mm_quant_f16", "mul_mm_tail",
            [_mem("load", "storage", 99 * 4, 4, 4, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "global_n": 99, "global_k": 0, "k_local": 0}),
             _mem("store", "shared", 99 * 2, 2, 2, 507, lane=3, region_name="buf_b_rm", logical_coords={"loadc_b": 96, "l": 3, "dst_col_b": 99, "k_local": 0}, owner_lane_id=3),
             _mem("store", "shared", 128 * 2, 2, 2, 507, lane=31, region_name="buf_b_rm", predicate=False, logical_coords={"loadc_b": 128, "l": 0}),
             _bar(0, 1, 512), _mem("load", "shared", 99 * 2, 2, 2, 525, region_name="buf_b_rm", phase=1)],
            wg_x=128, bindings=[BufferBinding(1, "data_b", "float", 4, 4, 64 * 100 * 4), BufferBinding(2, "data_d", "float", 4, 4, 128 * 100 * 4)],
            shared=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)], params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64, "M": 128},
        ),
        "valid_mul_mm_tail_bk_tail_guarded": _tr(
            "mul_mm_f16", "mul_mm_tail",
            [_mem("load", "storage", 79 * 32 * 2, 4, 4, 507, binding=1, view_name="data_b", logical_coords={"loadc_b": 0, "l": 0, "k_local": 15, "global_k": 79, "global_n": 0}),
             _mem("store", "shared", 15 * 32 * 2, 2, 2, 507, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0, "k_local": 15, "dst_col_b": 0}, owner_lane_id=0),
             _bar(0, 1, 512), _mem("load", "shared", 15 * 32 * 2, 2, 2, 525, lane=4, region_name="buf_b_rm", phase=1)],
            wg_x=64, bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 80 * 32 * 2)],
            shared=[SharedMemRegion("buf_b_rm", 0, 64 * 32 * 2, elem_align=2)], params={"BM": 128, "BN": 32, "BK": 64, "N": 32, "K": 80, "M": 128},
        ),
        "valid_coopmat_alias_agx_128x128_bk64": _tr(
            "mul_mm_cm1_agx_l", "coopmat_alias",
            [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", owner_lane_id=0), _mem("store", "shared", 0, 4, 4, 507, lane=1, region_name="buf_b_rm", owner_lane_id=1),
             _bar(0, 1, 512), _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=4, region_name="buf_a", phase=1), _mem("load", "shared", 0, 4, 4, 525, sg=1, lane=4, region_name="buf_b_rm", phase=1),
             _bar(1, 2, 545), _mem("store", "shared", 0, 4, 4, 560, region_name="coopmat_stage", phase=2, owner_lane_id=0),
             _bar(2, 3, 565), _mem("load", "shared", 0, 4, 4, 572, region_name="coopmat_stage", phase=3), _mem("store", "storage", 0, 4, 4, 580, binding=2, view_name="data_d", phase=3, owner_lane_id=0)],
            wg_x=512, bindings=[BufferBinding(2, "data_d", "float", 4, 4, 128 * 128 * 4)],
            shared=[_SHM_A16, _SHM_S16, SharedMemRegion("buf_b_rm", 16384, 16384, elem_align=2)], params=_AGX_L_PARAMS,
        ),
        "valid_coopmat_alias_agx_64x64_bk64": _tr("mul_mm_cm1_agx_m", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a"), _bar(0, 1, 512), _mem("load", "shared", 0, 4, 4, 532, sg=2, lane=1, region_name="buf_a", phase=1), _bar(1, 2, 545), _mem("store", "shared", 128, 4, 4, 560, sg=1, region_name="coopmat_stage", phase=2)], wg_x=128, bindings=[BufferBinding(2, "data_d", "float", 4, 4, 64 * 64 * 4)], shared=[_SHM_A8, SharedMemRegion("coopmat_stage", 0, 512, alias_group="buf_a_stage", elem_align=4), SharedMemRegion("buf_b_rm", 8192, 8192, elem_align=2)], params=_AGX_M_PARAMS),
        "valid_coopmat_alias_intel_xe_stage_dominates": _tr("mul_mm_cm1_xe", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a"), _bar(0, 1, 512), _mem("store", "shared", 8188, 4, 4, 560, region_name="coopmat_stage", phase=1)], wg_x=1024, shared=[_SHM_A8, SharedMemRegion("coopmat_stage", 0, 8192, alias_group="buf_a_stage", elem_align=4), SharedMemRegion("buf_b_rm", 8192, 4096, elem_align=2)], params=_XE_PARAMS),
        "valid_coopmat_alias_bf16_non_aliased": _tr("mul_mm_bf16", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a"), _mem("store", "shared", 0, 4, 4, 560, sg=1, region_name="coopmat_stage")], wg_x=128, shared=[SharedMemRegion("buf_a", 0, 4096, elem_align=4), SharedMemRegion("coopmat_stage", 4096, 1024, elem_align=4)], params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": True, "is_f32acc": False, "use_coopmat_alias": False}),
        "valid_coopmat_alias_f32acc_non_aliased": _tr("mul_mm_f32acc", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a"), _bar(0, 1, 512), _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=2, region_name="buf_a", phase=1)], wg_x=128, shared=[SharedMemRegion("buf_a", 0, 4096, elem_align=4), SharedMemRegion("coopmat_stage", 4096, 4096, elem_align=4)], params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": True, "use_coopmat_alias": False}),
    }


def build_corrupt_traces() -> dict[str, KernelTrace]:
    return {
        "corrupt_q1_0_sb8_storage_oob": _tr("mul_mat_vec_q1_0_pc", "q1_0_sb8", [_mem("load", "storage", 144, 16, 16, 45, lane=9, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp")], bindings=[_b_q1(1)]),
        "corrupt_q1_0_sb8_uvec4_misaligned": _tr("mul_mat_vec_q1_0_pc", "q1_0_sb8", [_mem("load", "storage", 148, 16, 16, 46, lane=4, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp")], bindings=[_b_q1(2)]),
        "corrupt_q1_0_sb8_qs_d_straddle": _tr("mul_mm_q1_0_pc", "q1_0_sb8", [_mem("load", "storage", 120, 16, 8, 63, lane=3, binding=0, view_name="data_a_sb8", fname="mul_mm_q1_0_pc.comp")], bindings=[_b_q1(2)]),
        "corrupt_q1_0_sb8_bad_stride": _tr("mul_mat_vec_q1_0_pc", "q1_0_sb8", [_mem("load", "storage", 0, 16, 16, 41, lane=0, binding=0, view_name="data_a_sb8")], bindings=[_b_q1(2, stride=140)]),
        "corrupt_mxfp4_sb16_qs_e_straddle": _tr("mul_mm_mxfp4_sb16", "mxfp4_sb16", [_mem("load", "storage", 248, 16, 8, 529, lane=15, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl")], bindings=[_b_mx(2)]),
        "corrupt_mxfp4_sb16_sb_straddle": _tr("dequant_mxfp4_sb16", "mxfp4_sb16", [_mem("load", "storage", 270, 4, 2, 708, lane=2, binding=0, view_name="a_mxfp4_sb16")], bindings=[_b_mx(2)]),
        "corrupt_mxfp4_sb16_vec_misaligned": _tr("mul_mm_mxfp4_sb16", "mxfp4_sb16", [_mem("load", "storage", 4, 8, 4, 529, lane=1, binding=0, view_name="a_mxfp4_sb16")], bindings=[_b_mx(1)]),
        "corrupt_iq_packed_view_mixed_binding0": _tr("mul_mat_vec_iq2_xs", "iq_packed_view", [_mem("load", "storage", 0, 16, 16, 89, lane=0, binding=0, view_name="data_a_packed16")], bindings=[_b_iq(4), BufferBinding(0, "data_a_u32", "block_iq2_xs_packed32", 68, 68, 68 * 4)]),
        "corrupt_iq_packed_view_owner_mismatch": _tr("mul_mat_vec_iq2_xs", "iq_packed_view", [_mem("store", "storage", 12, 4, 4, 152, lane=7, binding=2, view_name="data_d", owner_lane_id=3)], bindings=[_b_iq(4), BufferBinding(2, "data_d", "float", 4, 4, 128)]),
        "corrupt_iq_packed_view_cross_lane_waw": _tr("mul_mat_vec_iq2_xs", "iq_packed_view", [_mem("store", "storage", 16, 4, 4, 150, lane=2, binding=2, view_name="data_d"), _mem("store", "storage", 18, 4, 2, 151, lane=5, binding=2, view_name="data_d")], bindings=[_b_iq(4), BufferBinding(2, "data_d", "float", 4, 4, 128)]),
        "corrupt_mul_mm_tail_loadc_b_ge_bn": _tr("mul_mm_quant_f16", "mul_mm_tail", [_mem("store", "shared", 127 * 2, 2, 2, 504, lane=15, region_name="buf_b_rm", logical_coords={"loadc_b": 96, "l": 32})], wg_x=128, bindings=[BufferBinding(1, "data_b", "float", 4, 4, 64 * 128 * 4)], shared=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)], params={"BM": 128, "BN": 128, "BK": 64, "N": 128, "K": 64}),
        "corrupt_mul_mm_tail_global_and_shmem_oob": _tr("mul_mm_quant_f16", "mul_mm_tail", [_mem("load", "storage", 64 * 100 * 2, 4, 2, 507, lane=20, binding=1, view_name="data_b", logical_coords={"loadc_b": 100, "l": 4, "global_n": 104}), _mem("store", "shared", 64 * 128 * 2, 2, 2, 507, lane=20, region_name="buf_b_rm", logical_coords={"k_local": 64})], wg_x=64, bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)], shared=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)], params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64}),
        "corrupt_coopmat_alias_insufficient_capacity": _tr("mul_mm_cm1_xe", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0)], wg_x=1024, shared=[SharedMemRegion("buf_a", 0, 4096, alias_group="buf_a_stage", elem_align=4), SharedMemRegion("coopmat_stage", 0, 8192, alias_group="buf_a_stage", elem_align=4)], params=_XE_PARAMS),
        "corrupt_coopmat_alias_disallowed_bf16": _tr("mul_mm_bf16_alias", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0)], wg_x=128, shared=[_SHM_A8, SharedMemRegion("coopmat_stage", 0, 512, alias_group="buf_a_stage", elem_align=4)], params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": True, "is_f32acc": False, "use_coopmat_alias": True}),
        "corrupt_coopmat_alias_missing_barrier": _tr("mul_mm_cm1_agx", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0), _mem("store", "shared", 0, 4, 4, 560, sg=1, lane=2, region_name="coopmat_stage", phase=0)], wg_x=512, shared=[_SHM_A16, _SHM_S16], params=_AGX_L_SHORT),
        "corrupt_coopmat_alias_shared_raw_race": _tr("mul_mm_cm1_agx", "coopmat_alias", [_mem("store", "shared", 64, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0), _mem("load", "shared", 64, 4, 4, 532, sg=0, lane=4, region_name="buf_a", phase=0)], wg_x=512, shared=[_SHM_A16], params=_AGX_L_SHORT),
        "corrupt_coopmat_alias_weak_barrier": _tr("mul_mm_cm1_agx", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0), _bar(0, 1, 512, semantics="relaxed"), _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=1, region_name="buf_a", phase=1)], wg_x=512, shared=[_SHM_A16], params=_AGX_L_SHORT),
    }


def build_unsupported_traces() -> dict[str, KernelTrace]:
    return {
        "unsupported_unknown_op_atomic": _tr("k_unknown_op", "q1_0_sb8", [_mem("load", "storage", 0, 16, 16, 40, lane=0, binding=0, view_name="data_a_sb8"), UnknownOpEvent("OpAtomicIAdd", "storage", (0, 0, 0), 0, 1, _loc("k.comp", 48, 8, 701), "unmodeled atomic")], bindings=[_b_q1(1)]),
        "unsupported_unknown_space": _tr("k_unknown_space", "mxfp4_sb16", [_mem("load", "physical_storage_buffer", 0, 8, 8, 55, lane=2, binding=0, view_name="a_mxfp4_sb16")], bindings=[_b_mx(1)]),
        "unsupported_unknown_mem_op": _tr("k_unknown_mem_op", "iq_packed_view", [_mem("atomic_exchange", "storage", 0, 4, 4, 71, lane=3, binding=0, view_name="data_a_packed16")], bindings=[_b_iq(2)]),
        "unsupported_missing_binding": _tr("k_missing_binding", "mul_mm_tail", [_mem("load", "storage", 0, 4, 4, 120, lane=4, binding=7, view_name="data_missing")], wg_x=64, bindings=[BufferBinding(0, "data_a", "float16_t", 2, 2, 4096)], params={"BM": 64, "BN": 64, "BK": 32}),
        "unsupported_missing_shared_region": _tr("k_missing_shmem", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 130, lane=5, region_name="buf_b_unknown")], wg_x=128, shared=[_SHM_A8], params=_AGX_M_SHORT),
        "unsupported_barrier_semantics": _tr("k_unknown_barrier", "coopmat_alias", [_mem("store", "shared", 0, 4, 4, 100, lane=0, region_name="buf_a", phase=0), _bar(0, 1, 105, semantics="custom_vendor_barrier_99"), _mem("load", "shared", 0, 4, 4, 110, lane=1, region_name="buf_a", phase=1)], wg_x=128, shared=[_SHM_A8], params=_AGX_M_SHORT),
    }


class EventVerifierFalsificationTests(unittest.TestCase):
    def _assert_parity(self, trace: KernelTrace, expected_verdict: str, label: str = "") -> tuple:
        fast, ref, res = verify_trace_fast(trace), verify_trace_reference(trace), verify_trace(trace)
        self.assertEqual((fast.verdict, ref.verdict, res.verdict), (expected_verdict,) * 3, msg=f"{label}: {fast.issues}")
        self.assertTrue(res.holds_par_eq and res.issues_with_eq)
        return fast, ref, res

    def test_corpus_sizes_meet_minimums(self) -> None:
        valid, corrupt, unsup = build_valid_traces(), build_corrupt_traces(), build_unsupported_traces()
        self.assertGreaterEqual(len(valid), 12)
        self.assertGreaterEqual(len(corrupt), 12)
        self.assertGreaterEqual(len(unsup), 3)
        self.assertGreaterEqual(len(valid) + len(corrupt) + len(unsup), 27)

    def test_all_valid_traces_proved_with_dual_path_parity(self) -> None:
        for name, trace in build_valid_traces().items():
            with self.subTest(trace=name):
                self.assertEqual(self._assert_parity(trace, "proved", name)[2].issues, ())

    def test_all_corrupt_traces_fail_with_structured_counterexamples_and_parity(self) -> None:
        for name, trace in build_corrupt_traces().items():
            with self.subTest(trace=name):
                fast, ref, res = self._assert_parity(trace, "failed", name)
                self.assertGreater(len(res.issues), 0)
                self.assertEqual([i.canonical_key() for i in fast.issues], [i.canonical_key() for i in ref.issues])
                for iss in res.issues:
                    d = iss.to_dict()
                    for f in ("workgroup_id", "subgroup_id", "lane_id", "byte_offset", "barrier_phase", "source_location"):
                        self.assertIn(f, d)
                    self.assertEqual(len(d["workgroup_id"]), 3)
                    for f in ("subgroup_id", "lane_id", "byte_offset", "barrier_phase"):
                        self.assertIsInstance(d[f], int)
                    self.assertIn("file", d["source_location"])
                    self.assertIn("line", d["source_location"])

    def test_all_unsupported_traces_fail_closed_with_parity(self) -> None:
        for name, trace in build_unsupported_traces().items():
            with self.subTest(trace=name):
                res = self._assert_parity(trace, "unsupported", name)[2]
                self.assertGreater(len(res.issues), 0)
                self.assertTrue(any(i.verdict_impact == "unsupported" for i in res.issues))

    def test_failure_takes_precedence_while_preserving_unsupported_issue(self) -> None:
        trace = _tr("mixed_fail_unsup", "q1_0_sb8", [UnknownOpEvent("OpUnknownExt", "storage", (0, 0, 0), 0, 2, _loc("mix.comp", 12)), _mem("load", "storage", 144, 16, 16, 20, lane=5, binding=0, view_name="data_a_sb8", fname="mix.comp")], bindings=[_b_q1(1)])
        res = verify_trace(trace)
        self.assertEqual((res.verdict, {i.verdict_impact for i in res.issues}), ("failed", {"failed", "unsupported"}))

    def test_cross_workgroup_storage_races_and_global_synchronization(self) -> None:
        ssbo_bindings = [_b_iq(4), BufferBinding(2, "data_d", "float", 4, 4, 256)]
        for label, op0, op1, extra_bar, exp_code in (
            ("cross_wg_waw_same_phase", "store", "store", False, "STORAGE_WAW_RACE"),
            ("cross_wg_raw_diff_phase", "store", "load", True, "STORAGE_RAW_RACE"),
            ("cross_wg_war_diff_phase", "load", "store", True, "STORAGE_WAR_RACE"),
        ):
            with self.subTest(case=label):
                events: list[MemoryEvent | BarrierEvent] = [_mem(op0, "storage", 16, 4, 4, 80, wg=(0, 0, 0), lane=1, binding=2, view_name="data_d", phase=0)]
                wg1_phase = 1 if extra_bar else 0
                if extra_bar:
                    events.append(_bar(0, 1, 84, wg=(1, 0, 0), semantics="storage_and_shared"))
                events.append(_mem(op1, "storage", 16, 4, 4, 90, wg=(1, 0, 0), lane=1, binding=2, view_name="data_d", phase=wg1_phase))
                res = self._assert_parity(_tr("cross_wg_ssbo", "iq_packed_view", events, grid=(2, 1, 1), bindings=ssbo_bindings), "failed", label)[2]
                self.assertTrue(any(i.code == exp_code for i in res.issues), msg=res.issues)
                self.assertTrue(any(i.workgroup_id == (1, 0, 0) and i.barrier_phase == wg1_phase for i in res.issues))

        disjoint = _tr("cross_wg_disjoint", "iq_packed_view", [_mem("store", "storage", 0, 4, 4, 80, wg=(0, 0, 0), binding=2, view_name="data_d"), _mem("store", "storage", 4, 4, 4, 80, wg=(1, 0, 0), binding=2, view_name="data_d")], grid=(2, 1, 1), bindings=ssbo_bindings)
        self.assertEqual(verify_trace(disjoint).verdict, "proved")
        for sem, exp in (("storage_and_shared", "proved"), ("workgroup_shared", "failed")):
            with self.subTest(same_wg_barrier=sem):
                self._assert_parity(_tr("same_wg_ssbo", "iq_packed_view", [_mem("store", "storage", 8, 4, 4, 80, sg=0, binding=2, view_name="data_d", phase=0), _bar(0, 1, 85, semantics=sem), _mem("load", "storage", 8, 4, 4, 92, sg=1, binding=2, view_name="data_d", phase=1)], wg_x=64, bindings=ssbo_bindings), exp, sem)

    def test_mul_mm_tail_missing_metadata_fails_closed_as_unsupported(self) -> None:
        base = build_corrupt_traces()["corrupt_mul_mm_tail_loadc_b_ge_bn"]
        ev0 = base.events[0]
        assert isinstance(ev0, MemoryEvent)
        b_f16 = [BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)]
        p_100 = {"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64}
        p_full = {**p_100, "M": 128}
        b_full = [BufferBinding(0, "data_a", "float16_t", 2, 2, 128 * 64 * 2), b_f16[0], BufferBinding(2, "data_d", "float", 4, 4, 128 * 100 * 4)]
        r_full = [SharedMemRegion("buf_a", 0, 128 * 64 * 2, elem_align=2), SharedMemRegion("buf_b_rm", 16384, 64 * 128 * 2, elem_align=2), SharedMemRegion("buf_unknown", 32768, 1024, elem_align=4)]

        def _ev0(coords):
            return _mem(ev0.op, ev0.space, ev0.byte_offset, ev0.access_bytes, ev0.align_bytes, ev0.source_loc.line, wg=ev0.workgroup_id, sg=ev0.subgroup_id, lane=ev0.lane_id, binding=ev0.binding, view_name=ev0.view_name, region_name=ev0.region_name, phase=ev0.barrier_phase, logical_coords=coords)

        unsup_cases: list[tuple[str, list, list, dict, list]] = [
            ("none", base.bindings, base.shared_regions, base.params, [_ev0(None)]),
            ("empty", base.bindings, base.shared_regions, base.params, [_ev0({})]),
            ("missing_bn", base.bindings, base.shared_regions, {k: v for k, v in base.params.items() if k != "BN"}, base.events),
            ("storage_none", base.bindings, base.shared_regions, base.params, [_mem("load", "storage", 0, 4, 4, 507, lane=0, binding=1, view_name="data_b", logical_coords=None)]),
            ("shared_store_only_k_local", base.bindings, base.shared_regions, base.params, [_mem("store", "shared", 127 * 2, 2, 2, 504, lane=15, region_name="buf_b_rm", logical_coords={"k_local": 0})]),
            ("shared_store_missing_k_local", base.bindings, base.shared_regions, base.params, [_mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0})]),
            ("storage_load_missing_global_n", b_f16, base.shared_regions, p_100, [_mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0})]),
            ("storage_load_missing_global_k", b_f16, base.shared_regions, p_100, [_mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_n": 99})]),
            ("storage_load_missing_k_local", b_f16, base.shared_regions, p_100, [_mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "global_n": 99, "global_k": 0})]),
            ("storage_load_missing_col_b", b_f16, base.shared_regions, p_100, [_mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_n": 99, "global_k": 0})]),
            ("storage_store_missing_global_m", [b_full[2]], [], p_full, [_mem("store", "storage", 0, 4, 4, 580, lane=0, binding=2, view_name="data_d", logical_coords={"global_n": 10})]),
            ("invalid_bn_zero", base.bindings, base.shared_regions, {**p_100, "BN": 0}, [_mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0, "k_local": 0})]),
            ("buf_b_store_loadr_a_spoof", b_full, r_full, p_full, [_mem("store", "shared", 0, 2, 2, 504, region_name="buf_b_rm", logical_coords={"k_local": 0, "loadr_a": 0})]),
            ("buf_b_store_dst_row_a_spoof", b_full, r_full, p_full, [_mem("store", "shared", 0, 2, 2, 504, region_name="buf_b_rm", logical_coords={"k_local": 0, "dst_row_a": 0})]),
            ("data_b_load_global_m_only_spoof", b_full, r_full, p_full, [_mem("load", "storage", 0, 4, 2, 507, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_m": 0, "global_k": 0})]),
            ("data_b_load_missing_global_n_with_global_m", b_full, r_full, p_full, [_mem("load", "storage", 0, 4, 2, 507, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0, "global_m": 0})]),
            ("data_b_load_missing_col_with_global_m", b_full, r_full, p_full, [_mem("load", "storage", 0, 4, 2, 507, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_k": 0, "global_n": 99, "global_m": 0})]),
            ("data_b_load_contradictory_all_b_plus_global_m", b_full, r_full, p_full, [_mem("load", "storage", 0, 4, 2, 507, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0, "global_n": 99, "global_m": 0})]),
            ("data_a_load_b_coords_spoof", b_full, r_full, p_full, [_mem("load", "storage", 0, 4, 2, 480, binding=0, view_name="data_a", logical_coords={"loadc_b": 0, "l": 0, "k_local": 0, "global_n": 0, "global_k": 0})]),
            ("unrecognized_shared_region_store", b_full, r_full, p_full, [_mem("store", "shared", 0, 4, 4, 505, region_name="buf_unknown", logical_coords={"k_local": 0, "loadc_b": 0, "l": 0})]),
        ]
        for label, bnds, regs, prms, evs in unsup_cases:
            with self.subTest(case=label):
                res = self._assert_parity(KernelTrace(base.launch, bnds, regs, evs, prms), "unsupported", label)[2]
                self.assertTrue(any(i.code == "MISSING_PROOF_METADATA" for i in res.issues))

        valid_a_and_d = KernelTrace(base.launch, b_full, r_full, [_mem("load", "storage", 0, 4, 2, 480, binding=0, view_name="data_a", logical_coords={"global_m": 0, "global_k": 0, "k_local": 0}), _mem("store", "shared", 0, 2, 2, 491, region_name="buf_a", logical_coords={"dst_row_a": 0, "k_local": 0}), _mem("store", "storage", 0, 4, 4, 580, binding=2, view_name="data_d", logical_coords={"global_m": 12, "global_n": 10})], p_full)
        self._assert_parity(valid_a_and_d, "proved", "valid_a_and_d")

    def test_randomized_multi_lane_trace_parity(self) -> None:
        rng = random.Random(20261213)
        shared = [SharedMemRegion("buf_a", 0, 2048, alias_group="buf_a_stage", elem_align=4), SharedMemRegion("coopmat_stage", 0, 2048, alias_group="buf_a_stage", elem_align=4)]
        params = {"BM": 32, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 2, "TM": 8, "TN": 8, "use_coopmat_alias": True}
        for trial in range(15):
            events: list[MemoryEvent | BarrierEvent] = []
            phase = 0
            for step in range(40):
                if step in (15, 30):
                    events.append(_bar(phase, phase + 1, 100 + step))
                    phase += 1
                    continue
                events.append(_mem(rng.choice(["load", "store"]), "shared", rng.choice([0, 2, 4, 8, 12, 16, 20, 64, 128]), rng.choice([2, 4, 8]), 2, 200 + step, sg=rng.randint(0, 1), lane=rng.randint(0, 7), region_name=rng.choice(["buf_a", "coopmat_stage"]), phase=phase))
            res = verify_trace(_tr(f"rand_{trial}", "coopmat_alias", events, wg_x=64, shared=shared, params=params))
            self.assertTrue(res.holds_par_eq and res.issues_with_eq)

    def test_certificate_determinism_roundtrip_and_tamper_detection(self) -> None:
        for name, trace in list(build_valid_traces().items())[:3] + list(build_corrupt_traces().items())[:3]:
            roundtrip = KernelTrace.from_dict(json.loads(json.dumps(trace.to_dict())))
            cert1, cert2 = build_certificate(trace), build_certificate(roundtrip)
            self.assertEqual((cert1["schema"], cert1["cert_sha256"], cert1["trace_sha256"]), (CERT_SCHEMA_V1, cert2["cert_sha256"], cert2["trace_sha256"]), msg=f"Hash drift on {name}")
            self.assertTrue(verify_certificate(cert1))
            self.assertFalse(verify_certificate({**cert1, "verdict": "proved" if cert1["verdict"] != "proved" else "failed"}))

    def test_discrepancy_guard_raises_if_paths_diverge(self) -> None:
        trace = next(iter(build_valid_traces().values()))
        bad_ref = verify_trace_reference(trace)
        divergent = type(bad_ref)(verdict="failed", issues=bad_ref.issues, checker="mocked")
        with mock.patch("tools.sandrune.verify_spirv.event_verifier.verify_trace_reference", return_value=divergent):
            with self.assertRaises(VerifierDiscrepancyError):
                verify_trace(trace)

    def test_cli_self_test_and_json_file_exit_codes(self) -> None:
        p_self = subprocess.run(["python3", "-m", "tools.sandrune.verify_spirv.event_verifier", "--self-test", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
        self.assertEqual(p_self.returncode, 0, msg=p_self.stderr)
        self.assertTrue(json.loads(p_self.stdout)["ok"])

        cases = (
            (build_valid_traces()["valid_q1_0_sb8_matvec_uvec4"], 0, "proved"),
            (build_corrupt_traces()["corrupt_iq_packed_view_mixed_binding0"], 1, "failed"),
            (build_unsupported_traces()["unsupported_unknown_op_atomic"], 2, "unsupported"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            for trace, expected_rc, expected_verdict in cases:
                p = Path(tmpdir) / f"{expected_verdict}.json"
                p.write_text(json.dumps(trace.to_dict()), encoding="utf-8")
                proc = subprocess.run(["python3", "-m", "tools.sandrune.verify_spirv.event_verifier", str(p), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, expected_rc, msg=proc.stderr)
                cert = json.loads(proc.stdout)
                self.assertEqual((cert["schema"], cert["verdict"]), (CERT_SCHEMA_V1, expected_verdict))
                self.assertTrue(verify_certificate(cert))


if __name__ == "__main__":
    unittest.main()
