"""
Falsification & Dual-Path Parity Test Suite for `event_verifier.py`.

Covers >= 14 valid traces, >= 16 corrupt traces, and >= 6 fail-closed unsupported
traces across all 5 Sandrune kernel classes (`q1_0_sb8`, `mxfp4_sb16`,
`iq_packed_view`, `mul_mm_tail`, `coopmat_alias`), plus certificate determinism,
JSON round-trip, and CLI subprocess checks.
"""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.sandrune.verify_spirv.event_verifier import (
    BarrierEvent,
    BufferBinding,
    CERT_SCHEMA_V1,
    KernelLaunchConfig,
    KernelTrace,
    MemoryEvent,
    SharedMemRegion,
    SourceLocation,
    UnknownOpEvent,
    VerifierDiscrepancyError,
    build_certificate,
    verify_certificate,
    verify_trace,
    verify_trace_fast,
    verify_trace_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _loc(fname: str, line: int, col: int = 4, spv_id: int = 100) -> SourceLocation:
    return SourceLocation(file=fname, line=line, col=col, spv_id=spv_id)


def _mem(
    op: str,
    space: str,
    byte_offset: int,
    access_bytes: int,
    align_bytes: int,
    line: int,
    *,
    wg: tuple[int, int, int] = (0, 0, 0),
    sg: int = 0,
    lane: int = 0,
    binding: int | None = None,
    view_name: str = "",
    region_name: str | None = None,
    phase: int = 0,
    predicate: bool = True,
    fname: str = "kernel.comp",
    spv_id: int = 200,
    logical_coords: dict[str, int] | None = None,
    owner_lane_id: int | None = None,
) -> MemoryEvent:
    return MemoryEvent(
        op=op,
        space=space,
        workgroup_id=wg,
        subgroup_id=sg,
        lane_id=lane,
        binding=binding,
        view_name=view_name,
        region_name=region_name,
        byte_offset=byte_offset,
        access_bytes=access_bytes,
        align_bytes=align_bytes,
        barrier_phase=phase,
        predicate=predicate,
        source_loc=_loc(fname, line, col=8, spv_id=spv_id + line),
        logical_coords=logical_coords,
        owner_lane_id=owner_lane_id,
    )


def _bar(
    before: int,
    after: int,
    line: int,
    *,
    wg: tuple[int, int, int] = (0, 0, 0),
    semantics: str = "workgroup_acquire_release",
    fname: str = "kernel.comp",
) -> BarrierEvent:
    return BarrierEvent(
        workgroup_id=wg,
        barrier_phase_before=before,
        barrier_phase_after=after,
        memory_semantics=semantics,
        source_loc=_loc(fname, line, col=4, spv_id=900 + line),
    )


# =============================================================================
# SYNTHETIC TRACE CORPUS (>= 14 VALID, >= 16 CORRUPT, >= 6 UNSUPPORTED)
# =============================================================================


def build_valid_traces() -> dict[str, KernelTrace]:
    traces: dict[str, KernelTrace] = {}

    # 1. q1_0_sb8: uvec4 loads from qs[0..128) and d[128..144)
    traces["valid_q1_0_sb8_matvec_uvec4"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (4, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144 * 4),
            BufferBinding(1, "data_b_planes", "uint32", 4, 4, 1024),
            BufferBinding(2, "data_d", "float", 4, 4, 256),
        ],
        shared_regions=[],
        events=[
            _mem("load", "storage", 0, 16, 16, 41, lane=0, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp", logical_coords={"sb": 0}),
            _mem("load", "storage", 112, 16, 16, 42, lane=7, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp", logical_coords={"sb": 0}),
            _mem("load", "storage", 128, 16, 16, 44, lane=0, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp", logical_coords={"sb": 0}),
            _mem("load", "storage", 144 + 128, 16, 16, 45, wg=(1, 0, 0), lane=1, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp", logical_coords={"sb": 1}),
            _mem("store", "storage", 0, 4, 4, 88, lane=0, binding=2, view_name="data_d", fname="mul_mat_vec_q1_0_pc.comp", owner_lane_id=0),
        ],
        spv_sha256="a" * 64,
    )

    # 2. q1_0_sb8: mul_mm_q1_0_pc multi-superblock with shared staging
    traces["valid_q1_0_sb8_mul_mm_multi_sb"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_q1_0_pc", "q1_0_sb8", (2, 1, 1), (64, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_sb8", "block_q1_0_sb8_v4", 144, 144, 144 * 8),
            BufferBinding(2, "data_d", "float", 4, 4, 512),
        ],
        shared_regions=[SharedMemRegion("sh_p", 0, 4096, elem_align=4)],
        events=[
            _mem("load", "storage", 144 * 3 + 32, 16, 16, 62, sg=0, lane=2, binding=0, view_name="data_a_sb8", fname="mul_mm_q1_0_pc.comp", logical_coords={"sb": 3}),
            _mem("store", "shared", 0, 4, 4, 70, sg=0, lane=0, region_name="sh_p", fname="mul_mm_q1_0_pc.comp", owner_lane_id=0),
            _mem("store", "shared", 4, 4, 4, 70, sg=1, lane=0, region_name="sh_p", fname="mul_mm_q1_0_pc.comp", owner_lane_id=0),
            _bar(0, 1, 75, fname="mul_mm_q1_0_pc.comp"),
            _mem("load", "shared", 4, 4, 4, 82, sg=0, lane=0, region_name="sh_p", phase=1, fname="mul_mm_q1_0_pc.comp"),
            _mem("load", "shared", 0, 4, 4, 82, sg=1, lane=0, region_name="sh_p", phase=1, fname="mul_mm_q1_0_pc.comp"),
        ],
    )

    # 3. q1_0_sb8: predicated-off out-of-bounds lane does not execute
    traces["valid_q1_0_sb8_predicated_off_tail"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144)],
        shared_regions=[],
        events=[
            _mem("load", "storage", 0, 16, 16, 51, lane=0, binding=0, view_name="data_a_sb8", predicate=True),
            _mem("load", "storage", 144, 16, 16, 51, lane=31, binding=0, view_name="data_a_sb8", predicate=False),
        ],
    )

    # 4. mxfp4_sb16: uvec2 qs loads and uint8 e scale loads
    traces["valid_mxfp4_sb16_uvec2_and_u8"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_mxfp4_sb16", "mxfp4_sb16", (1, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 272 * 4),
            BufferBinding(1, "data_b", "float16_t", 2, 2, 2048),
        ],
        shared_regions=[],
        events=[
            _mem("load", "storage", 16 * 5 + 8, 8, 8, 529, lane=5, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl", logical_coords={"blk": 5}),
            _mem("load", "storage", 256 + 5, 1, 1, 530, lane=5, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl", logical_coords={"blk": 5}),
            _mem("load", "storage", 272 + 16 * 15, 8, 8, 529, lane=15, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl", logical_coords={"blk": 15}),
            _mem("load", "storage", 272 + 256 + 15, 1, 1, 530, lane=15, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl", logical_coords={"blk": 15}),
        ],
    )

    # 5. mxfp4_sb16: uvec4 aligned 16B loads on qs and e
    traces["valid_mxfp4_sb16_uvec4_qs_and_e"] = KernelTrace(
        launch=KernelLaunchConfig("dequant_mxfp4_sb16", "mxfp4_sb16", (2, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 272 * 2)],
        shared_regions=[],
        events=[
            _mem("load", "storage", 0, 16, 16, 704, lane=0, binding=0, view_name="a_mxfp4_sb16", logical_coords={"blk": 0}),
            _mem("load", "storage", 256, 16, 16, 708, lane=1, binding=0, view_name="a_mxfp4_sb16"),
            _mem("load", "storage", 272 + 240, 16, 16, 704, wg=(1, 0, 0), lane=2, binding=0, view_name="a_mxfp4_sb16", logical_coords={"blk": 15}),
        ],
    )

    # 6. iq_packed_view: single binding=0 view + disjoint per-lane output stores
    traces["valid_iq_packed_view_single_binding0"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_iq2_xs", "iq_packed_view", (1, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 8),
            BufferBinding(1, "data_b_v4", "vec4", 16, 16, 4096),
            BufferBinding(2, "data_d", "float", 4, 4, 128),
        ],
        shared_regions=[],
        events=[
            _mem("load", "storage", 0, 16, 16, 89, lane=0, binding=0, view_name="data_a_packed16", fname="mul_mat_vec_iq2_xs.comp"),
            _mem("load", "storage", 66, 16, 2, 89, lane=1, binding=0, view_name="data_a_packed16", fname="mul_mat_vec_iq2_xs.comp"),
            _mem("store", "storage", 0, 4, 4, 150, lane=0, binding=2, view_name="data_d", owner_lane_id=0),
            _mem("store", "storage", 4, 4, 4, 150, lane=1, binding=2, view_name="data_d", owner_lane_id=1),
        ],
    )

    # 7. iq_packed_view: shared smask init + barrier + cross-lane read
    traces["valid_iq_packed_view_shared_barrier"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_iq2_xs", "iq_packed_view", (1, 1, 1), (64, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4)],
        shared_regions=[SharedMemRegion("sh_smask", 0, 128 * 16, elem_align=16)],
        events=[
            _mem("store", "shared", 0, 16, 16, 21, sg=0, lane=0, region_name="sh_smask", owner_lane_id=0),
            _mem("store", "shared", 16, 16, 16, 21, sg=0, lane=1, region_name="sh_smask", owner_lane_id=1),
            _bar(0, 1, 28, fname="mul_mat_vec_iq2_xs.comp"),
            _mem("load", "shared", 0, 16, 16, 95, sg=1, lane=5, region_name="sh_smask", phase=1),
            _mem("load", "shared", 16, 16, 16, 95, sg=0, lane=0, region_name="sh_smask", phase=1),
        ],
    )

    # 8. mul_mm_tail: N=100 < BN=128 with loadc_b + l < BN and global_n < N
    traces["valid_mul_mm_tail_n_tail_guarded"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_quant_f16", "mul_mm_tail", (1, 1, 1), (128, 1, 1), 32),
        bindings=[
            BufferBinding(1, "data_b", "float", 4, 4, 64 * 100 * 4),
            BufferBinding(2, "data_d", "float", 4, 4, 128 * 100 * 4),
        ],
        shared_regions=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)],
        params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64, "M": 128},
        events=[
            _mem("load", "storage", 99 * 4, 4, 4, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "global_n": 99, "global_k": 0, "k_local": 0}),
            _mem("store", "shared", 99 * 2, 2, 2, 507, lane=3, region_name="buf_b_rm", logical_coords={"loadc_b": 96, "l": 3, "dst_col_b": 99, "k_local": 0}, owner_lane_id=3),
            # Tail lane >= N or >= BN predicated off
            _mem("store", "shared", 128 * 2, 2, 2, 507, lane=31, region_name="buf_b_rm", predicate=False, logical_coords={"loadc_b": 128, "l": 0}),
            _bar(0, 1, 512),
            _mem("load", "shared", 99 * 2, 2, 2, 525, lane=0, region_name="buf_b_rm", phase=1),
        ],
    )

    # 9. mul_mm_tail: BK=64 with K=80 tail chunk (k_local=15 < BK, global_k=79 < K)
    traces["valid_mul_mm_tail_bk_tail_guarded"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_f16", "mul_mm_tail", (1, 1, 1), (64, 1, 1), 32),
        bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 80 * 32 * 2)],
        shared_regions=[SharedMemRegion("buf_b_rm", 0, 64 * 32 * 2, elem_align=2)],
        params={"BM": 128, "BN": 32, "BK": 64, "N": 32, "K": 80, "M": 128},
        events=[
            _mem("load", "storage", 79 * 32 * 2, 4, 4, 507, lane=0, binding=1, view_name="data_b", logical_coords={"loadc_b": 0, "l": 0, "k_local": 15, "global_k": 79, "global_n": 0}),
            _mem("store", "shared", 15 * 32 * 2, 2, 2, 507, lane=0, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0, "k_local": 15, "dst_col_b": 0}, owner_lane_id=0),
            _bar(0, 1, 512),
            _mem("load", "shared", 15 * 32 * 2, 2, 2, 525, lane=4, region_name="buf_b_rm", phase=1),
        ],
    )

    # 10. coopmat_alias: AGX 128x128 BK=64 f16acc (exact 32768 B) with 4 barrier phases
    traces["valid_coopmat_alias_agx_128x128_bk64"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_agx_l", "coopmat_alias", (1, 1, 1), (512, 1, 1), 32),
        bindings=[BufferBinding(2, "data_d", "float", 4, 4, 128 * 128 * 4)],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 16384, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 16384, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("buf_b_rm", 16384, 16384, alias_group=None, elem_align=2),
        ],
        params={
            "BM": 128,
            "BN": 128,
            "BK": 64,
            "SHMEM_STRIDE": 32,
            "NUM_WARPS": 16,
            "TM": 8,
            "TN": 8,
            "elem_bytes": 4,
            "is_bf16": False,
            "is_f32acc": False,
            "use_coopmat_alias": True,
        },
        events=[
            _mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0, owner_lane_id=0),
            _mem("store", "shared", 0, 4, 4, 507, sg=0, lane=1, region_name="buf_b_rm", phase=0, owner_lane_id=1),
            _bar(0, 1, 512),
            _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=4, region_name="buf_a", phase=1),
            _mem("load", "shared", 0, 4, 4, 525, sg=1, lane=4, region_name="buf_b_rm", phase=1),
            _bar(1, 2, 545),
            _mem("store", "shared", 0, 4, 4, 560, sg=0, lane=0, region_name="coopmat_stage", phase=2, owner_lane_id=0),
            _bar(2, 3, 565),
            _mem("load", "shared", 0, 4, 4, 572, sg=0, lane=0, region_name="coopmat_stage", phase=3),
            _mem("store", "storage", 0, 4, 4, 580, sg=0, lane=0, binding=2, view_name="data_d", phase=3, owner_lane_id=0),
        ],
    )

    # 11. coopmat_alias: AGX 64x64 BK=64 f16acc (16384 B)
    traces["valid_coopmat_alias_agx_64x64_bk64"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_agx_m", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[BufferBinding(2, "data_d", "float", 4, 4, 64 * 64 * 4)],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 8192, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 512, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("buf_b_rm", 8192, 8192, alias_group=None, elem_align=2),
        ],
        params={"BM": 64, "BN": 64, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0),
            _bar(0, 1, 512),
            _mem("load", "shared", 0, 4, 4, 532, sg=2, lane=1, region_name="buf_a", phase=1),
            _bar(1, 2, 545),
            _mem("store", "shared", 128, 4, 4, 560, sg=1, lane=0, region_name="coopmat_stage", phase=2),
        ],
    )

    # 12. coopmat_alias: Intel Xe 128x128 BK=16 where NUM_WARPS*(TM*TN//2) > BM*SHMEM_STRIDE
    traces["valid_coopmat_alias_intel_xe_stage_dominates"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_xe", "coopmat_alias", (1, 1, 1), (1024, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 2048 * 4, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 2048 * 4, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("buf_b_rm", 8192, 4096, alias_group=None, elem_align=2),
        ],
        params={"BM": 128, "BN": 128, "BK": 16, "SHMEM_STRIDE": 8, "NUM_WARPS": 32, "TM": 8, "TN": 16, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0),
            _bar(0, 1, 512),
            _mem("store", "shared", 8188, 4, 4, 560, region_name="coopmat_stage", phase=1),
        ],
    )

    # 13. coopmat_alias: bf16 with use_coopmat_alias=False and separate stage region
    traces["valid_coopmat_alias_bf16_non_aliased"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_bf16", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 4096, alias_group=None, elem_align=4),
            SharedMemRegion("coopmat_stage", 4096, 1024, alias_group=None, elem_align=4),
        ],
        params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": True, "is_f32acc": False, "use_coopmat_alias": False},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0),
            _mem("store", "shared", 0, 4, 4, 560, sg=1, lane=0, region_name="coopmat_stage", phase=0),
        ],
    )

    # 14. coopmat_alias: f32acc with use_coopmat_alias=False and separate stage region
    traces["valid_coopmat_alias_f32acc_non_aliased"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_f32acc", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 4096, alias_group=None, elem_align=4),
            SharedMemRegion("coopmat_stage", 4096, 4096, alias_group=None, elem_align=4),
        ],
        params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": True, "use_coopmat_alias": False},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0),
            _bar(0, 1, 512),
            _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=2, region_name="buf_a", phase=1),
        ],
    )

    return traces


def build_corrupt_traces() -> dict[str, KernelTrace]:
    traces: dict[str, KernelTrace] = {}

    # 1. q1_0_sb8 OOB end
    traces["corrupt_q1_0_sb8_storage_oob"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144)],
        shared_regions=[],
        events=[_mem("load", "storage", 144, 16, 16, 45, lane=9, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp")],
    )

    # 2. q1_0_sb8 uvec4 misaligned
    traces["corrupt_q1_0_sb8_uvec4_misaligned"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 288)],
        shared_regions=[],
        events=[_mem("load", "storage", 148, 16, 16, 46, lane=4, binding=0, view_name="data_a_sb8", fname="mul_mat_vec_q1_0_pc.comp")],
    )

    # 3. q1_0_sb8 straddle qs -> d
    traces["corrupt_q1_0_sb8_qs_d_straddle"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_q1_0_pc", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 288)],
        shared_regions=[],
        events=[_mem("load", "storage", 120, 16, 8, 63, lane=3, binding=0, view_name="data_a_sb8", fname="mul_mm_q1_0_pc.comp")],
    )

    # 4. q1_0_sb8 bad binding stride (!= 144)
    traces["corrupt_q1_0_sb8_bad_stride"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_q1_0_pc", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 140, 140, 280)],
        shared_regions=[],
        events=[_mem("load", "storage", 0, 16, 16, 41, lane=0, binding=0, view_name="data_a_sb8")],
    )

    # 5. mxfp4_sb16 straddle qs -> e
    traces["corrupt_mxfp4_sb16_qs_e_straddle"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_mxfp4_sb16", "mxfp4_sb16", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 544)],
        shared_regions=[],
        events=[_mem("load", "storage", 248, 16, 8, 529, lane=15, binding=0, view_name="a_mxfp4_sb16", fname="mul_mm_funcs.glsl")],
    )

    # 6. mxfp4_sb16 superblock straddle across 272B boundary
    traces["corrupt_mxfp4_sb16_sb_straddle"] = KernelTrace(
        launch=KernelLaunchConfig("dequant_mxfp4_sb16", "mxfp4_sb16", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 544)],
        shared_regions=[],
        events=[_mem("load", "storage", 270, 4, 2, 708, lane=2, binding=0, view_name="a_mxfp4_sb16")],
    )

    # 7. mxfp4_sb16 uvec2 misalignment (offset 4, 8B load)
    traces["corrupt_mxfp4_sb16_vec_misaligned"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_mxfp4_sb16", "mxfp4_sb16", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 272)],
        shared_regions=[],
        events=[_mem("load", "storage", 4, 8, 4, 529, lane=1, binding=0, view_name="a_mxfp4_sb16")],
    )

    # 8. iq_packed_view KosmicKrisp-breaking mixed binding=0 view alias
    traces["corrupt_iq_packed_view_mixed_binding0"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_iq2_xs", "iq_packed_view", (1, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
            BufferBinding(0, "data_a_u32", "block_iq2_xs_packed32", 68, 68, 68 * 4),
        ],
        shared_regions=[],
        events=[_mem("load", "storage", 0, 16, 16, 89, lane=0, binding=0, view_name="data_a_packed16")],
    )

    # 9. iq_packed_view per-lane write ownership violation (owner_lane_id != lane_id)
    traces["corrupt_iq_packed_view_owner_mismatch"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_iq2_xs", "iq_packed_view", (1, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
            BufferBinding(2, "data_d", "float", 4, 4, 128),
        ],
        shared_regions=[],
        events=[_mem("store", "storage", 12, 4, 4, 152, lane=7, binding=2, view_name="data_d", owner_lane_id=3)],
    )

    # 10. iq_packed_view cross-lane WAW write conflict in same barrier_phase
    traces["corrupt_iq_packed_view_cross_lane_waw"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mat_vec_iq2_xs", "iq_packed_view", (1, 1, 1), (32, 1, 1), 32),
        bindings=[
            BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
            BufferBinding(2, "data_d", "float", 4, 4, 128),
        ],
        shared_regions=[],
        events=[
            _mem("store", "storage", 16, 4, 4, 150, lane=2, binding=2, view_name="data_d"),
            _mem("store", "storage", 18, 4, 2, 151, lane=5, binding=2, view_name="data_d"),
        ],
    )

    # 11. mul_mm_tail loadc_b + l >= BN
    traces["corrupt_mul_mm_tail_loadc_b_ge_bn"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_quant_f16", "mul_mm_tail", (1, 1, 1), (128, 1, 1), 32),
        bindings=[BufferBinding(1, "data_b", "float", 4, 4, 64 * 128 * 4)],
        shared_regions=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)],
        params={"BM": 128, "BN": 128, "BK": 64, "N": 128, "K": 64},
        events=[
            _mem("store", "shared", 127 * 2, 2, 2, 504, lane=15, region_name="buf_b_rm", logical_coords={"loadc_b": 96, "l": 32}),
        ],
    )

    # 12. mul_mm_tail unguarded global N tail & BK shared OOB
    traces["corrupt_mul_mm_tail_global_and_shmem_oob"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_quant_f16", "mul_mm_tail", (1, 1, 1), (64, 1, 1), 32),
        bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)],
        shared_regions=[SharedMemRegion("buf_b_rm", 0, 64 * 128 * 2, elem_align=2)],
        params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64},
        events=[
            _mem("load", "storage", 64 * 100 * 2, 4, 2, 507, lane=20, binding=1, view_name="data_b", logical_coords={"loadc_b": 100, "l": 4, "global_n": 104}),
            _mem("store", "shared", 64 * 128 * 2, 2, 2, 507, lane=20, region_name="buf_b_rm", logical_coords={"k_local": 64}),
        ],
    )

    # 13. coopmat_alias insufficient buf_a capacity (BM*SHMEM_STRIDE < NUM_WARPS*(TM*TN//2))
    traces["corrupt_coopmat_alias_insufficient_capacity"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_xe", "coopmat_alias", (1, 1, 1), (1024, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 1024 * 4, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 2048 * 4, alias_group="buf_a_stage", elem_align=4),
        ],
        params={"BM": 128, "BN": 128, "BK": 16, "SHMEM_STRIDE": 8, "NUM_WARPS": 32, "TM": 8, "TN": 16, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0)],
    )

    # 14. coopmat_alias disallowed on bf16
    traces["corrupt_coopmat_alias_disallowed_bf16"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_bf16_alias", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 8192, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 512, alias_group="buf_a_stage", elem_align=4),
        ],
        params={"BM": 64, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": True, "is_f32acc": False, "use_coopmat_alias": True},
        events=[_mem("store", "shared", 0, 4, 4, 491, region_name="buf_a", phase=0)],
    )

    # 15. coopmat_alias missing barrier between buf_a and coopmat_stage (same phase conflict)
    traces["corrupt_coopmat_alias_missing_barrier"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_agx", "coopmat_alias", (1, 1, 1), (512, 1, 1), 32),
        bindings=[],
        shared_regions=[
            SharedMemRegion("buf_a", 0, 16384, alias_group="buf_a_stage", elem_align=4),
            SharedMemRegion("coopmat_stage", 0, 16384, alias_group="buf_a_stage", elem_align=4),
        ],
        params={"BM": 128, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 16, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0),
            _mem("store", "shared", 0, 4, 4, 560, sg=1, lane=2, region_name="coopmat_stage", phase=0),
        ],
    )

    # 16. coopmat_alias cross-lane RAW race in shared memory without barrier
    traces["corrupt_coopmat_alias_shared_raw_race"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_agx", "coopmat_alias", (1, 1, 1), (512, 1, 1), 32),
        bindings=[],
        shared_regions=[SharedMemRegion("buf_a", 0, 16384, alias_group="buf_a_stage", elem_align=4)],
        params={"BM": 128, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 16, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 64, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0),
            _mem("load", "shared", 64, 4, 4, 532, sg=0, lane=4, region_name="buf_a", phase=0),
        ],
    )

    # 17. coopmat_alias weak barrier semantics ("relaxed")
    traces["corrupt_coopmat_alias_weak_barrier"] = KernelTrace(
        launch=KernelLaunchConfig("mul_mm_cm1_agx", "coopmat_alias", (1, 1, 1), (512, 1, 1), 32),
        bindings=[],
        shared_regions=[SharedMemRegion("buf_a", 0, 16384, alias_group="buf_a_stage", elem_align=4)],
        params={"BM": 128, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 16, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 491, sg=0, lane=0, region_name="buf_a", phase=0),
            _bar(0, 1, 512, semantics="relaxed"),
            _mem("load", "shared", 0, 4, 4, 532, sg=1, lane=1, region_name="buf_a", phase=1),
        ],
    )

    return traces


def build_unsupported_traces() -> dict[str, KernelTrace]:
    traces: dict[str, KernelTrace] = {}

    # 1. UnknownOpEvent
    traces["unsupported_unknown_op_atomic"] = KernelTrace(
        launch=KernelLaunchConfig("k_unknown_op", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144)],
        shared_regions=[],
        events=[
            _mem("load", "storage", 0, 16, 16, 40, lane=0, binding=0, view_name="data_a_sb8"),
            UnknownOpEvent("OpAtomicIAdd", "storage", (0, 0, 0), 0, 1, _loc("k.comp", 48, 8, 701), "unmodeled atomic"),
        ],
    )

    # 2. Unrecognized space
    traces["unsupported_unknown_space"] = KernelTrace(
        launch=KernelLaunchConfig("k_unknown_space", "mxfp4_sb16", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "a_mxfp4_sb16", "block_mxfp4_sb16", 272, 272, 272)],
        shared_regions=[],
        events=[
            _mem("load", "physical_storage_buffer", 0, 8, 8, 55, lane=2, binding=0, view_name="a_mxfp4_sb16"),
        ],
    )

    # 3. Unrecognized memory op
    traces["unsupported_unknown_mem_op"] = KernelTrace(
        launch=KernelLaunchConfig("k_unknown_mem_op", "iq_packed_view", (1, 1, 1), (32, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 2)],
        shared_regions=[],
        events=[
            _mem("atomic_exchange", "storage", 0, 4, 4, 71, lane=3, binding=0, view_name="data_a_packed16"),
        ],
    )

    # 4. Missing BufferBinding
    traces["unsupported_missing_binding"] = KernelTrace(
        launch=KernelLaunchConfig("k_missing_binding", "mul_mm_tail", (1, 1, 1), (64, 1, 1), 32),
        bindings=[BufferBinding(0, "data_a", "float16_t", 2, 2, 4096)],
        shared_regions=[],
        params={"BM": 64, "BN": 64, "BK": 32},
        events=[
            _mem("load", "storage", 0, 4, 4, 120, lane=4, binding=7, view_name="data_missing"),
        ],
    )

    # 5. Missing SharedMemRegion
    traces["unsupported_missing_shared_region"] = KernelTrace(
        launch=KernelLaunchConfig("k_missing_shmem", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[],
        shared_regions=[SharedMemRegion("buf_a", 0, 8192, alias_group="buf_a_stage", elem_align=4)],
        params={"BM": 64, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 130, lane=5, region_name="buf_b_unknown"),
        ],
    )

    # 6. Unrecognized barrier semantics
    traces["unsupported_barrier_semantics"] = KernelTrace(
        launch=KernelLaunchConfig("k_unknown_barrier", "coopmat_alias", (1, 1, 1), (128, 1, 1), 32),
        bindings=[],
        shared_regions=[SharedMemRegion("buf_a", 0, 8192, alias_group="buf_a_stage", elem_align=4)],
        params={"BM": 64, "BK": 64, "SHMEM_STRIDE": 32, "NUM_WARPS": 4, "TM": 8, "TN": 8, "is_bf16": False, "is_f32acc": False, "use_coopmat_alias": True},
        events=[
            _mem("store", "shared", 0, 4, 4, 100, lane=0, region_name="buf_a", phase=0),
            _bar(0, 1, 105, semantics="custom_vendor_barrier_99"),
            _mem("load", "shared", 0, 4, 4, 110, lane=1, region_name="buf_a", phase=1),
        ],
    )

    return traces


class EventVerifierFalsificationTests(unittest.TestCase):
    def test_corpus_sizes_meet_minimums(self) -> None:
        valid = build_valid_traces()
        corrupt = build_corrupt_traces()
        unsup = build_unsupported_traces()
        self.assertGreaterEqual(len(valid), 12)
        self.assertGreaterEqual(len(corrupt), 12)
        self.assertGreaterEqual(len(unsup), 3)
        self.assertGreaterEqual(len(valid) + len(corrupt) + len(unsup), 27)

    def test_all_valid_traces_proved_with_dual_path_parity(self) -> None:
        for name, trace in build_valid_traces().items():
            with self.subTest(trace=name):
                fast = verify_trace_fast(trace)
                ref = verify_trace_reference(trace)
                res = verify_trace(trace)
                self.assertEqual(fast.verdict, "proved", msg=f"{name}: {fast.issues}")
                self.assertEqual(ref.verdict, "proved", msg=f"{name}: {ref.issues}")
                self.assertEqual(res.verdict, "proved")
                self.assertTrue(res.holds_par_eq)
                self.assertTrue(res.issues_with_eq)
                self.assertEqual(res.issues, ())

    def test_all_corrupt_traces_fail_with_structured_counterexamples_and_parity(self) -> None:
        for name, trace in build_corrupt_traces().items():
            with self.subTest(trace=name):
                fast = verify_trace_fast(trace)
                ref = verify_trace_reference(trace)
                res = verify_trace(trace)
                self.assertEqual(fast.verdict, "failed", msg=f"{name} unexpectedly got {fast.verdict}")
                self.assertEqual(ref.verdict, "failed", msg=f"{name} unexpectedly got {ref.verdict}")
                self.assertEqual(res.verdict, "failed")
                self.assertTrue(res.holds_par_eq)
                self.assertTrue(res.issues_with_eq)
                self.assertGreater(len(res.issues), 0)
                self.assertEqual(
                    [i.canonical_key() for i in fast.issues],
                    [i.canonical_key() for i in ref.issues],
                )
                for iss in res.issues:
                    d = iss.to_dict()
                    self.assertIn("workgroup_id", d)
                    self.assertIn("subgroup_id", d)
                    self.assertIn("lane_id", d)
                    self.assertIn("byte_offset", d)
                    self.assertIn("barrier_phase", d)
                    self.assertIn("source_location", d)
                    self.assertEqual(len(d["workgroup_id"]), 3)
                    self.assertIsInstance(d["subgroup_id"], int)
                    self.assertIsInstance(d["lane_id"], int)
                    self.assertIsInstance(d["byte_offset"], int)
                    self.assertIsInstance(d["barrier_phase"], int)
                    self.assertIn("file", d["source_location"])
                    self.assertIn("line", d["source_location"])

    def test_all_unsupported_traces_fail_closed_with_parity(self) -> None:
        for name, trace in build_unsupported_traces().items():
            with self.subTest(trace=name):
                fast = verify_trace_fast(trace)
                ref = verify_trace_reference(trace)
                res = verify_trace(trace)
                self.assertEqual(fast.verdict, "unsupported", msg=f"{name} got {fast.verdict}")
                self.assertEqual(ref.verdict, "unsupported", msg=f"{name} got {ref.verdict}")
                self.assertEqual(res.verdict, "unsupported")
                self.assertTrue(res.holds_par_eq)
                self.assertTrue(res.issues_with_eq)
                self.assertGreater(len(res.issues), 0)
                self.assertTrue(any(i.verdict_impact == "unsupported" for i in res.issues))

    def test_failure_takes_precedence_while_preserving_unsupported_issue(self) -> None:
        trace = KernelTrace(
            launch=KernelLaunchConfig("mixed_fail_unsup", "q1_0_sb8", (1, 1, 1), (32, 1, 1), 32),
            bindings=[BufferBinding(0, "data_a_sb8", "block_q1_0_sb8", 144, 144, 144)],
            shared_regions=[],
            events=[
                UnknownOpEvent("OpUnknownExt", "storage", (0, 0, 0), 0, 2, _loc("mix.comp", 12)),
                _mem("load", "storage", 144, 16, 16, 20, lane=5, binding=0, view_name="data_a_sb8", fname="mix.comp"),
            ],
        )
        res = verify_trace(trace)
        self.assertEqual(res.verdict, "failed")
        impacts = {i.verdict_impact for i in res.issues}
        self.assertEqual(impacts, {"failed", "unsupported"})

    def test_cross_workgroup_storage_races_and_global_synchronization(self) -> None:
        # Cross-workgroup WAW/RAW/WAR on SSBO must FAIL even across distinct wg barrier phases
        for label, op0, op1, extra_barriers, expected_code in (
            ("cross_wg_waw_same_phase", "store", "store", False, "STORAGE_WAW_RACE"),
            ("cross_wg_raw_diff_phase", "store", "load", True, "STORAGE_RAW_RACE"),
            ("cross_wg_war_diff_phase", "load", "store", True, "STORAGE_WAR_RACE"),
        ):
            with self.subTest(case=label):
                events: list[MemoryEvent | BarrierEvent] = [
                    _mem(op0, "storage", 16, 4, 4, 80, wg=(0, 0, 0), sg=0, lane=1, binding=2, view_name="data_d", phase=0),
                ]
                wg1_phase = 0
                if extra_barriers:
                    events.append(_bar(0, 1, 84, wg=(1, 0, 0), semantics="storage_and_shared"))
                    wg1_phase = 1
                events.append(
                    _mem(op1, "storage", 16, 4, 4, 90, wg=(1, 0, 0), sg=0, lane=1, binding=2, view_name="data_d", phase=wg1_phase)
                )
                trace = KernelTrace(
                    launch=KernelLaunchConfig("cross_wg_ssbo", "iq_packed_view", (2, 1, 1), (32, 1, 1), 32),
                    bindings=[
                        BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
                        BufferBinding(2, "data_d", "float", 4, 4, 256),
                    ],
                    shared_regions=[],
                    events=events,
                )
                fast = verify_trace_fast(trace)
                ref = verify_trace_reference(trace)
                res = verify_trace(trace)
                self.assertEqual(fast.verdict, "failed")
                self.assertEqual(ref.verdict, "failed")
                self.assertEqual(res.verdict, "failed")
                self.assertTrue(res.holds_par_eq and res.issues_with_eq)
                self.assertTrue(any(i.code == expected_code for i in res.issues), msg=res.issues)
                self.assertTrue(any(i.workgroup_id == (1, 0, 0) and i.barrier_phase == wg1_phase for i in res.issues))

        # Disjoint cross-workgroup SSBO stores must PROVE cleanly
        disjoint = KernelTrace(
            launch=KernelLaunchConfig("cross_wg_disjoint", "iq_packed_view", (2, 1, 1), (32, 1, 1), 32),
            bindings=[
                BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
                BufferBinding(2, "data_d", "float", 4, 4, 256),
            ],
            shared_regions=[],
            events=[
                _mem("store", "storage", 0, 4, 4, 80, wg=(0, 0, 0), sg=0, lane=0, binding=2, view_name="data_d", phase=0),
                _mem("store", "storage", 4, 4, 4, 80, wg=(1, 0, 0), sg=0, lane=0, binding=2, view_name="data_d", phase=0),
            ],
        )
        res_disjoint = verify_trace(disjoint)
        self.assertEqual(res_disjoint.verdict, "proved")

        # Same-workgroup storage store->load: storage_and_shared proves; workgroup_shared fails
        for sem, expected_verdict in (("storage_and_shared", "proved"), ("workgroup_shared", "failed")):
            with self.subTest(same_wg_barrier=sem):
                same_wg = KernelTrace(
                    launch=KernelLaunchConfig("same_wg_ssbo", "iq_packed_view", (1, 1, 1), (64, 1, 1), 32),
                    bindings=[
                        BufferBinding(0, "data_a_packed16", "block_iq2_xs_packed16", 66, 66, 66 * 4),
                        BufferBinding(2, "data_d", "float", 4, 4, 256),
                    ],
                    shared_regions=[],
                    events=[
                        _mem("store", "storage", 8, 4, 4, 80, wg=(0, 0, 0), sg=0, lane=0, binding=2, view_name="data_d", phase=0),
                        _bar(0, 1, 85, wg=(0, 0, 0), semantics=sem),
                        _mem("load", "storage", 8, 4, 4, 92, wg=(0, 0, 0), sg=1, lane=0, binding=2, view_name="data_d", phase=1),
                    ],
                )
                r = verify_trace(same_wg)
                self.assertEqual(r.verdict, expected_verdict)
                self.assertTrue(r.holds_par_eq and r.issues_with_eq)

    def test_mul_mm_tail_missing_metadata_fails_closed_as_unsupported(self) -> None:
        base = build_corrupt_traces()["corrupt_mul_mm_tail_loadc_b_ge_bn"]

        # Case 1: Exact P1-3 bypass (remove logical_coords=None from active shared-store event)
        ev0 = base.events[0]
        assert isinstance(ev0, MemoryEvent)
        stripped_none = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=base.params,
            events=[
                _mem(
                    ev0.op,
                    ev0.space,
                    ev0.byte_offset,
                    ev0.access_bytes,
                    ev0.align_bytes,
                    ev0.source_loc.line,
                    wg=ev0.workgroup_id,
                    sg=ev0.subgroup_id,
                    lane=ev0.lane_id,
                    binding=ev0.binding,
                    view_name=ev0.view_name,
                    region_name=ev0.region_name,
                    phase=ev0.barrier_phase,
                    logical_coords=None,
                )
            ],
        )
        # Case 2: Empty logical_coords={}
        stripped_empty = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=base.params,
            events=[
                _mem(
                    ev0.op,
                    ev0.space,
                    ev0.byte_offset,
                    ev0.access_bytes,
                    ev0.align_bytes,
                    ev0.source_loc.line,
                    wg=ev0.workgroup_id,
                    sg=ev0.subgroup_id,
                    lane=ev0.lane_id,
                    binding=ev0.binding,
                    view_name=ev0.view_name,
                    region_name=ev0.region_name,
                    phase=ev0.barrier_phase,
                    logical_coords={},
                )
            ],
        )
        # Case 3: Present logical_coords but missing BN param
        params_no_bn = {k: v for k, v in base.params.items() if k != "BN"}
        missing_bn = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=params_no_bn,
            events=base.events,
        )
        # Case 4: Active storage load without logical_coords
        storage_no_coords = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=base.params,
            events=[
                _mem("load", "storage", 0, 4, 4, 507, lane=0, binding=1, view_name="data_b", logical_coords=None),
            ],
        )
        # Case 5: Exact Astra Pass #2 P1-3 bypass #1 -- shared store preserving ONLY k_local=0
        shared_store_only_k_local = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=base.params,
            events=[
                _mem("store", "shared", 127 * 2, 2, 2, 504, lane=15, region_name="buf_b_rm", logical_coords={"k_local": 0}),
            ],
        )
        # Case 6: Shared store preserving ONLY loadc_b/l (missing k_local)
        shared_store_missing_k_local = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params=base.params,
            events=[
                _mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0}),
            ],
        )
        # Case 7: Exact Astra Pass #2 P1-3 bypass #2 -- storage B-load with ONLY global_n removed
        storage_load_missing_global_n = KernelTrace(
            launch=base.launch,
            bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)],
            shared_regions=base.shared_regions,
            params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64},
            events=[
                _mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0}),
            ],
        )
        # Case 8: Storage B-load missing ONLY global_k
        storage_load_missing_global_k = KernelTrace(
            launch=base.launch,
            bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)],
            shared_regions=base.shared_regions,
            params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64},
            events=[
                _mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_n": 99}),
            ],
        )
        # Case 9: Storage B-load missing ONLY k_local
        storage_load_missing_k_local = KernelTrace(
            launch=base.launch,
            bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)],
            shared_regions=base.shared_regions,
            params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64},
            events=[
                _mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "global_n": 99, "global_k": 0}),
            ],
        )
        # Case 10: Storage B-load missing ONLY loadc_b/l
        storage_load_missing_col_b = KernelTrace(
            launch=base.launch,
            bindings=[BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2)],
            shared_regions=base.shared_regions,
            params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64},
            events=[
                _mem("load", "storage", 0, 4, 2, 507, lane=3, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_n": 99, "global_k": 0}),
            ],
        )
        # Case 11: Storage store missing global_m
        storage_store_missing_global_m = KernelTrace(
            launch=base.launch,
            bindings=[BufferBinding(2, "data_d", "float", 4, 4, 128 * 100 * 4)],
            shared_regions=[],
            params={"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64, "M": 128},
            events=[
                _mem("store", "storage", 0, 4, 4, 580, lane=0, binding=2, view_name="data_d", logical_coords={"global_n": 10}),
            ],
        )
        # Case 12: Zero / bool dimension param BN
        invalid_bn_zero = KernelTrace(
            launch=base.launch,
            bindings=base.bindings,
            shared_regions=base.shared_regions,
            params={"BM": 128, "BN": 0, "BK": 64, "N": 100, "K": 64},
            events=[
                _mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"loadc_b": 0, "l": 0, "k_local": 0}),
            ],
        )

        # Case 13..20: Astra Pass #3 P1-3 operand-role impersonation & contradictory metadata
        full_b_params = {"BM": 128, "BN": 128, "BK": 64, "N": 100, "K": 64, "M": 128}
        full_b_bindings = [
            BufferBinding(0, "data_a", "float16_t", 2, 2, 128 * 64 * 2),
            BufferBinding(1, "data_b", "float16_t", 2, 2, 64 * 100 * 2),
            BufferBinding(2, "data_d", "float", 4, 4, 128 * 100 * 4),
        ]
        full_b_regions = [
            SharedMemRegion("buf_a", 0, 128 * 64 * 2, elem_align=2),
            SharedMemRegion("buf_b_rm", 16384, 64 * 128 * 2, elem_align=2),
            SharedMemRegion("buf_unknown", 32768, 1024, elem_align=4),
        ]
        role_spoof_cases = [
            (
                "buf_b_store_loadr_a_spoof",
                _mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"k_local": 0, "loadr_a": 0}),
            ),
            (
                "buf_b_store_dst_row_a_spoof",
                _mem("store", "shared", 0, 2, 2, 504, lane=0, region_name="buf_b_rm", logical_coords={"k_local": 0, "dst_row_a": 0}),
            ),
            (
                "data_b_load_global_m_only_spoof",
                _mem("load", "storage", 0, 4, 2, 507, lane=0, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_m": 0, "global_k": 0}),
            ),
            (
                "data_b_load_missing_global_n_with_global_m",
                _mem("load", "storage", 0, 4, 2, 507, lane=0, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0, "global_m": 0}),
            ),
            (
                "data_b_load_missing_col_with_global_m",
                _mem("load", "storage", 0, 4, 2, 507, lane=0, binding=1, view_name="data_b", logical_coords={"k_local": 0, "global_k": 0, "global_n": 99, "global_m": 0}),
            ),
            (
                "data_b_load_contradictory_all_b_plus_global_m",
                _mem("load", "storage", 0, 4, 2, 507, lane=0, binding=1, view_name="data_b", logical_coords={"loadc_b": 96, "l": 3, "k_local": 0, "global_k": 0, "global_n": 99, "global_m": 0}),
            ),
            (
                "data_a_load_b_coords_spoof",
                _mem("load", "storage", 0, 4, 2, 480, lane=0, binding=0, view_name="data_a", logical_coords={"loadc_b": 0, "l": 0, "k_local": 0, "global_n": 0, "global_k": 0}),
            ),
            (
                "unrecognized_shared_region_store",
                _mem("store", "shared", 0, 4, 4, 505, lane=0, region_name="buf_unknown", logical_coords={"k_local": 0, "loadc_b": 0, "l": 0}),
            ),
        ]

        all_unsup_cases = [
            ("none", stripped_none),
            ("empty", stripped_empty),
            ("missing_bn", missing_bn),
            ("storage_none", storage_no_coords),
            ("shared_store_only_k_local", shared_store_only_k_local),
            ("shared_store_missing_k_local", shared_store_missing_k_local),
            ("storage_load_missing_global_n", storage_load_missing_global_n),
            ("storage_load_missing_global_k", storage_load_missing_global_k),
            ("storage_load_missing_k_local", storage_load_missing_k_local),
            ("storage_load_missing_col_b", storage_load_missing_col_b),
            ("storage_store_missing_global_m", storage_store_missing_global_m),
            ("invalid_bn_zero", invalid_bn_zero),
        ] + [
            (
                lbl,
                KernelTrace(
                    launch=base.launch,
                    bindings=full_b_bindings,
                    shared_regions=full_b_regions,
                    params=full_b_params,
                    events=[ev_obj],
                ),
            )
            for lbl, ev_obj in role_spoof_cases
        ]

        for label, tr in all_unsup_cases:
            with self.subTest(case=label):
                fast = verify_trace_fast(tr)
                ref = verify_trace_reference(tr)
                res = verify_trace(tr)
                self.assertEqual(fast.verdict, "unsupported")
                self.assertEqual(ref.verdict, "unsupported")
                self.assertEqual(res.verdict, "unsupported")
                self.assertTrue(res.holds_par_eq and res.issues_with_eq)
                self.assertTrue(any(i.code == "MISSING_PROOF_METADATA" for i in res.issues))

        # Positive controls: valid A-load, buf_a store, and data_d store prove cleanly
        valid_a_and_d = KernelTrace(
            launch=base.launch,
            bindings=full_b_bindings,
            shared_regions=full_b_regions,
            params=full_b_params,
            events=[
                _mem("load", "storage", 0, 4, 2, 480, lane=0, binding=0, view_name="data_a", logical_coords={"global_m": 0, "global_k": 0, "k_local": 0}),
                _mem("store", "shared", 0, 2, 2, 491, lane=0, region_name="buf_a", logical_coords={"dst_row_a": 0, "k_local": 0}),
                _mem("store", "storage", 0, 4, 4, 580, lane=0, binding=2, view_name="data_d", logical_coords={"global_m": 12, "global_n": 10}),
            ],
        )
        res_valid_store = verify_trace(valid_a_and_d)
        self.assertEqual(res_valid_store.verdict, "proved")
        self.assertTrue(res_valid_store.holds_par_eq and res_valid_store.issues_with_eq)

    def test_randomized_multi_lane_trace_parity(self) -> None:
        rng = random.Random(20261213)
        for trial in range(15):
            events: list[MemoryEvent | BarrierEvent] = []
            phase = 0
            for step in range(40):
                if step in (15, 30):
                    events.append(_bar(phase, phase + 1, 100 + step))
                    phase += 1
                    continue
                op = rng.choice(["load", "store"])
                sg = rng.randint(0, 1)
                lane = rng.randint(0, 7)
                off = rng.choice([0, 2, 4, 8, 12, 16, 20, 64, 128])
                size = rng.choice([2, 4, 8])
                reg = rng.choice(["buf_a", "coopmat_stage"])
                events.append(
                    _mem(op, "shared", off, size, 2, 200 + step, sg=sg, lane=lane, region_name=reg, phase=phase)
                )
            trace = KernelTrace(
                launch=KernelLaunchConfig(f"rand_{trial}", "coopmat_alias", (1, 1, 1), (64, 1, 1), 32),
                bindings=[],
                shared_regions=[
                    SharedMemRegion("buf_a", 0, 2048, alias_group="buf_a_stage", elem_align=4),
                    SharedMemRegion("coopmat_stage", 0, 2048, alias_group="buf_a_stage", elem_align=4),
                ],
                params={"BM": 32, "BK": 32, "SHMEM_STRIDE": 16, "NUM_WARPS": 2, "TM": 8, "TN": 8, "use_coopmat_alias": True},
                events=events,
            )
            res = verify_trace(trace)
            self.assertTrue(res.holds_par_eq and res.issues_with_eq)

    def test_certificate_determinism_roundtrip_and_tamper_detection(self) -> None:
        for name, trace in list(build_valid_traces().items())[:3] + list(build_corrupt_traces().items())[:3]:
            roundtrip = KernelTrace.from_dict(json.loads(json.dumps(trace.to_dict())))
            cert1 = build_certificate(trace)
            cert2 = build_certificate(roundtrip)
            self.assertEqual(cert1["schema"], CERT_SCHEMA_V1)
            self.assertEqual(cert1["cert_sha256"], cert2["cert_sha256"], msg=f"Hash drift on {name}")
            self.assertEqual(cert1["trace_sha256"], cert2["trace_sha256"])
            self.assertTrue(verify_certificate(cert1))

            tampered = dict(cert1)
            tampered["verdict"] = "proved" if cert1["verdict"] != "proved" else "failed"
            self.assertFalse(verify_certificate(tampered))

    def test_discrepancy_guard_raises_if_paths_diverge(self) -> None:
        from unittest import mock

        trace = next(iter(build_valid_traces().values()))
        bad_ref = verify_trace_reference(trace)
        divergent = type(bad_ref)(
            verdict="failed",
            issues=bad_ref.issues,
            checker="mocked",
        )
        with mock.patch("tools.sandrune.verify_spirv.event_verifier.verify_trace_reference", return_value=divergent):
            with self.assertRaises(VerifierDiscrepancyError):
                verify_trace(trace)

    def test_cli_self_test_and_json_file_exit_codes(self) -> None:
        p_self = subprocess.run(
            ["python3", "-m", "tools.sandrune.verify_spirv.event_verifier", "--self-test", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(p_self.returncode, 0, msg=p_self.stderr)
        self.assertTrue(json.loads(p_self.stdout)["ok"])

        valid_trace = build_valid_traces()["valid_q1_0_sb8_matvec_uvec4"]
        corrupt_trace = build_corrupt_traces()["corrupt_iq_packed_view_mixed_binding0"]
        unsup_trace = build_unsupported_traces()["unsupported_unknown_op_atomic"]

        with tempfile.TemporaryDirectory() as tmpdir:
            for trace, expected_rc, expected_verdict in (
                (valid_trace, 0, "proved"),
                (corrupt_trace, 1, "failed"),
                (unsup_trace, 2, "unsupported"),
            ):
                p = Path(tmpdir) / f"{expected_verdict}.json"
                p.write_text(json.dumps(trace.to_dict()), encoding="utf-8")
                proc = subprocess.run(
                    ["python3", "-m", "tools.sandrune.verify_spirv.event_verifier", str(p), "--json"],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, expected_rc, msg=proc.stderr)
                cert = json.loads(proc.stdout)
                self.assertEqual(cert["schema"], CERT_SCHEMA_V1)
                self.assertEqual(cert["verdict"], expected_verdict)
                self.assertTrue(verify_certificate(cert))


if __name__ == "__main__":
    unittest.main()
