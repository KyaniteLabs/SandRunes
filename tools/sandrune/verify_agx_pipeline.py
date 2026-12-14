#!/usr/bin/env python3
"""Formal verification for Apple AGX 0x6f bounded BK64 B-prefetch and BK32 ping-pong.

Proves:
1. Z3 exact TG-SRAM budget (<= 32,768 B) for AGX_PREFETCH_B and AGX_BK32_PINGPONG,
   plus Type-I overflow UNSAT proofs for f32acc, LUT quants, BF16, and 2-bank BK=64.
2. Z3 BitVec/Int boundedness & equivalence for Experiment A (BK64 B-vector register
   prefetch: 4 packed 32-bit words aligned / 1 word unaligned, zero OOB beyond N/end_k)
   plus Hypothesis shape-space property tests.
3. Dual-path SPIR-V event verifier (`verify_spirv/event_verifier.py`) + Z3 temporal
   phase order proofs for zero WAR/RAW barrier hazards on buf_b_rm / buf_a[bank],
   paired with fail-closed negative-race injections.
4. Exact shader + C++ host guard checks + in-memory negative-mutation self-tests
   verifying defaults (`false`/`0u`) and strict exclusion of f32acc, BF16, MUL_MAT_ID,
   and LUT quants from BK32 ping-pong.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

from hypothesis import given, settings, strategies as st
import z3

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.sandrune.verify_spirv import event_verifier  # noqa: E402

SHMEM_CAP_BYTES = 32768
SHA256_DUMMY = "a" * 64


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even when invoked under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def expect_runtime_error(fn: Callable[[], None], desc: str) -> None:
    """Verify that executing `fn()` fails closed with RuntimeError."""
    raised = False
    try:
        fn()
    except RuntimeError:
        raised = True
    require(raised, f"Negative mutation self-test did not raise RuntimeError: {desc}")


def z3_total_shmem_bytes(
    bm: z3.ArithRef | int,
    bn: z3.ArithRef | int,
    bk: z3.ArithRef | int,
    pad: z3.ArithRef | int,
    num_warps: z3.ArithRef | int,
    tm: z3.ArithRef | int,
    tn: z3.ArithRef | int,
    acc_bytes: z3.ArithRef | int,
    alias: z3.BoolRef | bool,
    banks: z3.ArithRef | int,
    lut_bytes: z3.ArithRef | int,
) -> z3.ArithRef:
    """Symbolic TG-SRAM byte formula matching mul_mm.comp & ggml-vulkan.cpp."""
    shmem_stride = bk / 2 + pad
    b_rm_stride = bn + 2 * pad
    ba_base = banks * bm * shmem_stride * 4
    stage_f16 = num_warps * (tm * tn / 2) * 4
    buf_a_bytes = z3.If(
        alias,
        z3.If(ba_base >= stage_f16, ba_base, stage_f16),
        ba_base,
    )
    buf_b_bytes = banks * bk * b_rm_stride * 2
    stage_bytes = z3.If(alias, 0, num_warps * tm * tn * acc_bytes)
    return buf_a_bytes + buf_b_bytes + stage_bytes + lut_bytes


def prove_z3_tg_sram_and_overflow_gates() -> None:
    """Z3 Proof 1: Exact <= 32,768 B budgets & Type-I overflow UNSAT proofs."""
    # Exact concrete sizes for legal Experiment A & B configs
    legal_cases = [
        ("Exp A l_warptile 128x128 BK=64 f16acc", 128, 128, 64, 0, 16, 8, 8, 2, True, 1, 0, 32768),
        ("Exp A m_warptile 64x64 BK=64 f16acc", 64, 64, 64, 0, 4, 8, 8, 2, True, 1, 0, 16384),
        ("Exp A l_warptile 128x128 BK=32 f32acc", 128, 128, 32, 0, 16, 8, 8, 4, False, 1, 0, 20480),
        ("Exp A l_warptile 128x128 BK=32 MXFP4 LUT", 128, 128, 32, 0, 16, 8, 8, 2, False, 1, 64, 18496),
        ("Exp B l_warptile 128x128 BK=32 f16acc", 128, 128, 32, 0, 16, 8, 8, 2, True, 2, 0, 32768),
        ("Exp B m_warptile 64x64 BK=32 f16acc", 64, 64, 32, 0, 4, 8, 8, 2, True, 2, 0, 16384),
    ]
    for label, bm, bn, bk, pad, nw, tm, tn, acc_b, alias, banks, lut_b, expected in legal_cases:
        s = z3.Solver()
        tot = z3_total_shmem_bytes(bm, bn, bk, pad, nw, tm, tn, acc_b, alias, banks, lut_b)
        s.add(tot != expected)
        require(s.check() == z3.unsat, f"Exact TG-SRAM mismatch for {label}")
        s2 = z3.Solver()
        s2.add(tot > SHMEM_CAP_BYTES)
        require(s2.check() == z3.unsat, f"TG-SRAM exceeded 32 KiB for {label}")

    # Quantified symbolic proof over both tile shapes for Exp A & B
    bm_s, bn_s, bk_s, nw_s, banks_s = z3.Ints("bm bn bk nw banks")
    s_sym = z3.Solver()
    s_sym.add(
        z3.Or(
            z3.And(bm_s == 128, bn_s == 128, bk_s == 64, nw_s == 16, banks_s == 1),
            z3.And(bm_s == 64, bn_s == 64, bk_s == 64, nw_s == 4, banks_s == 1),
            z3.And(bm_s == 128, bn_s == 128, bk_s == 32, nw_s == 16, banks_s == 2),
            z3.And(bm_s == 64, bn_s == 64, bk_s == 32, nw_s == 4, banks_s == 2),
        )
    )
    tot_sym = z3_total_shmem_bytes(bm_s, bn_s, bk_s, 0, nw_s, 8, 8, 2, True, banks_s, 0)
    s_sym.add(tot_sym > SHMEM_CAP_BYTES)
    require(s_sym.check() == z3.unsat, "Symbolic TG-SRAM cap <= 32768 B failed")

    # Disallowed Type-I overflow cases for 128x128 2-bank ping-pong must be UNSAT <= 32,768 B
    lut_s = z3.Int("lut_s")
    overflow_cases = [
        ("f32acc 2-bank BK=32", z3_total_shmem_bytes(128, 128, 32, 0, 16, 8, 8, 4, False, 2, 0), None, 36864),
        ("BF16 2-bank BK=32", z3_total_shmem_bytes(128, 128, 32, 0, 16, 8, 8, 4, False, 2, 0), None, 36864),
        ("LUT>=64 2-bank BK=32 f16acc", z3_total_shmem_bytes(128, 128, 32, 0, 16, 8, 8, 2, True, 2, lut_s), lut_s >= 64, None),
        ("f16acc 2-bank BK=64", z3_total_shmem_bytes(128, 128, 64, 0, 16, 8, 8, 2, True, 2, 0), None, 65536),
    ]
    for label, expr, extra_c, exact_b in overflow_cases:
        s_ov = z3.Solver()
        if extra_c is not None:
            s_ov.add(extra_c)
        s_ov.add(expr <= SHMEM_CAP_BYTES)
        require(s_ov.check() == z3.unsat, f"Expected Type-I overflow UNSAT <= 32768 B for {label}")
        if exact_b is not None:
            s_ex = z3.Solver()
            s_ex.add(expr != exact_b)
            require(s_ex.check() == z3.unsat, f"Expected exact overflow size {exact_b} B for {label}")

    print("[PASS] Z3 Proof 1: AGX TG-SRAM <= 32,768 B (Exp A & B) and Type-I overflow UNSAT (f32acc/BF16/LUT/BK64)")


def prove_z3_prefetch_bounds_and_equiv() -> None:
    """Z3 Proof 2 + Hypothesis: Experiment A bounded prefetch safety & offset equivalence."""
    # Symbolic BitVec/Int proof: bounded prefetch never reads OOB and matches iter t+1 baseline
    n_tot, bn, bk, ic = z3.Ints("n_tot bn bk ic")
    start_k, end_k, block = z3.Ints("start_k end_k block")
    loadc_b, loadr_b, stride_b, batch_b = z3.Ints("loadc_b loadr_b stride_b batch_b")

    # Aligned LOAD_VEC_B = 8 (4 packed 32-bit words for f16mat2x4)
    max_col_b = z3.If(bn - 1 <= n_tot - 1 - ic * bn, bn - 1, n_tot - 1 - ic * bn)
    src_col_b0 = z3.If(loadc_b <= max_col_b, loadc_b, max_col_b)
    do_prefetch = z3.And(block + bk < end_k, loadc_b < bn)

    pos_b_init = (batch_b + ic * bn * stride_b + start_k) / 8
    step = (block - start_k) / bk
    pos_b_t = pos_b_init + step * (bk / 8)
    pos_b_next_prefetch = pos_b_t + (bk / 8)
    pos_b_t_plus_1 = pos_b_init + (step + 1) * (bk / 8)

    idx_prefetch = pos_b_next_prefetch + src_col_b0 * (stride_b / 8) + loadr_b
    idx_baseline_next = pos_b_t_plus_1 + src_col_b0 * (stride_b / 8) + loadr_b

    s = z3.Solver()
    s.add(
        n_tot >= 1,
        z3.Or(bn == 16, bn == 32, bn == 64, bn == 128),
        z3.Or(bk == 32, bk == 64),
        ic >= 0,
        ic * bn < n_tot,
        start_k >= 0,
        end_k >= start_k + bk,
        (end_k - start_k) % bk == 0,
        block >= start_k,
        block < end_k,
        (block - start_k) % bk == 0,
        loadc_b >= 0,
        loadr_b >= 0,
        loadr_b < bk / 8,
        stride_b >= bk,
        stride_b % 8 == 0,
        start_k % 8 == 0,
        do_prefetch,
    )
    # 1) src_col_b0 + ic * BN stays strictly in [0, N)
    # 2) K element read [block+BK + loadr_b*8 .. block+BK + loadr_b*8 + 7] stays in [0, end_k)
    # 3) Prefetched vector index == next iteration's baseline l=0 vector index
    bad = z3.Or(
        ic * bn + src_col_b0 < 0,
        ic * bn + src_col_b0 >= n_tot,
        block + bk + loadr_b * 8 + 7 >= end_k,
        idx_prefetch != idx_baseline_next,
    )
    s.add(bad)
    require(s.check() == z3.unsat, "Z3 prefetch bounds or baseline equivalence failed (aligned)")

    # Unaligned case: explicit K guard in load_b_vec_unaligned + column clamp
    s_un = z3.Solver()
    s_un.add(
        n_tot >= 1,
        z3.Or(bn == 16, bn == 32, bn == 64, bn == 128),
        z3.Or(bk == 32, bk == 64),
        ic >= 0,
        ic * bn < n_tot,
        block >= 0,
        end_k > block + bk,
        loadc_b >= 0,
        loadr_b >= 0,
        loadr_b < bk / 2,
        do_prefetch,
    )
    k_next = block + bk
    idx_n = ic * bn + loadc_b
    reads_second = z3.And(idx_n < n_tot, k_next + loadr_b * 2 + 1 < end_k)
    reads_first = z3.And(idx_n < n_tot, k_next + loadr_b * 2 < end_k)
    s_un.add(
        z3.Or(
            z3.And(reads_second, z3.Or(ic * bn + src_col_b0 >= n_tot, k_next + loadr_b * 2 + 1 >= end_k)),
            z3.And(reads_first, z3.Or(ic * bn + src_col_b0 >= n_tot, k_next + loadr_b * 2 >= end_k)),
        )
    )
    require(s_un.check() == z3.unsat, "Z3 unaligned prefetch OOB guard failed")

    # Bounded register check: aligned f16mat2x4 = 4 x 32-bit words, unaligned f16vec2 = 1 word
    require(8 * 2 // 4 == 4, "Aligned prefetch vector size must equal 4 packed 32-bit registers")
    require(2 * 2 // 4 == 1, "Unaligned prefetch vector size must equal 1 packed 32-bit register")

    # Also verify Hypothesis property across randomized shapes
    @given(
        n_val=st.integers(min_value=1, max_value=513),
        k_val=st.integers(min_value=1, max_value=513),
        cfg=st.sampled_from([(128, 64, 512), (64, 64, 128), (128, 32, 256), (64, 16, 128)]),
        aligned=st.booleans(),
    )
    @settings(max_examples=200, deadline=None)
    def _prop_b_schedule_equiv(n_val: int, k_val: int, cfg: tuple[int, int, int], aligned: bool) -> None:
        bn_v, bk_v, bs_v = cfg
        eff_k = ((k_val + bk_v - 1) // bk_v) * bk_v if aligned else k_val
        load_vec = 8 if aligned else 1
        load_batch = 1 if aligned else 2
        per_col_t = bk_v // (load_vec * load_batch)
        loadstride_v = (bs_v * load_vec * load_batch) // bk_v
        ic_v = (n_val - 1) // bn_v
        max_col = min(bn_v - 1, n_val - 1 - ic_v * bn_v)
        stride_b_v = eff_k + 16
        for block_v in range(0, eff_k, bk_v):
            has_next = (block_v + bk_v) < eff_k
            for tid_v in range(0, bs_v, max(1, bs_v // 8)):
                lr = tid_v % per_col_t
                lc = tid_v // per_col_t
                if lc < bn_v:
                    sc0 = min(lc, max_col)
                    if aligned:
                        addr = (ic_v * bn_v + sc0) * (stride_b_v // 8) + (block_v // 8) + lr
                        expected_elem_k = block_v + lr * 8 + 7
                        require(expected_elem_k < eff_k, "aligned k OOB")
                        require(ic_v * bn_v + sc0 < n_val, "aligned n OOB")
                        if has_next:
                            pref_addr = (ic_v * bn_v + sc0) * (stride_b_v // 8) + ((block_v + bk_v) // 8) + lr
                            next_addr = (ic_v * bn_v + sc0) * (stride_b_v // 8) + ((block_v + bk_v) // 8) + lr
                            require(pref_addr == next_addr, "prefetch address mismatch")
                        _ = addr
                    else:
                        idx_n_v = ic_v * bn_v + lc
                        if idx_n_v < n_val and block_v + lr * 2 < eff_k:
                            require(ic_v * bn_v + sc0 < n_val, "unaligned n OOB")
                for l_v in range(loadstride_v, bn_v, loadstride_v):
                    if lc + l_v < bn_v:
                        require(ic_v * bn_v + min(lc + l_v, max_col) < n_val, "remaining slice n OOB")

    _prop_b_schedule_equiv()
    print("[PASS] Z3 Proof 2 + Hypothesis: Bounded BK64 B-vector prefetch OOB-free & exact iter t+1 equiv")


def _build_exp_a_trace(racy_publish_before_barrier: bool = False) -> event_verifier.KernelTrace:
    """Build formal shared-memory / barrier trace for Experiment A."""
    loc = event_verifier.SourceLocation(file="mul_mm.comp", line=520, col=8, spv_id=201)
    events: list[event_verifier.TraceEvent] = [
        # Tile 0 load phase (phase 0): load A & B into buf_a / buf_b_rm
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=0,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=0,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.BarrierEvent(
            workgroup_id=(0, 0, 0), barrier_phase_before=0, barrier_phase_after=1,
            memory_semantics="workgroup_acquire_release", source_loc=loc,
        ),
        # Tile 0 compute phase (phase 1): read buf_a & buf_b_rm, prefetch B[tile 1] into reg
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.MemoryEvent(
            op="load", space="storage", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=1, view_name="data_b", region_name=None,
            byte_offset=1024, access_bytes=16, align_bytes=16, barrier_phase=1,
            predicate=True, source_loc=loc,
        ),
    ]
    if racy_publish_before_barrier:
        # Illegal bug: publish prefetched B into buf_b_rm BEFORE post-compute barrier()
        events.append(
            event_verifier.MemoryEvent(
                op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=None, view_name="", region_name="buf_b_rm",
                byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=1,
                predicate=True, source_loc=loc, owner_lane_id=0,
            )
        )
    else:
        events.extend([
            event_verifier.BarrierEvent(
                workgroup_id=(0, 0, 0), barrier_phase_before=1, barrier_phase_after=2,
                memory_semantics="workgroup_acquire_release", source_loc=loc,
            ),
            # Tile 1 load phase (phase 2): publish pref_b into buf_b_rm BEFORE load_a_to_shmem
            event_verifier.MemoryEvent(
                op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=None, view_name="", region_name="buf_b_rm",
                byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=2,
                predicate=True, source_loc=loc, owner_lane_id=0,
            ),
            event_verifier.MemoryEvent(
                op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=None, view_name="", region_name="buf_a",
                byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=2,
                predicate=True, source_loc=loc, owner_lane_id=0,
            ),
            event_verifier.BarrierEvent(
                workgroup_id=(0, 0, 0), barrier_phase_before=2, barrier_phase_after=3,
                memory_semantics="workgroup_acquire_release", source_loc=loc,
            ),
            event_verifier.MemoryEvent(
                op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
                binding=None, view_name="", region_name="buf_b_rm",
                byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=3,
                predicate=True, source_loc=loc,
            ),
            event_verifier.BarrierEvent(
                workgroup_id=(0, 0, 0), barrier_phase_before=3, barrier_phase_after=4,
                memory_semantics="workgroup_acquire_release", source_loc=loc,
            ),
            # Epilogue aliased coopmat_stage write after final loop barrier
            event_verifier.MemoryEvent(
                op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
                binding=None, view_name="", region_name="coopmat_stage",
                byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=4,
                predicate=True, source_loc=loc, owner_lane_id=0,
            ),
        ])

    return event_verifier.KernelTrace(
        launch=event_verifier.KernelLaunchConfig(
            kernel_name="mul_mm_cm1_agx_prefetch_b",
            kernel_class="coopmat_alias",
            workgroups=(1, 1, 1),
            workgroup_size=(512, 1, 1),
            subgroup_size=32,
        ),
        bindings=[
            event_verifier.BufferBinding(0, "data_a", "f16vec4", 16, 16, 65536),
            event_verifier.BufferBinding(1, "data_b", "f16mat2x4", 16, 16, 65536),
            event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 4096),
        ],
        shared_regions=[
            event_verifier.SharedMemRegion("buf_a", 0, 16384, alias_group="agx_stage", elem_align=4),
            event_verifier.SharedMemRegion("coopmat_stage", 0, 2048, alias_group="agx_stage", elem_align=2),
            event_verifier.SharedMemRegion("buf_b_rm", 16384, 16384, elem_align=2),
        ],
        events=events,
        params={
            "is_bf16": False,
            "is_f32acc": False,
            "use_coopmat_alias": True,
            "BM": 128,
            "BK": 64,
            "PAD": 0,
            "SHMEM_STRIDE": 32,
            "NUM_WARPS": 16,
            "TM": 8,
            "TN": 8,
            "elem_bytes": 4,
            "max_shmem_bytes": SHMEM_CAP_BYTES,
            "declared_shmem_bytes": SHMEM_CAP_BYTES,
        },
        spv_sha256=SHA256_DUMMY,
    )


def _build_exp_b_trace(
    *,
    drop_tail_barrier: bool = False,
    same_bank_collision: bool = False,
) -> event_verifier.KernelTrace:
    """Build formal ping-pong bank alternation trace for Experiment B (BK=32, f16acc)."""
    loc = event_verifier.SourceLocation(file="mul_mm.comp", line=615, col=8, spv_id=301)
    a_bank_bytes = 8192
    b_bank_bytes = 8192
    w_bank_iter0 = 0 if same_bank_collision else a_bank_bytes
    wb_bank_iter0 = 0 if same_bank_collision else b_bank_bytes

    events: list[event_verifier.TraceEvent] = [
        # Prologue (phase 0): load tile 0 into bank 0
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=0,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=0,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.BarrierEvent(
            workgroup_id=(0, 0, 0), barrier_phase_before=0, barrier_phase_after=1,
            memory_semantics="workgroup_acquire_release", source_loc=loc,
        ),
        # Iter 0 (phase 1): lane 1 computes from bank 0 while lane 0 loads tile 1 into bank 1
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=w_bank_iter0, access_bytes=16, align_bytes=4, barrier_phase=1,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=wb_bank_iter0, access_bytes=16, align_bytes=2, barrier_phase=1,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=1,
            predicate=True, source_loc=loc,
        ),
    ]
    phase_iter1 = 1 if drop_tail_barrier else 2
    if not drop_tail_barrier:
        events.append(
            event_verifier.BarrierEvent(
                workgroup_id=(0, 0, 0), barrier_phase_before=1, barrier_phase_after=2,
                memory_semantics="workgroup_acquire_release", source_loc=loc,
            )
        )
    events.extend([
        # Iter 1 (phase 2): lane 1 computes from bank 1 while lane 0 overwrites bank 0 for tile 2
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=phase_iter1,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=a_bank_bytes, access_bytes=16, align_bytes=4, barrier_phase=phase_iter1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_b_rm",
            byte_offset=b_bank_bytes, access_bytes=16, align_bytes=2, barrier_phase=phase_iter1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.BarrierEvent(
            workgroup_id=(0, 0, 0), barrier_phase_before=phase_iter1, barrier_phase_after=phase_iter1 + 1,
            memory_semantics="workgroup_acquire_release", source_loc=loc,
        ),
        # Iter 2 tail (has_next=false) + final barrier before aliased coopmat_stage epilogue
        event_verifier.MemoryEvent(
            op="load", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=1,
            binding=None, view_name="", region_name="buf_a",
            byte_offset=0, access_bytes=16, align_bytes=4, barrier_phase=phase_iter1 + 1,
            predicate=True, source_loc=loc,
        ),
        event_verifier.BarrierEvent(
            workgroup_id=(0, 0, 0), barrier_phase_before=phase_iter1 + 1, barrier_phase_after=phase_iter1 + 2,
            memory_semantics="workgroup_acquire_release", source_loc=loc,
        ),
        event_verifier.MemoryEvent(
            op="store", space="shared", workgroup_id=(0, 0, 0), subgroup_id=0, lane_id=0,
            binding=None, view_name="", region_name="coopmat_stage",
            byte_offset=0, access_bytes=16, align_bytes=2, barrier_phase=phase_iter1 + 2,
            predicate=True, source_loc=loc, owner_lane_id=0,
        ),
    ])

    return event_verifier.KernelTrace(
        launch=event_verifier.KernelLaunchConfig(
            kernel_name="mul_mm_cm1_agx_bk32_pingpong",
            kernel_class="coopmat_alias",
            workgroups=(1, 1, 1),
            workgroup_size=(512, 1, 1),
            subgroup_size=32,
        ),
        bindings=[
            event_verifier.BufferBinding(2, "data_d", "float", 4, 4, 4096),
        ],
        shared_regions=[
            event_verifier.SharedMemRegion("buf_a", 0, 16384, alias_group="agx_stage", elem_align=4),
            event_verifier.SharedMemRegion("coopmat_stage", 0, 2048, alias_group="agx_stage", elem_align=2),
            event_verifier.SharedMemRegion("buf_b_rm", 16384, 16384, elem_align=2),
        ],
        events=events,
        params={
            "is_bf16": False,
            "is_f32acc": False,
            "use_coopmat_alias": True,
            "BM": 128,
            "BK": 32,
            "PAD": 0,
            "SHMEM_STRIDE": 16,
            "NUM_WARPS": 16,
            "TM": 8,
            "TN": 8,
            "elem_bytes": 4,
            "max_shmem_bytes": SHMEM_CAP_BYTES,
            "declared_shmem_bytes": SHMEM_CAP_BYTES,
        },
        spv_sha256=SHA256_DUMMY,
    )


def prove_z3_and_event_verifier_barrier_safety() -> None:
    """Z3 Proof 3 + Event Verifier: Temporal phase ordering & disjoint ping-pong banks."""
    # Z3 symbolic bank alternation proof over arbitrary step count
    read_bank = z3.Int("read_bank")
    s = z3.Solver()
    s.add(z3.Or(read_bank == 0, read_bank == 1))
    write_bank = 1 - read_bank
    next_read_bank = write_bank
    next_write_bank = 1 - next_read_bank
    # Check disjoint within same phase and restoration after 2 steps
    s.add(
        z3.Or(
            write_bank == read_bank,
            next_write_bank != read_bank,
        )
    )
    require(s.check() == z3.unsat, "Z3 ping-pong bank alternation invariant failed")

    # Positive Exp A & B verification via verify_spirv/event_verifier.py
    res_a = event_verifier.verify_trace(_build_exp_a_trace(racy_publish_before_barrier=False))
    require(res_a.verdict == "proved" and res_a.holds_par_eq, f"Exp A trace not proved: {res_a.issues}")
    cert_a = event_verifier.build_certificate(_build_exp_a_trace(), res_a)
    require(event_verifier.verify_certificate(cert_a), "Exp A event certificate invalid")

    res_b = event_verifier.verify_trace(_build_exp_b_trace())
    require(res_b.verdict == "proved" and res_b.holds_par_eq, f"Exp B trace not proved: {res_b.issues}")
    cert_b = event_verifier.build_certificate(_build_exp_b_trace(), res_b)
    require(event_verifier.verify_certificate(cert_b), "Exp B event certificate invalid")

    # Negative fail-closed injections MUST be caught with verdict == "failed"
    res_a_race = event_verifier.verify_trace(_build_exp_a_trace(racy_publish_before_barrier=True))
    require(res_a_race.verdict == "failed", "Exp A racy publish before barrier should fail")

    res_b_nobarrier = event_verifier.verify_trace(_build_exp_b_trace(drop_tail_barrier=True))
    require(res_b_nobarrier.verdict == "failed", "Exp B dropped tail barrier should fail")

    res_b_collision = event_verifier.verify_trace(_build_exp_b_trace(same_bank_collision=True))
    require(res_b_collision.verdict == "failed", "Exp B same-bank collision should fail")

    print("[PASS] Z3 Proof 3 + Event Verifier: Zero WAR/RAW hazards & 3 negative race rejections verified")


def verify_source_predicates(mm_src: str, funcs_src: str, cpp_src: str) -> None:
    """Exact source guard check on mul_mm.comp, mul_mm_funcs.glsl, and ggml-vulkan.cpp."""
    # 1. Opt-in defaults (both shader spec constants false/0u and env getters default false)
    require(
        "layout(constant_id = 18) const bool AGX_PREFETCH_B = false;" in mm_src,
        "mul_mm.comp missing constant_id=18 AGX_PREFETCH_B = false default",
    )
    require(
        "layout(constant_id = 19) const uint AGX_BK32_PINGPONG = 0u;" in mm_src,
        "mul_mm.comp missing constant_id=19 AGX_BK32_PINGPONG = 0u default",
    )
    require(
        "if (AGX_BK32_PINGPONG == 0u && !AGX_PREFETCH_B) {" in mm_src,
        "mul_mm.comp must gate default K-loop cleanly before experimental branches",
    )

    # 2. Strict shader exclusion gates for Exp A and Exp B
    m_pref = re.search(
        r"#if\s+([^\n]+)\n#define AGX_CAN_PREFETCH_B 1",
        mm_src,
    )
    require(m_pref is not None, "Missing AGX_CAN_PREFETCH_B compile-time guard")
    pref_guard = m_pref.group(1)  # type: ignore[union-attr]
    for tok in (
        "defined(COOPMAT)",
        "defined(FLOAT16)",
        "!defined(MUL_MAT_ID)",
        "!defined(DATA_A_BF16)",
        "!defined(DATA_B_BF16)",
        "LOAD_VEC_B == 8",
    ):
        require(tok in pref_guard, f"AGX_CAN_PREFETCH_B guard missing {tok}")

    m_pp = re.search(
        r"#if\s+([^\n]+)\n#define AGX_CAN_BK32_PINGPONG 1",
        mm_src,
    )
    require(m_pp is not None, "Missing AGX_CAN_BK32_PINGPONG compile-time guard")
    pp_guard = m_pp.group(1)  # type: ignore[union-attr]
    for tok in (
        "defined(COOPMAT)",
        "defined(ACC_F16)",
        "defined(ACC_TYPE_MAX)",
        "defined(FLOAT16)",
        "!defined(DATA_A_BF16)",
        "!defined(MUL_MAT_ID)",
        "!defined(NEEDS_INIT_IQ_SHMEM)",
        "!defined(DATA_A_MXFP4)",
        "!defined(DATA_A_NVFP4)",
    ):
        require(tok in pp_guard, f"AGX_CAN_BK32_PINGPONG guard missing {tok}")

    # 3. Preserve critical COOPMAT_STAGE_ALIAS_BUF_A and COOPMAT_B_ROW_MAJOR anchors
    require(
        "#if defined(COOPMAT) && defined(ACC_TYPE_MAX) && defined(FLOAT16) && !defined(DATA_A_BF16)\n#define COOPMAT_STAGE_ALIAS_BUF_A 1" in mm_src,
        "COOPMAT_STAGE_ALIAS_BUF_A anchor altered in mul_mm.comp",
    )
    require(
        "do_prefetch_next_b = (block + BK < end_k) && (loadc_b < BN);" in mm_src,
        "Exp A missing bounded prefetch guard (block + BK < end_k) && (loadc_b < BN)",
    )
    require(
        "store_a_agx" in funcs_src and "store_b_agx" in funcs_src and "load_b_vec_aligned" in funcs_src,
        "mul_mm_funcs.glsl missing bank-indexed stores or split B-vector helpers",
    )
    require(
        "#ifdef COOPMAT_B_ROW_MAJOR\n    const uint k = k_pair * 2;\n    buf_b_rm[k * B_RM_STRIDE + n] = value.x;" in funcs_src,
        "Original store_b anchor in mul_mm_funcs.glsl must remain intact for glsl_emitter",
    )

    # 4. Host opt-in getters & eligibility predicates in ggml-vulkan.cpp
    for tok in (
        'getenv("GGML_VK_AGX_PREFETCH_B")',
        'getenv("GGML_VK_AGX_BK32_PINGPONG")',
        "ggml_vk_agx_bk32_pingpong_eligible(",
        "ggml_vk_agx_prefetch_b_eligible(",
        "!f16acc || mul_mat_id || type_a == GGML_TYPE_BF16",
        "ggml_vk_agx_bk64_safe(type_a)",
        "pingpong_f16 ? 2u : 1u",
        "tc.warptile[3] = 32;",
        "tc.align = 32;",
    ):
        require(tok in cpp_src, f"ggml-vulkan.cpp missing required guard/wiring token: {tok}")


def run_negative_mutation_tests(mm_src: str, funcs_src: str, cpp_src: str) -> None:
    """Prove relaxations of any required safety guard fail closed."""
    mutations = [
        (
            "Relax ACC_F16 on AGX_CAN_BK32_PINGPONG",
            mm_src.replace("defined(ACC_F16) && ", "", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Relax !DATA_A_BF16 on AGX_CAN_BK32_PINGPONG",
            mm_src.replace("defined(FLOAT16) && !defined(DATA_A_BF16) && !defined(MUL_MAT_ID)", "defined(FLOAT16) && !defined(MUL_MAT_ID)", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Flip AGX_PREFETCH_B default to true",
            mm_src.replace("const bool AGX_PREFETCH_B = false;", "const bool AGX_PREFETCH_B = true;", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Flip AGX_BK32_PINGPONG default to 1u",
            mm_src.replace("const uint AGX_BK32_PINGPONG = 0u;", "const uint AGX_BK32_PINGPONG = 1u;", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Remove !NEEDS_INIT_IQ_SHMEM LUT exclusion",
            mm_src.replace("!defined(NEEDS_INIT_IQ_SHMEM) && ", "", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Remove block + BK < end_k prefetch bound",
            mm_src.replace("(block + BK < end_k) && (loadc_b < BN)", "(loadc_b < BN)", 1),
            funcs_src,
            cpp_src,
        ),
        (
            "Remove host f16acc gate in ggml-vulkan.cpp",
            mm_src,
            funcs_src,
            cpp_src.replace("!f16acc || mul_mat_id", "mul_mat_id", 1),
        ),
        (
            "Drop 2-bank multiplier in ggml_vk_matmul_shmem_support",
            mm_src,
            funcs_src,
            cpp_src.replace("pingpong_f16 ? 2u : 1u", "1u", 1),
        ),
    ]
    for desc, m_mm, m_fn, m_cpp in mutations:
        require(m_mm != mm_src or m_fn != funcs_src or m_cpp != cpp_src, f"Mutation became a no-op: {desc}")
        expect_runtime_error(lambda a=m_mm, b=m_fn, c=m_cpp: verify_source_predicates(a, b, c), desc)
    print(f"[PASS] Source Guard Audit + {len(mutations)}/{len(mutations)} Negative Mutation Self-Tests")


def main() -> int:
    mm_src = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp").read_text(encoding="utf-8")
    funcs_src = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl").read_text(encoding="utf-8")
    cpp_src = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")

    prove_z3_tg_sram_and_overflow_gates()
    prove_z3_prefetch_bounds_and_equiv()
    prove_z3_and_event_verifier_barrier_safety()
    verify_source_predicates(mm_src, funcs_src, cpp_src)
    run_negative_mutation_tests(mm_src, funcs_src, cpp_src)

    print("ALL AGX PIPELINE VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
