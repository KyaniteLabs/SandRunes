"""Multi-stage fast static pre-filter (invariants, TG-SRAM, bank conflicts, coalescing, SPIR-V, roofline)."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .device_profiles import DeviceProfile, OccupancyEstimate, compute_occupancy
from .gf2_layout import (
    BankConflictReport,
    CoalescingReport,
    WarpLanePermGF2,
    simulate_coalesced_uvec4,
    simulate_shmem_bank_conflicts,
    verify_layout_bijection_and_bounds,
)
from .glsl_emitter import EmittedShader, emit_and_compile
from .kernel_space import QUANT_SPECS, KernelGenome, is_falsified_on_device


@dataclass(frozen=True)
class PrefilterVerdict:
    passed: bool
    stage_failed: str
    reason: str
    shmem_bytes: int
    est_vgprs: int
    est_spills: int
    occupancy: OccupancyEstimate
    bank_report_a: Optional[BankConflictReport]
    bank_report_b: Optional[BankConflictReport]
    coalesce_report: Optional[CoalescingReport]
    emitted: Optional[EmittedShader]
    static_score: float


def compute_exact_shmem_bytes(genome: KernelGenome, profile: DeviceProfile) -> int:
    """
    Mirror ggml_vk_matmul_shmem_support (ggml-vulkan.cpp:1915-1990) & verify_formal.py
    Models 1.7/1.8 to the exact byte, plus mul_mat_vecq tmpsh overhead.
    """
    if genome.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
        if genome.reduction == "subgroup_no_shmem":
            return 0
        # tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE] of float (4 B)
        return genome.num_cols * genome.num_rows * genome.block_size * 4

    if genome.op == "mul_mmq":
        # Approximate exact mul_mmq.comp shmem (buf_a + buf_b + optional b_qsum)
        block_a_map = {
            "q4_0": 20, "q4_1": 20, "q5_0": 24, "q5_1": 24, "q8_0": 36,
            "q2_K": 16, "q3_K": 24, "q4_K": 24, "q5_K": 40, "q6_K": 40, "iq4_xs": 36, "mxfp4": 36,
        }
        ba_sz = block_a_map.get(genome.quant_type, 36)
        bb_sz = 40  # block_b_cache with fp16vec2 ds
        buf_a = genome.bm * genome.bk_step * ba_sz
        buf_b = genome.bn * genome.bk_step * bb_sz
        return buf_a + buf_b

    # mul_mm_cm1 / mul_mm_scalar
    type_size = 2 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
    warps = max(1, genome.block_size // max(1, genome.warp_size))
    pad = genome.shmem_pad
    acc_bytes = 2 if genome.f16acc == 1 else 4
    stage_f16 = genome.tm * genome.tn * warps * 2
    stage_acc = (genome.tm * genome.tn * warps * acc_bytes) if genome.op == "mul_mm_cm1" else 0
    use_alias = (
        genome.op == "mul_mm_cm1"
        and genome.stage_alias_buf_a == 1
        and genome.f16acc == 1
        and genome.quant_type != "bf16"
    )
    ba_base = genome.bm * (genome.bk + 2 * pad) * type_size if type_size == 2 else genome.bm * (genome.bk // 2 + pad) * 8
    ba_sz = max(ba_base, stage_f16) if use_alias else ba_base
    if genome.op == "mul_mm_cm1" and genome.b_row_major == 1:
        bb_sz = genome.bk * (genome.bn + 2 * pad) * type_size
    else:
        bb_sz = genome.bn * (genome.bk + 2 * pad) * type_size
    # Output alignment and tail bounds are runtime push-constant checks, so non-aliased staging remains declared.
    stage_sz = 0 if use_alias else stage_acc

    lut_map = {"iq4_nl": 64, "iq4_xs": 64, "mxfp4": 64}
    lut_sz = lut_map.get(genome.quant_type, 0)
    return ba_sz + bb_sz + stage_sz + lut_sz


def _estimate_kernel_vgprs(genome: KernelGenome, profile: DeviceProfile, em: Optional[EmittedShader]) -> int:
    """Calibrated register-per-thread estimator (validated against Turing/AGX hardware stats)."""
    if genome.op == "mul_mm_cm1":
        warps = max(1, genome.block_size // max(1, genome.warp_size))
        wm, wn = genome.wm, genome.wn
        tm, tn = max(1, genome.tm), max(1, genome.tn)
        cm_r = wm // tm
        cm_c = wn // tn
        # Per-fragment register footprint: AGX 8x8 f16 uses ~2 GPR/frag; Turing 16x16 f16 uses ~4 GPR/frag.
        regs_per_acc = 2 if (profile.is_agx and tm == 8 and tn == 8) else (4 if genome.f16acc else 8)
        frag_regs = (cm_r * cm_c) * regs_per_acc + cm_c * regs_per_acc + regs_per_acc
        dequant_overhead = 22 if genome.quant_type in ("q4_K", "q5_K", "q6_K") else 10
        load_iters_a = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        load_iters_b = max(1, (genome.bn * genome.bk) // max(1, genome.block_size * 8))
        unroll_regs = (
            (genome.bk // max(8, genome.tk)) * (4 if genome.k_loop_unroll else 1)
            + (load_iters_a + load_iters_b) * (2 if genome.load_unroll else 1)
        )
        base = 22 + frag_regs + dequant_overhead + unroll_regs
        if profile.is_agx:
            base = int(base * 0.85)
        elif warps >= 8 and cm_r * cm_c <= 8:
            base = int(base * 0.90)
        return max(32, base)

    if genome.op == "mul_mat_vecq":
        per_row = 7 if genome.use_hoist else 4
        if genome.quant_type in ("q4_K", "q5_K"):
            per_row = 9 if genome.use_hoist else 6
        unroll_extra = {1: 0, 2: 3, 4: 8}[max(1, min(4, genome.k_unroll))]
        shmem_extra = 0 if genome.reduction == "subgroup_no_shmem" else 4
        cols_extra = max(0, genome.num_cols - 1) * 3
        return max(26, min(160, 20 + genome.num_rows * per_row + unroll_extra + shmem_extra + cols_extra))

    if genome.op == "mul_mm_scalar":
        if profile.is_cpu:
            return max(8, min(profile.max_regs_per_thread, 8 + genome.wmiter * 4 + 4))
        outputs_per_thread = (genome.wm * genome.wn) // max(1, genome.warp_size)
        cache_a_elems = genome.wmiter * genome.tm
        load_iters_a = max(1, (genome.bm * genome.bk) // max(1, genome.block_size * 4))
        unroll_pen = 46 if (genome.k_loop_unroll == 1 and genome.bk >= 32) else 8
        load_pen = load_iters_a * (2 if genome.load_unroll else 1)
        deq_pen = 16 if genome.quant_type.endswith("_K") else (10 if genome.quant_type in ("q4_0", "q8_0") else 8)
        est = 16 + int(outputs_per_thread * 1.75) + cache_a_elems * 3 + load_pen + unroll_pen + deq_pen
        if genome.swizzle_a is not None or genome.swizzle_b is not None:
            est += 2
        return max(32, min(255, est))

    return 44


def _stage1_algebraic_invariants(genome: KernelGenome, profile: DeviceProfile) -> Optional[str]:
    fals = is_falsified_on_device(genome, profile)
    if fals:
        return fals

    if genome.block_size <= 0 or genome.block_size > profile.max_workgroup_size:
        return f"block_size {genome.block_size} outside 1..{profile.max_workgroup_size}"

    ws = genome.warp_size
    if ws < profile.min_subgroup_size or ws > profile.max_subgroup_size:
        return f"warp_size {ws} not supported on {profile.name}"

    if genome.block_size % ws != 0:
        return f"block_size {genome.block_size} not divisible by warp_size {ws}"

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        num_warps = genome.block_size // ws
        if genome.wm <= 0 or genome.wn <= 0 or genome.bm % genome.wm != 0 or genome.bn % genome.wn != 0:
            return "BM/BN not divisible by WM/WN"
        if (genome.bm // genome.wm) * (genome.bn // genome.wn) != num_warps:
            return "Warp grid (BM/WM)*(BN/WN) != NUM_WARPS"
        if genome.op == "mul_mm_scalar":
            if genome.tm < 2 or (genome.tm % 2) != 0 or genome.tn <= 0 or genome.wmiter <= 0:
                return "Invalid scalar TM/TN/WMITER (TM must be even >= 2)"
            if genome.wm % genome.wmiter != 0 or (genome.wm // genome.wmiter) % genome.tm != 0:
                return "WM not divisible by WMITER * TM"
            prod = ws * genome.tm * genome.tn * genome.wmiter
            if (genome.wm * genome.wn) < prod or (genome.wm * genome.wn) % prod != 0:
                return "WNITER = (WM * WN) / (WARP * TM * TN * WMITER) not positive integer"
            wniter = (genome.wm * genome.wn) // prod
            if genome.wn % wniter != 0 or (genome.wn // wniter) % genome.tn != 0:
                return "WN not divisible by WNITER * TN"
            if genome.quant_type in ("f16", "f32") and genome.bk != 32:
                return f"Scalar {genome.quant_type} mul_mm.comp hardcodes BK=32, got BK={genome.bk}"
            if not profile.is_cpu and genome.block_size < (genome.bk // 2):
                return f"Scalar block_size {genome.block_size} < BK/2 ({genome.bk // 2}) for unaligned B loads"
        if genome.op == "mul_mm_cm1":
            if not profile.coopmat_support:
                return "Device has no coopmat support"
            if genome.wm % genome.tm != 0 or genome.wn % genome.tn != 0 or genome.bk % genome.tk != 0:
                return "WM/WN/BK not divisible by TM/TN/TK"
            if ws % genome.tm != 0 or ws > genome.tm * genome.tn:
                return "Tail store stride invariant failed (ws % TM != 0 or ws > TM*TN)"
            # Verify coopMatLoad fragment contiguity for GF(2) swizzles
            if genome.swizzle_a and genome.swizzle_a.b_bits > 0:
                if (1 << genome.swizzle_a.m_base) < (genome.tk // 2):
                    return "swizzle_a breaks TK/2 f16vec2 fragment contiguity for coopMatLoad"
                if genome.swizzle_a.s_shift < int(math.log2(genome.tm)):
                    return "swizzle_a varies inside a single TM rows fragment for coopMatLoad"
            if genome.swizzle_b and genome.swizzle_b.b_bits > 0 and genome.b_row_major:
                if (1 << genome.swizzle_b.m_base) < genome.tn:
                    return "swizzle_b breaks TN row-major fragment contiguity for coopMatLoad"
                if genome.swizzle_b.s_shift < int(math.log2(genome.tk)):
                    return "swizzle_b varies inside a single TK cols fragment for coopMatLoad"
        if genome.quant_type in ("f16", "f32"):
            load_vec_a = 8 if (genome.quant_type == "f16" and (genome.op == "mul_mm_cm1" or profile.fp16_support)) else 4
        elif genome.quant_type in ("q4_K", "q5_K", "q4_0", "q4_1", "q5_1"):
            load_vec_a = 8
        elif genome.quant_type in ("q3_K", "q6_K", "tq2_0"):
            load_vec_a = 2 if profile.is_nvidia else 8
        elif genome.quant_type in ("q2_0", "q5_0", "q8_0", "q2_K"):
            load_vec_a = 4 if profile.is_nvidia else 8
        elif genome.quant_type == "q1_0":
            load_vec_a = 16
        else:
            load_vec_a = 8
        if genome.use_uvec4_q4k_a != 0:
            return "use_uvec4_q4k_a is retired (mainline already uses 8-weight uvec4 Q4_K loading)"
        if genome.bk < load_vec_a or (genome.bk % load_vec_a) != 0 or (genome.block_size * load_vec_a) < genome.bk or ((genome.block_size * load_vec_a) % genome.bk) != 0:
            return "loadstride_a invalid"
        load_vec_b = 8 if (genome.op == "mul_mm_cm1" or profile.fp16_support) else 4
        if (genome.bk % load_vec_b) != 0 or (genome.block_size * load_vec_b) < genome.bk or ((genome.block_size * load_vec_b) % genome.bk) != 0:
            return "loadstride_b invalid"

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        if genome.swizzle_a is not None:
            col_cap_a = genome.bk // 2
            if genome.swizzle_a.row_bits <= 0 or (1 << genome.swizzle_a.row_bits) > genome.bm:
                return f"swizzle_a row_bits ({genome.swizzle_a.row_bits}) exceeds BM ({genome.bm})"
            if genome.swizzle_a.col_bits <= 0 or (1 << genome.swizzle_a.col_bits) > col_cap_a:
                return f"swizzle_a col_bits ({genome.swizzle_a.col_bits}) exceeds BK/2 ({col_cap_a})"
            if hasattr(genome.swizzle_a, "b_bits") and genome.swizzle_a.b_bits > 0:
                if (1 << (genome.swizzle_a.m_base + genome.swizzle_a.b_bits)) > col_cap_a:
                    return f"swizzle_a col mask exceeds physical buf_a stride BK/2={col_cap_a}"
        if genome.swizzle_b is not None:
            is_rm = (genome.op == "mul_mm_cm1" and genome.b_row_major == 1)
            row_cap_b = genome.bk if is_rm else genome.bn
            col_cap_b = genome.bn if is_rm else (genome.bk // 2)
            if genome.swizzle_b.row_bits <= 0 or (1 << genome.swizzle_b.row_bits) > row_cap_b:
                return f"swizzle_b row_bits ({genome.swizzle_b.row_bits}) exceeds physical rows ({row_cap_b})"
            if genome.swizzle_b.col_bits <= 0 or (1 << genome.swizzle_b.col_bits) > col_cap_b:
                return f"swizzle_b col_bits ({genome.swizzle_b.col_bits}) exceeds physical cols ({col_cap_b})"
            if hasattr(genome.swizzle_b, "b_bits") and genome.swizzle_b.b_bits > 0:
                if (1 << (genome.swizzle_b.m_base + genome.swizzle_b.b_bits)) > col_cap_b:
                    return f"swizzle_b col mask exceeds physical B stride={col_cap_b}"

    if genome.swizzle_a is not None:
        chk_a = verify_layout_bijection_and_bounds(genome.swizzle_a, use_z3=False)
        if not chk_a.passed:
            return f"swizzle_a invalid: {chk_a.message}"
    if genome.swizzle_b is not None:
        chk_b = verify_layout_bijection_and_bounds(genome.swizzle_b, use_z3=False)
        if not chk_b.passed:
            return f"swizzle_b invalid: {chk_b.message}"
    if genome.lane_perm is not None:
        chk_p = verify_layout_bijection_and_bounds(genome.lane_perm, use_z3=False)
        if not chk_p.passed:
            return f"lane_perm invalid: {chk_p.message}"

    return None


def static_prefilter(
    genome: KernelGenome,
    profile: DeviceProfile,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = True,
    require_zero_spills: bool = True,
    use_glslc_opt: Optional[bool] = None,
    out_dir: Optional[Path] = None,
) -> PrefilterVerdict:
    """
    Run the 4-stage static pre-filter on a candidate KernelGenome.
    Rejects algebraic/invariant bugs, TG-SRAM overflows, misaligned loads,
    severe bank conflicts, and SPIR-V validation failures before any GPU run.
    """
    zero_occ = OccupancyEstimate(0, profile.max_warps_per_sm, 0.0, "infeasible", 0, 0, 0, 0)

    # Stage 1: Algebraic & hardware invariants
    err1 = _stage1_algebraic_invariants(genome, profile)
    if err1 is not None:
        return PrefilterVerdict(
            passed=False, stage_failed="stage1_invariants", reason=err1,
            shmem_bytes=0, est_vgprs=0, est_spills=0, occupancy=zero_occ,
            bank_report_a=None, bank_report_b=None, coalesce_report=None,
            emitted=None, static_score=-1e9,
        )

    # Stage 2: Exact TG-SRAM / Shared-Memory budget
    shmem_bytes = compute_exact_shmem_bytes(genome, profile)
    if shmem_bytes > profile.max_shmem_bytes:
        return PrefilterVerdict(
            passed=False, stage_failed="stage2_shmem",
            reason=f"shmem {shmem_bytes} B > limit {profile.max_shmem_bytes} B",
            shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
            bank_report_a=None, bank_report_b=None, coalesce_report=None,
            emitted=None, static_score=-1e9,
        )

    # Stage 3: Bank conflicts & uvec4 coalescing
    bank_a: Optional[BankConflictReport] = None
    bank_b: Optional[BankConflictReport] = None
    coal: Optional[CoalescingReport] = None

    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        stride_a_elems = genome.bk // 2 + genome.shmem_pad
        bank_a = simulate_shmem_bank_conflicts(
            genome.swizzle_a, profile,
            num_rows=genome.bm, row_cols=genome.bk // 2,
            row_stride_elems=stride_a_elems, elem_bytes=4, vec_elems=1, read_col_step=1,
        )
        if genome.op == "mul_mm_cm1" and genome.b_row_major:
            stride_b_elems = genome.bn + 2 * genome.shmem_pad
            bank_b = simulate_shmem_bank_conflicts(
                genome.swizzle_b, profile,
                num_rows=genome.bk, row_cols=genome.bn,
                row_stride_elems=stride_b_elems, elem_bytes=2, vec_elems=2, read_col_step=2,
            )
        else:
            stride_b_elems = genome.bk // 2 + genome.shmem_pad
            bank_b = simulate_shmem_bank_conflicts(
                genome.swizzle_b, profile,
                num_rows=genome.bn, row_cols=genome.bk // 2,
                row_stride_elems=stride_b_elems, elem_bytes=4, vec_elems=1, read_col_step=1,
            )
    else:
        qspec = QUANT_SPECS[genome.quant_type]
        lp = genome.lane_perm or WarpLanePermGF2.identity(int(math.log2(max(2, genome.warp_size))))
        coal = simulate_coalesced_uvec4(
            lp,
            lanes_per_block=genome.lanes_per_block,
            block_bytes=qspec["block_bytes"],
            access_bytes=16 if genome.quant_type in ("q4_K", "q5_K") else 8,
            cache_line_bytes=profile.cache_line_bytes,
            warp_size=genome.warp_size,
        )
        if genome.quant_type in ("q4_K", "q5_K") and not coal.uvec4_aligned:
            return PrefilterVerdict(
                passed=False, stage_failed="stage3_coalescing",
                reason="uvec4 access alignment violated",
                shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
                bank_report_a=None, bank_report_b=None, coalesce_report=coal,
                emitted=None, static_score=-1e9,
            )

    # Stage 4: Compile GLSL -> SPIR-V, spirv-val, static IR + VGPR/occupancy roofline
    emitted: Optional[EmittedShader] = None
    if compile_spirv and not profile.is_cpu:
        emitted = emit_and_compile(genome, profile=profile, use_glslc_opt=use_glslc_opt, out_dir=out_dir)
        if not emitted.spirv_valid:
            return PrefilterVerdict(
                passed=False, stage_failed="stage4_spirv",
                reason=emitted.validation_msg,
                shmem_bytes=shmem_bytes, est_vgprs=0, est_spills=0, occupancy=zero_occ,
                bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
                emitted=emitted, static_score=-1e9,
            )

    est_vgprs = _estimate_kernel_vgprs(genome, profile, emitted)
    est_spills = max(0, est_vgprs - profile.max_regs_per_thread)
    if require_zero_spills and est_spills > 0:
        return PrefilterVerdict(
            passed=False, stage_failed="stage4_spills",
            reason=f"Estimated {est_vgprs} VGPRs > max {profile.max_regs_per_thread} ({est_spills} spills)",
            shmem_bytes=shmem_bytes, est_vgprs=est_vgprs, est_spills=est_spills, occupancy=zero_occ,
            bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
            emitted=emitted, static_score=-1e9,
        )

    occ = compute_occupancy(profile, genome.block_size, est_vgprs, shmem_bytes, genome.warp_size)
    if occ.occupancy <= 0.0:
        return PrefilterVerdict(
            passed=False, stage_failed="stage4_occupancy",
            reason="Zero active warps on SM/CU",
            shmem_bytes=shmem_bytes, est_vgprs=est_vgprs, est_spills=est_spills, occupancy=occ,
            bank_report_a=bank_a, bank_report_b=bank_b, coalesce_report=coal,
            emitted=emitted, static_score=-1e9,
        )

    # Analytical roofline score (higher is better)
    if genome.op in ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq"):
        # Arithmetic intensity ~ (2*BM*BN) / (BM*bytes_A + BN*bytes_B)
        ai = (2.0 * genome.bm * genome.bn) / max(1.0, genome.bm * 0.6 + genome.bn * 2.0)
        tile_count = math.ceil(m / genome.bm) * math.ceil(n / genome.bn)
        sm_waves = math.ceil(tile_count / max(1, profile.sm_count * max(1, occ.active_warps_per_sm // max(1, genome.block_size // genome.warp_size))))
        tail_eff = (m * n) / max(1.0, math.ceil(m / genome.bm) * genome.bm * math.ceil(n / genome.bn) * genome.bn)
        bank_eff = 1.0
        bank_conflict_pen = 0.0
        if bank_a and bank_b:
            bank_eff = 0.5 * (bank_a.avg_bank_efficiency + bank_b.avg_bank_efficiency)
            if not profile.broadcast_tg_sram and max(bank_a.max_way_conflict, bank_b.max_way_conflict) >= 4:
                bank_conflict_pen = 35.0
        swz_cost = (bank_a.alu_xor_cost if bank_a else 0) + (bank_b.alu_xor_cost if bank_b else 0)
        if genome.op == "mul_mm_scalar" and not profile.is_cpu:
            reg_ai = (2.0 * genome.tm * genome.tn) / max(1.0, float(genome.tm + genome.tn))
            hw_simd = 16 if (profile.is_intel and not profile.coopmat_support) else profile.warp_size
            wniter = max(1, (genome.wm * genome.wn) // max(1, genome.warp_size * genome.tm * genome.tn * genome.wmiter))
            m_lanes = max(1, min(hw_simd, (genome.wm // max(1, genome.wmiter)) // max(1, genome.tm)))
            n_lanes = max(1, hw_simd // m_lanes)
            m_sg = float(m_lanes * genome.wmiter * genome.tm)
            n_sg = float(n_lanes * wniter * genome.tn)
            sg_slm_ai = (2.0 * m_sg * n_sg) / max(1.0, m_sg + n_sg)
            store_coal = min(4.0, float(m_lanes)) / 4.0
            occ_w = 65.0 * occ.occupancy
            reg_reuse_w = (
                26.0 * math.log2(max(1.0, reg_ai))
                + 18.0 * math.log2(max(1.0, sg_slm_ai))
                + 8.0 * store_coal
            )
        else:
            occ_w = 100.0 * occ.occupancy
            reg_reuse_w = 0.0
        score = (
            occ_w
            + reg_reuse_w
            + 18.0 * math.log2(max(1.0, ai))
            + 20.0 * tail_eff
            + 15.0 * bank_eff
            + (6.0 if genome.bk == 64 else 0.0)
            + (4.0 if (profile.is_agx and genome.bk == 64) else 0.0)
            - 0.08 * sm_waves
            - bank_conflict_pen
            - 0.25 * swz_cost
        )
    else:
        # Bandwidth-bound GEMV / MMVQ roofline
        sg_per_wg = (genome.block_size // max(1, genome.warp_size)) if genome.reduction == "subgroup_no_shmem" else 1
        row_groups = math.ceil(m / max(1, genome.num_rows * sg_per_wg))
        # B reuse factor across num_rows; penalty for reg pressure and barriers
        b_reuse = min(6.0, float(genome.num_rows))
        barrier_pen = 0.0 if genome.reduction == "subgroup_no_shmem" else 8.0
        coal_eff = coal.coalescing_efficiency if coal else 1.0
        par_fit = min(1.0, float(row_groups) / max(1.0, profile.sm_count * 2.0))
        reg_pen = max(0, est_vgprs - 64) * 1.2
        score = (
            80.0 * occ.occupancy
            + 14.0 * math.log2(1.0 + b_reuse)
            + 20.0 * coal_eff
            + 15.0 * par_fit
            - barrier_pen
            - reg_pen
        )

    return PrefilterVerdict(
        passed=True,
        stage_failed="none",
        reason="ok",
        shmem_bytes=shmem_bytes,
        est_vgprs=est_vgprs,
        est_spills=est_spills,
        occupancy=occ,
        bank_report_a=bank_a,
        bank_report_b=bank_b,
        coalesce_report=coal,
        emitted=emitted,
        static_score=score,
    )


def batch_prefilter(
    genomes: Sequence[KernelGenome],
    profile: DeviceProfile,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = True,
    max_workers: int = 4,
) -> List[PrefilterVerdict]:
    """Run static_prefilter across candidates capped at <= 4 workers."""
    workers = max(1, min(4, max_workers))
    if workers == 1 or len(genomes) <= 1:
        return [static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv) for g in genomes]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda g: static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv), genomes))
