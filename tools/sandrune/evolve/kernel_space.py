"""Kernel genome representation, Sandrune baselines, device-scoped falsifications, and mutation/crossover."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .device_profiles import DeviceProfile
from .gf2_layout import CuTeSwizzle, WarpLanePermGF2

VALID_OPS = (
    "mul_mm_cm1",
    "mul_mm_scalar",
    "mul_mmq",
    "mul_mat_vecq",
    "mul_mat_vec_fp",
)

QUANT_SPECS: Dict[str, Dict[str, int]] = {
    "f32": {"block_k": 1, "block_bytes": 4},
    "f16": {"block_k": 1, "block_bytes": 2},
    "bf16": {"block_k": 1, "block_bytes": 2},
    "q4_0": {"block_k": 32, "block_bytes": 18},
    "q4_1": {"block_k": 32, "block_bytes": 20},
    "q5_0": {"block_k": 32, "block_bytes": 22},
    "q5_1": {"block_k": 32, "block_bytes": 24},
    "q8_0": {"block_k": 32, "block_bytes": 34},
    "q2_K": {"block_k": 256, "block_bytes": 84},
    "q3_K": {"block_k": 256, "block_bytes": 110},
    "q4_K": {"block_k": 256, "block_bytes": 144},
    "q5_K": {"block_k": 256, "block_bytes": 176},
    "q6_K": {"block_k": 256, "block_bytes": 210},
    "iq4_xs": {"block_k": 256, "block_bytes": 136},
    "iq4_nl": {"block_k": 32, "block_bytes": 18},
    "mxfp4": {"block_k": 32, "block_bytes": 17},
    "q1_0": {"block_k": 128, "block_bytes": 18},
}


@dataclass(frozen=True)
class KernelGenome:
    """Unified parameterization for evolved Sandrune Vulkan compute kernels."""

    op: str
    quant_type: str
    device_profile: str
    # Common workgroup / subgroup parameters
    block_size: int = 128
    warp_size: int = 32
    # GEMM / MMQ parameters (mul_mm_cm1, mul_mm_scalar, mul_mmq)
    bm: int = 128
    bn: int = 128
    bk: int = 32
    wm: int = 64
    wn: int = 64
    wmiter: int = 2
    tm: int = 16
    tn: int = 16
    tk: int = 16
    bk_step: int = 4  # mul_mmq
    shmem_pad: int = 4
    b_row_major: int = 1
    stage_alias_buf_a: int = 0
    f16acc: int = 1
    aligned: int = 1
    split_k: int = 1
    k_loop_unroll: int = 1
    load_unroll: int = 1
    use_uvec4_q4k_a: int = 0
    swizzle_a: Optional[CuTeSwizzle] = None
    swizzle_b: Optional[CuTeSwizzle] = None
    # GEMV / MMVQ parameters (mul_mat_vecq, mul_mat_vec_fp)
    num_rows: int = 4
    num_cols: int = 1
    reduction: str = "hybrid"  # "subgroup_no_shmem" | "hybrid" | "shmem"
    k_unroll: int = 4
    use_hoist: int = 1
    q8_0_load_u32: int = 0
    lanes_per_block: int = 8
    row_interleave_stride: int = 1
    lane_perm: Optional[WarpLanePermGF2] = None
    # Metadata
    origin: str = "evolved"
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.op not in VALID_OPS:
            raise ValueError(f"Unsupported op {self.op!r}")
        if self.quant_type not in QUANT_SPECS:
            raise ValueError(f"Unsupported quant_type {self.quant_type!r}")
        if self.reduction not in ("subgroup_no_shmem", "hybrid", "shmem"):
            raise ValueError(f"Invalid reduction {self.reduction!r}")
        if type(self.row_interleave_stride) is not int or self.row_interleave_stride not in (1, 2, 4):
            raise ValueError(
                f"Invalid row_interleave_stride {self.row_interleave_stride!r}; must be 1, 2, or 4"
            )

    def canonical_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("origin", None)
        d.pop("extra", None)
        if d.get("row_interleave_stride", 1) == 1:
            d.pop("row_interleave_stride", None)
        return d

    def genome_id(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def layout_class_bin(self) -> int:
        if self.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
            if self.reduction == "subgroup_no_shmem":
                return 3 if (self.lane_perm and not self.lane_perm.matrix.is_identity()) else 2
            if self.lane_perm and not self.lane_perm.matrix.is_identity():
                return 2
            return 0 if self.use_hoist == 0 else 1
        has_swz = (self.swizzle_a and self.swizzle_a.b_bits > 0) or (
            self.swizzle_b and self.swizzle_b.b_bits > 0
        )
        if self.stage_alias_buf_a:
            return 3
        if has_swz:
            return 2
        return 0 if self.shmem_pad == 0 else 1

    def warptile_vec(self) -> List[int]:
        return [
            self.block_size,
            self.bm,
            self.bn,
            self.bk,
            self.wm,
            self.wn,
            self.wmiter,
            self.tm,
            self.tn,
            self.tk,
            self.warp_size,
        ]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.swizzle_a is not None:
            d["swizzle_a"] = self.swizzle_a.to_dict()
        if self.swizzle_b is not None:
            d["swizzle_b"] = self.swizzle_b.to_dict()
        if self.lane_perm is not None:
            d["lane_perm"] = self.lane_perm.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KernelGenome":
        from .gf2_layout import GeneralShearGF2

        d = dict(d)
        for fld in ("swizzle_a", "swizzle_b"):
            val = d.get(fld)
            if isinstance(val, dict):
                if val.get("kind") == "general_shear" or "col_shear_masks" in val:
                    d[fld] = GeneralShearGF2.from_dict(val)
                else:
                    d[fld] = CuTeSwizzle.from_dict(val)
        if isinstance(d.get("lane_perm"), dict):
            d["lane_perm"] = WarpLanePermGF2.from_dict(d["lane_perm"])
        return cls(**d)


def is_falsified_on_device(genome: KernelGenome, profile: DeviceProfile) -> Optional[str]:
    """
    Enforce AGENTS.md SS4 & SS5 known falsifications strictly per device profile.
    Never apply one GPU vendor's falsification to another vendor!
    """
    if profile.is_agx:
        if genome.op == "mul_mm_cm1":
            if genome.quant_type == "bf16" and genome.bm == 128 and genome.bn == 128:
                return "AGX SS4/SS5: BF16 128x128 spills 255 GPRs / 241 spills"
            if genome.bm == 128 and genome.bn == 128 and (genome.block_size // max(1, genome.warp_size)) == 4:
                return "AGX SS5: 4-warp 128x128 spills GPRs (772 GFLOPS vs 2.70 TFLOPS 16-warp)"
            if genome.bm == 128 and genome.bn == 32 and (genome.block_size // max(1, genome.warp_size)) == 4:
                return "AGX SS5: 4-warp 128x32 regressed 55% (use 8-warp WM=16, WN=32)"
            if ((genome.swizzle_a and genome.swizzle_a.b_bits > 0) or
                    (genome.swizzle_b and genome.swizzle_b.b_bits > 0)):
                return "AGX SS5: SLM reshape / index XOR hurt on broadcast TG-SRAM (-0.8%..-1.6%)"
            if genome.tk == 16:
                return "AGX SS5: 16x16x16 coopmat lost to native 8x8x8 0x6f tile"
        if genome.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
            if genome.quant_type == "q6_K" and genome.lanes_per_block == 8:
                return "AGX SS5: 8-lane Q6_K regressed -22.7% (210 B blocks non-16B-aligned)"

    if profile.is_nvidia:
        if genome.op == "mul_mm_cm1" and not profile.coopmat_support:
            return "Device lacks KHR_cooperative_matrix"

    if profile.is_intel and not profile.coopmat_support and genome.op == "mul_mm_cm1":
        return "Intel UHD Gen9 lacks KHR_cooperative_matrix"

    if profile.is_amd and not profile.coopmat_support and genome.op == "mul_mm_cm1":
        return "RDNA2 lacks KHR_cooperative_matrix"

    return None


def _turing_baseline_mm_tile(m: int, n: int) -> Tuple[int, int, int, int, int, int]:
    """Match ggml_vk_load_shaders + add_narrow_n_cm1_tile for NVIDIA Turing."""
    if n <= 16:
        return (64, 32, 16, 16, 16, 2)   # narrow_n16: 2 warps, 49 regs, 4096 B
    if n <= 32:
        return (128, 32, 32, 16, 16, 2)  # narrow_n32: 4 warps, 43 regs, 5120 B
    if m <= 32:
        return (32, 32, 32, 32, 32, 2)   # s_warptile_mmq
    if m <= 64 or n <= 64:
        return (128, 64, 64, 32, 32, 2)  # m_warptile_mmq
    return (128, 128, 128, 64, 64, 2)    # l_warptile_mmq


def baseline_genome(
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
) -> KernelGenome:
    """Return the exact current hand-tuned Sandrune v0.6.0 kernel genome for (device, op, quant, M, N, K)."""
    if op == "mul_mm_cm1":
        if profile.is_agx:
            if m <= 64 or n <= 64:
                return KernelGenome(
                    op=op, quant_type=quant_type, device_profile=profile.name,
                    block_size=128, warp_size=32, bm=64, bn=64, bk=64, wm=32, wn=32,
                    wmiter=2, tm=8, tn=8, tk=8, shmem_pad=0, b_row_major=1,
                    stage_alias_buf_a=1, f16acc=1, origin="baseline_sandrune_v06",
                )
            return KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=512, warp_size=32, bm=128, bn=128, bk=64, wm=32, wn=32,
                wmiter=2, tm=8, tn=8, tk=8, shmem_pad=0, b_row_major=1,
                stage_alias_buf_a=1, f16acc=1, origin="baseline_sandrune_v06",
            )
        if profile.is_intel and profile.coopmat_support:
            return KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=512, warp_size=16, bm=256, bn=128, bk=32, wm=32, wn=32,
                wmiter=2, tm=8, tn=16, tk=16, shmem_pad=4, b_row_major=1,
                stage_alias_buf_a=1 if quant_type != "bf16" else 0,
                f16acc=1, origin="baseline_sandrune_v06",
            )
        bs, bm, bn, wm, wn, wmiter = _turing_baseline_mm_tile(m, n)
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=bs, warp_size=profile.warp_size, bm=bm, bn=bn, bk=32,
            wm=wm, wn=wn, wmiter=wmiter, tm=profile.coopmat_m, tn=profile.coopmat_n,
            tk=profile.coopmat_k, shmem_pad=4, b_row_major=1,
            stage_alias_buf_a=1 if quant_type != "bf16" else 0,
            f16acc=1, origin="baseline_sandrune_v06",
        )

    if op == "mul_mm_scalar":
        if profile.is_cpu:
            return KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=8, warp_size=8, bm=32, bn=16, bk=32, wm=32, wn=16,
                wmiter=1, tm=4, tn=2, tk=1, shmem_pad=0, b_row_major=0,
                stage_alias_buf_a=0, f16acc=0, origin="baseline_sandrune_v06",
            )
        ws = profile.warp_size
        if profile.is_intel and not profile.coopmat_support:
            # Exact ggml-vulkan.cpp:3244-3259 evolved Gen9 baselines on Intel UHD (1ba10d7)
            if m <= 32 or n <= 32:
                return KernelGenome(
                    op=op, quant_type=quant_type, device_profile=profile.name,
                    block_size=128, warp_size=16, bm=128, bn=32, bk=32,
                    wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
                    shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
                    f16acc=1 if profile.fp16_support else 0, aligned=1,
                    k_loop_unroll=0, load_unroll=1,
                    origin="baseline_sandrune_v06",
                )
            return KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=256, warp_size=ws, bm=128, bn=64,
                bk=32 if quant_type in ("f16", "f32") else 64,
                wm=16, wn=64, wmiter=1, tm=4, tn=4, tk=1,
                shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
                f16acc=1 if profile.fp16_support else 0, aligned=1,
                k_loop_unroll=0, load_unroll=1,
                origin="baseline_sandrune_v06",
            )
        bm = 64 if n >= 64 else 32
        bn = 64 if n >= 64 else 32
        bs = 128
        num_warps = max(1, bs // max(1, ws))
        wm = max(8, bm // min(num_warps, max(1, bm // 8)))
        wc = max(1, num_warps // max(1, bm // wm))
        wn = max(8, bn // wc)
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=bs,
            warp_size=ws,
            bm=bm,
            bn=bn,
            bk=32,
            wm=wm,
            wn=wn,
            wmiter=2,
            tm=4,
            tn=2,
            tk=1,
            shmem_pad=1,
            b_row_major=0,
            stage_alias_buf_a=0,
            f16acc=1 if profile.fp16_support else 0,
            origin="baseline_sandrune_v06",
        )

    if op == "mul_mmq":
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=128, warp_size=profile.warp_size,
            bm=128 if n > 64 else 64, bn=128 if n > 64 else 64, bk=32,
            wm=64 if n > 64 else 32, wn=64 if n > 64 else 32,
            wmiter=1 if quant_type.endswith("_K") else 2,
            tm=4 if n > 64 else 2, tn=4 if n > 64 else 2, tk=1, bk_step=4,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0, f16acc=0,
            origin="baseline_sandrune_v06",
        )

    if op == "mul_mat_vecq":
        # Exact ggml-vulkan.cpp:3982-4035 & 7206-7225 tuning
        use_large = (m <= 8192 and k >= 1024) if quant_type != "q6_K" else (m < 4096 and k >= 1024)
        bs = profile.warp_size * (4 if use_large else 1)
        reduc = "hybrid" if use_large else "subgroup_no_shmem"
        rows = 1
        if profile.is_nvidia and quant_type in ("q4_K", "q5_K", "q3_K", "q6_K", "iq4_xs", "mxfp4"):
            rows = 4
        elif profile.is_nvidia and quant_type in ("q5_0", "iq4_nl", "q2_K", "q8_0") and n > 1:
            rows = 4
        elif profile.is_nvidia and quant_type in ("q4_0", "iq4_nl", "q8_0"):
            rows = 2
        elif quant_type in ("q2_0", "q2_K"):
            rows = 2
        hoist = 0 if quant_type in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "mxfp4") else 1
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=bs, warp_size=profile.warp_size,
            num_rows=rows, num_cols=max(1, min(8, n)),
            reduction=reduc, k_unroll=4, use_hoist=hoist, q8_0_load_u32=0,
            lane_perm=WarpLanePermGF2.identity(int(math.log2(max(2, profile.warp_size)))),
            origin="baseline_sandrune_v06",
        )

    # mul_mat_vec_fp
    if profile.is_agx:
        is_kq = quant_type in ("q2_K", "q3_K", "q4_K", "q5_K", "q8_0", "q4_0", "f16", "iq4_nl")
        use_large = (m <= 2048 and k >= 1024 and quant_type != "q6_K")
        sg_mult = 1 if use_large else (2 if is_kq else 4)
        rows = 6 if quant_type == "q3_K" else (4 if quant_type in ("q2_K", "q4_K", "q5_K", "q8_0", "q4_0", "iq4_nl") else 2)
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=32 * sg_mult if not use_large else 128,
            warp_size=32, num_rows=rows if n == 1 else 2, num_cols=max(1, min(8, n)),
            reduction="hybrid" if use_large else "subgroup_no_shmem",
            k_unroll=1, use_hoist=1, lanes_per_block=8 if quant_type in ("q4_K", "q5_K") else 16,
            lane_perm=WarpLanePermGF2.identity(5),
            origin="baseline_sandrune_v06",
        )
    if profile.is_cpu:
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=min(profile.max_workgroup_size, profile.warp_size),
            warp_size=profile.warp_size, num_rows=2,
            num_cols=max(1, min(8, n)), reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1,
            lane_perm=WarpLanePermGF2.identity(int(math.log2(max(2, profile.warp_size)))),
            origin="baseline_sandrune_v06",
        )
    return KernelGenome(
        op=op, quant_type=quant_type, device_profile=profile.name,
        block_size=min(profile.max_workgroup_size, profile.warp_size * (4 if m <= 4096 and k >= 1024 else 1)),
        warp_size=profile.warp_size, num_rows=4 if profile.is_intel else 2,
        num_cols=max(1, min(8, n)), reduction="hybrid", k_unroll=2, use_hoist=1,
        lane_perm=WarpLanePermGF2.identity(int(math.log2(max(2, profile.warp_size)))),
        origin="baseline_sandrune_v06",
    )


def _valid_scalar_warp_tiles(
    bm: int, bn: int, bs: int, ws: int,
) -> List[Tuple[int, int, int, int, int]]:
    """Return all legal (wm, wn, wmiter, tm, tn) decompositions for scalar mul_mm.comp."""
    if bs <= 0 or ws <= 0 or bs % ws != 0:
        return []
    num_warps = bs // ws
    out: List[Tuple[int, int, int, int, int]] = []
    for wm in (8, 16, 32, 64, 128):
        if bm % wm != 0:
            continue
        wr = bm // wm
        if num_warps % wr != 0:
            continue
        wc = num_warps // wr
        if bn % wc != 0:
            continue
        wn = bn // wc
        for wmiter in (1, 2):
            if wm % wmiter != 0:
                continue
            wsubm = wm // wmiter
            for tm in (2, 4):
                if wsubm % tm != 0:
                    continue
                for tn in (1, 2, 4):
                    prod = ws * tm * tn * wmiter
                    if (wm * wn) % prod != 0:
                        continue
                    wniter = (wm * wn) // prod
                    if wniter < 1 or wn % wniter != 0:
                        continue
                    wsubn = wn // wniter
                    if wsubn % tn != 0:
                        continue
                    out.append((wm, wn, wmiter, tm, tn))
    return out


def _valid_cm1_warp_tiles(profile: DeviceProfile, bm: int, bn: int, bs: int) -> List[Tuple[int, int, int]]:
    """Return all legal (wm, wn, wmiter) decompositions for coopmat1 (BM, BN, BLOCK_SIZE)."""
    ws = profile.warp_size
    if bs % ws != 0 or bs == 0:
        return []
    num_warps = bs // ws
    tm, tn = profile.coopmat_m, profile.coopmat_n
    if tm == 0 or tn == 0:
        return []
    out: List[Tuple[int, int, int]] = []
    for wm in (16, 32, 64, 128):
        if bm % wm != 0 or wm % tm != 0:
            continue
        wr = bm // wm
        if num_warps % wr != 0:
            continue
        wc = num_warps // wr
        if bn % wc != 0:
            continue
        wn = bn // wc
        if wn % tn != 0:
            continue
        out.append((wm, wn, 2))
    return out


def _legal_swizzle_for_gemm(rng: random.Random, bm: int, bn: int, bk: int, is_b_rm: bool, min_m: int) -> Tuple[Optional[CuTeSwizzle], Optional[CuTeSwizzle]]:
    row_bits_a = max(1, int(math.log2(bm)))
    col_bits_a = max(1, int(math.log2(bk // 2)))  # FLOAT_TYPEV2 indices
    row_bits_b = max(1, int(math.log2(bk if is_b_rm else bn)))
    col_bits_b = max(1, int(math.log2(bn if is_b_rm else (bk // 2))))

    def pick(rb: int, cb: int, mm: int) -> Optional[CuTeSwizzle]:
        if mm >= cb or rng.random() < 0.35:
            return None
        max_b = min(3, rb, cb - mm)
        if max_b <= 0:
            return None
        b = rng.randint(1, max_b)
        m = rng.randint(mm, cb - b)
        s = rng.randint(0, rb - b)
        return CuTeSwizzle(b, m, s, rb, cb)

    # For coopmat, keep fragment width contiguous in buf_a / buf_b_rm unless scalar
    return pick(row_bits_a, col_bits_a, min_m), pick(row_bits_b, col_bits_b, min_m)


def sample_random_genome(
    rng: random.Random,
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
) -> KernelGenome:
    """Sample a uniformly valid random genome (used for both seeding and equal-budget Random Search)."""
    if op == "mul_mm_cm1":
        bm_choices = [32, 64, 128]
        bn_choices = [16, 32] if n <= 32 else ([32, 64] if n <= 64 else [32, 64, 128])
        bs_choices = [64, 128, 256, 512]
        bk_choices = [32, 64] if profile.is_agx or profile.is_nvidia else [16, 32]
        for _ in range(64):
            bm = rng.choice(bm_choices)
            bn = rng.choice(bn_choices)
            bs = rng.choice(bs_choices)
            bk = rng.choice(bk_choices)
            wts = _valid_cm1_warp_tiles(profile, bm, bn, bs)
            if not wts:
                continue
            wm, wn, wmiter = rng.choice(wts)
            pad = rng.choice([0, 2, 4, 8])
            alias = 1 if (not profile.is_agx or pad == 0) and rng.random() < 0.5 else 0
            b_rm = 1
            # Coopmat loads 16x16 or 8x8 fragments; keep min_m >= log2(tk//2) for A and m_base >= coopmat_n for B
            min_ma = max(1, int(math.log2(max(2, profile.coopmat_k // 2))))
            swz_a, swz_b = _legal_swizzle_for_gemm(rng, bm, bn, bk, True, min(min_ma, 3))
            if swz_b and (1 << swz_b.m_base) < profile.coopmat_n:
                swz_b = None
            g = KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=bs, warp_size=profile.warp_size,
                bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wmiter=wmiter,
                tm=profile.coopmat_m, tn=profile.coopmat_n, tk=profile.coopmat_k,
                shmem_pad=pad, b_row_major=b_rm, stage_alias_buf_a=alias,
                f16acc=1, aligned=1, k_loop_unroll=rng.choice([0, 1]),
                load_unroll=rng.choice([0, 1]),
                use_uvec4_q4k_a=0,
                swizzle_a=swz_a, swizzle_b=swz_b, origin="random",
            )
            if is_falsified_on_device(g, profile) is None:
                return g
        return baseline_genome(profile, op, quant_type, m, n, k)

    if op == "mul_mm_scalar":
        bm_choices = [32, 64, 128]
        bn_choices = [16, 32] if n <= 32 else ([16, 32, 64] if n <= 64 else [32, 64, 128])
        bs_choices = [32, 64, 128, 256, 512] if not profile.is_cpu else [8, 16]
        ws_choices = [16, 32] if (profile.is_intel and not profile.is_cpu) else [profile.warp_size]
        bk_choices = [32] if quant_type in ("f16", "f32") else [32, 64]
        for _ in range(96):
            bm = rng.choice(bm_choices)
            bn = rng.choice(bn_choices)
            bs = rng.choice(bs_choices)
            ws = rng.choice(ws_choices)
            bk = rng.choice(bk_choices)
            if bs > profile.max_workgroup_size or bs < bk // 2:
                continue
            wts = _valid_scalar_warp_tiles(bm, bn, bs, ws)
            if not wts:
                continue
            wm, wn, wmiter, tm, tn = rng.choice(wts)
            pad = rng.choice([0, 1, 2, 4])
            swz_a, swz_b = _legal_swizzle_for_gemm(rng, bm, bn, bk, False, 0)
            return KernelGenome(
                op=op, quant_type=quant_type, device_profile=profile.name,
                block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn,
                wmiter=wmiter, tm=tm, tn=tn, tk=1, shmem_pad=pad,
                b_row_major=0, stage_alias_buf_a=0,
                f16acc=1 if profile.fp16_support else 0, aligned=1,
                k_loop_unroll=rng.choice([0, 1]), load_unroll=rng.choice([0, 1]),
                swizzle_a=swz_a, swizzle_b=swz_b, origin="random",
            )
        return baseline_genome(profile, op, quant_type, m, n, k)

    if op == "mul_mmq":
        bm = rng.choice([64, 128])
        bn = rng.choice([32, 64, 128])
        bs = rng.choice([128, 256])
        return KernelGenome(
            op=op, quant_type=quant_type, device_profile=profile.name,
            block_size=bs, warp_size=profile.warp_size, bm=bm, bn=bn, bk=32,
            wm=64 if bm == 128 else 32, wn=32 if bn >= 64 else bn,
            wmiter=rng.choice([1, 2]), tm=4, tn=2, tk=1,
            bk_step=rng.choice([2, 4]), shmem_pad=0, b_row_major=0,
            stage_alias_buf_a=0, f16acc=0, origin="random",
        )

    # mul_mat_vecq / mul_mat_vec_fp
    ws = profile.warp_size
    lane_bits = int(math.log2(max(2, ws)))
    reduc = rng.choice(["subgroup_no_shmem", "hybrid", "shmem"])
    if reduc == "subgroup_no_shmem":
        sg_mult = rng.choice([1, 2, 4])
        bs = ws * sg_mult
    else:
        bs = rng.choice([ws, ws * 2, ws * 4])
    rows = rng.choice([1, 2, 3, 4, 6, 8]) if n <= 4 else rng.choice([1, 2, 4])
    lp = WarpLanePermGF2.identity(lane_bits)
    if rng.random() < 0.4 and lane_bits >= 4:
        s0, s1 = rng.sample(range(lane_bits), 2)
        lp = WarpLanePermGF2.xor_swap_groups(lane_bits, 1, s0, s1)
    return KernelGenome(
        op=op, quant_type=quant_type, device_profile=profile.name,
        block_size=bs, warp_size=ws, num_rows=rows, num_cols=max(1, min(8, n)),
        reduction=reduc, k_unroll=rng.choice([1, 2, 4]),
        use_hoist=rng.choice([0, 1]), q8_0_load_u32=rng.choice([0, 1]) if quant_type == "q8_0" else 0,
        lanes_per_block=rng.choice([8, 16]), lane_perm=lp, origin="random",
    )


def mutate(genome: KernelGenome, rng: random.Random, profile: DeviceProfile, n_cols: int = 1) -> KernelGenome:
    """Apply 1-2 targeted structural mutations preserving device-scoped invariants."""
    for _ in range(32):
        d = asdict(genome)
        d["origin"] = "mutated"
        if genome.op == "mul_mm_cm1":
            choice = rng.choice(["tile", "bk", "pad_alias", "unroll", "swizzle"])
            if choice == "tile":
                bm = rng.choice([32, 64, 128])
                bn = rng.choice([16, 32] if n_cols <= 32 else ([32, 64] if n_cols <= 64 else [32, 64, 128]))
                bs = rng.choice([128, 256, 512])
                wts = _valid_cm1_warp_tiles(profile, bm, bn, bs)
                if not wts:
                    continue
                wm, wn, wmiter = rng.choice(wts)
                d.update(bm=bm, bn=bn, block_size=bs, wm=wm, wn=wn, wmiter=wmiter)
                d["swizzle_a"] = None
                d["swizzle_b"] = None
            elif choice == "bk":
                d["bk"] = rng.choice([32, 64] if (profile.is_agx or profile.is_nvidia) else [16, 32])
                d["swizzle_a"] = None
                d["swizzle_b"] = None
            elif choice == "pad_alias":
                d["shmem_pad"] = rng.choice([0, 2, 4, 8])
                d["stage_alias_buf_a"] = rng.choice([0, 1])
            elif choice == "unroll":
                d["k_loop_unroll"] = rng.choice([0, 1])
                d["load_unroll"] = rng.choice([0, 1])
            elif choice == "swizzle":
                min_ma = max(1, int(math.log2(max(2, profile.coopmat_k // 2))))
                sa, sb = _legal_swizzle_for_gemm(rng, d["bm"], d["bn"], d["bk"], True, min(min_ma, 3))
                if sb and (1 << sb.m_base) < profile.coopmat_n:
                    sb = None
                d["swizzle_a"] = sa.to_dict() if sa else None
                d["swizzle_b"] = sb.to_dict() if sb else None
        elif genome.op == "mul_mm_scalar":
            choice = rng.choice(["tile", "warptile", "bk", "pad", "unroll", "swizzle"])
            if choice == "tile":
                bm = rng.choice([32, 64, 128])
                bn = rng.choice([16, 32] if n_cols <= 32 else ([16, 32, 64] if n_cols <= 64 else [32, 64, 128]))
                bs = rng.choice([32, 64, 128, 256, 512])
                ws = rng.choice([16, 32]) if (profile.is_intel and not profile.is_cpu) else profile.warp_size
                if bs > profile.max_workgroup_size:
                    continue
                wts = _valid_scalar_warp_tiles(bm, bn, bs, ws)
                if not wts:
                    continue
                wm, wn, wmiter, tm, tn = rng.choice(wts)
                d.update(bm=bm, bn=bn, block_size=bs, warp_size=ws, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn)
                d["swizzle_a"] = None
                d["swizzle_b"] = None
            elif choice == "warptile":
                ws = rng.choice([16, 32]) if (profile.is_intel and not profile.is_cpu) else profile.warp_size
                wts = _valid_scalar_warp_tiles(d["bm"], d["bn"], d["block_size"], ws)
                if not wts:
                    continue
                bal_wts = [wt for wt in wts if ((wt[0] * wt[1]) // ws) <= 32]
                wm, wn, wmiter, tm, tn = rng.choice(bal_wts or wts)
                d.update(warp_size=ws, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn)
                d["swizzle_a"] = None
                d["swizzle_b"] = None
            elif choice == "bk":
                if genome.quant_type in ("f16", "f32"):
                    continue
                d["bk"] = rng.choice([32, 64])
                d["swizzle_a"] = None
                d["swizzle_b"] = None
            elif choice == "pad":
                d["shmem_pad"] = rng.choice([0, 1, 2, 4])
            elif choice == "unroll":
                d["k_loop_unroll"] = rng.choice([0, 1])
                d["load_unroll"] = rng.choice([0, 1])
            else:
                sa, sb = _legal_swizzle_for_gemm(rng, d["bm"], d["bn"], d["bk"], False, 0)
                d["swizzle_a"] = sa.to_dict() if sa else None
                d["swizzle_b"] = sb.to_dict() if sb else None
        else:
            ws = profile.warp_size
            lane_bits = int(math.log2(max(2, ws)))
            choices = ["rows", "wg", "reduction", "unroll", "hoist", "lane_perm", "q8_u32"]
            if genome.op == "mul_mat_vecq" and genome.num_rows >= 2:
                choices.append("row_interleave")
            choice = rng.choice(choices)
            if choice == "rows":
                new_rows = rng.choice([1, 2, 3, 4, 6, 8])
                d["num_rows"] = new_rows
                cur_stride = int(d.get("row_interleave_stride", 1))
                if cur_stride > new_rows or (new_rows % cur_stride) != 0:
                    d["row_interleave_stride"] = 1
            elif choice == "wg":
                d["block_size"] = ws * rng.choice([1, 2, 4])
            elif choice == "reduction":
                d["reduction"] = rng.choice(["subgroup_no_shmem", "hybrid", "shmem"])
            elif choice == "unroll":
                d["k_unroll"] = rng.choice([1, 2, 4])
            elif choice == "hoist":
                d["use_hoist"] = 1 - int(genome.use_hoist)
            elif choice == "q8_u32" and genome.quant_type == "q8_0":
                d["q8_0_load_u32"] = 1 - int(genome.q8_0_load_u32)
            elif choice == "row_interleave":
                nr = int(d["num_rows"])
                valid_strides = [s for s in (1, 2, 4) if s <= nr and (nr % s) == 0]
                if valid_strides:
                    d["row_interleave_stride"] = rng.choice(valid_strides)
            else:
                if rng.random() < 0.3:
                    lp = WarpLanePermGF2.identity(lane_bits)
                else:
                    s0, s1 = rng.sample(range(lane_bits), 2)
                    lp = WarpLanePermGF2.xor_swap_groups(lane_bits, 1, s0, s1)
                d["lane_perm"] = lp.to_dict()

        cand = KernelGenome.from_dict(d)
        if is_falsified_on_device(cand, profile) is None and cand.genome_id() != genome.genome_id():
            return cand
    return genome


def crossover(g1: KernelGenome, g2: KernelGenome, rng: random.Random, profile: DeviceProfile) -> KernelGenome:
    """Combine compatible fields of two parent elites, clearing swizzles whose geometry changed."""
    d1 = asdict(g1)
    d2 = asdict(g2)
    keys = (
        ("bk", "shmem_pad", "stage_alias_buf_a", "k_loop_unroll", "load_unroll")
        if g1.op.startswith("mul_mm")
        else ("num_rows", "block_size", "reduction", "k_unroll", "use_hoist", "q8_0_load_u32", "row_interleave_stride")
    )
    out = dict(d1)
    for k in keys:
        if rng.random() < 0.5:
            out[k] = d2[k]
    if g1.op.startswith("mul_mm"):
        if (out["bm"], out["bn"], out["bk"], out["b_row_major"], out["warp_size"]) != (g1.bm, g1.bn, g1.bk, g1.b_row_major, g1.warp_size):
            out["swizzle_a"] = None
            out["swizzle_b"] = None
    else:
        if out.get("warp_size") != g1.warp_size:
            out["lane_perm"] = None
        nr = int(out.get("num_rows", 1))
        stride = int(out.get("row_interleave_stride", 1))
        if g1.op != "mul_mat_vecq" or nr < 2 or stride > nr or (nr % stride) != 0:
            out["row_interleave_stride"] = 1
    out["origin"] = "crossover"
    cand = KernelGenome.from_dict(out)
    if is_falsified_on_device(cand, profile) is None:
        return cand
    return g1
