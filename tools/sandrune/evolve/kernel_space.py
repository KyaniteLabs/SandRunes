"""Kernel genome representation, Sandrune baselines, device-scoped falsifications, and mutation/crossover."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, make_dataclass
import hashlib, json, math, random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .device_profiles import DeviceProfile
from .gf2_layout import CuTeSwizzle, GeneralShearGF2, WarpLanePermGF2, swizzle_is_active

VALID_OPS = ("mul_mm_cm1", "mul_mm_scalar", "mul_mmq", "mul_mat_vecq", "mul_mat_vec_fp")
SPEC_ID_STREAM_K, SPEC_ID_MM_WIDE_P16, SPEC_ID_SUPERBLOCK_LAYOUT, SPEC_ID_AGX_PREFETCH_B, SPEC_ID_AGX_BK32_PINGPONG = 15, 16, 17, 18, 19
PRODUCTION_MM_SPEC_IDS: Tuple[int, ...] = (15, 16, 17, 18, 19)
OPERATOR_CATEGORIES: Tuple[str, ...] = ("tile", "unroll", "layout", "reduction", "pipeline")
_NON_EXECUTABLE_EXTRA_KEYS = frozenset({"notes", "comment", "rationale", "label"})
_AGX_CM1_LUT_QUANTS = frozenset({"iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "mxfp4", "nvfp4"})
QUANT_SPECS: Dict[str, Dict[str, int]] = {
    k: {"block_k": bk, "block_bytes": bb} for k, bk, bb in (
        ("f32", 1, 4), ("f16", 1, 2), ("bf16", 1, 2), ("q4_0", 32, 18), ("q4_1", 32, 20), ("q5_0", 32, 22),
        ("q5_1", 32, 24), ("q8_0", 32, 34), ("q2_K", 256, 84), ("q3_K", 256, 110), ("q4_K", 256, 144),
        ("q5_K", 256, 176), ("q6_K", 256, 210), ("iq4_xs", 256, 136), ("iq4_nl", 32, 18), ("mxfp4", 32, 17), ("q1_0", 128, 18),
    )
}
_OP_ALLOWED_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "mul_mm_cm1": ("tile", "unroll", "layout", "pipeline"), "mul_mm_scalar": ("tile", "unroll", "layout", "pipeline"),
    "mul_mmq": ("tile", "layout", "pipeline"), "mul_mat_vec_fp": ("tile", "reduction"),
}
_SwzT = Optional[Union[CuTeSwizzle, GeneralShearGF2]]
_KernelGenomeBase = make_dataclass(
    "_KernelGenomeBase",
    [("op", str), ("quant_type", str), ("device_profile", str),
     *((n, t, field(default=v)) for n, t, v in (
         ("block_size", int, 128), ("warp_size", int, 32), ("bm", int, 128), ("bn", int, 128), ("bk", int, 32),
         ("wm", int, 64), ("wn", int, 64), ("wmiter", int, 2), ("tm", int, 16), ("tn", int, 16), ("tk", int, 16),
         ("bk_step", int, 4), ("shmem_pad", int, 4), ("b_row_major", int, 1), ("stage_alias_buf_a", int, 0),
         ("f16acc", int, 1), ("aligned", int, 1), ("split_k", int, 1), ("k_loop_unroll", int, 1), ("load_unroll", int, 1),
         ("use_uvec4_q4k_a", int, 0), ("swizzle_a", _SwzT, None), ("swizzle_b", _SwzT, None), ("num_rows", int, 4),
         ("num_cols", int, 1), ("reduction", str, "hybrid"), ("k_unroll", int, 4), ("use_hoist", int, 1),
         ("q8_0_load_u32", int, 0), ("lanes_per_block", int, 8), ("row_interleave_stride", int, 1),
         ("lane_perm", Optional[WarpLanePermGF2], None), ("spec_overrides", Tuple[Tuple[int, int], ...], ()),
         ("origin", str, "evolved"),
     )),
     ("extra", Dict[str, Any], field(default_factory=dict))],
    frozen=True,
)

@dataclass(frozen=True)
class KernelGenome(_KernelGenomeBase):
    """Unified parameterization for evolved Sandrune Vulkan compute kernels."""

    def __post_init__(self) -> None:
        if self.op not in VALID_OPS:
            raise ValueError(f"Unsupported op {self.op!r}")
        if self.quant_type not in QUANT_SPECS:
            raise ValueError(f"Unsupported quant_type {self.quant_type!r}")
        if self.reduction not in ("subgroup_no_shmem", "hybrid", "shmem"):
            raise ValueError(f"Invalid reduction {self.reduction!r}")
        if type(self.row_interleave_stride) is not int or self.row_interleave_stride not in (1, 2, 4):
            raise ValueError(f"Invalid row_interleave_stride {self.row_interleave_stride!r}; must be 1, 2, or 4")
        object.__setattr__(self, "spec_overrides", self._normalize_spec_overrides(self.spec_overrides))

    @staticmethod
    def _normalize_spec_overrides(raw: Any) -> Tuple[Tuple[int, int], ...]:
        if not raw:
            return ()
        pairs: Dict[int, int] = {}
        for item in (raw.items() if isinstance(raw, Mapping) else raw):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"Invalid spec_overrides entry {item!r}; expected (spec_id, value)")
            sid, val = item
            if type(sid) is not int or sid < 0:
                raise ValueError(f"spec_overrides id must be non-negative int, got {sid!r}")
            if type(val) is not int or val < 0:
                raise ValueError(f"spec_overrides value must be non-negative int, got {val!r}")
            pairs[sid] = val
        return tuple(sorted(pairs.items()))

    def spec_overrides_dict(self) -> Dict[int, int]:
        return dict(self.spec_overrides)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for fld, obj in (("swizzle_a", self.swizzle_a), ("swizzle_b", self.swizzle_b), ("lane_perm", self.lane_perm)):
            if obj is not None:
                d[fld] = obj.to_dict()
        if not self.spec_overrides:
            d.pop("spec_overrides", None)
        else:
            d["spec_overrides"] = [[sid, val] for sid, val in self.spec_overrides]
        return d

    def canonical_dict(self) -> Dict[str, Any]:
        d = self.to_dict()
        d.pop("origin", None)
        d.pop("extra", None)
        if d.get("row_interleave_stride", 1) == 1:
            d.pop("row_interleave_stride", None)
        if exec_extra := ({k: self.extra[k] for k in sorted(self.extra) if k not in _NON_EXECUTABLE_EXTRA_KEYS and self.extra[k] is not None} if self.extra else {}):
            d["extra"] = exec_extra
        return d

    def genome_id(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    def layout_class_bin(self) -> int:
        if self.op in ("mul_mat_vecq", "mul_mat_vec_fp"):
            lp = bool(self.lane_perm and not self.lane_perm.matrix.is_identity())
            return (3 if lp else 2) if self.reduction == "subgroup_no_shmem" else (2 if lp else (0 if self.use_hoist == 0 else 1))
        return 3 if self.stage_alias_buf_a else (2 if (swizzle_is_active(self.swizzle_a) or swizzle_is_active(self.swizzle_b)) else (0 if self.shmem_pad == 0 else 1))

    def warptile_vec(self) -> List[int]:
        return [self.block_size, self.bm, self.bn, self.bk, self.wm, self.wn, self.wmiter, self.tm, self.tn, self.tk, self.warp_size]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KernelGenome":
        d = dict(d)
        for fld in ("swizzle_a", "swizzle_b"):
            if isinstance(val := d.get(fld), dict):
                d[fld] = GeneralShearGF2.from_dict(val) if (val.get("kind") == "general_shear" or "col_shear_masks" in val) else CuTeSwizzle.from_dict(val)
        if isinstance(d.get("lane_perm"), dict):
            d["lane_perm"] = WarpLanePermGF2.from_dict(d["lane_perm"])
        if d.get("spec_overrides") is not None:
            d["spec_overrides"] = cls._normalize_spec_overrides(d["spec_overrides"])
        return cls(**d)

def is_falsified_on_device(genome: KernelGenome, profile: DeviceProfile) -> Optional[str]:
    if profile.is_agx:
        if genome.op == "mul_mm_cm1":
            nw = genome.block_size // max(1, genome.warp_size)
            if genome.quant_type == "bf16" and genome.bm == 128 and genome.bn == 128:
                return "AGX SS4/SS5: BF16 128x128 spills 255 GPRs / 241 spills"
            if genome.bm == 128 and genome.bn == 128 and nw == 4:
                return "AGX SS5: 4-warp 128x128 spills GPRs (772 GFLOPS vs 2.70 TFLOPS 16-warp)"
            if genome.bm == 128 and genome.bn == 32 and nw == 4:
                return "AGX SS5: 4-warp 128x32 regressed 55% (use 8-warp WM=16, WN=32)"
            if swizzle_is_active(genome.swizzle_a) or swizzle_is_active(genome.swizzle_b):
                return "AGX SS5: SLM reshape / index XOR hurt on broadcast TG-SRAM (-0.8%..-1.6%)"
            if genome.tk == 16:
                return "AGX SS5: 16x16x16 coopmat lost to native 8x8x8 0x6f tile"
        elif genome.op in ("mul_mat_vecq", "mul_mat_vec_fp") and genome.quant_type == "q6_K" and genome.lanes_per_block == 8:
            return "AGX SS5: 8-lane Q6_K regressed -22.7% (210 B blocks non-16B-aligned)"
    if genome.op == "mul_mm_cm1" and not profile.coopmat_support:
        return ("Device lacks KHR_cooperative_matrix" if profile.is_nvidia else "Intel UHD Gen9 lacks KHR_cooperative_matrix" if profile.is_intel else "RDNA2 lacks KHR_cooperative_matrix" if profile.is_amd else None)
    return None

def _turing_baseline_mm_tile(m: int, n: int) -> Tuple[int, int, int, int, int, int]:
    return ((64, 32, 16, 16, 16, 2) if n <= 16 else (128, 32, 32, 16, 16, 2) if n <= 32 else
            (32, 32, 32, 32, 32, 2) if m <= 32 else (128, 64, 64, 32, 32, 2) if (m <= 64 or n <= 64) else (128, 128, 128, 64, 64, 2))

def baseline_genome(profile: DeviceProfile, op: str, quant_type: str, m: int = 4096, n: int = 512, k: int = 14336) -> KernelGenome:
    kw: Dict[str, Any] = dict(op=op, quant_type=quant_type, device_profile=profile.name, origin="baseline_sandrune_v06")
    if op == "mul_mm_cm1":
        if profile.is_agx:
            sm = m <= 64 or n <= 64
            return KernelGenome(**kw, block_size=128 if sm else 512, warp_size=32, bm=64 if sm else 128, bn=64 if sm else 128, bk=32 if quant_type in _AGX_CM1_LUT_QUANTS else 64, wm=32, wn=32, wmiter=2, tm=8, tn=8, tk=8, shmem_pad=0, b_row_major=1, stage_alias_buf_a=1, f16acc=1)
        if profile.is_intel and profile.coopmat_support:
            return KernelGenome(**kw, block_size=512, warp_size=16, bm=256, bn=128, bk=32, wm=32, wn=32, wmiter=2, tm=8, tn=16, tk=16, shmem_pad=4, b_row_major=1, stage_alias_buf_a=int(quant_type != "bf16"), f16acc=1)
        bs, bm, bn, wm, wn, wmiter = _turing_baseline_mm_tile(m, n)
        return KernelGenome(**kw, block_size=bs, warp_size=profile.warp_size, bm=bm, bn=bn, bk=32, wm=wm, wn=wn, wmiter=wmiter, tm=profile.coopmat_m, tn=profile.coopmat_n, tk=profile.coopmat_k, shmem_pad=4, b_row_major=1, stage_alias_buf_a=int(quant_type != "bf16"), f16acc=1)
    if op == "mul_mm_scalar":
        if profile.is_cpu:
            return KernelGenome(**kw, block_size=8, warp_size=8, bm=32, bn=16, bk=32, wm=32, wn=16, wmiter=1, tm=4, tn=2, tk=1, shmem_pad=0, b_row_major=0, stage_alias_buf_a=0, f16acc=0)
        ws, f16a = profile.warp_size, int(profile.fp16_support)
        if profile.is_intel and not profile.coopmat_support:
            sm = m <= 32 or n <= 32
            return KernelGenome(**kw, block_size=128 if sm else 256, warp_size=16 if sm else ws, bm=128, bn=32 if sm else 64, bk=32 if (sm or quant_type in ("f16", "f32")) else 64, wm=16, wn=32 if sm else 64, wmiter=1, tm=4, tn=2 if sm else 4, tk=1, shmem_pad=1, b_row_major=0, stage_alias_buf_a=0, f16acc=f16a, aligned=1, k_loop_unroll=0, load_unroll=1)
        bm = bn = 64 if n >= 64 else 32
        nw = max(1, 128 // max(1, ws))
        wm = max(8, bm // min(nw, max(1, bm // 8)))
        return KernelGenome(**kw, block_size=128, warp_size=ws, bm=bm, bn=bn, bk=32, wm=wm, wn=max(8, bn // max(1, nw // max(1, bm // wm))), wmiter=2, tm=4, tn=2, tk=1, shmem_pad=1, b_row_major=0, stage_alias_buf_a=0, f16acc=f16a)
    if op == "mul_mmq":
        big = n > 64
        return KernelGenome(**kw, block_size=128, warp_size=profile.warp_size, bm=128 if big else 64, bn=128 if big else 64, bk=32, wm=64 if big else 32, wn=64 if big else 32, wmiter=1 if quant_type.endswith("_K") else 2, tm=4 if big else 2, tn=4 if big else 2, tk=1, bk_step=4, shmem_pad=0, b_row_major=0, stage_alias_buf_a=0, f16acc=0)
    lbits = int(math.log2(max(2, profile.warp_size)))
    if op == "mul_mat_vecq":
        use_large = (m <= 8192 and k >= 1024) if quant_type != "q6_K" else (m < 4096 and k >= 1024)
        rows = (4 if profile.is_nvidia and (quant_type in ("q4_K", "q5_K", "q3_K", "q6_K", "iq4_xs", "mxfp4") or (quant_type in ("q5_0", "iq4_nl", "q2_K", "q8_0") and n > 1)) else 2 if (profile.is_nvidia and quant_type in ("q4_0", "iq4_nl", "q8_0")) or quant_type in ("q2_0", "q2_K") else 1)
        return KernelGenome(**kw, block_size=profile.warp_size * (4 if use_large else 1), warp_size=profile.warp_size, num_rows=rows, num_cols=max(1, min(8, n)), reduction="hybrid" if use_large else "subgroup_no_shmem", k_unroll=4, use_hoist=0 if quant_type in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "mxfp4") else 1, q8_0_load_u32=0, lane_perm=WarpLanePermGF2.identity(lbits))
    if profile.is_agx:
        is_kq, use_large = quant_type in ("q2_K", "q3_K", "q4_K", "q5_K", "q8_0", "q4_0", "f16", "iq4_nl"), (m <= 2048 and k >= 1024 and quant_type != "q6_K")
        rows = 6 if quant_type == "q3_K" else (4 if quant_type in ("q2_K", "q4_K", "q5_K", "q8_0", "q4_0", "iq4_nl") else 2)
        return KernelGenome(**kw, block_size=128 if use_large else 32 * (2 if is_kq else 4), warp_size=32, num_rows=rows if n == 1 else 2, num_cols=max(1, min(8, n)), reduction="hybrid" if use_large else "subgroup_no_shmem", k_unroll=1, use_hoist=1, lanes_per_block=8 if quant_type in ("q4_K", "q5_K") else 16, lane_perm=WarpLanePermGF2.identity(5))
    if profile.is_cpu:
        return KernelGenome(**kw, block_size=min(profile.max_workgroup_size, profile.warp_size), warp_size=profile.warp_size, num_rows=2, num_cols=max(1, min(8, n)), reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1, lane_perm=WarpLanePermGF2.identity(lbits))
    return KernelGenome(**kw, block_size=min(profile.max_workgroup_size, profile.warp_size * (4 if m <= 4096 and k >= 1024 else 1)), warp_size=profile.warp_size, num_rows=4 if profile.is_intel else 2, num_cols=max(1, min(8, n)), reduction="hybrid", k_unroll=2, use_hoist=1, lane_perm=WarpLanePermGF2.identity(lbits))

def _valid_scalar_warp_tiles(bm: int, bn: int, bs: int, ws: int) -> List[Tuple[int, int, int, int, int]]:
    if bs <= 0 or ws <= 0 or bs % ws != 0:
        return []
    nw = bs // ws
    return [(wm, bn // (nw // (bm // wm)), wmiter, tm, tn)
            for wm in (8, 16, 32, 64, 128) if bm % wm == 0 and nw % (bm // wm) == 0 and bn % (nw // (bm // wm)) == 0
            for wn in (bn // (nw // (bm // wm)),) for wmiter in (1, 2) if wm % wmiter == 0
            for tm in (2, 4) if (wm // wmiter) % tm == 0 for tn in (1, 2, 4) if (wm * wn) % (ws * tm * tn * wmiter) == 0
            for wniter in ((wm * wn) // (ws * tm * tn * wmiter),) if wniter >= 1 and wn % wniter == 0 and (wn // wniter) % tn == 0]

def _valid_cm1_warp_tiles(profile: DeviceProfile, bm: int, bn: int, bs: int) -> List[Tuple[int, int, int]]:
    ws, tm, tn = profile.warp_size, profile.coopmat_m, profile.coopmat_n
    if bs == 0 or bs % ws != 0 or tm == 0 or tn == 0:
        return []
    nw = bs // ws
    return [(wm, bn // (nw // (bm // wm)), 2) for wm in (16, 32, 64, 128)
            if bm % wm == 0 and wm % tm == 0 and nw % (bm // wm) == 0 and bn % (nw // (bm // wm)) == 0 and (bn // (nw // (bm // wm))) % tn == 0]

def _legal_swizzle_for_gemm(rng: random.Random, bm: int, bn: int, bk: int, is_b_rm: bool, min_m: int) -> Tuple[Optional[CuTeSwizzle], Optional[CuTeSwizzle]]:
    def pick(rb: int, cb: int) -> Optional[CuTeSwizzle]:
        max_b = min(3, rb, cb - min_m)
        if min_m >= cb or max_b <= 0 or rng.random() < 0.35:
            return None
        b = rng.randint(1, max_b)
        return CuTeSwizzle(b, rng.randint(min_m, cb - b), rng.randint(0, rb - b), rb, cb)
    return pick(max(1, int(math.log2(bm))), max(1, int(math.log2(bk // 2)))), pick(max(1, int(math.log2(bk if is_b_rm else bn))), max(1, int(math.log2(bn if is_b_rm else bk // 2))))

def _cm1_swizzles(rng: random.Random, profile: DeviceProfile, bm: int, bn: int, bk: int) -> Tuple[Optional[CuTeSwizzle], Optional[CuTeSwizzle]]:
    sa, sb = _legal_swizzle_for_gemm(rng, bm, bn, bk, True, min(max(1, int(math.log2(max(2, profile.coopmat_k // 2)))), 3))
    return sa, (None if sb and (1 << sb.m_base) < profile.coopmat_n else sb)

def _cm1_bk_choices(profile: DeviceProfile, quant_type: str) -> List[int]:
    return [32] if (profile.is_agx and quant_type in _AGX_CM1_LUT_QUANTS) else ([32, 64] if (profile.is_agx or profile.is_nvidia) else [16, 32])

def _mm_bn_choices(n: int, scalar: bool = False) -> List[int]:
    return [16, 32] if n <= 32 else (([16, 32, 64] if scalar else [32, 64]) if n <= 64 else [32, 64, 128])

def sample_random_genome(rng: random.Random, profile: DeviceProfile, op: str, quant_type: str, m: int = 4096, n: int = 512, k: int = 14336) -> KernelGenome:
    if op == "mul_mm_cm1":
        bns, bks = _mm_bn_choices(n), _cm1_bk_choices(profile, quant_type)
        for _ in range(64):
            bm, bn, bs, bk = rng.choice([32, 64, 128]), rng.choice(bns), rng.choice([64, 128, 256, 512]), rng.choice(bks)
            if not (wts := _valid_cm1_warp_tiles(profile, bm, bn, bs)):
                continue
            wm, wn, wmiter = rng.choice(wts)
            pad, (sa, sb) = rng.choice([0, 2, 4, 8]), _cm1_swizzles(rng, profile, bm, bn, bk)
            g = KernelGenome(op=op, quant_type=quant_type, device_profile=profile.name, block_size=bs, warp_size=profile.warp_size, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wmiter=wmiter, tm=profile.coopmat_m, tn=profile.coopmat_n, tk=profile.coopmat_k, shmem_pad=pad, b_row_major=1, stage_alias_buf_a=int((not profile.is_agx or pad == 0) and rng.random() < 0.5), f16acc=1, aligned=1, k_loop_unroll=rng.choice([0, 1]), load_unroll=rng.choice([0, 1]), use_uvec4_q4k_a=0, swizzle_a=sa, swizzle_b=sb, origin="random")
            if is_falsified_on_device(g, profile) is None:
                return g
        return baseline_genome(profile, op, quant_type, m, n, k)
    if op == "mul_mm_scalar":
        bns, bss, wss, bks = _mm_bn_choices(n, scalar=True), ([8, 16] if profile.is_cpu else [32, 64, 128, 256, 512]), ([16, 32] if (profile.is_intel and not profile.is_cpu) else [profile.warp_size]), ([32] if quant_type in ("f16", "f32") else [32, 64])
        for _ in range(96):
            bm, bn, bs, ws, bk = rng.choice([32, 64, 128]), rng.choice(bns), rng.choice(bss), rng.choice(wss), rng.choice(bks)
            if bs > profile.max_workgroup_size or bs < bk // 2 or not (wts := _valid_scalar_warp_tiles(bm, bn, bs, ws)):
                continue
            wm, wn, wmiter, tm, tn = rng.choice(wts)
            sa, sb = _legal_swizzle_for_gemm(rng, bm, bn, bk, False, 0)
            return KernelGenome(op=op, quant_type=quant_type, device_profile=profile.name, block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn, tk=1, shmem_pad=rng.choice([0, 1, 2, 4]), b_row_major=0, stage_alias_buf_a=0, f16acc=int(profile.fp16_support), aligned=1, k_loop_unroll=rng.choice([0, 1]), load_unroll=rng.choice([0, 1]), swizzle_a=sa, swizzle_b=sb, origin="random")
        return baseline_genome(profile, op, quant_type, m, n, k)
    if op == "mul_mmq":
        bm, bn = rng.choice([64, 128]), rng.choice([32, 64, 128])
        return KernelGenome(op=op, quant_type=quant_type, device_profile=profile.name, block_size=rng.choice([128, 256]), warp_size=profile.warp_size, bm=bm, bn=bn, bk=32, wm=64 if bm == 128 else 32, wn=32 if bn >= 64 else bn, wmiter=rng.choice([1, 2]), tm=4, tn=2, tk=1, bk_step=rng.choice([2, 4]), shmem_pad=0, b_row_major=0, stage_alias_buf_a=0, f16acc=0, origin="random")
    ws = profile.warp_size
    lbits = int(math.log2(max(2, ws)))
    lp = WarpLanePermGF2.xor_swap_groups(lbits, 1, *rng.sample(range(lbits), 2)) if rng.random() < 0.4 and lbits >= 4 else WarpLanePermGF2.identity(lbits)
    return KernelGenome(op=op, quant_type=quant_type, device_profile=profile.name, block_size=ws * rng.choice([1, 2, 4]), warp_size=ws, num_rows=rng.choice([1, 2, 3, 4, 6, 8] if n <= 4 else [1, 2, 4]), num_cols=max(1, min(8, n)), reduction=rng.choice(["subgroup_no_shmem", "hybrid", "shmem"]), k_unroll=rng.choice([1, 2, 4]), use_hoist=rng.choice([0, 1]), q8_0_load_u32=rng.choice([0, 1]) if quant_type == "q8_0" else 0, lanes_per_block=rng.choice([8, 16]), lane_perm=lp, origin="random")

class UCB1OperatorBandit:
    """UCB1 multi-armed bandit tracking per-operator-category credit over mutation axes."""

    def __init__(self, operators: Sequence[str] = OPERATOR_CATEGORIES, exploration_c: float = 1.4142135623730951) -> None:
        if not operators:
            raise ValueError("operators must be non-empty")
        self.operators, self.exploration_c, self.total_pulls = tuple(operators), float(exploration_c), 0
        self.pulls: Dict[str, int] = {op: 0 for op in self.operators}
        self.total_reward: Dict[str, float] = {op: 0.0 for op in self.operators}
        self.wins: Dict[str, int] = {op: 0 for op in self.operators}

    def mean_reward(self, op: str) -> float:
        return (self.total_reward.get(op, 0.0) / float(p)) if (p := self.pulls.get(op, 0)) > 0 else 0.0

    def ucb_score(self, op: str) -> float:
        return float("inf") if (p := self.pulls.get(op, 0)) == 0 else self.total_reward[op] / float(p) + self.exploration_c * math.sqrt(math.log(float(self.total_pulls) + 1.0) / float(p))

    def select(self, rng: random.Random, allowed: Optional[Sequence[str]] = None) -> str:
        cands = [op for op in (allowed or self.operators) if op in self.pulls] or list(self.operators)
        if unpulled := [op for op in cands if self.pulls[op] == 0]:
            return rng.choice(unpulled)
        scored = [(self.ucb_score(op), op) for op in cands]
        max_sc = max(s for s, _ in scored)
        return rng.choice([op for s, op in scored if abs(s - max_sc) <= 1e-12])

    def update(self, op: str, reward: float, *, won: bool = False) -> None:
        if op not in self.pulls:
            return
        r = float(reward) if math.isfinite(float(reward)) and float(reward) > 0.0 else 0.0
        self.pulls[op], self.total_pulls, self.total_reward[op] = self.pulls[op] + 1, self.total_pulls + 1, self.total_reward[op] + r
        if won or r > 0.0:
            self.wins[op] += 1

    def to_dict(self) -> Dict[str, Any]:
        return {"total_pulls": self.total_pulls, "exploration_c": self.exploration_c, "operators": {op: {"pulls": self.pulls[op], "wins": self.wins[op], "mean_reward": round(self.mean_reward(op), 6), "ucb_score": None if self.pulls[op] == 0 else round(self.ucb_score(op), 6)} for op in self.operators}}

def _allowed_operators_for_op(op: str) -> Tuple[str, ...]:
    return _OP_ALLOWED_CATEGORIES.get(op, ("tile", "unroll", "layout", "reduction"))

def _mutate_production_spec_overrides(d: Dict[str, Any], genome: KernelGenome, rng: random.Random, profile: DeviceProfile, category: str) -> bool:
    if genome.op not in ("mul_mm_cm1", "mul_mm_scalar") or profile.is_cpu:
        return False
    cur, cands = dict(genome.spec_overrides), []
    if category == "pipeline":
        cands.append((SPEC_ID_STREAM_K, [0, 1]))
        if genome.op == "mul_mm_cm1" and profile.fp16_support and genome.quant_type != "bf16":
            cands.append((SPEC_ID_AGX_PREFETCH_B, [0, 1]))
            if genome.f16acc == 1 and genome.bk == 32 and genome.quant_type not in ("bf16", "iq4_xs", "iq4_nl", "mxfp4"):
                cands.append((SPEC_ID_AGX_BK32_PINGPONG, [0, 1]))
    elif category == "layout":
        if genome.quant_type not in ("f16", "f32", "iq4_xs", "iq4_nl", "mxfp4"):
            cands.append((SPEC_ID_MM_WIDE_P16, [0, 1]))
        elif genome.quant_type in ("iq4_xs", "iq4_nl"):
            cands.append((SPEC_ID_SUPERBLOCK_LAYOUT, [0, 1]))
    if not cands:
        return False
    sid, vals = rng.choice(cands)
    if not (alt := [v for v in vals if v != cur.get(sid)]):
        return False
    cur[sid] = rng.choice(alt)
    d["spec_overrides"] = tuple(sorted(cur.items()))
    return True

def _clear_swizzles(d: Dict[str, Any]) -> None:
    d["swizzle_a"], d["swizzle_b"] = None, None

def mutate_with_operator(genome: KernelGenome, rng: random.Random, profile: DeviceProfile, n_cols: int = 1, operator: Optional[str] = None) -> Tuple[KernelGenome, str]:
    allowed = _allowed_operators_for_op(genome.op)
    chosen_cat = operator if operator in allowed else rng.choice(allowed)
    for attempt in range(32):
        cat = chosen_cat if attempt < 16 else rng.choice(allowed)
        d = genome.to_dict()
        d["origin"] = "mutated"
        if genome.op in ("mul_mm_cm1", "mul_mm_scalar"):
            is_cm1 = genome.op == "mul_mm_cm1"
            if cat == "tile":
                ws = profile.warp_size if is_cm1 else (rng.choice([16, 32]) if (profile.is_intel and not profile.is_cpu) else profile.warp_size)
                if is_cm1 or rng.choice(["tile", "warptile"]) == "tile":
                    bm, bn, bs = rng.choice([32, 64, 128]), rng.choice(_mm_bn_choices(n_cols, scalar=not is_cm1)), rng.choice([128, 256, 512] if is_cm1 else [32, 64, 128, 256, 512])
                    if (not is_cm1 and bs > profile.max_workgroup_size) or not (wts := (_valid_cm1_warp_tiles(profile, bm, bn, bs) if is_cm1 else _valid_scalar_warp_tiles(bm, bn, bs, ws))):
                        continue
                    wt = rng.choice(wts)
                    d.update(bm=bm, bn=bn, block_size=bs, wm=wt[0], wn=wt[1], wmiter=wt[2], **({} if is_cm1 else dict(warp_size=ws, tm=wt[3], tn=wt[4])))
                else:
                    if not (wts := _valid_scalar_warp_tiles(d["bm"], d["bn"], d["block_size"], ws)):
                        continue
                    wm, wn, wmiter, tm, tn = rng.choice([wt for wt in wts if ((wt[0] * wt[1]) // ws) <= 32] or wts)
                    d.update(warp_size=ws, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn)
                _clear_swizzles(d)
            elif cat == "unroll":
                d.update(k_loop_unroll=rng.choice([0, 1]), load_unroll=rng.choice([0, 1]))
            elif cat == "layout":
                sub = rng.choice(["pad", "swizzle", "spec_layout"])
                if sub == "pad" or (sub == "spec_layout" and not _mutate_production_spec_overrides(d, genome, rng, profile, "layout")):
                    d["shmem_pad"] = rng.choice([0, 2, 4, 8] if is_cm1 else [0, 1, 2, 4])
                elif sub == "swizzle":
                    sa, sb = _cm1_swizzles(rng, profile, d["bm"], d["bn"], d["bk"]) if is_cm1 else _legal_swizzle_for_gemm(rng, d["bm"], d["bn"], d["bk"], False, 0)
                    d.update(swizzle_a=sa.to_dict() if sa else None, swizzle_b=sb.to_dict() if sb else None)
            elif is_cm1:
                sub = rng.choice(["bk", "alias", "spec_pipe"])
                if sub == "bk":
                    d["bk"] = rng.choice(_cm1_bk_choices(profile, genome.quant_type))
                    _clear_swizzles(d)
                elif sub == "alias" or not _mutate_production_spec_overrides(d, genome, rng, profile, "pipeline"):
                    d["stage_alias_buf_a"] = 1 - int(genome.stage_alias_buf_a)
            elif rng.choice(["bk", "spec_pipe"]) == "bk" and genome.quant_type not in ("f16", "f32"):
                d["bk"] = rng.choice([32, 64])
                _clear_swizzles(d)
            elif not _mutate_production_spec_overrides(d, genome, rng, profile, "pipeline"):
                if genome.quant_type not in ("f16", "f32"):
                    d["bk"] = 64 if genome.bk == 32 else 32
                    _clear_swizzles(d)
                else:
                    d["k_loop_unroll"] = 1 - int(genome.k_loop_unroll)
        elif genome.op == "mul_mmq":
            ws = profile.warp_size
            if cat == "tile":
                bm, bn, bs = rng.choice([32, 64, 128]), rng.choice([16, 32, 64] if n_cols <= 64 else [32, 64, 128]), rng.choice([64, 128, 256])
                if bs > profile.max_workgroup_size or not (wts := _valid_scalar_warp_tiles(bm, bn, bs, ws)):
                    continue
                wm, wn, wmiter, tm, tn = rng.choice(wts)
                d.update(bm=bm, bn=bn, block_size=bs, warp_size=ws, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn)
            elif cat == "layout" and (wts := _valid_scalar_warp_tiles(d["bm"], d["bn"], d["block_size"], ws)):
                wm, wn, wmiter, tm, tn = rng.choice(wts)
                d.update(warp_size=ws, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn)
            else:
                d["bk_step"] = rng.choice([1, 2, 4])
        elif genome.op == "mul_mat_vec_fp":
            ws = profile.warp_size
            wgs = [ws * m for m in (1, 2, 4, 8) if ws * m <= profile.max_workgroup_size] or [ws]
            rws, reds = ([1, 2, 3, 4, 6, 8] if n_cols <= 4 else [1, 2, 4]), ["subgroup_no_shmem", "hybrid", "shmem"]
            if cat == "tile":
                sub = rng.choice(["rows", "wg", "joint_tile", "joint_all"])
                if sub != "wg":
                    d["num_rows"] = rng.choice(rws)
                if sub != "rows":
                    d["block_size"] = rng.choice(wgs)
                if sub == "joint_all":
                    d["reduction"] = rng.choice(reds)
                    if genome.quant_type.lower() == "f16" and rng.random() < 0.5:
                        d["use_hoist"] = 1 - int(genome.use_hoist)
            else:
                sub = rng.choice(["reduction", "joint_red"] + (["hoist"] if genome.quant_type.lower() == "f16" else []))
                if sub == "hoist":
                    d["use_hoist"] = 1 - int(genome.use_hoist)
                    if rng.random() < 0.5:
                        d["num_rows"] = rng.choice(rws)
                else:
                    d["reduction"] = rng.choice(reds)
                    if sub == "joint_red":
                        if rng.random() < 0.5:
                            d["block_size"] = rng.choice(wgs)
                        else:
                            d["num_rows"] = rng.choice(rws)
        else:
            ws = profile.warp_size
            lbits = int(math.log2(max(2, ws)))
            if cat == "tile":
                sub = rng.choice(["rows", "wg", "joint"])
                if sub != "wg":
                    d["num_rows"] = rng.choice([1, 2, 3, 4, 6, 8])
                    if int(d.get("row_interleave_stride", 1)) > d["num_rows"] or d["num_rows"] % int(d.get("row_interleave_stride", 1)) != 0:
                        d["row_interleave_stride"] = 1
                if sub != "rows":
                    d["block_size"] = ws * rng.choice([1, 2, 4])
            elif cat == "unroll":
                d["k_unroll"] = rng.choice([1, 2, 4])
            elif cat == "reduction":
                if rng.choice(["reduction", "hoist"]) == "reduction":
                    d["reduction"] = rng.choice(["subgroup_no_shmem", "hybrid", "shmem"])
                else:
                    d["use_hoist"] = 1 - int(genome.use_hoist)
            else:
                lch = ["lane_perm"] + (["q8_u32"] if genome.quant_type == "q8_0" else []) + (["row_interleave"] if genome.op == "mul_mat_vecq" and genome.num_rows >= 2 else [])
                sub = rng.choice(lch)
                if sub == "q8_u32":
                    d["q8_0_load_u32"] = 1 - int(genome.q8_0_load_u32)
                elif sub == "row_interleave":
                    if vs := [s for s in (1, 2, 4) if s <= int(d["num_rows"]) and int(d["num_rows"]) % s == 0]:
                        d["row_interleave_stride"] = rng.choice(vs)
                else:
                    lp = WarpLanePermGF2.identity(lbits) if rng.random() < 0.3 else WarpLanePermGF2.xor_swap_groups(lbits, 1, *rng.sample(range(lbits), 2))
                    d["lane_perm"] = lp.to_dict()
        cand = KernelGenome.from_dict(d)
        if is_falsified_on_device(cand, profile) is None and cand.genome_id() != genome.genome_id():
            return cand, cat
    return genome, chosen_cat

def mutate(genome: KernelGenome, rng: random.Random, profile: DeviceProfile, n_cols: int = 1) -> KernelGenome:
    return mutate_with_operator(genome, rng, profile, n_cols=n_cols)[0]

def crossover(g1: KernelGenome, g2: KernelGenome, rng: random.Random, profile: DeviceProfile) -> KernelGenome:
    d1, d2 = g1.to_dict(), g2.to_dict()
    keys = (("bk_step", "spec_overrides") if g1.op == "mul_mmq" else ("bk", "shmem_pad", "stage_alias_buf_a", "k_loop_unroll", "load_unroll", "spec_overrides") if g1.op.startswith("mul_mm") else ("num_rows", "block_size", "reduction", "k_unroll", "use_hoist", "q8_0_load_u32", "row_interleave_stride"))
    out = dict(d1)
    for k in keys:
        if rng.random() < 0.5:
            if k in d2:
                out[k] = d2[k]
            else:
                out.pop(k, None)
    if g1.op.startswith("mul_mm"):
        if (out["bm"], out["bn"], out["bk"], out["b_row_major"], out["warp_size"]) != (g1.bm, g1.bn, g1.bk, g1.b_row_major, g1.warp_size):
            _clear_swizzles(out)
    else:
        if out.get("warp_size") != g1.warp_size:
            out["lane_perm"] = None
        nr, st = int(out.get("num_rows", 1)), int(out.get("row_interleave_stride", 1))
        if g1.op != "mul_mat_vecq" or nr < 2 or st > nr or nr % st != 0:
            out["row_interleave_stride"] = 1
    out["origin"] = "crossover"
    cand = KernelGenome.from_dict(out)
    return cand if is_falsified_on_device(cand, profile) is None else g1
