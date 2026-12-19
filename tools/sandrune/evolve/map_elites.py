"""Constrained MAP-Elites archive and equal-budget Random Search control for Sandrune-Evolve."""

from __future__ import annotations

import json
import math
import os
import tempfile
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .device_profiles import DeviceProfile
from .gf2_layout import CuTeSwizzle, WarpLanePermGF2
from .glsl_emitter import emit_and_compile, executable_signature
from .hardware_eval import AbbaResult, EvalResult, REMOTE_HOST, run_remote_abba, run_remote_eval
from .kernel_space import (
    KernelGenome,
    UCB1OperatorBandit,
    _allowed_operators_for_op,
    _valid_scalar_warp_tiles,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate_with_operator,
    sample_random_genome,
)
from .static_prefilter import OnlineRidgeSurrogate, PrefilterVerdict, SpirvStaticFeatureExtractor, static_prefilter

DEFAULT_ARCHIVE_PATH = Path(__file__).resolve().parent / "archive" / "map_elites_archive.json"


def occupancy_bin(occ: float) -> int:
    if occ < 0.25:
        return 0
    if occ < 0.50:
        return 1
    if occ < 0.75:
        return 2
    return 3


def shmem_bin(shmem_bytes: int) -> int:
    if shmem_bytes <= 2048:
        return 0
    if shmem_bytes <= 16384:
        return 1
    if shmem_bytes <= 32768:
        return 2
    return 3


@dataclass
class ArchiveEntry:
    genome: KernelGenome
    feasible: bool
    eval_kind: str  # "hardware" | "static"
    fitness: float  # gflops (hardware) or static_score (static)
    median_us: float
    gflops: float
    reg_count: Optional[int]
    shmem_bytes: Optional[int]
    stack_bytes: Optional[int]
    nmse: float
    occupancy: float
    bd: Tuple[int, int, int]  # (occ_bin, shmem_bin, layout_class)
    static_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "feasible": self.feasible,
            "eval_kind": self.eval_kind,
            "fitness": self.fitness,
            "median_us": self.median_us,
            "gflops": self.gflops,
            "reg_count": self.reg_count,
            "shmem_bytes": self.shmem_bytes,
            "stack_bytes": self.stack_bytes,
            "nmse": self.nmse,
            "occupancy": self.occupancy,
            "bd": list(self.bd),
            "static_score": self.static_score,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchiveEntry":
        return cls(
            genome=KernelGenome.from_dict(d["genome"]),
            feasible=bool(d["feasible"]),
            eval_kind=str(d["eval_kind"]),
            fitness=float(d["fitness"]),
            median_us=float(d["median_us"]),
            gflops=float(d["gflops"]),
            reg_count=None if d.get("reg_count") is None else int(d["reg_count"]),
            shmem_bytes=None if d.get("shmem_bytes") is None else int(d["shmem_bytes"]),
            stack_bytes=None if d.get("stack_bytes") is None else int(d["stack_bytes"]),
            nmse=float(d["nmse"]),
            occupancy=float(d["occupancy"]),
            bd=tuple(int(x) for x in d["bd"]),  # type: ignore[arg-type]
            static_score=float(d["static_score"]),
        )


def regime_key(device: str, op: str, quant_type: str, m: int, n: int, k: int) -> str:
    return f"{device}|{op}|{quant_type}|{m}x{n}x{k}"


class ConstrainedMapElitesArchive:
    """
    Constrained MAP-Elites archive keyed by outer (device, op, quant, MxNxK) regime
    and inner 3D behavioral descriptor (occupancy_bin, shmem_bin, layout_class).
    Feasible candidates always dominate infeasible ones; ties break on higher fitness,
    then lower register count / shared memory.
    """

    def __init__(self) -> None:
        self.regimes: Dict[str, Dict[str, ArchiveEntry]] = {}
        self.abba_receipts: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _cell_key(bd: Tuple[int, int, int]) -> str:
        return f"{bd[0]},{bd[1]},{bd[2]}"

    @staticmethod
    def _eval_rank(eval_kind: str) -> int:
        if eval_kind == "hardware":
            return 2
        if eval_kind == "replay":
            return 1
        return 0

    @staticmethod
    def _dominates(cand: ArchiveEntry, cur: ArchiveEntry) -> bool:
        # Feasibility ALWAYS takes priority: an infeasible hardware entry must NEVER displace a feasible entry.
        if cand.feasible != cur.feasible:
            return cand.feasible
        cr, ur = ConstrainedMapElitesArchive._eval_rank(cand.eval_kind), ConstrainedMapElitesArchive._eval_rank(cur.eval_kind)
        if cr != ur:
            return cr > ur
        if abs(cand.fitness - cur.fitness) > 1e-6:
            return cand.fitness > cur.fitness
        if cand.reg_count is not None and cur.reg_count is not None and cand.reg_count != cur.reg_count:
            return cand.reg_count < cur.reg_count
        if (cand.reg_count is not None) != (cur.reg_count is not None):
            return cand.reg_count is not None
        if cand.shmem_bytes is not None and cur.shmem_bytes is not None:
            return cand.shmem_bytes < cur.shmem_bytes
        return cand.shmem_bytes is not None

    def insert(self, rkey: str, entry: ArchiveEntry) -> bool:
        grid = self.regimes.setdefault(rkey, {})
        ck = self._cell_key(entry.bd)
        cur = grid.get(ck)
        if cur is None or self._dominates(entry, cur):
            grid[ck] = entry
            return True
        return False

    def best_entry(self, rkey: str, feasible_only: bool = True) -> Optional[ArchiveEntry]:
        grid = self.regimes.get(rkey, {})
        cands = [e for e in grid.values() if (not feasible_only or e.feasible)]
        if not cands:
            return None
        return max(
            cands,
            key=lambda e: (
                int(e.feasible),
                self._eval_rank(e.eval_kind),
                e.fitness,
                -(e.reg_count if e.reg_count is not None else 10**9),
            ),
        )

    def populated_entries(self, rkey: str) -> List[ArchiveEntry]:
        return list(self.regimes.get(rkey, {}).values())

    def save(self, path: Path = DEFAULT_ARCHIVE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "regimes": {
                rk: {ck: ent.to_dict() for ck, ent in grid.items()}
                for rk, grid in sorted(self.regimes.items())
            },
            "abba_receipts": self.abba_receipts,
        }
        data = json.dumps(payload, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path = DEFAULT_ARCHIVE_PATH) -> "ConstrainedMapElitesArchive":
        arch = cls()
        if not path.is_file():
            return arch
        raw = json.loads(path.read_text(encoding="utf-8"))
        for rk, grid in raw.get("regimes", {}).items():
            arch.regimes[rk] = {ck: ArchiveEntry.from_dict(ed) for ck, ed in grid.items()}
        arch.abba_receipts = dict(raw.get("abba_receipts", {}))
        return arch


def _seed_structured_candidates(
    profile: DeviceProfile, op: str, quant_type: str, m: int, n: int, k: int
) -> List[KernelGenome]:
    """Generate targeted structural & GF(2) seed proposals covering distinct MAP-Elites niches."""
    base = baseline_genome(profile, op, quant_type, m, n, k)
    seeds: List[KernelGenome] = [base]

    if op == "mul_mm_cm1" and profile.coopmat_support:
        tm, tn, tk = profile.coopmat_m, profile.coopmat_n, profile.coopmat_k
        ws = profile.warp_size
        # Explore warptiles across 4, 8, 16 warps; BK=32,64; PAD=0,2,4; alias=0,1; uvec4 Q4_K loader
        tiles = [
            (128, 128, 128, 64, 64),  # 4 warps (Sandrune Turing baseline)
            (256, 128, 128, 64, 32),  # 8 warps
            (256, 128, 128, 32, 64),  # 8 warps
            (512, 128, 128, 32, 32),  # 16 warps (cuts sums[] 4x!)
            (256, 128,  64, 32, 32),  # 8 warps 128x64
            (256,  64, 128, 32, 32),  # 8 warps 64x128
            (128,  64,  64, 32, 32),  # 4 warps 64x64
            (256,  64,  64, 16, 32),  # 8 warps 64x64
            (256,  64,  64, 32, 16),  # 8 warps 64x64
            (512,  64,  64, 16, 16),  # 16 warps 64x64
            (128,  64,  32, 32, 16),  # 4 warps 64x32
            (128,  64,  32, 16, 32),  # 4 warps 64x32
            (256,  64,  32, 16, 16),  # 8 warps 64x32
            (256, 128,  32, 16, 32),  # 8 warps 128x32
            (256, 128,  32, 32, 16),  # 8 warps 128x32
            (512, 128,  32, 16, 16),  # 16 warps 128x32
            (128,  32,  32, 16, 16),  # 4 warps 32x32 (Turing narrow_n32)
            ( 64,  64,  16, 32, 16),  # 2 warps 64x16
            (128,  64,  16, 16, 16),  # 4 warps 64x16
            (256, 128,  16, 16, 16),  # 8 warps 128x16
            (128,  32,  16, 16, 16),  # 4 warps 32x16
            ( 64,  32,  16, 16, 16),  # 2 warps 32x16 (Turing narrow_n16)
        ]
        if profile.is_intel:
            tiles.extend([
                (512, 256, 128, 32, 32),  # 32 warps (ws=16) Xe1 large
                (256, 128, 128, 32, 32),  # 16 warps (ws=16) Xe1
                (256, 128,  64, 16, 32),  # 16 warps (ws=16)
                (128,  64,  64, 16, 32),  # 8 warps (ws=16)
                ( 64,  32,  32, 16, 16),  # 4 warps (ws=16)
            ])
        for bs, bm, bn, wm, wn in tiles:
            if n <= 32 and bn > 32:
                continue
            if n <= 16 and bn > 32:
                continue
            if wm % tm != 0 or wn % tn != 0 or (bm // wm) * (bn // wn) != (bs // ws):
                continue
            for bk in (32, 64):
                if bk % tk != 0:
                    continue
                for pad, alias in ((4, 0), (2, 1), (0, 1)):
                    for kun in (1, 0):
                        cand = KernelGenome(
                            op=op, quant_type=quant_type, device_profile=profile.name,
                            block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk,
                            wm=wm, wn=wn, wmiter=2, tm=tm, tn=tn, tk=tk,
                            shmem_pad=pad, b_row_major=1, stage_alias_buf_a=alias,
                            f16acc=1, aligned=1, k_loop_unroll=kun, load_unroll=1,
                            use_uvec4_q4k_a=0, origin="seeded",
                        )
                        if is_falsified_on_device(cand, profile) is None:
                            seeds.append(cand)
        # Also test fragment-safe GF(2) swizzle on PAD=0 for BK=64 (m_base>=3, s_shift>=4 for A; m_base>=4, s_shift>=4 for B)
        if not profile.is_agx:
            swz_b = CuTeSwizzle(1, 4, 4, 6, 7) if n >= 64 else None
            for bs, bm, bn, wm, wn in ((256, 128, 128, 64, 32), (512, 128, 128, 32, 32), (256, 64, 64, 32, 16)):
                if n <= 32 and bn > 32:
                    continue
                if wm % tm != 0 or wn % tn != 0 or (bm // wm) * (bn // wn) != (bs // ws):
                    continue

                swz_a = CuTeSwizzle(1, 3, 4, int(math.log2(bm)), 5)
                cand = KernelGenome(
                    op=op, quant_type=quant_type, device_profile=profile.name,
                    block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=64,
                    wm=wm, wn=wn, wmiter=2, tm=tm, tn=tn, tk=tk,
                    shmem_pad=0, b_row_major=1, stage_alias_buf_a=1,
                    f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=1,
                    use_uvec4_q4k_a=0,
                    swizzle_a=swz_a, swizzle_b=swz_b if bn == 128 else None, origin="gf2_seed",
                )
                seeds.append(cand)

    elif op == "mul_mm_scalar":
        if profile.is_cpu:
            for bs in (8, 16):
                for bm, bn in ((32, 16), (32, 32), (64, 32)):
                    for wm, wn, wmiter, tm, tn in _valid_scalar_warp_tiles(bm, bn, bs, 8):
                        for pad in (0, 1):
                            swz_a = CuTeSwizzle(3, 0, 1, 5, 4) if pad == 0 else None
                            swz_b = CuTeSwizzle(3, 0, 1, 5, 4) if pad == 0 else None
                            seeds.append(KernelGenome(
                                op=op, quant_type=quant_type, device_profile=profile.name,
                                block_size=bs, warp_size=8, bm=bm, bn=bn, bk=32,
                                wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn, tk=1,
                                shmem_pad=pad, b_row_major=0, stage_alias_buf_a=0,
                                f16acc=0, aligned=1, swizzle_a=swz_a, swizzle_b=swz_b,
                                origin="gf2_seed",
                            ))
        else:
            import math

            ws_list = (16, 32) if profile.is_intel else (profile.warp_size,)
            bm_list = (32, 64, 128)
            bn_list = (16, 32) if n <= 32 else ((16, 32, 64) if n <= 64 else (32, 64, 128))
            bk_list = (32,) if quant_type in ("f16", "f32") else (32, 64)
            for bs in (32, 64, 128, 256, 512):
                if bs > profile.max_workgroup_size:
                    continue
                for ws in ws_list:
                    if bs % ws != 0:
                        continue
                    for bm in bm_list:
                        for bn in bn_list:
                            if bs >= 512 and (bm * bn) < 4096:
                                continue
                            wts = _valid_scalar_warp_tiles(bm, bn, bs, ws)
                            if not wts:
                                continue
                            # Prefer balanced outputs-per-thread (<=32), largest 2D (tm*tn), AM-GM 2D subgroup SLM AI, and wmiter=1
                            hw_simd = 16 if (profile.is_intel and not profile.coopmat_support) else profile.warp_size
                            filtered = [wt for wt in wts if ((wt[0] * wt[1]) // ws) <= 32]

                            def _wt_sort_key(wt: Tuple[int, int, int, int, int]) -> Tuple[int, float, int, int, int, int]:
                                _wm, _wn, _wmi, _tm, _tn = wt
                                _wni = max(1, (_wm * _wn) // max(1, ws * _tm * _tn * _wmi))
                                _m_l = max(1, min(hw_simd, (_wm // max(1, _wmi)) // max(1, _tm)))
                                _n_l = max(1, hw_simd // _m_l)
                                _m_sg = float(_m_l * _wmi * _tm)
                                _n_sg = float(_n_l * _wni * _tn)
                                _sg_ai = round((2.0 * _m_sg * _n_sg) / max(1.0, _m_sg + _n_sg), 4)
                                return (_tm * _tn, _sg_ai, min(4, _m_l), -_wmi, _m_l, (_wm * _wn) // ws)

                            filtered.sort(key=_wt_sort_key, reverse=True)
                            for wm, wn, wmiter, tm, tn in filtered[:4]:
                                for bk in bk_list:
                                    if bs < bk // 2:
                                        continue
                                    for pad, swz_flag in ((1, False), (2, False), (4, False), (0, True), (0, False)):
                                        swz_a = None
                                        swz_b = None
                                        if swz_flag and not profile.is_agx:
                                            rba = int(math.log2(bm))
                                            rbb = int(math.log2(bn))
                                            cb = int(math.log2(bk // 2))
                                            b_swz = min(3, rba, rbb, cb)
                                            if b_swz >= 1:
                                                swz_a = CuTeSwizzle(b_swz, 0, max(0, min(rba - b_swz, 1)), rba, cb)
                                                swz_b = CuTeSwizzle(b_swz, 0, max(0, min(rbb - b_swz, 1)), rbb, cb)
                                        for kun in (1, 0):
                                            if kun == 0 and pad not in (0, 1, 2, 4):
                                                continue
                                            lu_vals = (1,)
                                            for lun in lu_vals:
                                                cand = KernelGenome(
                                                    op=op, quant_type=quant_type, device_profile=profile.name,
                                                    block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk,
                                                    wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn, tk=1,
                                                    shmem_pad=pad, b_row_major=0, stage_alias_buf_a=0,
                                                    f16acc=1 if profile.fp16_support else 0, aligned=1,
                                                    k_loop_unroll=kun, load_unroll=lun,
                                                    swizzle_a=swz_a, swizzle_b=swz_b,
                                                    origin="gf2_seed" if swz_flag else "seeded",
                                                )
                                                if is_falsified_on_device(cand, profile) is None:
                                                    seeds.append(cand)

    else:
        # mul_mat_vecq / mul_mat_vec_fp
        ws = profile.warp_size
        lane_bits = 5 if ws == 32 else 4
        # On Apple AGX, unhoisted (use_hoist=0) high-row-ILP (rows=8) kernels with
        # k_unroll in (1, 2) and hybrid/shmem reductions capture the top decode ceiling.
        reduc_choices = ("subgroup_no_shmem", "hybrid", "shmem") if profile.is_agx else ("subgroup_no_shmem", "hybrid")
        hoist_choices = (0, 1) if (quant_type == "q8_0" or profile.is_agx) else (1,)
        if profile.is_agx:
            for reduc in ("hybrid", "shmem"):
                for sg_mult in (1, 2, 4):
                    bs = ws * sg_mult
                    for ku in (1, 2):
                        cand = KernelGenome(
                            op=op, quant_type=quant_type, device_profile=profile.name,
                            block_size=bs, warp_size=ws, num_rows=8,
                            num_cols=max(1, min(8, n)), reduction=reduc,
                            k_unroll=ku, use_hoist=0,
                            q8_0_load_u32=1 if quant_type == "q8_0" else 0,
                            lane_perm=WarpLanePermGF2.identity(lane_bits),
                            origin="agx_decode_seed",
                        )
                        if is_falsified_on_device(cand, profile) is None:
                            seeds.append(cand)
        for reduc in reduc_choices:
            for sg_mult in (1, 2, 4):
                bs = ws * sg_mult
                for rows in (1, 2, 3, 4, 6, 8):
                    for ku in (1, 2, 4):
                        for hoist in hoist_choices:
                            for u32_q8 in ((0, 1) if quant_type == "q8_0" else (0,)):
                                cand = KernelGenome(
                                    op=op, quant_type=quant_type, device_profile=profile.name,
                                    block_size=bs, warp_size=ws, num_rows=rows,
                                    num_cols=max(1, min(8, n)), reduction=reduc,
                                    k_unroll=ku, use_hoist=hoist, q8_0_load_u32=u32_q8,
                                    lane_perm=WarpLanePermGF2.identity(lane_bits),
                                    origin="seeded",
                                )
                                if is_falsified_on_device(cand, profile) is None:
                                    seeds.append(cand)
        # Add GF(2) lane-permutation proposals
        for s0, s1 in ((0, 2), (1, 3), (0, 3)):
            if s1 < lane_bits:
                lp = WarpLanePermGF2.xor_swap_groups(lane_bits, 1, s0, s1)
                seeds.append(KernelGenome(
                    op=op, quant_type=quant_type, device_profile=profile.name,
                    block_size=ws * 2, warp_size=ws, num_rows=4,
                    num_cols=max(1, min(8, n)), reduction="subgroup_no_shmem",
                    k_unroll=2, use_hoist=1, lane_perm=lp, origin="gf2_lane_seed",
                ))

    # Deduplicate while preserving order
    seen = set()
    uniq: List[KernelGenome] = []
    for g in seeds:
        gid = g.genome_id()
        if gid not in seen:
            seen.add(gid)
            uniq.append(g)
    return uniq


def run_static_prefilter_sweep(
    archive: ConstrainedMapElitesArchive,
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = True,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> Dict[str, Any]:
    """Populate MAP-Elites static archive across a device/op/quant/shape regime."""
    seeds = _seed_structured_candidates(profile, op, quant_type, m, n, k)
    rkey = regime_key(profile.name, op, quant_type, m, n, k)
    passed = 0
    inserted = 0
    for g in seeds:
        v = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, surrogate=surrogate)
        if not v.passed:
            continue
        passed += 1
        bd = (occupancy_bin(v.occupancy.occupancy), shmem_bin(v.shmem_bytes), g.layout_class_bin())
        ent = ArchiveEntry(
            genome=g,
            feasible=True,
            eval_kind="static",
            fitness=v.static_score,
            median_us=0.0,
            gflops=0.0,
            reg_count=v.est_vgprs,
            shmem_bytes=v.shmem_bytes,
            stack_bytes=0,
            nmse=0.0,
            occupancy=v.occupancy.occupancy,
            bd=bd,
            static_score=v.static_score,
        )
        if archive.insert(rkey, ent):
            inserted += 1
    return {
        "regime": rkey,
        "total_candidates": len(seeds),
        "prefilter_passed": passed,
        "archive_cells": len(archive.populated_entries(rkey)),
        "new_elites": inserted,
    }


def _is_zero_spill_feasible(res: EvalResult, *, require_reg_count: bool = True) -> bool:
    """Fail-closed hardware zero-spill feasibility across Vulkan drivers.

    NVIDIA proprietary reports Stack Size (stack_bytes == 0) with spill_count == None,
    while Honeykrisp and RADV ACO report both stack_bytes and spill_count. Require at
    least one explicit zero counter and reject any positive spill/stack counter.
    """
    if not (res.ok and res.parity_ok and res.nan_inf == 0):
        return False
    if require_reg_count and (res.reg_count is None or res.reg_count <= 0):
        return False
    if res.stack_bytes is not None and res.stack_bytes > 0:
        return False
    if res.spill_count is not None and res.spill_count > 0:
        return False
    return (res.stack_bytes == 0 and res.spill_count in (None, 0)) or (
        res.spill_count == 0 and res.stack_bytes in (None, 0)
    )


def run_evolution_campaign(
    archive: ConstrainedMapElitesArchive,
    profile: DeviceProfile,
    op: str,
    quant_type: str,
    m: int,
    n: int,
    k: int,
    budget: int = 16,
    gpu_index: int = 1,
    seed: int = 42,
    compare_random: bool = True,
    iters: int = 10,
    rounds: int = 5,
    abba_rounds: int = 11,
    archive_path: Optional[Path] = None,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
    local_runner: Optional[Path] = None,
    max_vram_mib: Optional[float] = None,
    cold_pool_mib: int = 0,
    certify: bool = False,
) -> Dict[str, Any]:
    """
    Run Constrained MAP-Elites with GF(2) + static pre-filtering against equal-budget
    Random Search, then verify top winners via interleaved ABBA on live hardware.
    """
    rng = random.Random(seed)
    rkey = regime_key(profile.name, op, quant_type, m, n, k)
    base_g = baseline_genome(profile, op, quant_type, m, n, k)
    base_ver = static_prefilter(base_g, profile, m=m, n=n, k=k, compile_spirv=True, require_zero_spills=False)
    if not base_ver.passed or base_ver.emitted is None:
        raise RuntimeError(f"Baseline failed prefilter: {base_ver.reason}")

    eval_cache: Dict[str, Tuple[EvalResult, PrefilterVerdict]] = {}
    exec_sig_cache: Dict[str, Tuple[EvalResult, PrefilterVerdict]] = {}
    hw_evals_used = 0
    prefilter_checked = 0
    prefilter_rejected = 0
    neutral_dedup_skipped = 0
    active_surrogate = surrogate if surrogate is not None else OnlineRidgeSurrogate(min_observations=6, n_folds=5, seed=seed)
    op_bandit = UCB1OperatorBandit(operators=_allowed_operators_for_op(op))
    eval_source_str = "native_vulkan" if local_runner else f"remote_ssh:{REMOTE_HOST}:gpu{gpu_index}"
    runner_args = {}
    if local_runner is not None or max_vram_mib is not None or cold_pool_mib:
        runner_args.update(local_runner=local_runner, max_vram_mib=max_vram_mib,
                           cold_pool_mib=cold_pool_mib)

    def _safe_exec_sig(g: KernelGenome) -> str:
        try:
            return executable_signature(g, profile)
        except Exception:
            return g.genome_id()

    # Isolate each evolution campaign in a fresh campaign-local archive so historical
    # evaluations never leak into parent selection or uncharged winner promotion.
    local_arch = ConstrainedMapElitesArchive()

    def evaluate_on_hw(g: KernelGenome, v: PrefilterVerdict) -> Optional[ArchiveEntry]:
        nonlocal hw_evals_used, neutral_dedup_skipped
        gid = g.genome_id()
        esig = _safe_exec_sig(g)
        if gid in eval_cache:
            res, _ = eval_cache[gid]
        elif esig in exec_sig_cache:
            neutral_dedup_skipped += 1
            res, _ = exec_sig_cache[esig]
            eval_cache[gid] = (res, v)
        else:
            if hw_evals_used >= budget:
                return None
            if v.emitted is None:
                raise RuntimeError(f"Expected compiled SPIR-V for {gid}")
            res = run_remote_eval(
                g, v.emitted, m=m, n=n, k=k, gpu_index=gpu_index,
                warmup=2, iters=iters, rounds=rounds, seed=seed, profile=profile, **runner_args,
            )
            hw_evals_used += 1
            eval_cache[gid] = (res, v)
            exec_sig_cache[esig] = (res, v)
            if (
                res.ok
                and res.parity_ok
                and res.nan_inf == 0
                and res.gflops > 0.0
                and v.emitted is not None
                and v.emitted.spv_path.is_file()
            ):
                try:
                    feats = SpirvStaticFeatureExtractor.extract_vector(
                        spv_bytes=v.emitted.spv_path.read_bytes(), genome=g
                    )
                    active_surrogate.add_observation(feats, float(res.gflops))
                    active_surrogate.fit()
                except (OSError, ValueError):
                    pass
        feasible = _is_zero_spill_feasible(res, require_reg_count=True)
        # Real SM occupancy from measured register count!
        from .device_profiles import compute_occupancy

        eff_shmem = res.shmem_bytes if res.shmem_bytes is not None else v.shmem_bytes
        real_occ = compute_occupancy(profile, g.block_size, res.reg_count or v.est_vgprs, eff_shmem, g.warp_size)
        bd = (occupancy_bin(real_occ.occupancy), shmem_bin(eff_shmem), g.layout_class_bin())
        ent = ArchiveEntry(
            genome=g,
            feasible=feasible,
            eval_kind="hardware",
            fitness=res.gflops if feasible else -1e6,
            median_us=res.median_us,
            gflops=res.gflops,
            reg_count=res.reg_count or 0,
            shmem_bytes=res.shmem_bytes,
            stack_bytes=res.stack_bytes,
            nmse=res.nmse,
            occupancy=real_occ.occupancy,
            bd=bd,
            static_score=v.static_score,
        )
        local_arch.insert(rkey, ent)
        if archive.insert(rkey, ent) and archive_path is not None:
            archive.save(archive_path)
        return ent

    # 1. Evaluate exact Sandrune baseline first (counts as 1 eval of budget)
    t0 = time.time()
    base_entry = evaluate_on_hw(base_g, base_ver)
    if base_entry is None:
        raise RuntimeError("Baseline evaluation failed to produce an archive entry")
    base_eval_res = eval_cache[base_g.genome_id()][0]

    # 2. Pre-filter initial structured + GF(2) seed pool, select diverse high-score seeds across niches
    raw_seeds = [g for g in _seed_structured_candidates(profile, op, quant_type, m, n, k) if g.genome_id() != base_g.genome_id()]
    surviving_by_bd: Dict[Tuple[int, int, int], List[Tuple[KernelGenome, PrefilterVerdict]]] = {}
    for g in raw_seeds:
        prefilter_checked += 1
        v = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=True, surrogate=surrogate)
        if not v.passed:
            prefilter_rejected += 1
            continue
        bd = (occupancy_bin(v.occupancy.occupancy), shmem_bin(v.shmem_bytes), g.layout_class_bin())
        surviving_by_bd.setdefault(bd, []).append((g, v))

    # Explore top-4 highest-scoring niches across depths 0..2 before lower-ranked niches
    ranked_bds = sorted(
        surviving_by_bd.keys(),
        key=lambda b: max(x[1].static_score for x in surviving_by_bd[b]),
        reverse=True,
    )
    ranked_by_bd = {
        bd: sorted(
            surviving_by_bd[bd],
            key=lambda x: (x[1].static_score, x[0].warp_size, x[0].wn),
            reverse=True,
        )
        for bd in ranked_bds
    }
    top_bds = ranked_bds[:4]
    seed_queue: List[Tuple[KernelGenome, PrefilterVerdict]] = []
    for depth in range(3):
        tier = [ranked_by_bd[bd][depth] for bd in top_bds if depth < len(ranked_by_bd[bd])]
        tier.sort(key=lambda x: x[1].static_score, reverse=True)
        seed_queue.extend(tier)
    for bd in ranked_bds[4:]:
        seed_queue.append(ranked_by_bd[bd][0])

    # Evaluate diverse pre-filtered seeds up to ~55% of budget (leaving ~45% for mutation refinement)
    seed_limit = max(2, int(budget * 0.55))
    for g, v in seed_queue:
        if hw_evals_used >= seed_limit:
            break
        evaluate_on_hw(g, v)
    seed_best_ent = local_arch.best_entry(rkey, feasible_only=True) or local_arch.best_entry(rkey, feasible_only=False) or base_entry
    seed_phase_best_gf = seed_best_ent.gflops

    # 3. Constrained MAP-Elites mutation/crossover loop with UCB1 operator bandit & 3x surrogate UCB ranking
    attempts = 0
    best_seen_gf = seed_phase_best_gf
    while hw_evals_used < budget and attempts < budget * 12:
        pop = [e for e in local_arch.populated_entries(rkey) if e.feasible and e.eval_kind == "hardware"]
        if not pop:
            pop = local_arch.populated_entries(rkey)
        pop.sort(key=lambda e: e.fitness, reverse=True)

        # Over-generate a 3x proposal pool and rank by UCB surrogate score before spending a hardware eval
        pool_target = 3
        proposal_pool: List[Tuple[float, KernelGenome, PrefilterVerdict, str]] = []
        pool_sigs: set[str] = set()
        pool_tries = 0
        while len(proposal_pool) < pool_target and pool_tries < 12 and attempts < budget * 12:
            attempts += 1
            pool_tries += 1
            p1 = rng.choice(pop[:min(3, len(pop))]).genome if rng.random() < 0.75 else rng.choice(pop).genome
            chosen_op = op_bandit.select(rng, allowed=_allowed_operators_for_op(op))
            if len(pop) >= 2 and rng.random() < 0.3:
                p2 = rng.choice(pop).genome
                child = crossover(p1, p2, rng, profile)
                if rng.random() < 0.7:
                    child, chosen_op = mutate_with_operator(child, rng, profile, n_cols=n, operator=chosen_op)
            else:
                child, chosen_op = mutate_with_operator(p1, rng, profile, n_cols=n, operator=chosen_op)

            cid = child.genome_id()
            esig = _safe_exec_sig(child)
            if cid in eval_cache or esig in exec_sig_cache or esig in pool_sigs:
                neutral_dedup_skipped += 1
                op_bandit.update(chosen_op, 0.0, won=False)
                continue
            pool_sigs.add(esig)
            prefilter_checked += 1
            v = static_prefilter(child, profile, m=m, n=n, k=k, compile_spirv=True, surrogate=active_surrogate)
            if not v.passed:
                prefilter_rejected += 1
                op_bandit.update(chosen_op, 0.0, won=False)
                continue
            ucb_bonus = 0.0
            if active_surrogate.is_fitted and active_surrogate.cv_mse is not None:
                ucb_bonus = 0.5 * math.sqrt(max(0.0, active_surrogate.cv_mse) / max(1.0, float(active_surrogate.observation_count)))
            acq_score = (v.surrogate_score + ucb_bonus) if v.surrogate_score is not None else v.static_score
            proposal_pool.append((acq_score, child, v, chosen_op))

        if not proposal_pool:
            continue
        proposal_pool.sort(key=lambda item: item[0], reverse=True)
        _, best_child, best_v, best_op = proposal_pool[0]
        ent = evaluate_on_hw(best_child, best_v)
        if ent is not None and ent.feasible and ent.gflops > best_seen_gf:
            gain = (ent.gflops - best_seen_gf) / max(1e-6, best_seen_gf)
            best_seen_gf = ent.gflops
            op_bandit.update(best_op, max(0.01, gain), won=True)
        else:
            op_bandit.update(best_op, 0.0, won=False)

    me_best = local_arch.best_entry(rkey, feasible_only=True) or local_arch.best_entry(rkey, feasible_only=False) or base_entry
    me_em = emit_and_compile(me_best.genome, profile)
    me_abba: Optional[AbbaResult] = None
    if certify or me_best.genome.genome_id() != base_g.genome_id():
        me_abba = run_remote_abba(
            base_g, base_ver.emitted, me_best.genome, me_em,
            m=m, n=n, k=k, gpu_index=gpu_index, warmup=3, iters=iters, rounds=abba_rounds, seed=seed, profile=profile, **runner_args,
        )
    me_wall_s = time.time() - t0

    # 4. Equal-budget Random Search control with symmetric baseline slot & eligibility
    rnd_summary: Optional[Dict[str, Any]] = None
    if compare_random:
        rt0 = time.time()
        rnd_rng = random.Random(seed + 9991)
        rnd_evals = 0
        rnd_checked = 0
        rnd_seen = {base_g.genome_id()}
        rnd_best_g: KernelGenome = base_g
        rnd_best_res: EvalResult = base_eval_res
        rnd_best_em = base_ver.emitted
        rnd_best_feas = _is_zero_spill_feasible(base_eval_res, require_reg_count=False)

        # Equal budget: baseline (symmetric, eligible!) + (budget - 1) random valid SPIR-V candidates
        rnd_evals += 1
        max_attempts = budget * 16
        while rnd_evals < budget and rnd_checked < max_attempts:
            rnd_checked += 1
            rg = sample_random_genome(rnd_rng, profile, op, quant_type, m=m, n=n, k=k)
            rgid = rg.genome_id()
            if rgid in rnd_seen:
                continue
            rnd_seen.add(rgid)
            from .static_prefilter import _stage1_algebraic_invariants, compute_exact_shmem_bytes

            if _stage1_algebraic_invariants(rg, profile) is not None:
                continue
            if compute_exact_shmem_bytes(rg, profile) > profile.max_shmem_bytes:
                continue
            rem = emit_and_compile(rg, profile)
            if not rem.spirv_valid:
                continue
            rres = run_remote_eval(
                rg, rem, m=m, n=n, k=k, gpu_index=gpu_index,
                warmup=2, iters=iters, rounds=rounds, seed=seed, profile=profile, **runner_args,
            )
            rnd_evals += 1
            r_feas = _is_zero_spill_feasible(rres, require_reg_count=True)
            if r_feas and ((not rnd_best_feas) or rres.gflops > rnd_best_res.gflops):
                rnd_best_g = rg
                rnd_best_res = rres
                rnd_best_em = rem
                rnd_best_feas = True

        rnd_abba: Optional[AbbaResult] = None
        if rnd_best_g.genome_id() != base_g.genome_id():
            rnd_abba = run_remote_abba(
                base_g, base_ver.emitted, rnd_best_g, rnd_best_em,
                m=m, n=n, k=k, gpu_index=gpu_index, warmup=3, iters=iters, rounds=abba_rounds, seed=seed, profile=profile, **runner_args,
            )
        rnd_summary = {
            "completed": True,
            "evals_used": rnd_evals,
            "candidates_sampled": rnd_checked,
            "best_genome": rnd_best_g.to_dict(),
            "best_gflops": rnd_best_res.gflops,
            "best_median_us": rnd_best_res.median_us,
            "best_reg_count": rnd_best_res.reg_count,
            "best_stack_bytes": rnd_best_res.stack_bytes,
            "best_spill_count": rnd_best_res.spill_count,
            "abba_vs_baseline": asdict(rnd_abba) if rnd_abba else None,
            "wall_s": round(time.time() - rt0, 2),
        }

    receipt = {
        "regime": rkey,
        "device": profile.name,
        "op": op,
        "quant": quant_type,
        "eval_kind": "hardware",
        "eval_source": eval_source_str,
        "device_identity": {
            "profile_name": profile.name,
            "vendor": profile.vendor,
            "arch": profile.arch,
            "driver_backend": profile.driver_backend,
        },
        "budget": budget,
        "hw_evals_used": hw_evals_used,
        "prefilter_checked": prefilter_checked,
        "prefilter_rejected": prefilter_rejected,
        "neutral_dedup_skipped": neutral_dedup_skipped,
        "surrogate_fitted": active_surrogate.is_fitted,
        "surrogate_observations": active_surrogate.observation_count,
        "operator_bandit": op_bandit.to_dict(),
        "archive_niches": len(local_arch.populated_entries(rkey)),
        "seed_phase_best_gflops": seed_phase_best_gf,
        "mutation_phase_best_gflops": me_best.gflops,
        "baseline": base_entry.to_dict(),
        "map_elites_best": me_best.to_dict(),
        "map_elites_abba": asdict(me_abba) if me_abba else None,
        "random_search_control": rnd_summary,
        "wall_s": round(me_wall_s, 2),
    }
    archive.abba_receipts[rkey] = receipt
    return receipt
