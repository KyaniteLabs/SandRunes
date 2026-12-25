"""Constrained MAP-Elites archive and equal-budget Random Search control for Sandrune-Evolve."""
from __future__ import annotations

import json, math, random, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .device_profiles import DeviceProfile, compute_occupancy
from .gf2_layout import CuTeSwizzle, WarpLanePermGF2
from .glsl_emitter import emit_and_compile, executable_signature
from .hardware_eval import AbbaResult, EvalResult, get_remote_host, run_remote_abba, run_remote_eval
from .kernel_space import (
    KernelGenome, UCB1OperatorBandit, _allowed_operators_for_op, _valid_scalar_warp_tiles,
    baseline_genome, crossover, is_falsified_on_device, mutate_with_operator, sample_random_genome,
)
from .static_prefilter import (
    OnlineRidgeSurrogate, PrefilterVerdict, SpirvStaticFeatureExtractor,
    _stage1_algebraic_invariants, compute_exact_shmem_bytes, static_prefilter,
)

DEFAULT_ARCHIVE_PATH = Path(__file__).resolve().parent / "archive" / "map_elites_archive.json"
_CM1_BASE_TILES = (
    (128, 128, 128, 64, 64), (256, 128, 128, 64, 32), (256, 128, 128, 32, 64), (512, 128, 128, 32, 32),
    (256, 128, 64, 32, 32), (256, 64, 128, 32, 32), (128, 64, 64, 32, 32), (256, 64, 64, 16, 32),
    (256, 64, 64, 32, 16), (512, 64, 64, 16, 16), (128, 64, 32, 32, 16), (128, 64, 32, 16, 32),
    (256, 64, 32, 16, 16), (256, 128, 32, 16, 32), (256, 128, 32, 32, 16), (512, 128, 32, 16, 16),
    (128, 32, 32, 16, 16), (64, 64, 16, 32, 16), (128, 64, 16, 16, 16), (256, 128, 16, 16, 16),
    (128, 32, 16, 16, 16), (64, 32, 16, 16, 16),
)
_CM1_INTEL_TILES = ((512, 256, 128, 32, 32), (256, 128, 128, 32, 32), (256, 128, 64, 16, 32), (128, 64, 64, 16, 32), (64, 32, 32, 16, 16))
_EVAL_RANKS = {"hardware": 2, "replay": 1}

def occupancy_bin(occ: float) -> int:
    return 0 if occ < 0.25 else (1 if occ < 0.50 else (2 if occ < 0.75 else 3))

def shmem_bin(shmem_bytes: int) -> int:
    return 0 if shmem_bytes <= 2048 else (1 if shmem_bytes <= 16384 else (2 if shmem_bytes <= 32768 else 3))

@dataclass
class ArchiveEntry:
    genome: KernelGenome
    feasible: bool
    eval_kind: str
    fitness: float
    median_us: float
    gflops: float
    reg_count: Optional[int]
    shmem_bytes: Optional[int]
    stack_bytes: Optional[int]
    nmse: float
    occupancy: float
    bd: Tuple[int, int, int]
    static_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {"genome": self.genome.to_dict(), "feasible": self.feasible, "eval_kind": self.eval_kind, "fitness": self.fitness, "median_us": self.median_us, "gflops": self.gflops, "reg_count": self.reg_count, "shmem_bytes": self.shmem_bytes, "stack_bytes": self.stack_bytes, "nmse": self.nmse, "occupancy": self.occupancy, "bd": list(self.bd), "static_score": self.static_score}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchiveEntry":
        oi = lambda k: None if d.get(k) is None else int(d[k])
        return cls(KernelGenome.from_dict(d["genome"]), bool(d["feasible"]), str(d["eval_kind"]), float(d["fitness"]), float(d["median_us"]), float(d["gflops"]), oi("reg_count"), oi("shmem_bytes"), oi("stack_bytes"), float(d["nmse"]), float(d["occupancy"]), tuple(int(x) for x in d["bd"]), float(d["static_score"]))  # type: ignore[arg-type]

def regime_key(device: str, op: str, quant_type: str, m: int, n: int, k: int) -> str:
    return f"{device}|{op}|{quant_type}|{m}x{n}x{k}"

class ConstrainedMapElitesArchive:
    """Constrained MAP-Elites archive keyed by outer regime and 3D behavioral descriptor."""
    def __init__(self) -> None:
        self.regimes: Dict[str, Dict[str, ArchiveEntry]] = {}
        self.abba_receipts: Dict[str, Dict[str, Any]] = {}
    @staticmethod
    def _cell_key(bd: Tuple[int, int, int]) -> str:
        return f"{bd[0]},{bd[1]},{bd[2]}"
    @staticmethod
    def _eval_rank(eval_kind: str) -> int:
        return _EVAL_RANKS.get(eval_kind, 0)
    @staticmethod
    def _dominates(cand: ArchiveEntry, cur: ArchiveEntry) -> bool:
        if cand.feasible != cur.feasible:
            return cand.feasible
        cr, ur = _EVAL_RANKS.get(cand.eval_kind, 0), _EVAL_RANKS.get(cur.eval_kind, 0)
        if cr != ur:
            return cr > ur
        if abs(cand.fitness - cur.fitness) > 1e-6:
            return cand.fitness > cur.fitness
        for ca, ua in ((cand.reg_count, cur.reg_count), (cand.shmem_bytes, cur.shmem_bytes)):
            if ca is not None and ua is not None:
                if ca != ua:
                    return ca < ua
            elif ca != ua:
                return ca is not None
        return False
    def insert(self, rkey: str, entry: ArchiveEntry) -> bool:
        grid, ck = self.regimes.setdefault(rkey, {}), self._cell_key(entry.bd)
        cur = grid.get(ck)
        if cur is None or self._dominates(entry, cur):
            grid[ck] = entry
            return True
        return False
    def best_entry(self, rkey: str, feasible_only: bool = True) -> Optional[ArchiveEntry]:
        cands = [e for e in self.regimes.get(rkey, {}).values() if not feasible_only or e.feasible]
        return None if not cands else max(cands, key=lambda e: (int(e.feasible), self._eval_rank(e.eval_kind), e.fitness, -(e.reg_count if e.reg_count is not None else 10**9)))
    def populated_entries(self, rkey: str) -> List[ArchiveEntry]:
        return list(self.regimes.get(rkey, {}).values())
    def save(self, path: Path = DEFAULT_ARCHIVE_PATH) -> None:
        from ..sandrune_common import atomic_write_json
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "regimes": {rk: {ck: ent.to_dict() for ck, ent in grid.items()} for rk, grid in sorted(self.regimes.items())}, "abba_receipts": self.abba_receipts}
        atomic_write_json(path, payload, mode=0o644, ensure_ascii=False, sort_keys=True, indent=2, trailing_newline=False, refuse_symlink=True)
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

def _seed_structured_candidates(profile: DeviceProfile, op: str, quant_type: str, m: int, n: int, k: int) -> List[KernelGenome]:
    """Generate targeted structural & GF(2) seed proposals covering distinct MAP-Elites niches."""
    seeds: List[KernelGenome] = [baseline_genome(profile, op, quant_type, m, n, k)]

    def _kg(check: bool = True, **kw: Any) -> None:
        cand = KernelGenome(op=op, quant_type=quant_type, device_profile=profile.name, **kw)
        if not check or is_falsified_on_device(cand, profile) is None:
            seeds.append(cand)

    if op == "mul_mm_cm1" and profile.coopmat_support:
        tm, tn, tk, ws = profile.coopmat_m, profile.coopmat_n, profile.coopmat_k, profile.warp_size
        for bs, bm, bn, wm, wn in list(_CM1_BASE_TILES) + (list(_CM1_INTEL_TILES) if profile.is_intel else []):
            if (n <= 32 and bn > 32) or wm % tm or wn % tn or (bm // wm) * (bn // wn) != (bs // ws):
                continue
            for bk in (32, 64):
                if bk % tk:
                    continue
                for pad, alias in ((4, 0), (2, 1), (0, 1)):
                    for kun in (1, 0):
                        _kg(block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wmiter=2, tm=tm, tn=tn, tk=tk, shmem_pad=pad, b_row_major=1, stage_alias_buf_a=alias, f16acc=1, aligned=1, k_loop_unroll=kun, load_unroll=1, use_uvec4_q4k_a=0, origin="seeded")
        if not profile.is_agx:
            swz_b = CuTeSwizzle(1, 4, 4, 6, 7) if n >= 64 else None
            for bs, bm, bn, wm, wn in ((256, 128, 128, 64, 32), (512, 128, 128, 32, 32), (256, 64, 64, 32, 16)):
                if (n <= 32 and bn > 32) or wm % tm or wn % tn or (bm // wm) * (bn // wn) != (bs // ws):
                    continue
                _kg(False, block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=64, wm=wm, wn=wn, wmiter=2, tm=tm, tn=tn, tk=tk, shmem_pad=0, b_row_major=1, stage_alias_buf_a=1, f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=1, use_uvec4_q4k_a=0, swizzle_a=CuTeSwizzle(1, 3, 4, int(math.log2(bm)), 5), swizzle_b=swz_b if bn == 128 else None, origin="gf2_seed")
    elif op == "mul_mm_scalar":
        if profile.is_cpu:
            for bs in (8, 16):
                for bm, bn in ((32, 16), (32, 32), (64, 32)):
                    for wm, wn, wmiter, tm, tn in _valid_scalar_warp_tiles(bm, bn, bs, 8):
                        for pad in (0, 1):
                            swz = CuTeSwizzle(3, 0, 1, 5, 4) if pad == 0 else None
                            _kg(False, block_size=bs, warp_size=8, bm=bm, bn=bn, bk=32, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn, tk=1, shmem_pad=pad, b_row_major=0, stage_alias_buf_a=0, f16acc=0, aligned=1, swizzle_a=swz, swizzle_b=swz, origin="gf2_seed")
        else:
            ws_list = (16, 32) if profile.is_intel else (profile.warp_size,)
            bn_list = (16, 32) if n <= 32 else ((16, 32, 64) if n <= 64 else (32, 64, 128))
            bk_list = (32,) if quant_type in ("f16", "f32") else (32, 64)
            hw_simd = 16 if (profile.is_intel and not profile.coopmat_support) else profile.warp_size
            for bs in (32, 64, 128, 256, 512):
                if bs > profile.max_workgroup_size:
                    continue
                for ws in ws_list:
                    if bs % ws:
                        continue
                    for bm in (32, 64, 128):
                        for bn in bn_list:
                            if bs >= 512 and (bm * bn) < 4096:
                                continue
                            wts = [wt for wt in _valid_scalar_warp_tiles(bm, bn, bs, ws) if ((wt[0] * wt[1]) // ws) <= 32]
                            if not wts:
                                continue
                            def _wt_key(wt: Tuple[int, int, int, int, int]) -> Tuple[int, float, int, int, int, int]:
                                _wm, _wn, _wmi, _tm, _tn = wt
                                _wni = max(1, (_wm * _wn) // max(1, ws * _tm * _tn * _wmi))
                                _m_l = max(1, min(hw_simd, (_wm // max(1, _wmi)) // max(1, _tm)))
                                _m_sg, _n_sg = float(_m_l * _wmi * _tm), float(max(1, hw_simd // _m_l) * _wni * _tn)
                                return (_tm * _tn, round((2.0 * _m_sg * _n_sg) / max(1.0, _m_sg + _n_sg), 4), min(4, _m_l), -_wmi, _m_l, (_wm * _wn) // ws)
                            wts.sort(key=_wt_key, reverse=True)
                            for wm, wn, wmiter, tm, tn in wts[:4]:
                                for bk in bk_list:
                                    if bs < bk // 2:
                                        continue
                                    for pad, swz_flag in ((1, False), (2, False), (4, False), (0, True), (0, False)):
                                        swz_a = swz_b = None
                                        if swz_flag and not profile.is_agx:
                                            rba, rbb, cb = int(math.log2(bm)), int(math.log2(bn)), int(math.log2(bk // 2))
                                            b_swz = min(3, rba, rbb, cb)
                                            if b_swz >= 1:
                                                swz_a, swz_b = CuTeSwizzle(b_swz, 0, max(0, min(rba - b_swz, 1)), rba, cb), CuTeSwizzle(b_swz, 0, max(0, min(rbb - b_swz, 1)), rbb, cb)
                                        for kun in (1, 0):
                                            _kg(block_size=bs, warp_size=ws, bm=bm, bn=bn, bk=bk, wm=wm, wn=wn, wmiter=wmiter, tm=tm, tn=tn, tk=1, shmem_pad=pad, b_row_major=0, stage_alias_buf_a=0, f16acc=1 if profile.fp16_support else 0, aligned=1, k_loop_unroll=kun, load_unroll=1, swizzle_a=swz_a, swizzle_b=swz_b, origin="gf2_seed" if swz_flag else "seeded")
    else:
        ws, nc = profile.warp_size, max(1, min(8, n))
        lane_bits = 5 if ws == 32 else 4
        id_lp = WarpLanePermGF2.identity(lane_bits)
        if profile.is_agx:
            for reduc in ("hybrid", "shmem"):
                for sg_mult in (1, 2, 4):
                    for ku in (1, 2):
                        _kg(block_size=ws * sg_mult, warp_size=ws, num_rows=8, num_cols=nc, reduction=reduc, k_unroll=ku, use_hoist=0, q8_0_load_u32=1 if quant_type == "q8_0" else 0, lane_perm=id_lp, origin="agx_decode_seed")
        for reduc in (("subgroup_no_shmem", "hybrid", "shmem") if profile.is_agx else ("subgroup_no_shmem", "hybrid")):
            for sg_mult in (1, 2, 4):
                for rows in (1, 2, 3, 4, 6, 8):
                    for ku in (1, 2, 4):
                        for hoist in ((0, 1) if (quant_type == "q8_0" or profile.is_agx) else (1,)):
                            for u32_q8 in ((0, 1) if quant_type == "q8_0" else (0,)):
                                _kg(block_size=ws * sg_mult, warp_size=ws, num_rows=rows, num_cols=nc, reduction=reduc, k_unroll=ku, use_hoist=hoist, q8_0_load_u32=u32_q8, lane_perm=id_lp, origin="seeded")
        for s0, s1 in ((0, 2), (1, 3), (0, 3)):
            if s1 < lane_bits:
                _kg(False, block_size=ws * 2, warp_size=ws, num_rows=4, num_cols=nc, reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1, lane_perm=WarpLanePermGF2.xor_swap_groups(lane_bits, 1, s0, s1), origin="gf2_lane_seed")

    seen: set[str] = set()
    uniq: List[KernelGenome] = []
    for g in seeds:
        gid = g.genome_id()
        if gid not in seen:
            seen.add(gid)
            uniq.append(g)
    return uniq

def run_static_prefilter_sweep(
    archive: ConstrainedMapElitesArchive, profile: DeviceProfile, op: str, quant_type: str,
    m: int = 4096, n: int = 512, k: int = 14336, compile_spirv: bool = True,
    surrogate: Optional[OnlineRidgeSurrogate] = None,
) -> Dict[str, Any]:
    """Populate MAP-Elites static archive across a device/op/quant/shape regime."""
    seeds = _seed_structured_candidates(profile, op, quant_type, m, n, k)
    rkey = regime_key(profile.name, op, quant_type, m, n, k)
    passed = inserted = 0
    for g in seeds:
        v = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, surrogate=surrogate)
        if not v.passed:
            continue
        passed += 1
        ent = ArchiveEntry(g, True, "static", v.static_score, 0.0, 0.0, v.est_vgprs, v.shmem_bytes, 0, 0.0, v.occupancy.occupancy, (occupancy_bin(v.occupancy.occupancy), shmem_bin(v.shmem_bytes), g.layout_class_bin()), v.static_score)
        if archive.insert(rkey, ent):
            inserted += 1
    return {"regime": rkey, "total_candidates": len(seeds), "prefilter_passed": passed, "archive_cells": len(archive.populated_entries(rkey)), "new_elites": inserted}

def _is_zero_spill_feasible(res: EvalResult, *, require_reg_count: bool = True) -> bool:
    """Fail-closed hardware zero-spill feasibility across Vulkan drivers."""
    if not (res.ok and res.parity_ok and res.nan_inf == 0):
        return False
    if require_reg_count and (res.reg_count is None or res.reg_count <= 0):
        return False
    if (res.stack_bytes is not None and res.stack_bytes > 0) or (res.spill_count is not None and res.spill_count > 0):
        return False
    return (res.stack_bytes == 0 and res.spill_count in (None, 0)) or (res.spill_count == 0 and res.stack_bytes in (None, 0))

def run_evolution_campaign(
    archive: ConstrainedMapElitesArchive, profile: DeviceProfile, op: str, quant_type: str,
    m: int, n: int, k: int, budget: int = 16, gpu_index: int = 1, seed: int = 42,
    compare_random: bool = True, iters: int = 10, rounds: int = 5, abba_rounds: int = 11,
    archive_path: Optional[Path] = None, surrogate: Optional[OnlineRidgeSurrogate] = None,
    local_runner: Optional[Path] = None, max_vram_mib: Optional[float] = None,
    cold_pool_mib: int = 0, certify: bool = False,
) -> Dict[str, Any]:
    """Run Constrained MAP-Elites with GF(2) + static pre-filtering vs equal-budget Random Search."""
    rng, rkey = random.Random(seed), regime_key(profile.name, op, quant_type, m, n, k)
    base_g = baseline_genome(profile, op, quant_type, m, n, k)
    base_ver = static_prefilter(base_g, profile, m=m, n=n, k=k, compile_spirv=True, require_zero_spills=False)
    if not base_ver.passed or base_ver.emitted is None:
        raise RuntimeError(f"Baseline failed prefilter: {base_ver.reason}")
    eval_cache: Dict[str, Tuple[EvalResult, PrefilterVerdict]] = {}
    exec_sig_cache: Dict[str, Tuple[EvalResult, PrefilterVerdict]] = {}
    hw_evals_used = prefilter_checked = prefilter_rejected = neutral_dedup_skipped = 0
    active_surrogate = surrogate if surrogate is not None else OnlineRidgeSurrogate(min_observations=6, n_folds=5, seed=seed)
    op_bandit, local_arch = UCB1OperatorBandit(operators=_allowed_operators_for_op(op)), ConstrainedMapElitesArchive()
    eval_source_str = "native_vulkan" if local_runner else f"remote_ssh:{get_remote_host()}:gpu{gpu_index}"
    rargs = {"local_runner": local_runner, "max_vram_mib": max_vram_mib, "cold_pool_mib": cold_pool_mib} if (local_runner is not None or max_vram_mib is not None or cold_pool_mib) else {}
    def _safe_exec_sig(g: KernelGenome) -> str:
        try:
            return executable_signature(g, profile)
        except Exception:  # noqa: silent-swallow
            return g.genome_id()
    _run_eval = lambda g, em: run_remote_eval(g, em, m=m, n=n, k=k, gpu_index=gpu_index, warmup=2, iters=iters, rounds=rounds, seed=seed, profile=profile, **rargs)
    _run_abba = lambda cg, cem: run_remote_abba(base_g, base_ver.emitted, cg, cem, m=m, n=n, k=k, gpu_index=gpu_index, warmup=3, iters=iters, rounds=abba_rounds, seed=seed, profile=profile, **rargs)
    def evaluate_on_hw(g: KernelGenome, v: PrefilterVerdict) -> Optional[ArchiveEntry]:
        nonlocal hw_evals_used, neutral_dedup_skipped
        gid, esig = g.genome_id(), _safe_exec_sig(g)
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
            res = _run_eval(g, v.emitted)
            hw_evals_used += 1
            eval_cache[gid] = exec_sig_cache[esig] = (res, v)
            if res.ok and res.parity_ok and res.nan_inf == 0 and res.gflops > 0.0 and v.emitted.spv_path.is_file():
                try:
                    active_surrogate.add_observation(SpirvStaticFeatureExtractor.extract_vector(spv_bytes=v.emitted.spv_path.read_bytes(), genome=g), float(res.gflops))
                    active_surrogate.fit()
                except (OSError, ValueError):
                    pass
        feasible = _is_zero_spill_feasible(res, require_reg_count=True)
        eff_sh = res.shmem_bytes if res.shmem_bytes is not None else v.shmem_bytes
        occ = compute_occupancy(profile, g.block_size, res.reg_count or v.est_vgprs, eff_sh, g.warp_size)
        ent = ArchiveEntry(g, feasible, "hardware", res.gflops if feasible else -1e6, res.median_us, res.gflops, res.reg_count or 0, res.shmem_bytes, res.stack_bytes, res.nmse, occ.occupancy, (occupancy_bin(occ.occupancy), shmem_bin(eff_sh), g.layout_class_bin()), v.static_score)
        local_arch.insert(rkey, ent)
        if archive.insert(rkey, ent) and archive_path is not None:
            archive.save(archive_path)
        return ent
    t0 = time.time()
    base_entry = evaluate_on_hw(base_g, base_ver)
    if base_entry is None:
        raise RuntimeError("Baseline evaluation failed to produce an archive entry")
    base_eval_res = eval_cache[base_g.genome_id()][0]
    surv_bd: Dict[Tuple[int, int, int], List[Tuple[KernelGenome, PrefilterVerdict]]] = {}
    for g in _seed_structured_candidates(profile, op, quant_type, m, n, k):
        if g.genome_id() == base_g.genome_id():
            continue
        prefilter_checked += 1
        v = static_prefilter(g, profile, m=m, n=n, k=k, compile_spirv=True, surrogate=surrogate)
        if not v.passed:
            prefilter_rejected += 1
            continue
        surv_bd.setdefault((occupancy_bin(v.occupancy.occupancy), shmem_bin(v.shmem_bytes), g.layout_class_bin()), []).append((g, v))
    ranked_bds = sorted(surv_bd, key=lambda b: max(x[1].static_score for x in surv_bd[b]), reverse=True)
    ranked_by_bd = {bd: sorted(surv_bd[bd], key=lambda x: (x[1].static_score, x[0].warp_size, x[0].wn), reverse=True) for bd in ranked_bds}
    seed_queue = [it for depth in range(3) for it in sorted([ranked_by_bd[bd][depth] for bd in ranked_bds[:4] if depth < len(ranked_by_bd[bd])], key=lambda x: x[1].static_score, reverse=True)] + [ranked_by_bd[bd][0] for bd in ranked_bds[4:]]
    for g, v in seed_queue:
        if hw_evals_used >= max(2, int(budget * 0.55)):
            break
        evaluate_on_hw(g, v)
    seed_phase_best_gf = best_seen_gf = (local_arch.best_entry(rkey, feasible_only=True) or local_arch.best_entry(rkey, feasible_only=False) or base_entry).gflops
    attempts = 0
    while hw_evals_used < budget and attempts < budget * 12:
        pop = sorted([e for e in local_arch.populated_entries(rkey) if e.feasible and e.eval_kind == "hardware"] or local_arch.populated_entries(rkey), key=lambda e: e.fitness, reverse=True)
        proposal_pool: List[Tuple[float, KernelGenome, PrefilterVerdict, str]] = []
        pool_sigs, pool_tries = set(), 0
        while len(proposal_pool) < 3 and pool_tries < 12 and attempts < budget * 12:
            attempts, pool_tries = attempts + 1, pool_tries + 1
            p1 = rng.choice(pop[:min(3, len(pop))]).genome if rng.random() < 0.75 else rng.choice(pop).genome
            chosen_op = op_bandit.select(rng, allowed=_allowed_operators_for_op(op))
            if len(pop) >= 2 and rng.random() < 0.3:
                child = crossover(p1, rng.choice(pop).genome, rng, profile)
                if rng.random() < 0.7:
                    child, chosen_op = mutate_with_operator(child, rng, profile, n_cols=n, operator=chosen_op)
            else:
                child, chosen_op = mutate_with_operator(p1, rng, profile, n_cols=n, operator=chosen_op)
            cid, esig = child.genome_id(), _safe_exec_sig(child)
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
            ucb = 0.5 * math.sqrt(max(0.0, active_surrogate.cv_mse) / max(1.0, float(active_surrogate.observation_count))) if (active_surrogate.is_fitted and active_surrogate.cv_mse is not None) else 0.0
            proposal_pool.append(((v.surrogate_score + ucb) if v.surrogate_score is not None else v.static_score, child, v, chosen_op))
        if not proposal_pool:
            continue
        _, best_child, best_v, best_op = max(proposal_pool, key=lambda item: item[0])
        ent = evaluate_on_hw(best_child, best_v)
        if ent is not None and ent.feasible and ent.gflops > best_seen_gf:
            gain = (ent.gflops - best_seen_gf) / max(1e-6, best_seen_gf)
            best_seen_gf = ent.gflops
            op_bandit.update(best_op, max(0.01, gain), won=True)
        else:
            op_bandit.update(best_op, 0.0, won=False)
    me_best = local_arch.best_entry(rkey, feasible_only=True) or local_arch.best_entry(rkey, feasible_only=False) or base_entry
    me_abba: Optional[AbbaResult] = _run_abba(me_best.genome, emit_and_compile(me_best.genome, profile)) if (certify or me_best.genome.genome_id() != base_g.genome_id()) else None
    me_wall_s, rnd_summary = time.time() - t0, None
    if compare_random:
        rt0, rnd_rng, rnd_evals, rnd_checked = time.time(), random.Random(seed + 9991), 1, 0
        rnd_seen, rnd_best_g, rnd_best_res, rnd_best_em, rnd_best_feas = {base_g.genome_id()}, base_g, base_eval_res, base_ver.emitted, _is_zero_spill_feasible(base_eval_res, require_reg_count=False)
        while rnd_evals < budget and rnd_checked < budget * 16:
            rnd_checked += 1
            rg = sample_random_genome(rnd_rng, profile, op, quant_type, m=m, n=n, k=k)
            if rg.genome_id() in rnd_seen:
                continue
            rnd_seen.add(rg.genome_id())
            if _stage1_algebraic_invariants(rg, profile) is not None or compute_exact_shmem_bytes(rg, profile) > profile.max_shmem_bytes:
                continue
            rem = emit_and_compile(rg, profile)
            if not rem.spirv_valid:
                continue
            rres = _run_eval(rg, rem)
            rnd_evals += 1
            if _is_zero_spill_feasible(rres, require_reg_count=True) and ((not rnd_best_feas) or rres.gflops > rnd_best_res.gflops):
                rnd_best_g, rnd_best_res, rnd_best_em, rnd_best_feas = rg, rres, rem, True
        rnd_abba = _run_abba(rnd_best_g, rnd_best_em) if rnd_best_g.genome_id() != base_g.genome_id() else None
        rnd_summary = {"completed": True, "evals_used": rnd_evals, "candidates_sampled": rnd_checked, "best_genome": rnd_best_g.to_dict(), "best_gflops": rnd_best_res.gflops, "best_median_us": rnd_best_res.median_us, "best_reg_count": rnd_best_res.reg_count, "best_stack_bytes": rnd_best_res.stack_bytes, "best_spill_count": rnd_best_res.spill_count, "abba_vs_baseline": asdict(rnd_abba) if rnd_abba else None, "wall_s": round(time.time() - rt0, 2)}
    receipt = {"regime": rkey, "device": profile.name, "op": op, "quant": quant_type, "eval_kind": "hardware", "eval_source": eval_source_str, "device_identity": {"profile_name": profile.name, "vendor": profile.vendor, "arch": profile.arch, "driver_backend": profile.driver_backend}, "budget": budget, "hw_evals_used": hw_evals_used, "prefilter_checked": prefilter_checked, "prefilter_rejected": prefilter_rejected, "neutral_dedup_skipped": neutral_dedup_skipped, "surrogate_fitted": active_surrogate.is_fitted, "surrogate_observations": active_surrogate.observation_count, "operator_bandit": op_bandit.to_dict(), "archive_niches": len(local_arch.populated_entries(rkey)), "seed_phase_best_gflops": seed_phase_best_gf, "mutation_phase_best_gflops": me_best.gflops, "baseline": base_entry.to_dict(), "map_elites_best": me_best.to_dict(), "map_elites_abba": asdict(me_abba) if me_abba else None, "random_search_control": rnd_summary, "wall_s": round(me_wall_s, 2)}
    archive.abba_receipts[rkey] = receipt
    return receipt
