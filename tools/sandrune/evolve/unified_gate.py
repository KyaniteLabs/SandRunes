"""Unified verification + evolve gate integrating cert_checker, event_verifier, SOL-ExecBench roofline, and IslandEvolutionDB."""
from __future__ import annotations

import copy, hashlib, math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import sandrune_evolve
from ..verify_spirv import cert_checker, event_verifier
from .bootstrap import (
    _assert_all_finite_json, _is_valid_sha256_hex, _strict_dict, _validate_arbitration,
    canonical_json_dumps, verify_sealed_profile,
)
from .device_profiles import DeviceProfile
from .glsl_emitter import validate_matmul_spirv_semantics
from .kernel_space import KernelGenome
from .static_prefilter import PrefilterVerdict, static_prefilter

_DB_REQ_KEYS = frozenset({
    "capacity_per_island", "seed", "stagnation_threshold", "step", "island_names", "islands",
    "island_donor_inspirations", "slice_winners", "stagnation_counters", "last_reset_step",
    "rejected_log", "reset_history", "gpu_island", "cpu_island", "sealed_profile_sha256", "arbitration_routing",
})
_DB_OPT_KEYS = frozenset({"extra_islands", "sealed_profile"})
_CAND_REQ_FIELDS = frozenset({
    "candidate_id", "island", "shape_regime", "kernel_family", "metrics", "cert_status", "event_status",
    "compiler_ok", "numerical_pass", "spills", "max_allowed_spills", "non_regression_pass",
})
_HIST_ID_KEYS = ("before_ids", "preserved_slice_winner_ids", "reseeded_ids", "donor_inspiration_ids")

def _check(cond: bool, msg: str) -> None:
    if cond:
        raise ValueError(msg)

def _add_if(reasons: List[str], cond: bool, msg: str) -> None:
    if cond:
        reasons.append(msg)

def _strict_non_bool_number(val: Any, name: str) -> float:
    _check(type(val) not in (int, float), f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    _check(not math.isfinite(fval), f"{name} must be finite, got {val!r}")
    return fval

def _strict_int(val: Any, name: str) -> int:
    _check(type(val) is not int, f"{name} must be strict int, got {type(val).__name__}")
    return val

def _strict_bool(val: Any, name: str) -> bool:
    _check(type(val) is not bool, f"{name} must be strict bool, got {type(val).__name__}")
    return val

def _strict_str(val: Any, name: str) -> str:
    _check(type(val) is not str or not val.strip(), f"{name} must be a non-empty str")
    return val

def _strict_list(val: Any, name: str) -> list:
    _check(type(val) is not list, f"{name} must be a list, got {type(val).__name__}")
    return val

@dataclass(frozen=True)
class SOLScore:
    """NVIDIA SOL-ExecBench roofline score breakdown."""
    measured_us: float
    bytes_moved: float
    flops: float
    mem_bound_us: float
    compute_bound_us: float
    roofline_us: float
    sol_ratio: float
    sol_pct: float
    bound_regime: str
    headroom_pct: float

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        _assert_all_finite_json(out, "SOLScore")
        return out

def compute_sol_score(measured_us: float, bytes_moved: float, flops: float, profile: DeviceProfile) -> SOLScore:
    """Compute NVIDIA SOL-ExecBench Speed-of-Light roofline score."""
    m_us = _strict_non_bool_number(measured_us, "measured_us")
    b_moved = _strict_non_bool_number(bytes_moved, "bytes_moved")
    n_flops = _strict_non_bool_number(flops, "flops")
    pk_bw = _strict_non_bool_number(profile.peak_bw_gbs, "profile.peak_bw_gbs")
    pk_tf = _strict_non_bool_number(profile.peak_fp16_tflops, "profile.peak_fp16_tflops")
    _check(m_us <= 0.0, f"measured_us must be > 0, got {m_us}")
    _check(b_moved < 0.0, f"bytes_moved must be >= 0, got {b_moved}")
    _check(n_flops < 0.0, f"flops must be >= 0, got {n_flops}")
    _check(b_moved == 0.0 and n_flops == 0.0, "At least one of bytes_moved or flops must be > 0")
    _check(pk_bw <= 0.0, f"profile.peak_bw_gbs must be > 0, got {pk_bw}")
    _check(pk_tf <= 0.0, f"profile.peak_fp16_tflops must be > 0, got {pk_tf}")
    bw_scale, tf_scale = pk_bw * 1e3, pk_tf * 1e6
    _check(not math.isfinite(bw_scale) or bw_scale <= 0.0, "profile.peak_bw_gbs scale must be finite and > 0")
    _check(not math.isfinite(tf_scale) or tf_scale <= 0.0, "profile.peak_fp16_tflops scale must be finite and > 0")
    mem_us, comp_us = b_moved / bw_scale, n_flops / tf_scale
    _check(not math.isfinite(mem_us) or not math.isfinite(comp_us), "mem_bound_us and compute_bound_us must be finite")
    roof_us = max(mem_us, comp_us)
    _check(not math.isfinite(roof_us) or roof_us <= 0.0, "roofline_us must be finite and > 0")
    sol_ratio = roof_us / m_us
    _check(not math.isfinite(sol_ratio) or sol_ratio <= 0.0, "sol_ratio must be finite and > 0")
    sol_pct, headroom = sol_ratio * 100.0, max(0.0, (1.0 - sol_ratio) * 100.0)
    _check(not math.isfinite(sol_pct) or not math.isfinite(headroom), "sol_pct and headroom_pct must be finite")
    return SOLScore(m_us, b_moved, n_flops, mem_us, comp_us, roof_us, sol_ratio, sol_pct, "memory_bound" if mem_us >= comp_us else "compute_bound", headroom)

def _expected_bootstrap_extra_islands(gpu_prof: DeviceProfile, cpu_prof: DeviceProfile) -> Dict[str, Dict[str, Any]]:
    extra: Dict[str, Dict[str, Any]] = {}
    if not gpu_prof.is_cpu:
        extra[gpu_prof.name] = {"focus": f"Zero-knowledge GPU island ({gpu_prof.arch})", "target_backend": gpu_prof.name, "default_max_spills": 0}
    extra[cpu_prof.name] = {"focus": f"CPU fallback island ({cpu_prof.name} Q1_0/TQ1_0 + SKVP)", "target_backend": cpu_prof.name, "default_max_spills": 0}
    return extra

class BootstrapEligibilityGate(sandrune_evolve.EligibilityGate):
    """Fail-closed EligibilityGate extended to unseen-chip and cpu_neon/cpu_avx2 islands."""
    def __init__(self, extra_islands: Optional[Mapping[str, Mapping[str, Any]]] = None) -> None:
        self.island_specs: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in sandrune_evolve.ISLAND_SPECS.items()}
        for k, spec in (extra_islands or {}).items():
            _check(type(k) is not str or not k.strip(), f"Invalid extra island name: {k!r}")
            self.island_specs[k] = dict(spec)

    def evaluate(self, candidate: sandrune_evolve.Candidate) -> sandrune_evolve.GateDecision:
        if candidate.island in sandrune_evolve.ISLAND_SPECS:
            return super().evaluate(candidate)
        reasons: List[str] = []
        _add_if(reasons, not candidate.candidate_id, "missing_candidate_id")
        _add_if(reasons, candidate.island not in self.island_specs, f"unknown_island:{candidate.island}")
        _add_if(reasons, not candidate.shape_regime, "missing_shape_regime")
        _add_if(reasons, not candidate.kernel_family, "missing_kernel_family")
        _add_if(reasons, candidate.cert_status != "proved", f"cert_status_not_proved:{candidate.cert_status}")
        _add_if(reasons, candidate.event_status != "proved", f"event_status_not_proved:{candidate.event_status}")
        for attr, err in (("compiler_ok", "compiler_failed"), ("numerical_pass", "numerical_failed"), ("non_regression_pass", "non_regression_failed")):
            _add_if(reasons, getattr(candidate, attr) is not True, err)
        if type(candidate.spills) is not int or candidate.spills < 0:
            reasons.append(f"invalid_spills:{candidate.spills}")
        elif type(candidate.max_allowed_spills) is not int or candidate.max_allowed_spills < 0:
            reasons.append(f"invalid_max_allowed_spills:{candidate.max_allowed_spills}")
        elif candidate.spills > candidate.max_allowed_spills:
            reasons.append(f"spills_exceeded:{candidate.spills}>{candidate.max_allowed_spills}")
        for key, err in (("island_score", "invalid_island_score"), ("aggregate_score", "invalid_aggregate_score")):
            sv = candidate.metrics.get(key)
            _add_if(reasons, type(sv) not in (int, float) or not math.isfinite(float(sv)) or float(sv) <= 0.0, err)
        return sandrune_evolve.GateDecision(candidate.candidate_id, candidate.island, candidate.shape_regime, len(reasons) == 0, tuple(reasons))

class BootstrapIslandEvolutionDB(sandrune_evolve.IslandEvolutionDB):
    """IslandEvolutionDB supporting the 5 base islands plus sealed unseen-chip and CPU fallback islands."""
    def __init__(self, extra_islands: Optional[Mapping[str, Mapping[str, Any]]] = None, capacity_per_island: int = 5, seed: int = 20261213, stagnation_threshold: int = 4) -> None:
        gate = BootstrapEligibilityGate(extra_islands=extra_islands)
        super().__init__(capacity_per_island=capacity_per_island, seed=seed, stagnation_threshold=stagnation_threshold, gate=gate)
        self.island_specs: Dict[str, Dict[str, Any]] = dict(gate.island_specs)
        self.island_names: Tuple[str, ...] = tuple(sandrune_evolve.ISLANDS) + tuple(isl for isl in self.island_specs if isl not in sandrune_evolve.ISLAND_SPECS)
        for isl in self.island_names:
            self.islands.setdefault(isl, [])
            self.island_donor_inspirations.setdefault(isl, [])
            self.stagnation_counters.setdefault(isl, 0)
            self._last_reset_step.setdefault(isl, -1)
        self.arbitration_routing: Dict[str, Any] = {}
        self.gpu_island: Optional[str] = None
        self.cpu_island: Optional[str] = None
        self.sealed_profile_sha256: Optional[str] = None
        self.sealed_profile: Optional[Dict[str, Any]] = None

    @property
    def total_capacity(self) -> int:
        return len(self.island_names) * self.capacity_per_island
    def sample_parent(self, island: Optional[str] = None, temperature: float = 12.0, num_inspirations: int = 2) -> sandrune_evolve.ParentSample:
        populated = [isl for isl in self.island_names if self.islands[isl]]
        _check(not populated, "Cannot sample parent from an empty BootstrapIslandEvolutionDB")
        target = island if island is not None else self._choose_island(populated)
        pop = self.islands[target]
        _check(not pop, f"Island {target!r} has no eligible programs")
        parent = self._softmax_choice(pop, temperature=temperature)
        pool = [c for c in pop if c.candidate_id != parent.candidate_id]
        seen = {parent.candidate_id, *(c.candidate_id for c in pool)}
        if len(pool) < num_inspirations:
            for d in self.island_donor_inspirations.get(target, []):
                if d.candidate_id not in seen:
                    pool.append(d)
                    seen.add(d.candidate_id)
        if len(pool) < num_inspirations:
            pool.extend(sorted((c for isl in self.island_names if isl != target for c in self.islands[isl] if c.candidate_id not in seen), key=sandrune_evolve._candidate_rank_key, reverse=True))
        diag = {"target_island": target, "island_focus": self.island_specs[target]["focus"], "parent_score": parent.island_score, "parent_spills": parent.spills, "max_allowed_spills": parent.max_allowed_spills, "parent_diagnostics": dict(parent.diagnostics), "known_slices_on_island": sorted(shape for (isl, shape) in self.slice_winners if isl == target), "stagnation_counter": self.stagnation_counters[target], "recent_island_rejections": [r.to_dict() for r in self.rejected_log if r.island == target][-3:]}
        return sandrune_evolve.ParentSample(target, parent, tuple(pool[:num_inspirations]), diag)
    def _sync_slice_winners_for_island(self, island: str) -> None:
        for key in [k for k in self.slice_winners if k[0] == island]:
            del self.slice_winners[key]
        for cand in self.islands[island]:
            if cand.island == island and sandrune_evolve._is_better_for_slice(cand, self.slice_winners.get(cand.slice_key)):
                self.slice_winners[cand.slice_key] = cand
    def _insert_into_island(self, island: str, candidate: sandrune_evolve.Candidate) -> None:
        super()._insert_into_island(island, candidate)
        self._sync_slice_winners_for_island(island)
    def reset_island(self, island: str, reason: str = "stagnant_or_worst") -> Dict[str, Any]:
        _check(island not in self.island_specs, f"Unknown island: {island}")
        before_ids = [c.candidate_id for c in self.islands[island]]
        preserved = sorted((c for (isl, _), c in sorted(self.slice_winners.items()) if isl == island and self.gate.evaluate(c).eligible), key=sandrune_evolve._candidate_rank_key, reverse=True)
        reseeded = preserved[: self.capacity_per_island]
        seen_ids, donors = {c.candidate_id for c in reseeded}, []
        for elite in sorted((c for (isl, _), c in self.slice_winners.items() if isl != island and self.gate.evaluate(c).eligible), key=sandrune_evolve._candidate_rank_key, reverse=True):
            if elite.candidate_id not in seen_ids:
                donors.append(elite)
                seen_ids.add(elite.candidate_id)
                if len(donors) >= 3:
                    break
        self.islands[island] = reseeded
        self._sync_slice_winners_for_island(island)
        self.island_donor_inspirations[island], self.stagnation_counters[island], self._last_reset_step[island] = donors, 0, self._step
        event = {"step": self._step, "island": island, "reason": reason, "before_ids": before_ids, "preserved_slice_winner_ids": [c.candidate_id for c in preserved], "reseeded_ids": [c.candidate_id for c in reseeded], "donor_inspiration_ids": [c.candidate_id for c in donors]}
        self.reset_history.append(event)
        return event
    def reset_stagnant_or_worst_island(self) -> Optional[Dict[str, Any]]:
        stagnant = [isl for isl in self.island_names if self.islands[isl] and self.stagnation_counters[isl] >= self.stagnation_threshold]
        if stagnant:
            return self.reset_island(max(stagnant, key=lambda i: (self.stagnation_counters[i], -self.island_mean_score(i))), reason="stagnation_threshold_exceeded")
        populated = [isl for isl in self.island_names if self.islands[isl]]
        return None if not populated else self.reset_island(min(populated, key=lambda i: (self.island_mean_score(i), self._last_reset_step[i], i)), reason="worst_island_mean_score")
    def retained_candidates(self) -> List[sandrune_evolve.Candidate]:
        return [c for isl in self.island_names for c in self.islands[isl]]
    def recovered_slice_keys(self) -> set[Tuple[str, str]]:
        return {c.slice_key for isl in self.island_names for c in self.islands[isl] if c.island == isl}
    def to_dict(self) -> Dict[str, Any]:
        d = {"capacity_per_island": self.capacity_per_island, "seed": self.seed, "stagnation_threshold": self.stagnation_threshold, "step": self._step, "island_names": list(self.island_names), "extra_islands": {isl: dict(self.island_specs[isl]) for isl in self.island_names if isl not in sandrune_evolve.ISLAND_SPECS}, "islands": {isl: [c.to_dict() for c in self.islands[isl]] for isl in self.island_names}, "island_donor_inspirations": {isl: [c.to_dict() for c in self.island_donor_inspirations[isl]] for isl in self.island_names}, "slice_winners": [{"island": isl, "shape_regime": shape, "candidate": cand.to_dict()} for (isl, shape), cand in sorted(self.slice_winners.items())], "stagnation_counters": dict(self.stagnation_counters), "last_reset_step": dict(self._last_reset_step), "rejected_log": [r.to_dict() for r in self.rejected_log], "reset_history": list(self.reset_history), "gpu_island": self.gpu_island, "cpu_island": self.cpu_island, "sealed_profile_sha256": self.sealed_profile_sha256, "sealed_profile": copy.deepcopy(self.sealed_profile) if self.sealed_profile is not None else None, "arbitration_routing": dict(self.arbitration_routing)}
        _assert_all_finite_json(d, "BootstrapIslandEvolutionDB")
        return d
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BootstrapIslandEvolutionDB":
        _check(not isinstance(data, Mapping), f"BootstrapIslandEvolutionDB must be a mapping, got {type(data).__name__}")
        obj = dict(data)
        _assert_all_finite_json(obj, "BootstrapIslandEvolutionDB")
        _check(bool(_DB_REQ_KEYS - set(obj)) or bool(set(obj) - (_DB_REQ_KEYS | _DB_OPT_KEYS)), "BootstrapIslandEvolutionDB keys mismatch")
        cap, seed, stag_t, step = (_strict_int(obj[k], k) for k in ("capacity_per_island", "seed", "stagnation_threshold", "step"))
        _check(cap < 1 or stag_t < 1 or step < 0, f"Invalid DB bounds: capacity={cap}, stagnation_threshold={stag_t}, step={step}")
        island_names = [_strict_str(nm, f"island_names[{i}]") for i, nm in enumerate(_strict_list(obj["island_names"], "island_names"))]
        seen_names, static_set = set(island_names), set(sandrune_evolve.ISLANDS)
        _check(len(seen_names) != len(island_names) or not static_set.issubset(seen_names), "Invalid or incomplete island_names")
        gpu_isl = None if obj["gpu_island"] is None else _strict_str(obj["gpu_island"], "gpu_island")
        cpu_isl = None if obj["cpu_island"] is None else _strict_str(obj["cpu_island"], "cpu_island")
        _check((gpu_isl is not None and gpu_isl not in seen_names) or (cpu_isl is not None and cpu_isl not in seen_names), "gpu_island/cpu_island not in island_names")
        sealed_sha = None if obj["sealed_profile_sha256"] is None else _strict_str(obj["sealed_profile_sha256"], "sealed_profile_sha256")
        _check(sealed_sha is not None and not _is_valid_sha256_hex(sealed_sha), "sealed_profile_sha256 must be 64 lowercase hex characters")
        islands_obj, donors_obj, stag_obj, reset_obj, arb_obj = (_strict_dict(obj[k], k) for k in ("islands", "island_donor_inspirations", "stagnation_counters", "last_reset_step", "arbitration_routing"))
        raw_winners, raw_rej, raw_hist = (_strict_list(obj[k], k) for k in ("slice_winners", "rejected_log", "reset_history"))
        extra_map = _strict_dict(obj["extra_islands"], "extra_islands") if obj.get("extra_islands") is not None else None
        sealed_prof_obj = obj.get("sealed_profile")
        has_nonstatic = any(k not in static_set for m in (seen_names, islands_obj, donors_obj, stag_obj, reset_obj) for k in m) or any(isinstance(e, Mapping) and type(e.get("island")) is str and e.get("island") not in static_set for e in (*raw_winners, *raw_hist))
        is_sealed = any(x is not None for x in (sealed_prof_obj, sealed_sha, gpu_isl, cpu_isl)) or bool(arb_obj) or bool(extra_map) or has_nonstatic
        sealed_copy, extra_islands = None, {}
        if is_sealed:
            _check(sealed_prof_obj is None, "Sealed bootstrap archive missing sealed_profile")
            v_gpu, v_cpu, _, exp_arb = verify_sealed_profile(sealed_prof_obj)
            sealed_copy = copy.deepcopy(dict(sealed_prof_obj))
            _check(sealed_sha != sealed_prof_obj["profile_sha256"] or cpu_isl != v_cpu.name or (v_gpu.is_cpu and gpu_isl is not None) or (not v_gpu.is_cpu and gpu_isl != v_gpu.name), "Sealed bootstrap archive metadata mismatch")
            _validate_arbitration(arb_obj)
            _check(arb_obj != exp_arb, "arbitration_routing inconsistent with sealed_profile")
            exp_extra = _expected_bootstrap_extra_islands(v_gpu, v_cpu)
            _check(extra_map is None or set(extra_map) != set(exp_extra), "Sealed bootstrap archive missing or mismatched extra_islands")
            for isl, exp_spec in exp_extra.items():
                spec = _strict_dict(extra_map[isl], f"extra_islands[{isl!r}]")
                _check(set(spec) != {"focus", "target_backend", "default_max_spills"} or spec != exp_spec or _strict_int(spec["default_max_spills"], "default_max_spills") < 0, f"extra_islands[{isl!r}] mismatch")
                _strict_str(spec["focus"], "focus")
                _strict_str(spec["target_backend"], "target_backend")
            extra_islands = {k: dict(v) for k, v in exp_extra.items()}
            _check(seen_names != (static_set | set(exp_extra)), "island_names mismatch canonical sealed islands")
        else:
            _check(seen_names != static_set, "island_names mismatch canonical static islands")
        db = cls(extra_islands=extra_islands, capacity_per_island=cap, seed=seed, stagnation_threshold=stag_t)
        _check(list(db.island_names) != island_names, "island_names order/membership mismatch")
        db._step, db.gpu_island, db.cpu_island, db.sealed_profile_sha256, db.sealed_profile, db.arbitration_routing = step, gpu_isl, cpu_isl, sealed_sha, sealed_copy, copy.deepcopy(arb_obj)
        cand_all, reg_set = set(sandrune_evolve.Candidate.__dataclass_fields__), set(db.island_names)
        def _parse_cand(raw_item: Any, ctx: str) -> sandrune_evolve.Candidate:
            cobj = _strict_dict(raw_item, ctx)
            _check(not _CAND_REQ_FIELDS.issubset(cobj) or bool(set(cobj) - cand_all), f"{ctx} fields mismatch")
            cand = sandrune_evolve.Candidate.from_dict(cobj)
            for f in ("candidate_id", "island", "shape_regime", "kernel_family", "cert_status", "event_status"):
                _strict_str(getattr(cand, f), f"{ctx}.{f}")
            _check(cand.spills < 0 or cand.max_allowed_spills < 0, f"{ctx} negative spill count")
            return cand
        for mname, mobj in (("islands", islands_obj), ("island_donor_inspirations", donors_obj), ("stagnation_counters", stag_obj), ("last_reset_step", reset_obj)):
            _check(set(mobj) != reg_set, f"{mname} keys mismatch registered islands")
        for isl in db.island_names:
            raw_list = _strict_list(islands_obj[isl], f"islands[{isl!r}]")
            _check(len(raw_list) > db.capacity_per_island, f"islands[{isl!r}] exceeds capacity")
            checked, seen_cids = [], set()
            for idx, item in enumerate(raw_list):
                cand = _parse_cand(item, f"islands[{isl!r}][{idx}]")
                _check(cand.island != isl or cand.candidate_id in seen_cids or not db.gate.evaluate(cand).eligible, f"Invalid/duplicate/ineligible candidate {cand.candidate_id!r} in {isl!r}")
                seen_cids.add(cand.candidate_id)
                checked.append(cand)
            db.islands[isl] = checked
            db.island_donor_inspirations[isl] = []
            for idx, item in enumerate(_strict_list(donors_obj[isl], f"island_donor_inspirations[{isl!r}]")):
                cand = _parse_cand(item, f"island_donor_inspirations[{isl!r}][{idx}]")
                _check(cand.island not in reg_set or not db.gate.evaluate(cand).eligible, f"Ineligible donor {cand.candidate_id!r} in {isl!r}")
                db.island_donor_inspirations[isl].append(cand)
            sc, lrs = _strict_int(stag_obj[isl], "stagnation_counters"), _strict_int(reset_obj[isl], "last_reset_step")
            _check(sc < 0 or lrs < -1 or lrs > step, f"Invalid counter bounds for island {isl!r}")
            db.stagnation_counters[isl], db._last_reset_step[isl] = sc, lrs
        for idx, entry in enumerate(raw_winners):
            eobj = _strict_dict(entry, f"slice_winners[{idx}]")
            _check(set(eobj) != {"island", "shape_regime", "candidate"}, f"slice_winners[{idx}] keys mismatch")
            w_isl, w_shape, cand = _strict_str(eobj["island"], "island"), _strict_str(eobj["shape_regime"], "shape_regime"), _parse_cand(eobj["candidate"], f"slice_winners[{idx}].candidate")
            _check(w_isl not in reg_set or cand.island != w_isl or cand.shape_regime != w_shape or not db.gate.evaluate(cand).eligible or (w_isl, w_shape) in db.slice_winners, f"Invalid or duplicate slice_winners[{idx}]")
            db.slice_winners[(w_isl, w_shape)] = cand
        exp_winners: Dict[Tuple[str, str], sandrune_evolve.Candidate] = {}
        for isl in db.island_names:
            for cand in db.islands[isl]:
                if sandrune_evolve._is_better_for_slice(cand, exp_winners.get(cand.slice_key)):
                    exp_winners[cand.slice_key] = cand
        _check(set(db.slice_winners) != set(exp_winners), "slice_winners keys inconsistent with retained candidates")
        for key, exp_c in exp_winners.items():
            _check(canonical_json_dumps(db.slice_winners[key].to_dict()) != canonical_json_dumps(exp_c.to_dict()), f"slice_winners[{key!r}] inconsistent with best retained candidate")
        dec_req = {"candidate_id", "island", "shape_regime", "eligible"}
        for idx, r_item in enumerate(raw_rej):
            robj = _strict_dict(r_item, f"rejected_log[{idx}]")
            _check(not dec_req.issubset(robj) or bool(set(robj) - (dec_req | {"reasons"})) or any(type(robj[k]) is not str for k in ("candidate_id", "island", "shape_regime")) or _strict_bool(robj["eligible"], "eligible") is not False, f"rejected_log[{idx}] invalid")
            r_list = _strict_list(robj.get("reasons"), f"rejected_log[{idx}].reasons")
            _check(not r_list, f"rejected_log[{idx}].reasons must be non-empty")
            for r_i, r_val in enumerate(r_list):
                _strict_str(r_val, f"rejected_log[{idx}].reasons[{r_i}]")
            db.rejected_log.append(sandrune_evolve.GateDecision.from_dict(robj))
        hist_keys = {"step", "island", "reason", *_HIST_ID_KEYS}
        for idx, h_item in enumerate(raw_hist):
            hobj = _strict_dict(h_item, f"reset_history[{idx}]")
            _check(set(hobj) != hist_keys, f"reset_history[{idx}] keys mismatch")
            h_step, h_isl = _strict_int(hobj["step"], "step"), _strict_str(hobj["island"], "island")
            _check(h_step < 0 or h_step > step or h_isl not in reg_set, f"reset_history[{idx}] out-of-range")
            db.reset_history.append({"step": h_step, "island": h_isl, "reason": _strict_str(hobj["reason"], "reason"), **{lk: [_strict_str(cid, lk) for cid in _strict_list(hobj[lk], lk)] for lk in _HIST_ID_KEYS}})
        return db

@dataclass(frozen=True)
class AdmissionVerdict:
    """Fail-closed unified admission verdict combining cert, event trace, spills, non-regression, and SOL."""
    admitted: bool
    candidate_id: str
    island: str
    shape_regime: str
    reasons: Tuple[str, ...]
    cert_status: str
    event_status: str
    prefilter_passed: Optional[bool]
    sol_score: Optional[SOLScore]
    candidate: Optional[sandrune_evolve.Candidate]
    gate_decision: Optional[sandrune_evolve.GateDecision]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "admitted": self.admitted, "candidate_id": self.candidate_id, "island": self.island,
            "shape_regime": self.shape_regime, "reasons": list(self.reasons),
            "cert_status": self.cert_status, "event_status": self.event_status, "prefilter_passed": self.prefilter_passed,
            "sol_score": None if self.sol_score is None else self.sol_score.to_dict(),
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
            "gate_decision": None if self.gate_decision is None else self.gate_decision.to_dict(),
        }
        _assert_all_finite_json(out, "AdmissionVerdict")
        return out

def admit_evolved_candidate(
    *, candidate_id: str, island: str, shape_regime: str, kernel_family: str,
    profile: DeviceProfile, cert: Any, trace: Any, measured_us: float, bytes_moved: float, flops: float,
    baseline_us: Optional[float] = None, spills: int = 0, max_allowed_spills: int = 0,
    compiler_ok: bool = False, numerical_pass: bool = False, non_regression_pass: bool = False,
    bindings: Optional[cert_checker.ArtifactBindings] = None, expected_cert_profile: Optional[str] = None,
    event_cert: Optional[Dict[str, Any]] = None, genome: Optional[KernelGenome] = None,
    m: int = 4096, n: int = 512, k: int = 14336, compile_spirv: bool = False,
    regression_tolerance: float = 0.0, gate: Optional[sandrune_evolve.EligibilityGate] = None,
    lineage: Optional[Dict[str, Any]] = None, diagnostics: Optional[Dict[str, Any]] = None,
) -> AdmissionVerdict:
    """Fail-closed candidate admission gate combining cert, event trace, spills, non-regression, and SOL."""
    reasons: List[str] = []
    def _try_str(val: Any, name: str) -> str:
        try:
            return _strict_str(val, name)
        except ValueError as exc:
            reasons.append(f"invalid_{name}:{exc}")
            return ""
    cid, isl, s_reg, k_fam = _try_str(candidate_id, "candidate_id"), _try_str(island, "island"), _try_str(shape_regime, "shape_regime"), _try_str(kernel_family, "kernel_family")
    island_bound_ok = not (isl and isl != profile.name)
    _add_if(reasons, not island_bound_ok, f"island_profile_mismatch:{isl}!={profile.name}")
    cert_status = "failed"
    try:
        cv = cert_checker.verify_certificate(cert, bindings=bindings, expected_profile=expected_cert_profile)
        cert_status = cv.status or "failed"
        _add_if(reasons, not cv.ok, f"cert_rejected:{','.join(cv.rejection_codes) or 'check_failed'}")
        _add_if(reasons, cv.status != "proved", f"cert_status_not_proved:{cv.status}")
    except Exception as exc:
        reasons.append(f"cert_exception:{exc}")
    event_status, trace_obj = "failed", None
    try:
        trace_obj = trace if isinstance(trace, event_verifier.KernelTrace) else (event_verifier.KernelTrace.from_dict(dict(trace)) if isinstance(trace, Mapping) else None)
        if trace_obj is None:
            raise TypeError(f"Unsupported trace type: {type(trace).__name__}")
        ev_res = event_verifier.verify_trace(trace_obj)
        event_status = ev_res.verdict
        _add_if(reasons, not (ev_res.holds_par_eq and ev_res.issues_with_eq), "event_dual_path_parity_failed")
        _add_if(reasons, ev_res.verdict != "proved", f"event_not_proved:{ev_res.verdict}:{','.join(dict.fromkeys(iss.code for iss in ev_res.issues)) or ev_res.verdict}")
    except Exception as exc:
        reasons.append(f"event_exception:{exc}")
    cert_arts = cert.get("artifacts") if isinstance(cert, Mapping) else None
    if isinstance(cert_arts, Mapping):
        for fld in ("baseline_spv_sha256", "canonical_spec_sha256"):
            _add_if(reasons, not _is_valid_sha256_hex(cert_arts.get(fld)), f"ERR_CERT_{fld.upper()}_MALFORMED")
    if trace_obj is not None:
        t_spv = trace_obj.spv_sha256
        if t_spv is None or (type(t_spv) is str and not t_spv.strip()):
            reasons.append("ERR_MISSING_TRACE_SPV_SHA256")
        elif not _is_valid_sha256_hex(t_spv):
            reasons.append("ERR_TRACE_SPV_SHA256_MALFORMED")
        else:
            if isinstance(cert, Mapping):
                c_spv = cert_arts.get("candidate_spv_sha256") if isinstance(cert_arts, Mapping) else None
                _add_if(reasons, not _is_valid_sha256_hex(c_spv), "ERR_MISSING_CERT_SPV_SHA256")
                _add_if(reasons, _is_valid_sha256_hex(c_spv) and t_spv != c_spv, "ERR_TRACE_SPV_SHA256_MISMATCH")
            if bindings is not None:
                if bindings.candidate_spv_sha256 is not None:
                    _add_if(reasons, not _is_valid_sha256_hex(bindings.candidate_spv_sha256), "ERR_BINDINGS_SPV_SHA256_MALFORMED")
                    _add_if(reasons, _is_valid_sha256_hex(bindings.candidate_spv_sha256) and t_spv != bindings.candidate_spv_sha256, "ERR_TRACE_SPV_SHA256_MISMATCH")
                _add_if(reasons, bool(bindings.candidate_spv_bytes) and t_spv != hashlib.sha256(bindings.candidate_spv_bytes).hexdigest(), "ERR_TRACE_SPV_SHA256_MISMATCH")
    if bindings is None or not bindings.candidate_spv_bytes:
        reasons.append("missing_candidate_spv_bytes")
    else:
        spv_ok, spv_reasons = validate_matmul_spirv_semantics(bindings.candidate_spv_bytes, op=genome.op if genome is not None else None)
        if not spv_ok:
            reasons.extend(f"spv_semantic_failed:{sr}" for sr in spv_reasons)
    if event_cert is not None:
        if not isinstance(event_cert, Mapping) or not event_verifier.verify_certificate(dict(event_cert)):
            reasons.append("event_cert_invalid")
        elif event_cert.get("verdict") != "proved":
            reasons.append(f"event_cert_verdict_not_proved:{event_cert.get('verdict')}")
        elif trace_obj is not None:
            ev_sha = event_cert.get("trace_sha256")
            _add_if(reasons, not _is_valid_sha256_hex(ev_sha) or ev_sha != event_verifier._sha256_canonical(trace_obj.to_dict()), "event_cert_trace_sha256_mismatch")
    prefilter_passed: Optional[bool] = None
    if genome is not None and island_bound_ok:
        pf: PrefilterVerdict = static_prefilter(genome, profile, m=m, n=n, k=k, compile_spirv=compile_spirv, require_zero_spills=(type(max_allowed_spills) is int and max_allowed_spills == 0))
        prefilter_passed = bool(pf.passed)
        _add_if(reasons, not pf.passed, f"static_prefilter_failed:{pf.stage_failed}:{pf.reason}")
    spills_ok, sp, max_sp = False, -1, -1
    try:
        sp, max_sp = _strict_int(spills, "spills"), _strict_int(max_allowed_spills, "max_allowed_spills")
        if sp < 0 or max_sp < 0:
            reasons.append("negative_spill_count")
        elif sp > max_sp:
            reasons.append(f"spills_exceeded:{sp}>{max_sp}")
        else:
            spills_ok = True
    except ValueError as exc:
        reasons.append(f"invalid_spill_type:{exc}")
    def _try_flag(val: Any, name: str, false_reason: str) -> bool:
        try:
            b = _strict_bool(val, name)
            _add_if(reasons, not b, false_reason)
            return b
        except ValueError as exc:
            reasons.append(f"invalid_{name}:{exc}")
            return False
    comp_ok, num_ok, nonreg_flag = _try_flag(compiler_ok, "compiler_ok", "compiler_failed"), _try_flag(numerical_pass, "numerical_pass", "numerical_failed"), _try_flag(non_regression_pass, "non_regression_pass", "non_regression_flag_false")
    sol_score: Optional[SOLScore] = None
    if island_bound_ok:
        try:
            sol_score = compute_sol_score(measured_us, bytes_moved, flops, profile)
        except ValueError as exc:
            reasons.append(f"invalid_sol_score:{exc}")
    baseline_ok = True
    if baseline_us is not None:
        try:
            base_f, tol_f = _strict_non_bool_number(baseline_us, "baseline_us"), _strict_non_bool_number(regression_tolerance, "regression_tolerance")
            if base_f <= 0.0:
                reasons.append("invalid_baseline_us:non_positive")
                baseline_ok = False
            elif tol_f < 0.0:
                reasons.append("invalid_regression_tolerance:negative")
                baseline_ok = False
            elif sol_score is not None and sol_score.measured_us > base_f * (1.0 + tol_f):
                reasons.append(f"regression_vs_baseline:{sol_score.measured_us:.4f}us>{base_f * (1.0 + tol_f):.4f}us")
                baseline_ok = False
        except ValueError as exc:
            reasons.append(f"invalid_baseline_us:{exc}")
            baseline_ok = False
    cand, gate_decision = None, None
    if island_bound_ok and sol_score is not None and spills_ok and cid and isl and s_reg and k_fam:
        active_gate = gate or (sandrune_evolve.EligibilityGate() if isl in sandrune_evolve.ISLAND_SPECS else BootstrapEligibilityGate(extra_islands={isl: {"focus": f"SOL roofline and zero-spill bounds on {profile.name}", "target_backend": profile.arch, "default_max_spills": max_sp}}))
        metrics = {"island_score": float(sol_score.sol_pct), "aggregate_score": float(sol_score.sol_pct), "sol_ratio": float(sol_score.sol_ratio), "measured_us": float(sol_score.measured_us), "roofline_us": float(sol_score.roofline_us), "headroom_pct": float(sol_score.headroom_pct)}
        diag = {**(dict(diagnostics) if diagnostics is not None else {}), "bound_regime": sol_score.bound_regime, "profile_name": profile.name}
        eff_cert_st = "proved" if (cert_status == "proved" and not any(r.startswith("cert_") for r in reasons)) else cert_status
        cand = sandrune_evolve.Candidate(cid, isl, s_reg, k_fam, metrics, eff_cert_st, event_status, comp_ok, num_ok, sp, max_sp, bool(nonreg_flag and baseline_ok), dict(lineage) if lineage is not None else {"source": "unified_gate"}, diag)
        gate_decision = active_gate.evaluate(cand)
        if not gate_decision.eligible:
            reasons.extend(r for r in gate_decision.reasons if r not in reasons)
    admitted = len(reasons) == 0 and cand is not None and gate_decision is not None and gate_decision.eligible
    return AdmissionVerdict(admitted, cid, isl, s_reg, tuple(dict.fromkeys(reasons)), cert_status, event_status, prefilter_passed, sol_score, cand if admitted else None, gate_decision)

def build_bootstrap_evolution_db(sealed_profile: Mapping[str, Any], measurements: Optional[Sequence[Mapping[str, Any]]] = None, *, capacity_per_island: int = 5, seed: int = 20261213) -> BootstrapIslandEvolutionDB:
    """Verify a sealed profile fail-closed, register islands in BootstrapIslandEvolutionDB, and admit measurements."""
    gpu_prof, cpu_prof, _, arbitration = verify_sealed_profile(sealed_profile)
    db = BootstrapIslandEvolutionDB(extra_islands=_expected_bootstrap_extra_islands(gpu_prof, cpu_prof), capacity_per_island=capacity_per_island, seed=seed)
    db.gpu_island, db.cpu_island, db.sealed_profile_sha256, db.sealed_profile, db.arbitration_routing = (None if gpu_prof.is_cpu else gpu_prof.name), cpu_prof.name, str(sealed_profile["profile_sha256"]), copy.deepcopy(dict(sealed_profile)), dict(arbitration)

    if measurements:
        profs = {cpu_prof.name: cpu_prof, **({} if gpu_prof.is_cpu else {gpu_prof.name: gpu_prof})}
        opt_defaults = (("baseline_us", None), ("spills", 0), ("max_allowed_spills", 0), ("compiler_ok", False), ("numerical_pass", False), ("non_regression_pass", False), ("bindings", None), ("expected_cert_profile", None), ("event_cert", None), ("genome", None), ("lineage", None), ("diagnostics", None))
        for rec in measurements:
            _check(not isinstance(rec, Mapping), f"measurement record must be a mapping, got {type(rec).__name__}")
            isl = _strict_str(rec["island"], "measurement.island") if "island" in rec else (db.cpu_island if gpu_prof.is_cpu else gpu_prof.name)
            _check(isl not in profs, f"Unauthorized island {isl!r} for sealed profile; expected one of {sorted(profs)}")
            verdict = admit_evolved_candidate(
                island=isl, profile=profs[isl], gate=db.gate,
                **{k: rec[k] for k in ("candidate_id", "shape_regime", "kernel_family", "cert", "trace", "measured_us", "bytes_moved", "flops")},
                **{k: rec.get(k, d) for k, d in opt_defaults},
            )
            if verdict.admitted and verdict.candidate is not None:
                db.add(verdict.candidate)
            else:
                db._step += 1
                db.rejected_log.append(sandrune_evolve.GateDecision(verdict.candidate_id or "unknown", verdict.island or isl, verdict.shape_regime or "unknown", False, verdict.reasons))
    return db

def unified_gate_json(verdict: AdmissionVerdict, *, indent: int = 2) -> str:
    """Serialize AdmissionVerdict to strictly finite ASCII JSON."""
    return canonical_json_dumps(verdict.to_dict(), indent=indent)
