"""Unified verification + evolve gate integrating cert_checker, event_verifier, SOL-ExecBench roofline, and IslandEvolutionDB."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import sandrune_evolve
from ..verify_spirv import cert_checker, event_verifier
from .bootstrap import (
    _assert_all_finite_json,
    _is_valid_sha256_hex,
    _strict_dict,
    _validate_arbitration,
    canonical_json_dumps,
    verify_sealed_profile,
)
from .device_profiles import DeviceProfile
from .glsl_emitter import validate_matmul_spirv_semantics
from .kernel_space import KernelGenome
from .static_prefilter import PrefilterVerdict, static_prefilter


def _strict_non_bool_number(val: Any, name: str) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _strict_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be strict int, got {type(val).__name__}")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _strict_str(val: Any, name: str) -> str:
    if type(val) is not str or not val.strip():
        raise ValueError(f"{name} must be a non-empty str")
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
        out = {
            "measured_us": float(self.measured_us),
            "bytes_moved": float(self.bytes_moved),
            "flops": float(self.flops),
            "mem_bound_us": float(self.mem_bound_us),
            "compute_bound_us": float(self.compute_bound_us),
            "roofline_us": float(self.roofline_us),
            "sol_ratio": float(self.sol_ratio),
            "sol_pct": float(self.sol_pct),
            "bound_regime": self.bound_regime,
            "headroom_pct": float(self.headroom_pct),
        }
        _assert_all_finite_json(out, "SOLScore")
        return out


def compute_sol_score(
    measured_us: float,
    bytes_moved: float,
    flops: float,
    profile: DeviceProfile,
) -> SOLScore:
    """
    Compute NVIDIA SOL-ExecBench Speed-of-Light roofline score.

    Units:
      - measured_us: microseconds (> 0)
      - bytes_moved: bytes (>= 0)
      - flops: floating-point / integer-MAC operations (>= 0)
      - profile.peak_bw_gbs: GB/s (1e9 B/s = 1e3 B/us)
      - profile.peak_fp16_tflops: TFLOP/s (1e12 FLOP/s = 1e6 FLOP/us)
    """
    m_us = _strict_non_bool_number(measured_us, "measured_us")
    b_moved = _strict_non_bool_number(bytes_moved, "bytes_moved")
    n_flops = _strict_non_bool_number(flops, "flops")
    pk_bw = _strict_non_bool_number(profile.peak_bw_gbs, "profile.peak_bw_gbs")
    pk_tf = _strict_non_bool_number(profile.peak_fp16_tflops, "profile.peak_fp16_tflops")

    if m_us <= 0.0:
        raise ValueError(f"measured_us must be > 0, got {m_us}")
    if b_moved < 0.0:
        raise ValueError(f"bytes_moved must be >= 0, got {b_moved}")
    if n_flops < 0.0:
        raise ValueError(f"flops must be >= 0, got {n_flops}")
    if b_moved == 0.0 and n_flops == 0.0:
        raise ValueError("At least one of bytes_moved or flops must be > 0")
    if pk_bw <= 0.0:
        raise ValueError(f"profile.peak_bw_gbs must be > 0, got {pk_bw}")
    if pk_tf <= 0.0:
        raise ValueError(f"profile.peak_fp16_tflops must be > 0, got {pk_tf}")

    bw_scale = pk_bw * 1e3
    tf_scale = pk_tf * 1e6
    if not math.isfinite(bw_scale) or bw_scale <= 0.0:
        raise ValueError("profile.peak_bw_gbs scale must be finite and > 0")
    if not math.isfinite(tf_scale) or tf_scale <= 0.0:
        raise ValueError("profile.peak_fp16_tflops scale must be finite and > 0")

    mem_bound_us = b_moved / bw_scale
    compute_bound_us = n_flops / tf_scale
    if not math.isfinite(mem_bound_us) or not math.isfinite(compute_bound_us):
        raise ValueError("mem_bound_us and compute_bound_us must be finite")
    roofline_us = max(mem_bound_us, compute_bound_us)
    if not math.isfinite(roofline_us) or roofline_us <= 0.0:
        raise ValueError("roofline_us must be finite and > 0")

    sol_ratio = roofline_us / m_us
    if not math.isfinite(sol_ratio) or sol_ratio <= 0.0:
        raise ValueError("sol_ratio must be finite and > 0")

    sol_pct = sol_ratio * 100.0
    bound_regime = "memory_bound" if mem_bound_us >= compute_bound_us else "compute_bound"
    headroom_pct = max(0.0, (1.0 - sol_ratio) * 100.0)
    for fname, fval in (
        ("mem_bound_us", mem_bound_us),
        ("compute_bound_us", compute_bound_us),
        ("roofline_us", roofline_us),
        ("sol_ratio", sol_ratio),
        ("sol_pct", sol_pct),
        ("headroom_pct", headroom_pct),
    ):
        if not math.isfinite(fval):
            raise ValueError(f"{fname} must be finite, got {fval!r}")

    return SOLScore(
        measured_us=m_us,
        bytes_moved=b_moved,
        flops=n_flops,
        mem_bound_us=mem_bound_us,
        compute_bound_us=compute_bound_us,
        roofline_us=roofline_us,
        sol_ratio=sol_ratio,
        sol_pct=sol_pct,
        bound_regime=bound_regime,
        headroom_pct=headroom_pct,
    )


def _expected_bootstrap_extra_islands(
    gpu_prof: DeviceProfile,
    cpu_prof: DeviceProfile,
) -> Dict[str, Dict[str, Any]]:
    """Construct the exact canonical dynamic island specs for a verified sealed profile."""
    extra_islands: Dict[str, Dict[str, Any]] = {}
    if not gpu_prof.is_cpu:
        extra_islands[gpu_prof.name] = {
            "focus": f"Zero-knowledge GPU island ({gpu_prof.arch})",
            "target_backend": gpu_prof.name,
            "default_max_spills": 0,
        }
    extra_islands[cpu_prof.name] = {
        "focus": f"CPU fallback island ({cpu_prof.name} Q1_0/TQ1_0 + SKVP)",
        "target_backend": cpu_prof.name,
        "default_max_spills": 0,
    }
    return extra_islands


class BootstrapEligibilityGate(sandrune_evolve.EligibilityGate):
    """
    Fail-closed EligibilityGate extended to unseen-chip and cpu_neon/cpu_avx2 islands.
    """

    def __init__(self, extra_islands: Optional[Mapping[str, Mapping[str, Any]]] = None) -> None:
        self.island_specs: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in sandrune_evolve.ISLAND_SPECS.items()
        }
        if extra_islands:
            for k, spec in extra_islands.items():
                if type(k) is not str or not k.strip():
                    raise ValueError(f"Invalid extra island name: {k!r}")
                self.island_specs[k] = dict(spec)

    def evaluate(self, candidate: sandrune_evolve.Candidate) -> sandrune_evolve.GateDecision:
        if candidate.island in sandrune_evolve.ISLAND_SPECS:
            return super().evaluate(candidate)

        reasons: List[str] = []
        if not candidate.candidate_id:
            reasons.append("missing_candidate_id")
        if candidate.island not in self.island_specs:
            reasons.append(f"unknown_island:{candidate.island}")
        if not candidate.shape_regime:
            reasons.append("missing_shape_regime")
        if not candidate.kernel_family:
            reasons.append("missing_kernel_family")

        if candidate.cert_status != "proved":
            reasons.append(f"cert_status_not_proved:{candidate.cert_status}")
        if candidate.event_status != "proved":
            reasons.append(f"event_status_not_proved:{candidate.event_status}")
        if type(candidate.compiler_ok) is not bool or candidate.compiler_ok is not True:
            reasons.append("compiler_failed")
        if type(candidate.numerical_pass) is not bool or candidate.numerical_pass is not True:
            reasons.append("numerical_failed")

        if type(candidate.spills) is not int or candidate.spills < 0:
            reasons.append(f"invalid_spills:{candidate.spills}")
        elif type(candidate.max_allowed_spills) is not int or candidate.max_allowed_spills < 0:
            reasons.append(f"invalid_max_allowed_spills:{candidate.max_allowed_spills}")
        elif candidate.spills > candidate.max_allowed_spills:
            reasons.append(f"spills_exceeded:{candidate.spills}>{candidate.max_allowed_spills}")

        if type(candidate.non_regression_pass) is not bool or candidate.non_regression_pass is not True:
            reasons.append("non_regression_failed")

        island_score = candidate.metrics.get("island_score")
        agg_score = candidate.metrics.get("aggregate_score")
        if type(island_score) not in (int, float) or not math.isfinite(float(island_score)) or float(island_score) <= 0.0:
            reasons.append("invalid_island_score")
        if type(agg_score) not in (int, float) or not math.isfinite(float(agg_score)) or float(agg_score) <= 0.0:
            reasons.append("invalid_aggregate_score")

        return sandrune_evolve.GateDecision(
            candidate_id=candidate.candidate_id,
            island=candidate.island,
            shape_regime=candidate.shape_regime,
            eligible=len(reasons) == 0,
            reasons=tuple(reasons),
        )


class BootstrapIslandEvolutionDB(sandrune_evolve.IslandEvolutionDB):
    """
    IslandEvolutionDB supporting the 5 base islands plus sealed unseen-chip and
    CPU NEON/AVX2 fallback islands with deterministic slice-winner tracking.
    """

    def __init__(
        self,
        extra_islands: Optional[Mapping[str, Mapping[str, Any]]] = None,
        capacity_per_island: int = 5,
        seed: int = 20261213,
        stagnation_threshold: int = 4,
    ) -> None:
        gate = BootstrapEligibilityGate(extra_islands=extra_islands)
        super().__init__(
            capacity_per_island=capacity_per_island,
            seed=seed,
            stagnation_threshold=stagnation_threshold,
            gate=gate,
        )
        self.island_specs: Dict[str, Dict[str, Any]] = dict(gate.island_specs)
        self.island_names: Tuple[str, ...] = tuple(sandrune_evolve.ISLANDS) + tuple(
            isl for isl in self.island_specs if isl not in sandrune_evolve.ISLAND_SPECS
        )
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

    def sample_parent(
        self,
        island: Optional[str] = None,
        temperature: float = 12.0,
        num_inspirations: int = 2,
    ) -> sandrune_evolve.ParentSample:
        populated = [isl for isl in self.island_names if self.islands[isl]]
        if not populated:
            raise ValueError("Cannot sample parent from an empty BootstrapIslandEvolutionDB")
        target_island = island if island is not None else self._choose_island(populated)
        pop = self.islands[target_island]
        if not pop:
            raise ValueError(f"Island {target_island!r} has no eligible programs")

        parent = self._softmax_choice(pop, temperature=temperature)
        pool = [c for c in pop if c.candidate_id != parent.candidate_id]
        if len(pool) < num_inspirations:
            for donor in self.island_donor_inspirations.get(target_island, []):
                if donor.candidate_id != parent.candidate_id and all(
                    x.candidate_id != donor.candidate_id for x in pool
                ):
                    pool.append(donor)
        if len(pool) < num_inspirations:
            cross_island = [
                c
                for isl in self.island_names
                if isl != target_island
                for c in self.islands[isl]
                if c.candidate_id != parent.candidate_id
                and all(x.candidate_id != c.candidate_id for x in pool)
            ]
            cross_island.sort(key=sandrune_evolve._candidate_rank_key, reverse=True)
            pool.extend(cross_island)

        inspirations = tuple(pool[:num_inspirations])
        recent_rejections = [
            r.to_dict()
            for r in self.rejected_log
            if r.island == target_island
        ][-3:]
        island_slices = sorted(
            shape for (isl, shape) in self.slice_winners if isl == target_island
        )
        diagnostics = {
            "target_island": target_island,
            "island_focus": self.island_specs[target_island]["focus"],
            "parent_score": parent.island_score,
            "parent_spills": parent.spills,
            "max_allowed_spills": parent.max_allowed_spills,
            "parent_diagnostics": dict(parent.diagnostics),
            "known_slices_on_island": island_slices,
            "stagnation_counter": self.stagnation_counters[target_island],
            "recent_island_rejections": recent_rejections,
        }
        return sandrune_evolve.ParentSample(
            island=target_island,
            parent=parent,
            inspirations=inspirations,
            evaluator_diagnostics=diagnostics,
        )

    def _sync_slice_winners_for_island(self, island: str) -> None:
        stale_keys = [key for key in self.slice_winners if key[0] == island]
        for key in stale_keys:
            del self.slice_winners[key]
        for cand in self.islands[island]:
            if cand.island != island:
                continue
            key = (cand.island, cand.shape_regime)
            if sandrune_evolve._is_better_for_slice(cand, self.slice_winners.get(key)):
                self.slice_winners[key] = cand

    def _insert_into_island(self, island: str, candidate: sandrune_evolve.Candidate) -> None:
        super()._insert_into_island(island, candidate)
        self._sync_slice_winners_for_island(island)

    def reset_island(self, island: str, reason: str = "stagnant_or_worst") -> Dict[str, Any]:
        if island not in self.island_specs:
            raise ValueError(f"Unknown island: {island}")
        before_ids = [c.candidate_id for c in self.islands[island]]
        preserved_native = [
            c
            for (isl, _), c in sorted(self.slice_winners.items())
            if isl == island and self.gate.evaluate(c).eligible
        ]
        preserved_native.sort(key=sandrune_evolve._candidate_rank_key, reverse=True)
        reseeded: List[sandrune_evolve.Candidate] = preserved_native[: self.capacity_per_island]
        seen_ids = {c.candidate_id for c in reseeded}

        donor_inspirations: List[sandrune_evolve.Candidate] = []
        global_elites = sorted(
            (
                c
                for (isl, _), c in self.slice_winners.items()
                if isl != island and self.gate.evaluate(c).eligible
            ),
            key=sandrune_evolve._candidate_rank_key,
            reverse=True,
        )
        for elite in global_elites:
            if elite.candidate_id in seen_ids:
                continue
            donor_inspirations.append(elite)
            seen_ids.add(elite.candidate_id)
            if len(donor_inspirations) >= 3:
                break

        self.islands[island] = reseeded
        self._sync_slice_winners_for_island(island)
        self.island_donor_inspirations[island] = donor_inspirations
        self.stagnation_counters[island] = 0
        self._last_reset_step[island] = self._step
        event = {
            "step": self._step,
            "island": island,
            "reason": reason,
            "before_ids": before_ids,
            "preserved_slice_winner_ids": [c.candidate_id for c in preserved_native],
            "reseeded_ids": [c.candidate_id for c in reseeded],
            "donor_inspiration_ids": [c.candidate_id for c in donor_inspirations],
        }
        self.reset_history.append(event)
        return event

    def reset_stagnant_or_worst_island(self) -> Optional[Dict[str, Any]]:
        """Reset any stagnant island, or else the populated island with lowest mean score."""
        stagnant = [
            isl
            for isl in self.island_names
            if self.islands[isl] and self.stagnation_counters[isl] >= self.stagnation_threshold
        ]
        if stagnant:
            target = max(
                stagnant,
                key=lambda i: (self.stagnation_counters[i], -self.island_mean_score(i)),
            )
            return self.reset_island(target, reason="stagnation_threshold_exceeded")

        populated = [isl for isl in self.island_names if self.islands[isl]]
        if not populated:
            return None
        target = min(
            populated,
            key=lambda i: (self.island_mean_score(i), self._last_reset_step[i], i),
        )
        return self.reset_island(target, reason="worst_island_mean_score")

    def retained_candidates(self) -> List[sandrune_evolve.Candidate]:
        out: List[sandrune_evolve.Candidate] = []
        for isl in self.island_names:
            out.extend(self.islands[isl])
        return out

    def recovered_slice_keys(self) -> set[Tuple[str, str]]:
        return {
            c.slice_key
            for isl in self.island_names
            for c in self.islands[isl]
            if c.island == isl
        }

    def to_dict(self) -> Dict[str, Any]:
        extra_islands = {
            isl: dict(self.island_specs[isl])
            for isl in self.island_names
            if isl not in sandrune_evolve.ISLAND_SPECS
        }
        d = {
            "capacity_per_island": self.capacity_per_island,
            "seed": self.seed,
            "stagnation_threshold": self.stagnation_threshold,
            "step": self._step,
            "island_names": list(self.island_names),
            "extra_islands": extra_islands,
            "islands": {
                isl: [c.to_dict() for c in self.islands[isl]] for isl in self.island_names
            },
            "island_donor_inspirations": {
                isl: [c.to_dict() for c in self.island_donor_inspirations[isl]]
                for isl in self.island_names
            },
            "slice_winners": [
                {
                    "island": isl,
                    "shape_regime": shape,
                    "candidate": cand.to_dict(),
                }
                for (isl, shape), cand in sorted(self.slice_winners.items())
            ],
            "stagnation_counters": dict(self.stagnation_counters),
            "last_reset_step": dict(self._last_reset_step),
            "rejected_log": [r.to_dict() for r in self.rejected_log],
            "reset_history": list(self.reset_history),
            "gpu_island": self.gpu_island,
            "cpu_island": self.cpu_island,
            "sealed_profile_sha256": self.sealed_profile_sha256,
            "sealed_profile": copy.deepcopy(self.sealed_profile) if self.sealed_profile is not None else None,
            "arbitration_routing": dict(self.arbitration_routing),
        }
        _assert_all_finite_json(d, "BootstrapIslandEvolutionDB")
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BootstrapIslandEvolutionDB":
        if not isinstance(data, Mapping):
            raise ValueError(f"BootstrapIslandEvolutionDB must be a mapping, got {type(data).__name__}")
        obj = dict(data)
        _assert_all_finite_json(obj, "BootstrapIslandEvolutionDB")

        req_keys = {
            "capacity_per_island",
            "seed",
            "stagnation_threshold",
            "step",
            "island_names",
            "islands",
            "island_donor_inspirations",
            "slice_winners",
            "stagnation_counters",
            "last_reset_step",
            "rejected_log",
            "reset_history",
            "gpu_island",
            "cpu_island",
            "sealed_profile_sha256",
            "arbitration_routing",
        }
        opt_keys = {"extra_islands", "sealed_profile"}
        missing = sorted(req_keys - set(obj.keys()))
        extra = sorted(set(obj.keys()) - (req_keys | opt_keys))
        if missing:
            raise ValueError(f"BootstrapIslandEvolutionDB missing keys: {missing}")
        if extra:
            raise ValueError(f"BootstrapIslandEvolutionDB unexpected keys: {extra}")

        cap = _strict_int(obj["capacity_per_island"], "capacity_per_island")
        seed = _strict_int(obj["seed"], "seed")
        stag_thresh = _strict_int(obj["stagnation_threshold"], "stagnation_threshold")
        step = _strict_int(obj["step"], "step")
        if cap < 1:
            raise ValueError(f"capacity_per_island must be >= 1, got {cap}")
        if stag_thresh < 1:
            raise ValueError(f"stagnation_threshold must be >= 1, got {stag_thresh}")
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")

        raw_names = obj["island_names"]
        if type(raw_names) is not list:
            raise ValueError("island_names must be a list")
        island_names: List[str] = []
        seen_names = set()
        for idx, nm in enumerate(raw_names):
            s = _strict_str(nm, f"island_names[{idx}]")
            if s in seen_names:
                raise ValueError(f"Duplicate island name in island_names: {s!r}")
            seen_names.add(s)
            island_names.append(s)

        for static_isl in sandrune_evolve.ISLANDS:
            if static_isl not in seen_names:
                raise ValueError(f"Missing static island {static_isl!r} in island_names")

        gpu_island_raw = obj["gpu_island"]
        gpu_island = None if gpu_island_raw is None else _strict_str(gpu_island_raw, "gpu_island")
        if gpu_island is not None and gpu_island not in seen_names:
            raise ValueError(f"gpu_island {gpu_island!r} not in island_names")

        cpu_island_raw = obj["cpu_island"]
        cpu_island = None if cpu_island_raw is None else _strict_str(cpu_island_raw, "cpu_island")
        if cpu_island is not None and cpu_island not in seen_names:
            raise ValueError(f"cpu_island {cpu_island!r} not in island_names")

        sealed_sha_raw = obj["sealed_profile_sha256"]
        sealed_sha: Optional[str] = None
        if sealed_sha_raw is not None:
            sealed_sha = _strict_str(sealed_sha_raw, "sealed_profile_sha256")
            if not _is_valid_sha256_hex(sealed_sha):
                raise ValueError("sealed_profile_sha256 must be 64 lowercase hex characters")

        islands_obj = _strict_dict(obj["islands"], "islands")
        donors_obj = _strict_dict(obj["island_donor_inspirations"], "island_donor_inspirations")
        stag_obj = _strict_dict(obj["stagnation_counters"], "stagnation_counters")
        reset_step_obj = _strict_dict(obj["last_reset_step"], "last_reset_step")
        arb_obj = _strict_dict(obj["arbitration_routing"], "arbitration_routing")

        raw_winners = obj["slice_winners"]
        if type(raw_winners) is not list:
            raise ValueError("slice_winners must be a list")
        raw_rej = obj["rejected_log"]
        if type(raw_rej) is not list:
            raise ValueError("rejected_log must be a list")
        raw_hist = obj["reset_history"]
        if type(raw_hist) is not list:
            raise ValueError("reset_history must be a list")

        raw_extra = obj.get("extra_islands")
        extra_map = _strict_dict(raw_extra, "extra_islands") if raw_extra is not None else None
        sealed_prof_obj = obj.get("sealed_profile")

        static_set = set(sandrune_evolve.ISLANDS)
        has_nonstatic_island = (
            any(nm not in static_set for nm in seen_names)
            or any(k not in static_set for k in islands_obj)
            or any(k not in static_set for k in donors_obj)
            or any(k not in static_set for k in stag_obj)
            or any(k not in static_set for k in reset_step_obj)
            or any(
                isinstance(entry, Mapping)
                and type(entry.get("island")) is str
                and entry.get("island") not in static_set
                for entry in raw_winners
            )
            or any(
                isinstance(h_item, Mapping)
                and type(h_item.get("island")) is str
                and h_item.get("island") not in static_set
                for h_item in raw_hist
            )
        )
        is_sealed_bootstrap = (
            sealed_prof_obj is not None
            or sealed_sha_raw is not None
            or gpu_island_raw is not None
            or cpu_island_raw is not None
            or bool(arb_obj)
            or (extra_map is not None and len(extra_map) > 0)
            or has_nonstatic_island
        )

        sealed_prof_copy: Optional[Dict[str, Any]] = None
        extra_islands: Dict[str, Dict[str, Any]] = {}
        if is_sealed_bootstrap:
            if sealed_prof_obj is None:
                raise ValueError("Sealed bootstrap archive missing sealed_profile")
            verified_gpu_prof, verified_cpu_prof, _, expected_arb = verify_sealed_profile(sealed_prof_obj)
            sealed_prof_copy = copy.deepcopy(dict(sealed_prof_obj))

            if sealed_sha is None:
                raise ValueError("Sealed bootstrap archive missing sealed_profile_sha256")
            if sealed_sha != sealed_prof_obj["profile_sha256"]:
                raise ValueError("sealed_profile_sha256 mismatch with sealed_profile.profile_sha256")

            if cpu_island is None:
                raise ValueError("Sealed bootstrap archive missing cpu_island")
            if cpu_island != verified_cpu_prof.name:
                raise ValueError("cpu_island mismatch with sealed_profile cpu_fallback_profile.name")

            if verified_gpu_prof.is_cpu:
                if gpu_island is not None:
                    raise ValueError("gpu_island must be None when sealed_profile GPU is CPU fallback")
            else:
                if gpu_island is None:
                    raise ValueError("Sealed bootstrap archive missing gpu_island")
                if gpu_island != verified_gpu_prof.name:
                    raise ValueError("gpu_island mismatch with sealed_profile profile.name")

            _validate_arbitration(arb_obj)
            if arb_obj != expected_arb:
                raise ValueError("arbitration_routing inconsistent with sealed_profile")

            expected_extra_islands = _expected_bootstrap_extra_islands(verified_gpu_prof, verified_cpu_prof)
            if extra_map is None:
                raise ValueError("Sealed bootstrap archive missing extra_islands")
            if set(extra_map.keys()) != set(expected_extra_islands.keys()):
                raise ValueError(
                    f"extra_islands keys {sorted(extra_map.keys())} mismatch expected {sorted(expected_extra_islands.keys())}"
                )
            for isl, exp_spec in expected_extra_islands.items():
                spec = _strict_dict(extra_map[isl], f"extra_islands[{isl!r}]")
                if set(spec.keys()) != {"focus", "target_backend", "default_max_spills"}:
                    raise ValueError(f"extra_islands[{isl!r}] keys mismatch")
                _strict_str(spec["focus"], f"extra_islands[{isl!r}].focus")
                _strict_str(spec["target_backend"], f"extra_islands[{isl!r}].target_backend")
                max_sp = _strict_int(spec["default_max_spills"], f"extra_islands[{isl!r}].default_max_spills")
                if max_sp < 0 or spec != exp_spec:
                    raise ValueError(f"extra_islands[{isl!r}] spec mismatch with sealed_profile")
            extra_islands = {k: dict(v) for k, v in expected_extra_islands.items()}

            expected_island_set = static_set | set(expected_extra_islands.keys())
            if seen_names != expected_island_set:
                raise ValueError(
                    f"island_names {sorted(seen_names)} mismatch canonical sealed islands {sorted(expected_island_set)}"
                )
        else:
            if seen_names != static_set:
                raise ValueError(
                    f"island_names {sorted(seen_names)} mismatch canonical static islands {sorted(static_set)}"
                )

        db = cls(
            extra_islands=extra_islands,
            capacity_per_island=cap,
            seed=seed,
            stagnation_threshold=stag_thresh,
        )
        if list(db.island_names) != island_names:
            raise ValueError("island_names order/membership mismatch with reconstructed island registry")

        db._step = step
        db.gpu_island = gpu_island
        db.cpu_island = cpu_island
        db.sealed_profile_sha256 = sealed_sha
        db.sealed_profile = sealed_prof_copy
        db.arbitration_routing = copy.deepcopy(arb_obj)

        cand_req_fields = {
            "candidate_id",
            "island",
            "shape_regime",
            "kernel_family",
            "metrics",
            "cert_status",
            "event_status",
            "compiler_ok",
            "numerical_pass",
            "spills",
            "max_allowed_spills",
            "non_regression_pass",
        }
        cand_all_fields = set(sandrune_evolve.Candidate.__dataclass_fields__.keys())

        def _parse_strict_candidate(raw_item: Any, ctx: str) -> sandrune_evolve.Candidate:
            cobj = _strict_dict(raw_item, ctx)
            c_missing = sorted(cand_req_fields - set(cobj.keys()))
            c_extra = sorted(set(cobj.keys()) - cand_all_fields)
            if c_missing:
                raise ValueError(f"{ctx} missing fields: {c_missing}")
            if c_extra:
                raise ValueError(f"{ctx} unexpected fields: {c_extra}")
            cand = sandrune_evolve.Candidate.from_dict(cobj)
            _strict_str(cand.candidate_id, f"{ctx}.candidate_id")
            _strict_str(cand.island, f"{ctx}.island")
            _strict_str(cand.shape_regime, f"{ctx}.shape_regime")
            _strict_str(cand.kernel_family, f"{ctx}.kernel_family")
            _strict_str(cand.cert_status, f"{ctx}.cert_status")
            _strict_str(cand.event_status, f"{ctx}.event_status")
            if cand.spills < 0 or cand.max_allowed_spills < 0:
                raise ValueError(f"{ctx} negative spill count")
            return cand

        registered_set = set(db.island_names)
        if set(islands_obj.keys()) != registered_set:
            raise ValueError(f"islands keys {sorted(islands_obj.keys())} mismatch registered islands {sorted(registered_set)}")

        if set(donors_obj.keys()) != registered_set:
            raise ValueError("island_donor_inspirations keys mismatch registered islands")

        for isl in db.island_names:
            raw_list = islands_obj[isl]
            if type(raw_list) is not list:
                raise ValueError(f"islands[{isl!r}] must be a list")
            if len(raw_list) > db.capacity_per_island:
                raise ValueError(f"islands[{isl!r}] exceeds capacity_per_island={db.capacity_per_island}")
            checked: List[sandrune_evolve.Candidate] = []
            seen_cids = set()
            for idx, item in enumerate(raw_list):
                cand = _parse_strict_candidate(item, f"islands[{isl!r}][{idx}]")
                if cand.island != isl:
                    raise ValueError(f"Candidate {cand.candidate_id!r} island {cand.island!r} != bucket {isl!r}")
                if cand.candidate_id in seen_cids:
                    raise ValueError(f"Duplicate candidate_id {cand.candidate_id!r} in island {isl!r}")
                dec = db.gate.evaluate(cand)
                if not dec.eligible:
                    raise ValueError(f"Ineligible candidate {cand.candidate_id!r} in island {isl!r}: {dec.reasons}")
                seen_cids.add(cand.candidate_id)
                checked.append(cand)
            db.islands[isl] = checked

            donor_list = donors_obj[isl]
            if type(donor_list) is not list:
                raise ValueError(f"island_donor_inspirations[{isl!r}] must be a list")
            checked_donors: List[sandrune_evolve.Candidate] = []
            for idx, item in enumerate(donor_list):
                cand = _parse_strict_candidate(item, f"island_donor_inspirations[{isl!r}][{idx}]")
                if cand.island not in registered_set:
                    raise ValueError(f"Donor candidate {cand.candidate_id!r} unknown island {cand.island!r}")
                dec = db.gate.evaluate(cand)
                if not dec.eligible:
                    raise ValueError(f"Ineligible donor {cand.candidate_id!r} in {isl!r}: {dec.reasons}")
                checked_donors.append(cand)
            db.island_donor_inspirations[isl] = checked_donors

        for idx, entry in enumerate(raw_winners):
            entry_obj = _strict_dict(entry, f"slice_winners[{idx}]")
            if set(entry_obj.keys()) != {"island", "shape_regime", "candidate"}:
                raise ValueError(f"slice_winners[{idx}] keys mismatch")
            w_isl = _strict_str(entry_obj["island"], f"slice_winners[{idx}].island")
            w_shape = _strict_str(entry_obj["shape_regime"], f"slice_winners[{idx}].shape_regime")
            if w_isl not in registered_set:
                raise ValueError(f"slice_winners[{idx}] unknown island {w_isl!r}")
            cand = _parse_strict_candidate(entry_obj["candidate"], f"slice_winners[{idx}].candidate")
            if cand.island != w_isl or cand.shape_regime != w_shape:
                raise ValueError(f"slice_winners[{idx}] candidate slice mismatch")
            dec = db.gate.evaluate(cand)
            if not dec.eligible:
                raise ValueError(f"Ineligible slice_winner {cand.candidate_id!r}: {dec.reasons}")
            if (w_isl, w_shape) in db.slice_winners:
                raise ValueError(f"Duplicate slice_winner key ({w_isl!r}, {w_shape!r})")
            db.slice_winners[(w_isl, w_shape)] = cand

        expected_winners: Dict[Tuple[str, str], sandrune_evolve.Candidate] = {}
        for isl in db.island_names:
            for cand in db.islands[isl]:
                key = (cand.island, cand.shape_regime)
                incumbent = expected_winners.get(key)
                if sandrune_evolve._is_better_for_slice(cand, incumbent):
                    expected_winners[key] = cand

        if set(db.slice_winners.keys()) != set(expected_winners.keys()):
            raise ValueError(
                f"slice_winners keys {sorted(db.slice_winners.keys())} inconsistent with retained candidates {sorted(expected_winners.keys())}"
            )
        for key, exp_cand in expected_winners.items():
            if canonical_json_dumps(db.slice_winners[key].to_dict()) != canonical_json_dumps(exp_cand.to_dict()):
                raise ValueError(f"slice_winners[{key!r}] inconsistent with best retained candidate")

        if set(stag_obj.keys()) != registered_set:
            raise ValueError("stagnation_counters keys mismatch registered islands")
        if set(reset_step_obj.keys()) != registered_set:
            raise ValueError("last_reset_step keys mismatch registered islands")
        for isl in db.island_names:
            sc = _strict_int(stag_obj[isl], f"stagnation_counters[{isl!r}]")
            if sc < 0:
                raise ValueError(f"stagnation_counters[{isl!r}] must be >= 0")
            lrs = _strict_int(reset_step_obj[isl], f"last_reset_step[{isl!r}]")
            if lrs < -1 or lrs > step:
                raise ValueError(f"last_reset_step[{isl!r}] must satisfy -1 <= val <= step ({step})")
            db.stagnation_counters[isl] = sc
            db._last_reset_step[isl] = lrs

        dec_req = {"candidate_id", "island", "shape_regime", "eligible"}
        dec_all = dec_req | {"reasons"}
        for idx, r_item in enumerate(raw_rej):
            robj = _strict_dict(r_item, f"rejected_log[{idx}]")
            if not dec_req.issubset(set(robj.keys())) or set(robj.keys()) - dec_all:
                raise ValueError(f"rejected_log[{idx}] keys mismatch")
            for k in ("candidate_id", "island", "shape_regime"):
                if type(robj[k]) is not str:
                    raise ValueError(f"rejected_log[{idx}].{k} must be str, got {type(robj[k]).__name__}")
            elig = _strict_bool(robj["eligible"], f"rejected_log[{idx}].eligible")
            if elig is not False:
                raise ValueError(f"rejected_log[{idx}].eligible must be False")
            if "reasons" not in robj or type(robj["reasons"]) is not list or not robj["reasons"]:
                raise ValueError(f"rejected_log[{idx}].reasons must be a non-empty list")
            for r_i, r_val in enumerate(robj["reasons"]):
                _strict_str(r_val, f"rejected_log[{idx}].reasons[{r_i}]")
            db.rejected_log.append(sandrune_evolve.GateDecision.from_dict(robj))

        hist_id_keys = (
            "before_ids",
            "preserved_slice_winner_ids",
            "reseeded_ids",
            "donor_inspiration_ids",
        )
        hist_keys = {"step", "island", "reason"} | set(hist_id_keys)
        for idx, h_item in enumerate(raw_hist):
            hobj = _strict_dict(h_item, f"reset_history[{idx}]")
            if set(hobj.keys()) != hist_keys:
                raise ValueError(
                    f"reset_history[{idx}] keys {sorted(hobj.keys())} mismatch expected {sorted(hist_keys)}"
                )
            h_step = _strict_int(hobj["step"], f"reset_history[{idx}].step")
            if h_step < 0 or h_step > step:
                raise ValueError(f"reset_history[{idx}].step={h_step} out of [0, {step}]")
            h_isl = _strict_str(hobj["island"], f"reset_history[{idx}].island")
            if h_isl not in registered_set:
                raise ValueError(f"reset_history[{idx}] unknown island {h_isl!r}")
            h_reason = _strict_str(hobj["reason"], f"reset_history[{idx}].reason")
            sanitized: Dict[str, Any] = {
                "step": h_step,
                "island": h_isl,
                "reason": h_reason,
            }
            for lk in hist_id_keys:
                raw_ids = hobj[lk]
                if type(raw_ids) is not list:
                    raise ValueError(
                        f"reset_history[{idx}].{lk} must be a list, got {type(raw_ids).__name__}"
                    )
                sanitized[lk] = [
                    _strict_str(cid, f"reset_history[{idx}].{lk}[{c_idx}]")
                    for c_idx, cid in enumerate(raw_ids)
                ]
            db.reset_history.append(sanitized)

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
            "admitted": self.admitted,
            "candidate_id": self.candidate_id,
            "island": self.island,
            "shape_regime": self.shape_regime,
            "reasons": list(self.reasons),
            "cert_status": self.cert_status,
            "event_status": self.event_status,
            "prefilter_passed": self.prefilter_passed,
            "sol_score": self.sol_score.to_dict() if self.sol_score is not None else None,
            "candidate": self.candidate.to_dict() if self.candidate is not None else None,
            "gate_decision": self.gate_decision.to_dict() if self.gate_decision is not None else None,
        }
        _assert_all_finite_json(out, "AdmissionVerdict")
        return out


def admit_evolved_candidate(
    *,
    candidate_id: str,
    island: str,
    shape_regime: str,
    kernel_family: str,
    profile: DeviceProfile,
    cert: Any,
    trace: Any,
    measured_us: float,
    bytes_moved: float,
    flops: float,
    baseline_us: Optional[float] = None,
    spills: int = 0,
    max_allowed_spills: int = 0,
    compiler_ok: bool = False,
    numerical_pass: bool = False,
    non_regression_pass: bool = False,
    bindings: Optional[cert_checker.ArtifactBindings] = None,
    expected_cert_profile: Optional[str] = None,
    event_cert: Optional[Dict[str, Any]] = None,
    genome: Optional[KernelGenome] = None,
    m: int = 4096,
    n: int = 512,
    k: int = 14336,
    compile_spirv: bool = False,
    regression_tolerance: float = 0.0,
    gate: Optional[sandrune_evolve.EligibilityGate] = None,
    lineage: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> AdmissionVerdict:
    """
    Fail-closed candidate admission gate.

    Requires ALL of:
      1. cert_checker.verify_certificate(cert).ok == True AND status == "proved"
      2. event_verifier.verify_trace(trace).verdict == "proved" with dual-path parity
      3. Optional static_prefilter(genome, profile) passed (if genome supplied)
      4. spills <= max_allowed_spills (both strict ints >= 0)
      5. compiler_ok, numerical_pass, non_regression_pass all strict True
      6. measured_us <= baseline_us * (1 + regression_tolerance) when baseline_us is provided
      7. Finite, valid NVIDIA SOL-ExecBench score via compute_sol_score(...)
      8. EligibilityGate approval on the resulting Candidate
    """
    reasons: List[str] = []

    try:
        cid = _strict_str(candidate_id, "candidate_id")
    except ValueError as exc:
        cid = ""
        reasons.append(f"invalid_candidate_id:{exc}")

    try:
        isl = _strict_str(island, "island")
    except ValueError as exc:
        isl = ""
        reasons.append(f"invalid_island:{exc}")

    try:
        s_reg = _strict_str(shape_regime, "shape_regime")
    except ValueError as exc:
        s_reg = ""
        reasons.append(f"invalid_shape_regime:{exc}")

    try:
        k_fam = _strict_str(kernel_family, "kernel_family")
    except ValueError as exc:
        k_fam = ""
        reasons.append(f"invalid_kernel_family:{exc}")

    island_bound_ok = True
    if isl and isl != profile.name:
        reasons.append(f"island_profile_mismatch:{isl}!={profile.name}")
        island_bound_ok = False

    # 1. Certificate check (strict status == "proved"; host_guarded/unresolved/failed rejected)
    cert_status = "failed"
    try:
        cert_verdict = cert_checker.verify_certificate(
            cert,
            bindings=bindings,
            expected_profile=expected_cert_profile,
        )
        cert_status = cert_verdict.status or "failed"
        if not cert_verdict.ok:
            codes = ",".join(cert_verdict.rejection_codes) or "check_failed"
            reasons.append(f"cert_rejected:{codes}")
        if cert_verdict.status != "proved":
            reasons.append(f"cert_status_not_proved:{cert_verdict.status}")
    except Exception as exc:
        reasons.append(f"cert_exception:{exc}")

    # 2. Event trace check (strict verdict == "proved" + dual-path parity)
    event_status = "failed"
    trace_obj: Optional[event_verifier.KernelTrace] = None
    try:
        if isinstance(trace, event_verifier.KernelTrace):
            trace_obj = trace
        elif isinstance(trace, Mapping):
            trace_obj = event_verifier.KernelTrace.from_dict(dict(trace))
        else:
            raise TypeError(f"Unsupported trace type: {type(trace).__name__}")
        ev_res = event_verifier.verify_trace(trace_obj)
        event_status = ev_res.verdict
        if not (ev_res.holds_par_eq and ev_res.issues_with_eq):
            reasons.append("event_dual_path_parity_failed")
        if ev_res.verdict != "proved":
            codes = ",".join(dict.fromkeys(iss.code for iss in ev_res.issues)) or ev_res.verdict
            reasons.append(f"event_not_proved:{ev_res.verdict}:{codes}")
    except Exception as exc:
        reasons.append(f"event_exception:{exc}")

    # Cross-check SPV SHA-256: require valid 64-hex lowercase trace.spv_sha256 matching cert and bindings
    cert_arts = cert.get("artifacts") if isinstance(cert, Mapping) else None
    if isinstance(cert_arts, Mapping):
        for extra_sha_field in ("baseline_spv_sha256", "canonical_spec_sha256"):
            if not _is_valid_sha256_hex(cert_arts.get(extra_sha_field)):
                reasons.append(f"ERR_CERT_{extra_sha_field.upper()}_MALFORMED")

    if trace_obj is not None:
        trace_spv = trace_obj.spv_sha256
        if trace_spv is None or (type(trace_spv) is str and not trace_spv.strip()):
            reasons.append("ERR_MISSING_TRACE_SPV_SHA256")
        elif not _is_valid_sha256_hex(trace_spv):
            reasons.append("ERR_TRACE_SPV_SHA256_MALFORMED")
        else:
            if isinstance(cert, Mapping):
                cert_spv = cert_arts.get("candidate_spv_sha256") if isinstance(cert_arts, Mapping) else None
                if not _is_valid_sha256_hex(cert_spv):
                    reasons.append("ERR_MISSING_CERT_SPV_SHA256")
                elif trace_spv != cert_spv:
                    reasons.append("ERR_TRACE_SPV_SHA256_MISMATCH")
            if bindings is not None:
                if bindings.candidate_spv_sha256 is not None:
                    if not _is_valid_sha256_hex(bindings.candidate_spv_sha256):
                        reasons.append("ERR_BINDINGS_SPV_SHA256_MALFORMED")
                    elif trace_spv != bindings.candidate_spv_sha256:
                        reasons.append("ERR_TRACE_SPV_SHA256_MISMATCH")
                if bindings.candidate_spv_bytes is not None and len(bindings.candidate_spv_bytes) > 0:
                    bind_sha = hashlib.sha256(bindings.candidate_spv_bytes).hexdigest()
                    if trace_spv != bind_sha:
                        reasons.append("ERR_TRACE_SPV_SHA256_MISMATCH")

    # Fail-closed mandatory SPIR-V semantic check: never admit without real candidate SPIR-V bytes
    if bindings is None or bindings.candidate_spv_bytes is None or len(bindings.candidate_spv_bytes) == 0:
        reasons.append("missing_candidate_spv_bytes")
    else:
        spv_sem_ok, spv_sem_reasons = validate_matmul_spirv_semantics(
            bindings.candidate_spv_bytes,
            op=genome.op if genome is not None else None,
        )
        if not spv_sem_ok:
            for sr in spv_sem_reasons:
                reasons.append(f"spv_semantic_failed:{sr}")

    # Optional serialized event_trace_cert.v1 check
    if event_cert is not None:
        if not isinstance(event_cert, Mapping) or not event_verifier.verify_certificate(dict(event_cert)):
            reasons.append("event_cert_invalid")
        elif event_cert.get("verdict") != "proved":
            reasons.append(f"event_cert_verdict_not_proved:{event_cert.get('verdict')}")
        elif trace_obj is not None:
            expected_trace_sha = event_verifier._sha256_canonical(trace_obj.to_dict())
            ev_trace_sha = event_cert.get("trace_sha256")
            if not _is_valid_sha256_hex(ev_trace_sha) or ev_trace_sha != expected_trace_sha:
                reasons.append("event_cert_trace_sha256_mismatch")

    # 3. Optional static prefilter on KernelGenome
    prefilter_passed: Optional[bool] = None
    if genome is not None and island_bound_ok:
        req_zero = (type(max_allowed_spills) is int and max_allowed_spills == 0)
        pf: PrefilterVerdict = static_prefilter(
            genome,
            profile,
            m=m,
            n=n,
            k=k,
            compile_spirv=compile_spirv,
            require_zero_spills=req_zero,
        )
        prefilter_passed = bool(pf.passed)
        if not pf.passed:
            reasons.append(f"static_prefilter_failed:{pf.stage_failed}:{pf.reason}")

    # 4. Strict spills and flags
    spills_ok = False
    try:
        sp = _strict_int(spills, "spills")
        max_sp = _strict_int(max_allowed_spills, "max_allowed_spills")
        if sp < 0 or max_sp < 0:
            reasons.append("negative_spill_count")
        elif sp > max_sp:
            reasons.append(f"spills_exceeded:{sp}>{max_sp}")
        else:
            spills_ok = True
    except ValueError as exc:
        reasons.append(f"invalid_spill_type:{exc}")
        sp = -1
        max_sp = -1

    try:
        comp_ok = _strict_bool(compiler_ok, "compiler_ok")
        if not comp_ok:
            reasons.append("compiler_failed")
    except ValueError as exc:
        comp_ok = False
        reasons.append(f"invalid_compiler_ok:{exc}")

    try:
        num_ok = _strict_bool(numerical_pass, "numerical_pass")
        if not num_ok:
            reasons.append("numerical_failed")
    except ValueError as exc:
        num_ok = False
        reasons.append(f"invalid_numerical_pass:{exc}")

    try:
        nonreg_flag = _strict_bool(non_regression_pass, "non_regression_pass")
        if not nonreg_flag:
            reasons.append("non_regression_flag_false")
    except ValueError as exc:
        nonreg_flag = False
        reasons.append(f"invalid_non_regression_pass:{exc}")

    # 5. SOL-ExecBench scoring & baseline non-regression
    sol_score: Optional[SOLScore] = None
    if island_bound_ok:
        try:
            sol_score = compute_sol_score(measured_us, bytes_moved, flops, profile)
        except ValueError as exc:
            reasons.append(f"invalid_sol_score:{exc}")

    baseline_ok = True
    if baseline_us is not None:
        try:
            base_f = _strict_non_bool_number(baseline_us, "baseline_us")
            tol_f = _strict_non_bool_number(regression_tolerance, "regression_tolerance")
            if base_f <= 0.0:
                reasons.append("invalid_baseline_us:non_positive")
                baseline_ok = False
            elif tol_f < 0.0:
                reasons.append("invalid_regression_tolerance:negative")
                baseline_ok = False
            elif sol_score is not None and sol_score.measured_us > base_f * (1.0 + tol_f):
                reasons.append(
                    f"regression_vs_baseline:{sol_score.measured_us:.4f}us>{base_f * (1.0 + tol_f):.4f}us"
                )
                baseline_ok = False
        except ValueError as exc:
            reasons.append(f"invalid_baseline_us:{exc}")
            baseline_ok = False

    effective_nonreg = bool(nonreg_flag and baseline_ok)

    # 6. Construct Candidate & run EligibilityGate
    cand: Optional[sandrune_evolve.Candidate] = None
    gate_decision: Optional[sandrune_evolve.GateDecision] = None
    if island_bound_ok and sol_score is not None and spills_ok and cid and isl and s_reg and k_fam:
        active_gate = gate
        if active_gate is None:
            if isl in sandrune_evolve.ISLAND_SPECS:
                active_gate = sandrune_evolve.EligibilityGate()
            else:
                active_gate = BootstrapEligibilityGate(
                    extra_islands={
                        isl: {
                            "focus": f"SOL roofline and zero-spill bounds on {profile.name}",
                            "target_backend": profile.arch,
                            "default_max_spills": max_sp,
                        }
                    }
                )
        metrics: Dict[str, float] = {
            "island_score": float(sol_score.sol_pct),
            "aggregate_score": float(sol_score.sol_pct),
            "sol_ratio": float(sol_score.sol_ratio),
            "measured_us": float(sol_score.measured_us),
            "roofline_us": float(sol_score.roofline_us),
            "headroom_pct": float(sol_score.headroom_pct),
        }
        diag = dict(diagnostics) if diagnostics is not None else {}
        diag["bound_regime"] = sol_score.bound_regime
        diag["profile_name"] = profile.name
        cand = sandrune_evolve.Candidate(
            candidate_id=cid,
            island=isl,
            shape_regime=s_reg,
            kernel_family=k_fam,
            metrics=metrics,
            cert_status="proved" if (cert_status == "proved" and not any(r.startswith("cert_") for r in reasons)) else cert_status,
            event_status=event_status,
            compiler_ok=comp_ok,
            numerical_pass=num_ok,
            spills=sp,
            max_allowed_spills=max_sp,
            non_regression_pass=effective_nonreg,
            lineage=dict(lineage) if lineage is not None else {"source": "unified_gate"},
            diagnostics=diag,
        )
        gate_decision = active_gate.evaluate(cand)
        if not gate_decision.eligible:
            for r in gate_decision.reasons:
                if r not in reasons:
                    reasons.append(r)

    admitted = len(reasons) == 0 and cand is not None and gate_decision is not None and gate_decision.eligible
    if not admitted:
        cand = None

    return AdmissionVerdict(
        admitted=admitted,
        candidate_id=cid,
        island=isl,
        shape_regime=s_reg,
        reasons=tuple(dict.fromkeys(reasons)),
        cert_status=cert_status,
        event_status=event_status,
        prefilter_passed=prefilter_passed,
        sol_score=sol_score,
        candidate=cand,
        gate_decision=gate_decision,
    )


def build_bootstrap_evolution_db(
    sealed_profile: Mapping[str, Any],
    measurements: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    capacity_per_island: int = 5,
    seed: int = 20261213,
) -> BootstrapIslandEvolutionDB:
    """
    Verify a sealed unseen-chip profile fail-closed, register its GPU island + CPU
    NEON/AVX2 fallback island in a BootstrapIslandEvolutionDB, and admit any
    verified SOL-scored measurements deterministically.
    """
    gpu_prof, cpu_prof, _, arbitration = verify_sealed_profile(sealed_profile)

    extra_islands = _expected_bootstrap_extra_islands(gpu_prof, cpu_prof)

    db = BootstrapIslandEvolutionDB(
        extra_islands=extra_islands,
        capacity_per_island=capacity_per_island,
        seed=seed,
    )
    db.gpu_island = None if gpu_prof.is_cpu else gpu_prof.name
    db.cpu_island = cpu_prof.name
    db.sealed_profile_sha256 = str(sealed_profile["profile_sha256"])
    db.sealed_profile = copy.deepcopy(dict(sealed_profile))
    db.arbitration_routing = dict(arbitration)

    if measurements:
        profile_by_island: Dict[str, DeviceProfile] = {cpu_prof.name: cpu_prof}
        if not gpu_prof.is_cpu:
            profile_by_island[gpu_prof.name] = gpu_prof

        for rec in measurements:
            if not isinstance(rec, Mapping):
                raise ValueError(f"measurement record must be a mapping, got {type(rec).__name__}")
            if "island" in rec:
                isl = _strict_str(rec["island"], "measurement.island")
            else:
                isl = db.cpu_island if gpu_prof.is_cpu else gpu_prof.name
            if isl not in profile_by_island:
                raise ValueError(
                    f"Unauthorized island {isl!r} for sealed profile; expected one of {sorted(profile_by_island)}"
                )
            target_prof = profile_by_island[isl]
            verdict = admit_evolved_candidate(
                candidate_id=rec["candidate_id"],
                island=isl,
                shape_regime=rec["shape_regime"],
                kernel_family=rec["kernel_family"],
                profile=target_prof,
                cert=rec["cert"],
                trace=rec["trace"],
                measured_us=rec["measured_us"],
                bytes_moved=rec["bytes_moved"],
                flops=rec["flops"],
                baseline_us=rec.get("baseline_us"),
                spills=rec.get("spills", 0),
                max_allowed_spills=rec.get("max_allowed_spills", 0),
                compiler_ok=rec.get("compiler_ok", False),
                numerical_pass=rec.get("numerical_pass", False),
                non_regression_pass=rec.get("non_regression_pass", False),
                bindings=rec.get("bindings"),
                expected_cert_profile=rec.get("expected_cert_profile"),
                event_cert=rec.get("event_cert"),
                genome=rec.get("genome"),
                gate=db.gate,
                lineage=rec.get("lineage"),
                diagnostics=rec.get("diagnostics"),
            )
            if verdict.admitted and verdict.candidate is not None:
                db.add(verdict.candidate)
            else:
                db._step += 1
                db.rejected_log.append(
                    sandrune_evolve.GateDecision(
                        candidate_id=verdict.candidate_id or "unknown",
                        island=verdict.island or isl,
                        shape_regime=verdict.shape_regime or "unknown",
                        eligible=False,
                        reasons=verdict.reasons,
                    )
                )

    return db


def unified_gate_json(verdict: AdmissionVerdict, *, indent: int = 2) -> str:
    """Serialize AdmissionVerdict to strictly finite ASCII JSON."""
    return canonical_json_dumps(verdict.to_dict(), indent=indent)
