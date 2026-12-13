"""Unified verification + evolve gate integrating cert_checker, event_verifier, SOL-ExecBench roofline, and IslandEvolutionDB."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import sandrune_evolve
from ..verify_spirv import cert_checker, event_verifier
from .bootstrap import (
    _assert_all_finite_json,
    canonical_json_dumps,
    verify_sealed_profile,
)
from .device_profiles import DeviceProfile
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

    mem_bound_us = b_moved / (pk_bw * 1e3)
    compute_bound_us = n_flops / (pk_tf * 1e6)
    roofline_us = max(mem_bound_us, compute_bound_us)
    if not math.isfinite(roofline_us) or roofline_us <= 0.0:
        raise ValueError("roofline_us must be finite and > 0")

    sol_ratio = roofline_us / m_us
    if not math.isfinite(sol_ratio) or sol_ratio <= 0.0:
        raise ValueError("sol_ratio must be finite and > 0")

    sol_pct = sol_ratio * 100.0
    bound_regime = "memory_bound" if mem_bound_us >= compute_bound_us else "compute_bound"
    headroom_pct = max(0.0, (1.0 - sol_ratio) * 100.0)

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
        d = {
            "capacity_per_island": self.capacity_per_island,
            "seed": self.seed,
            "stagnation_threshold": self.stagnation_threshold,
            "step": self._step,
            "island_names": list(self.island_names),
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
            "arbitration_routing": dict(self.arbitration_routing),
        }
        _assert_all_finite_json(d, "BootstrapIslandEvolutionDB")
        return d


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
    compiler_ok: bool = True,
    numerical_pass: bool = True,
    non_regression_pass: bool = True,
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

    # Cross-check SPV SHA-256 between cert and trace when both exist
    if trace_obj is not None and isinstance(cert, Mapping):
        cert_arts = cert.get("artifacts")
        if isinstance(cert_arts, Mapping):
            cert_spv = cert_arts.get("candidate_spv_sha256")
            if trace_obj.spv_sha256 is not None and cert_spv is not None:
                if trace_obj.spv_sha256 != cert_spv:
                    reasons.append("spv_sha256_mismatch_cert_vs_trace")

    # Optional serialized event_trace_cert.v1 check
    if event_cert is not None:
        if not isinstance(event_cert, Mapping) or not event_verifier.verify_certificate(dict(event_cert)):
            reasons.append("event_cert_invalid")
        elif event_cert.get("verdict") != "proved":
            reasons.append(f"event_cert_verdict_not_proved:{event_cert.get('verdict')}")
        elif trace_obj is not None:
            expected_trace_sha = event_verifier._sha256_canonical(trace_obj.to_dict())
            if event_cert.get("trace_sha256") != expected_trace_sha:
                reasons.append("event_cert_trace_sha256_mismatch")

    # 3. Optional static prefilter on KernelGenome
    prefilter_passed: Optional[bool] = None
    if genome is not None:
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
    if sol_score is not None and spills_ok and cid and isl and s_reg and k_fam:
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

    db = BootstrapIslandEvolutionDB(
        extra_islands=extra_islands,
        capacity_per_island=capacity_per_island,
        seed=seed,
    )
    db.gpu_island = None if gpu_prof.is_cpu else gpu_prof.name
    db.cpu_island = cpu_prof.name
    db.sealed_profile_sha256 = str(sealed_profile["profile_sha256"])
    db.arbitration_routing = dict(arbitration)

    if measurements:
        profile_by_island: Dict[str, DeviceProfile] = {cpu_prof.name: cpu_prof}
        if not gpu_prof.is_cpu:
            profile_by_island[gpu_prof.name] = gpu_prof

        for rec in measurements:
            isl = str(rec.get("island", db.cpu_island if gpu_prof.is_cpu else gpu_prof.name))
            target_prof = profile_by_island.get(isl, cpu_prof if isl == cpu_prof.name else gpu_prof)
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
                compiler_ok=rec.get("compiler_ok", True),
                numerical_pass=rec.get("numerical_pass", True),
                non_regression_pass=rec.get("non_regression_pass", True),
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
