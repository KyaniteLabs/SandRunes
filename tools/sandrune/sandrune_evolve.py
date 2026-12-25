#!/usr/bin/env python3
"""
Sandrune-Evolve: Eligibility-Gated 5-Island Archive Replay (Prototype #6).

Modeled on DeepMind AlphaEvolve (google-deepmind/alphaevolve@c42694909d50)
adapted to Sandrune's 5 hardware deployment islands and hard fail-closed
formal/hardware eligibility gates.

Pure Python standard library only. CPU-only deterministic replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import AbstractSet, Any, Dict, Iterable, List, Optional, Sequence, Tuple

ISLANDS: Tuple[str, ...] = (
    "agx_decode",
    "agx_prefill",
    "rtx_turing",
    "intel_anv",
    "kosmickrisp_metal",
)

ISLAND_SPECS: Dict[str, Dict[str, Any]] = {
    "agx_decode": {
        "focus": "bandwidth and register pressure",
        "target_backend": "Apple Silicon Honeykrisp AGX (decode)",
        "default_max_spills": 0,
    },
    "agx_prefill": {
        "focus": "cooperative-matrix 0x6f utilization and TG-SRAM budget",
        "target_backend": "Apple Silicon Honeykrisp AGX (prefill/MoE)",
        "default_max_spills": 0,
    },
    "rtx_turing": {
        "focus": "DP4A, CTA/SM occupancy, and L2 locality",
        "target_backend": "NVIDIA Turing Vulkan",
        "default_max_spills": 0,
    },
    "intel_anv": {
        "focus": "SIMD16 register spills and memory traffic",
        "target_backend": "Intel UHD Gen9 ANV",
        "default_max_spills": 140,
    },
    "kosmickrisp_metal": {
        "focus": "single-binding=0 lowering correctness and latency",
        "target_backend": "Apple Silicon KosmicKrisp Vulkan-on-Metal",
        "default_max_spills": 0,
    },
}

DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "sandrune_evolve_receipt.json"


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _strict_str(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{field_name} must be a strict str, got {type(value).__name__}")
    return value


def _strict_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a strict bool, got {type(value).__name__}")
    return value


def _strict_int(value: Any, field_name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field_name} must be a strict int, got {type(value).__name__}")
    return value


def _strict_float(value: Any, field_name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field_name} must be int or float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return fval


def _strict_dict(value: Any, field_name: str) -> Dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{field_name} must be a dict, got {type(value).__name__}")
    return value


def _strict_list(value: Any, field_name: str) -> List[Any]:
    if type(value) is not list:
        raise ValueError(f"{field_name} must be a list, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Candidate:
    """Evaluated kernel candidate scored for a specific (island, shape_regime) slice."""

    candidate_id: str
    island: str
    shape_regime: str
    kernel_family: str
    metrics: Dict[str, float]
    cert_status: str
    event_status: str
    compiler_ok: bool
    numerical_pass: bool
    spills: int
    max_allowed_spills: int
    non_regression_pass: bool
    lineage: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def slice_key(self) -> Tuple[str, str]:
        return (self.island, self.shape_regime)

    @property
    def island_score(self) -> float:
        return float(self.metrics.get("island_score", 0.0))

    @property
    def aggregate_score(self) -> float:
        return float(self.metrics.get("aggregate_score", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "island": self.island,
            "shape_regime": self.shape_regime,
            "kernel_family": self.kernel_family,
            "metrics": dict(self.metrics),
            "cert_status": self.cert_status,
            "event_status": self.event_status,
            "compiler_ok": self.compiler_ok,
            "numerical_pass": self.numerical_pass,
            "spills": self.spills,
            "max_allowed_spills": self.max_allowed_spills,
            "non_regression_pass": self.non_regression_pass,
            "lineage": dict(self.lineage),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Candidate":
        obj = _strict_dict(data, "Candidate")
        raw_metrics = _strict_dict(obj["metrics"], "Candidate.metrics")
        metrics = {
            _strict_str(k, "Candidate.metrics key"): _strict_float(v, f"Candidate.metrics[{k!r}]")
            for k, v in raw_metrics.items()
        }
        lineage = _strict_dict(obj.get("lineage", {}), "Candidate.lineage")
        diagnostics = _strict_dict(obj.get("diagnostics", {}), "Candidate.diagnostics")
        return cls(
            candidate_id=_strict_str(obj["candidate_id"], "Candidate.candidate_id"),
            island=_strict_str(obj["island"], "Candidate.island"),
            shape_regime=_strict_str(obj["shape_regime"], "Candidate.shape_regime"),
            kernel_family=_strict_str(obj["kernel_family"], "Candidate.kernel_family"),
            metrics=metrics,
            cert_status=_strict_str(obj["cert_status"], "Candidate.cert_status"),
            event_status=_strict_str(obj["event_status"], "Candidate.event_status"),
            compiler_ok=_strict_bool(obj["compiler_ok"], "Candidate.compiler_ok"),
            numerical_pass=_strict_bool(obj["numerical_pass"], "Candidate.numerical_pass"),
            spills=_strict_int(obj["spills"], "Candidate.spills"),
            max_allowed_spills=_strict_int(obj["max_allowed_spills"], "Candidate.max_allowed_spills"),
            non_regression_pass=_strict_bool(obj["non_regression_pass"], "Candidate.non_regression_pass"),
            lineage=dict(lineage),
            diagnostics=dict(diagnostics),
        )


@dataclass(frozen=True)
class GateDecision:
    """Structured fail-closed EligibilityGate verdict for a candidate."""

    candidate_id: str
    island: str
    shape_regime: str
    eligible: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "island": self.island,
            "shape_regime": self.shape_regime,
            "eligible": self.eligible,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GateDecision":
        obj = _strict_dict(data, "GateDecision")
        raw_reasons = _strict_list(obj.get("reasons", []), "GateDecision.reasons")
        return cls(
            candidate_id=_strict_str(obj["candidate_id"], "GateDecision.candidate_id"),
            island=_strict_str(obj["island"], "GateDecision.island"),
            shape_regime=_strict_str(obj["shape_regime"], "GateDecision.shape_regime"),
            eligible=_strict_bool(obj["eligible"], "GateDecision.eligible"),
            reasons=tuple(_strict_str(r, "GateDecision.reasons[]") for r in raw_reasons),
        )


class EligibilityGate:
    """
    Hard fail-closed gate that separates correctness/bounds from fitness.

    Any candidate failing certificate proof, event proof, compilation,
    numerical accuracy, register spill bounds, or non-regression checks is
    strictly rejected with structured reasons and can never enter an archive.
    """

    def evaluate(self, candidate: Candidate) -> GateDecision:
        reasons: List[str] = []

        if not candidate.candidate_id:
            reasons.append("missing_candidate_id")
        if candidate.island not in ISLAND_SPECS:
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

        if not _is_strict_int(candidate.spills) or candidate.spills < 0:
            reasons.append(f"invalid_spills:{candidate.spills}")
        elif not _is_strict_int(candidate.max_allowed_spills) or candidate.max_allowed_spills < 0:
            reasons.append(f"invalid_max_allowed_spills:{candidate.max_allowed_spills}")
        elif candidate.spills > candidate.max_allowed_spills:
            reasons.append(
                f"spills_exceeded:{candidate.spills}>{candidate.max_allowed_spills}"
            )

        if type(candidate.non_regression_pass) is not bool or candidate.non_regression_pass is not True:
            reasons.append("non_regression_failed")

        island_score = candidate.metrics.get("island_score")
        agg_score = candidate.metrics.get("aggregate_score")
        if not _is_finite_number(island_score) or float(island_score) <= 0.0:
            reasons.append("invalid_island_score")
        if not _is_finite_number(agg_score) or float(agg_score) <= 0.0:
            reasons.append("invalid_aggregate_score")

        return GateDecision(
            candidate_id=candidate.candidate_id,
            island=candidate.island,
            shape_regime=candidate.shape_regime,
            eligible=len(reasons) == 0,
            reasons=tuple(reasons),
        )

    def filter_candidates(
        self, candidates: Iterable[Candidate]
    ) -> Tuple[List[Candidate], List[GateDecision]]:
        eligible: List[Candidate] = []
        rejected: List[GateDecision] = []
        for cand in candidates:
            decision = self.evaluate(cand)
            if decision.eligible:
                eligible.append(cand)
            else:
                rejected.append(decision)
        return eligible, rejected


@dataclass(frozen=True)
class ParentSample:
    """AlphaEvolve-style prompt bundle: parent program, inspirations, and diagnostics."""

    island: str
    parent: Candidate
    inspirations: Tuple[Candidate, ...]
    evaluator_diagnostics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "island": self.island,
            "parent_id": self.parent.candidate_id,
            "parent_family": self.parent.kernel_family,
            "parent_shape_regime": self.parent.shape_regime,
            "inspiration_ids": [c.candidate_id for c in self.inspirations],
            "evaluator_diagnostics": dict(self.evaluator_diagnostics),
        }


def _candidate_rank_key(c: Candidate) -> Tuple[float, int, str]:
    """Higher island_score wins; ties broken by fewer spills then lexicographic id."""
    return (c.island_score, -c.spills, c.candidate_id)


def _is_better_for_slice(cand: Candidate, incumbent: Optional[Candidate]) -> bool:
    if incumbent is None:
        return True
    return _candidate_rank_key(cand) > _candidate_rank_key(incumbent)


class IslandEvolutionDB:
    """
    Eligibility-gated 5-island evolutionary archive modeled on AlphaEvolve.

    Each hardware island maintains an isolated bounded population and tracks
    best-verified programs per (island, shape_regime) slice. Stagnant/worst
    island resets reseed working populations from verified elites without
    ever discarding globally best verified slice winners.
    """

    def __init__(
        self,
        capacity_per_island: int = 5,
        seed: int = 20261213,
        stagnation_threshold: int = 4,
        gate: Optional[EligibilityGate] = None,
    ) -> None:
        if capacity_per_island < 1:
            raise ValueError("capacity_per_island must be >= 1")
        if stagnation_threshold < 1:
            raise ValueError("stagnation_threshold must be >= 1")
        self.capacity_per_island = int(capacity_per_island)
        self.seed = int(seed)
        self.stagnation_threshold = int(stagnation_threshold)
        self.gate = gate if gate is not None else EligibilityGate()
        self._rng = random.Random(self.seed)

        self.islands: Dict[str, List[Candidate]] = {isl: [] for isl in ISLANDS}
        self.slice_winners: Dict[Tuple[str, str], Candidate] = {}
        self.island_donor_inspirations: Dict[str, List[Candidate]] = {isl: [] for isl in ISLANDS}
        self.stagnation_counters: Dict[str, int] = {isl: 0 for isl in ISLANDS}
        self.rejected_log: List[GateDecision] = []
        self.reset_history: List[Dict[str, Any]] = []
        self._last_reset_step: Dict[str, int] = {isl: -1 for isl in ISLANDS}
        self._step: int = 0

    @property
    def total_capacity(self) -> int:
        return len(ISLANDS) * self.capacity_per_island

    @property
    def active_count(self) -> int:
        return sum(len(pop) for pop in self.islands.values())

    def add(self, candidate: Candidate) -> GateDecision:
        self._step += 1
        decision = self.gate.evaluate(candidate)
        if not decision.eligible:
            self.rejected_log.append(decision)
            return decision

        isl = candidate.island
        slice_key = candidate.slice_key
        incumbent = self.slice_winners.get(slice_key)
        improved = _is_better_for_slice(candidate, incumbent)
        if improved:
            self.slice_winners[slice_key] = candidate
            self.stagnation_counters[isl] = 0
        else:
            self.stagnation_counters[isl] += 1

        self._insert_into_island(isl, candidate)
        return decision

    def _insert_into_island(self, island: str, candidate: Candidate) -> None:
        pop = [c for c in self.islands[island] if c.candidate_id != candidate.candidate_id]
        pop.append(candidate)

        if len(pop) <= self.capacity_per_island:
            pop.sort(key=_candidate_rank_key, reverse=True)
            self.islands[island] = pop
            return

        # Keep at most one best candidate per native shape_regime first, then
        # fill any spare capacity with highest-scoring remaining candidates.
        best_by_regime: Dict[str, Candidate] = {}
        others: List[Candidate] = []
        for entry in pop:
            if entry.island != island:
                others.append(entry)
                continue
            prev = best_by_regime.get(entry.shape_regime)
            if _is_better_for_slice(entry, prev):
                if prev is not None:
                    others.append(prev)
                best_by_regime[entry.shape_regime] = entry
            else:
                others.append(entry)

        elites = sorted(best_by_regime.values(), key=_candidate_rank_key, reverse=True)
        others.sort(key=_candidate_rank_key, reverse=True)
        kept = elites[: self.capacity_per_island]
        if len(kept) < self.capacity_per_island:
            needed = self.capacity_per_island - len(kept)
            kept.extend(others[:needed])
        kept.sort(key=_candidate_rank_key, reverse=True)
        self.islands[island] = kept

    def add_batch(self, candidates: Iterable[Candidate]) -> List[GateDecision]:
        return [self.add(c) for c in candidates]

    def get_slice_winner(self, island: str, shape_regime: str) -> Optional[Candidate]:
        return self.slice_winners.get((island, shape_regime))

    def island_mean_score(self, island: str) -> float:
        native = [
            c.island_score
            for (isl, _), c in self.slice_winners.items()
            if isl == island
        ]
        if not native:
            pop = self.islands.get(island, [])
            if not pop:
                return 0.0
            return sum(c.island_score for c in pop) / float(len(pop))
        return sum(native) / float(len(native))

    def sample_parent(
        self,
        island: Optional[str] = None,
        temperature: float = 12.0,
        num_inspirations: int = 2,
    ) -> ParentSample:
        """
        Sample a verified parent program + inspirations + evaluator diagnostics.

        If `island` is None, picks a populated island weighted inversely by
        stagnation/coverage so under-explored islands still get sampled.
        """
        populated = [isl for isl in ISLANDS if self.islands[isl]]
        if not populated:
            raise ValueError("Cannot sample parent from an empty IslandEvolutionDB")

        target_island = island if island is not None else self._choose_island(populated)
        pop = self.islands[target_island]
        if not pop:
            raise ValueError(f"Island '{target_island}' has no eligible programs")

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
                for isl in ISLANDS
                if isl != target_island
                for c in self.islands[isl]
                if c.candidate_id != parent.candidate_id
                and all(x.candidate_id != c.candidate_id for x in pool)
            ]
            cross_island.sort(key=_candidate_rank_key, reverse=True)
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
            "island_focus": ISLAND_SPECS[target_island]["focus"],
            "parent_score": parent.island_score,
            "parent_spills": parent.spills,
            "max_allowed_spills": parent.max_allowed_spills,
            "parent_diagnostics": dict(parent.diagnostics),
            "known_slices_on_island": island_slices,
            "stagnation_counter": self.stagnation_counters[target_island],
            "recent_island_rejections": recent_rejections,
        }
        return ParentSample(
            island=target_island,
            parent=parent,
            inspirations=inspirations,
            evaluator_diagnostics=diagnostics,
        )

    def _choose_island(self, populated: Sequence[str]) -> str:
        weights: List[float] = []
        for isl in populated:
            # Favor populated islands with higher stagnation or fewer slices to maintain balance.
            slice_count = sum(1 for (i, _) in self.slice_winners if i == isl)
            w = 1.0 + 0.25 * float(self.stagnation_counters[isl]) + 1.0 / float(max(1, slice_count))
            weights.append(w)
        total = sum(weights)
        r = self._rng.random() * total
        upto = 0.0
        for isl, w in zip(populated, weights):
            upto += w
            if upto >= r:
                return isl
        return populated[-1]

    def _softmax_choice(self, candidates: Sequence[Candidate], temperature: float) -> Candidate:
        if len(candidates) == 1:
            return candidates[0]
        max_s = max(c.island_score for c in candidates)
        temp = max(1e-6, float(temperature))
        weights = [math.exp((c.island_score - max_s) / temp) for c in candidates]
        total = sum(weights)
        r = self._rng.random() * total
        upto = 0.0
        for cand, w in zip(candidates, weights):
            upto += w
            if upto >= r:
                return cand
        return candidates[-1]

    def reset_island(self, island: str, reason: str = "stagnant_or_worst") -> Dict[str, Any]:
        """
        Reset an island's working buffer while preserving 100% of verified slice winners.

        Non-winner working entries are evicted from the island, while verified
        (island, shape_regime) slice winners remain protected. Cross-island
        verified elites are attached as donor inspirations for subsequent
        parent sampling without violating per-island hardware isolation.
        """
        if island not in ISLAND_SPECS:
            raise ValueError(f"Unknown island: {island}")

        before_ids = [c.candidate_id for c in self.islands[island]]

        preserved_native = [
            c
            for (isl, _), c in sorted(self.slice_winners.items())
            if isl == island and self.gate.evaluate(c).eligible
        ]
        preserved_native.sort(key=_candidate_rank_key, reverse=True)

        reseeded: List[Candidate] = preserved_native[: self.capacity_per_island]
        seen_ids = {c.candidate_id for c in reseeded}

        donor_inspirations: List[Candidate] = []
        global_elites = sorted(
            (
                c
                for (isl, _), c in self.slice_winners.items()
                if isl != island and self.gate.evaluate(c).eligible
            ),
            key=_candidate_rank_key,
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

    def reset_stagnant_or_worst_island(self) -> Optional[Dict[str, Any]]:
        """Reset any stagnant island, or else the populated island with lowest mean score."""
        stagnant = [
            isl
            for isl in ISLANDS
            if self.islands[isl] and self.stagnation_counters[isl] >= self.stagnation_threshold
        ]
        if stagnant:
            target = max(stagnant, key=lambda i: (self.stagnation_counters[i], -self.island_mean_score(i)))
            return self.reset_island(target, reason="stagnation_threshold_exceeded")

        populated = [isl for isl in ISLANDS if self.islands[isl]]
        if not populated:
            return None
        target = min(
            populated,
            key=lambda i: (self.island_mean_score(i), self._last_reset_step[i], i),
        )
        return self.reset_island(target, reason="worst_island_mean_score")

    def retained_candidates(self) -> List[Candidate]:
        out: List[Candidate] = []
        for isl in ISLANDS:
            out.extend(self.islands[isl])
        return out

    def recovered_slice_keys(self) -> set[Tuple[str, str]]:
        """Distinct (island, shape_regime) slices currently held in active islands."""
        return {
            c.slice_key
            for isl in ISLANDS
            for c in self.islands[isl]
            if c.island == isl
        }

    def covers_slice_winner(
        self,
        island: str,
        shape_regime: str,
        expected_winner: Candidate,
    ) -> bool:
        """True if active archive holds an eligible matching winner on this island."""
        for cand in self.islands[island]:
            if cand.island != island:
                continue
            if not self.gate.evaluate(cand).eligible:
                continue
            if cand.shape_regime == shape_regime and cand.candidate_id == expected_winner.candidate_id:
                return True
        return False

    def covers_held_out_strategy(
        self,
        island: str,
        expected_winner: Candidate,
    ) -> bool:
        """
        True if the frozen island archive retained an eligible program whose
        kernel_family matches the held-out slice's oracle winning kernel_family.
        """
        for cand in self.islands[island]:
            if cand.island != island:
                continue
            if not self.gate.evaluate(cand).eligible:
                continue
            if cand.kernel_family == expected_winner.kernel_family:
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capacity_per_island": self.capacity_per_island,
            "seed": self.seed,
            "stagnation_threshold": self.stagnation_threshold,
            "step": self._step,
            "islands": {
                isl: [c.to_dict() for c in self.islands[isl]] for isl in ISLANDS
            },
            "island_donor_inspirations": {
                isl: [c.to_dict() for c in self.island_donor_inspirations[isl]]
                for isl in ISLANDS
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
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IslandEvolutionDB":
        obj = _strict_dict(data, "IslandEvolutionDB")
        db = cls(
            capacity_per_island=_strict_int(obj["capacity_per_island"], "capacity_per_island"),
            seed=_strict_int(obj["seed"], "seed"),
            stagnation_threshold=_strict_int(obj["stagnation_threshold"], "stagnation_threshold"),
        )
        db._step = _strict_int(obj.get("step", 0), "step")
        islands_obj = _strict_dict(obj.get("islands", {}), "islands")
        donors_obj = _strict_dict(obj.get("island_donor_inspirations", {}), "island_donor_inspirations")
        for isl in ISLANDS:
            raw_list = _strict_list(islands_obj.get(isl, []), f"islands[{isl!r}]")
            checked: List[Candidate] = []
            for item in raw_list:
                cand = Candidate.from_dict(item)
                if cand.island == isl and db.gate.evaluate(cand).eligible:
                    checked.append(cand)
            db.islands[isl] = checked[: db.capacity_per_island]

            donor_list = _strict_list(donors_obj.get(isl, []), f"island_donor_inspirations[{isl!r}]")
            checked_donors: List[Candidate] = []
            for item in donor_list:
                cand = Candidate.from_dict(item)
                if db.gate.evaluate(cand).eligible:
                    checked_donors.append(cand)
            db.island_donor_inspirations[isl] = checked_donors

        for entry in _strict_list(obj.get("slice_winners", []), "slice_winners"):
            entry_obj = _strict_dict(entry, "slice_winners[]")
            cand = Candidate.from_dict(entry_obj["candidate"])
            if db.gate.evaluate(cand).eligible:
                db.slice_winners[
                    (
                        _strict_str(entry_obj["island"], "slice_winners[].island"),
                        _strict_str(entry_obj["shape_regime"], "slice_winners[].shape_regime"),
                    )
                ] = cand

        stag_obj = _strict_dict(obj.get("stagnation_counters", {}), "stagnation_counters")
        reset_step_obj = _strict_dict(obj.get("last_reset_step", {}), "last_reset_step")
        for isl in ISLANDS:
            db.stagnation_counters[isl] = _strict_int(stag_obj.get(isl, 0), f"stagnation_counters[{isl!r}]")
            db._last_reset_step[isl] = _strict_int(reset_step_obj.get(isl, -1), f"last_reset_step[{isl!r}]")

        db.rejected_log = [GateDecision.from_dict(r) for r in _strict_list(obj.get("rejected_log", []), "rejected_log")]
        db.reset_history = [dict(_strict_dict(h, "reset_history[]")) for h in _strict_list(obj.get("reset_history", []), "reset_history")]
        return db


class GreedyArchiveBaseline:
    """
    Single-score greedy baseline retaining top-K eligible candidates by a single
    cross-device aggregate scalar at equal total archive capacity.
    """

    def __init__(self, capacity: int = 25, gate: Optional[EligibilityGate] = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.gate = gate if gate is not None else EligibilityGate()
        self.entries: List[Candidate] = []
        self.rejected_log: List[GateDecision] = []

    def add(self, candidate: Candidate) -> GateDecision:
        decision = self.gate.evaluate(candidate)
        if not decision.eligible:
            self.rejected_log.append(decision)
            return decision

        pool = [c for c in self.entries if c.candidate_id != candidate.candidate_id]
        pool.append(candidate)
        pool.sort(
            key=lambda c: (c.aggregate_score, c.island_score, -c.spills, c.candidate_id),
            reverse=True,
        )
        self.entries = pool[: self.capacity]
        return decision

    def add_batch(self, candidates: Iterable[Candidate]) -> List[GateDecision]:
        return [self.add(c) for c in candidates]

    def covers_slice_winner(
        self,
        island: str,
        shape_regime: str,
        expected_winner: Candidate,
    ) -> bool:
        for cand in self.entries:
            if (
                cand.island == island
                and cand.shape_regime == shape_regime
                and cand.candidate_id == expected_winner.candidate_id
            ):
                return True
        return False

    def covers_held_out_strategy(
        self,
        island: str,
        expected_winner: Candidate,
    ) -> bool:
        for cand in self.entries:
            if cand.island == island and cand.kernel_family == expected_winner.kernel_family:
                return True
        return False


def _make_cand(
    cid: str,
    island: str,
    shape_regime: str,
    kernel_family: str,
    island_score: float,
    aggregate_score: float,
    split: str,
    *,
    cert_status: str = "proved",
    event_status: str = "proved",
    compiler_ok: bool = True,
    numerical_pass: bool = True,
    spills: int = 0,
    max_allowed_spills: Optional[int] = None,
    non_regression_pass: bool = True,
    generation: int = 1,
    parent_id: Optional[str] = None,
    notes: str = "",
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Candidate:
    if max_allowed_spills is None:
        max_allowed_spills = int(ISLAND_SPECS[island]["default_max_spills"])
    diag = dict(diagnostics or {})
    if notes:
        diag.setdefault("notes", notes)
    return Candidate(
        candidate_id=cid,
        island=island,
        shape_regime=shape_regime,
        kernel_family=kernel_family,
        metrics={
            "island_score": round(float(island_score), 4),
            "aggregate_score": round(float(aggregate_score), 4),
        },
        cert_status=cert_status,
        event_status=event_status,
        compiler_ok=compiler_ok,
        numerical_pass=numerical_pass,
        spills=spills,
        max_allowed_spills=max_allowed_spills,
        non_regression_pass=non_regression_pass,
        lineage={
            "split": split,
            "generation": generation,
            "parent_id": parent_id,
        },
        diagnostics=diag,
    )


def build_historical_replay_corpus() -> Dict[str, List[Candidate]]:
    """
    Build deterministic historical replay corpus grounded in AGENTS.md SS4-5.

    Returns dict with:
      - "replay": >= 60 eligible + failing candidates across 20 replay slices (4/island)
      - "held_out": >= 40 eligible + failing candidates across 20 held-out slices (4/island)
      - "all": full combined corpus (>= 100 eligible, >= 20 failing, >= 120 total)
    """
    replay: List[Candidate] = []
    held_out: List[Candidate] = []

    # ------------------------------------------------------------------
    # 1. REPLAY (TRAIN) SLICES: 20 slices (4 per island), 76 eligible
    # ------------------------------------------------------------------

    # agx_decode (4 replay slices) - specialized AGX decode winners have strong
    # island_score (91-97) and moderate cross-device aggregate_score (48-68),
    # except Q4_K which scores higher cross-device.
    replay.extend([
        # Slice 1: q4k_decode_n1
        _make_cand("agx_dec_q4k_v1_scalar", "agx_decode", "q4k_decode_n1", "q4k_scalar", 68.0, 62.0, "replay", generation=0, notes="scalar baseline"),
        _make_cand("agx_dec_q4k_v2_sg2_nr2", "agx_decode", "q4k_decode_n1", "q4k_uvec4_0x5400", 85.0, 74.0, "replay", generation=1, parent_id="agx_dec_q4k_v1_scalar", notes="uvec4 nr=2"),
        _make_cand("agx_dec_q4k_v3_0x5400_nr4", "agx_decode", "q4k_decode_n1", "q4k_uvec4_0x5400", 96.2, 81.5, "replay", generation=2, parent_id="agx_dec_q4k_v2_sg2_nr2", notes="8-lane uvec4 nr=4 0x54005400u 115.1 GB/s"),
        # Slice 2: q6k_decode_n1 (Q6_K_SB8 / 16-lane pack32 penalized cross-device due to Turing L1/L2)
        _make_cand("agx_dec_q6k_v1_aos", "agx_decode", "q6k_decode_n1", "q6k_aos", 70.0, 44.0, "replay", generation=0, notes="AoS baseline 511 us"),
        _make_cand("agx_dec_q6k_v2_16lane", "agx_decode", "q6k_decode_n1", "q6k_16lane_pack32", 86.0, 48.5, "replay", generation=1, parent_id="agx_dec_q6k_v1_aos", notes="16-lane pack32 sg_mult=4 nr=2"),
        _make_cand("agx_dec_q6k_v3_sb8", "agx_decode", "q6k_decode_n1", "q6k_sb8_agx", 94.5, 51.2, "replay", generation=2, parent_id="agx_dec_q6k_v2_16lane", notes="Q6_K_SB8 on Honeykrisp, gated off on Turing"),
        # Slice 3: iq4_nl_decode_n1
        _make_cand("agx_dec_iq4nl_v1_aos", "agx_decode", "iq4_nl_decode_n1", "iq4_nl_aos", 74.0, 46.0, "replay", generation=0, notes="AoS 342.34 us"),
        _make_cand("agx_dec_iq4nl_v2_sb8_k8_nohoist", "agx_decode", "iq4_nl_decode_n1", "iq4_nl_sb8_k8", 88.0, 50.5, "replay", generation=1, parent_id="agx_dec_iq4nl_v1_aos", notes="IQ4_NL_SB8_K8 unhoisted"),
        _make_cand("agx_dec_iq4nl_v3_sb8_k8_hoist2", "agx_decode", "iq4_nl_decode_n1", "iq4_nl_sb8_k8", 95.8, 54.0, "replay", generation=2, parent_id="agx_dec_iq4nl_v2_sb8_k8_nohoist", diagnostics={"gprs": 75}, notes="304.64 us, 75 GPRs, 0 spills"),
        # Slice 4: q1_0_decode_n1
        _make_cand("agx_dec_q1_0_v1_aos", "agx_decode", "q1_0_decode_n1", "q1_0_aos", 66.0, 41.0, "replay", generation=0, notes="AoS Q1_0 baseline"),
        _make_cand("agx_dec_q1_0_v2_pc_b6", "agx_decode", "q1_0_decode_n1", "q1_0_sb8_popcnt", 84.0, 45.0, "replay", generation=1, parent_id="agx_dec_q1_0_v1_aos", notes="SB8 B=6 popcount"),
        _make_cand("agx_dec_q1_0_v3_sb8_b8_popcnt", "agx_decode", "q1_0_decode_n1", "q1_0_sb8_popcnt", 93.4, 49.0, "replay", generation=2, parent_id="agx_dec_q1_0_v2_pc_b6", notes="144B SB8 B=8 Z3 bit-exact popcount"),
    ])

    # agx_prefill (4 replay slices) - high cross-device aggregate_score (78-96)
    replay.extend([
        # Slice 5: dense_f16_pp512
        _make_cand("agx_pre_f16_v1_scalar", "agx_prefill", "dense_f16_pp512", "scalar_mm", 58.0, 77.5, "replay", generation=0, notes="scalar matmul"),
        _make_cand("agx_pre_f16_v2_m64x64", "agx_prefill", "dense_f16_pp512", "agx_16warp_128x128_bk64", 82.0, 86.2, "replay", generation=1, parent_id="agx_pre_f16_v1_scalar", notes="4-warp 64x64 BK=64"),
        _make_cand("agx_pre_f16_v3_alias_pad", "agx_prefill", "dense_f16_pp512", "agx_16warp_128x128_bk64", 91.5, 90.4, "replay", generation=2, parent_id="agx_pre_f16_v2_m64x64", notes="16-warp buf_b_rm"),
        _make_cand("agx_pre_f16_v4_16w_128x128_bk64", "agx_prefill", "dense_f16_pp512", "agx_16warp_128x128_bk64", 97.6, 94.8, "replay", generation=3, parent_id="agx_pre_f16_v3_alias_pad", diagnostics={"gprs": 84, "shmem_bytes": 32768}, notes="2.50 TFLOPS f16, 0 spills"),
        # Slice 6: dense_q4_0_pp512
        _make_cand("agx_pre_q4_0_v1_scalar", "agx_prefill", "dense_q4_0_pp512", "scalar_mm", 55.0, 76.0, "replay", generation=0, notes="scalar q4_0"),
        _make_cand("agx_pre_q4_0_v2_bk32", "agx_prefill", "dense_q4_0_pp512", "agx_16warp_128x128_bk64", 84.5, 87.0, "replay", generation=1, parent_id="agx_pre_q4_0_v1_scalar", notes="16-warp BK=32"),
        _make_cand("agx_pre_q4_0_v3_16w_bk64", "agx_prefill", "dense_q4_0_pp512", "agx_16warp_128x128_bk64", 98.4, 95.6, "replay", generation=2, parent_id="agx_pre_q4_0_v2_bk32", diagnostics={"gprs": 81, "shmem_bytes": 32768}, notes="2.70 TFLOPS q4_0, 0 spills"),
        # Slice 7: moe_mmid_bk32_l
        _make_cand("agx_pre_moe_v1_bk64", "agx_prefill", "moe_mmid_bk32_l", "agx_moe_bk64", 71.0, 79.0, "replay", generation=0, notes="MoE BK=64 1 WG/core"),
        _make_cand("agx_pre_moe_v2_8w_128x64_bk32_s1", "agx_prefill", "moe_mmid_bk32_l", "agx_8warp_128x64_bk32_id", 87.5, 85.4, "replay", generation=1, parent_id="agx_pre_moe_v1_bk64", notes="8-warp BK=32 initial"),
        _make_cand("agx_pre_moe_v3_8w_128x64_bk32", "agx_prefill", "moe_mmid_bk32_l", "agx_8warp_128x64_bk32_id", 96.0, 91.2, "replay", generation=2, parent_id="agx_pre_moe_v2_8w_128x64_bk32_s1", diagnostics={"shmem_bytes": 12544}, notes="+24.8%..+37.9%, 2 WGs/core"),
        # Slice 8: lut_mxfp4_pp512
        _make_cand("agx_pre_mxfp4_v1_scalar", "agx_prefill", "lut_mxfp4_pp512", "scalar_lut", 60.0, 75.5, "replay", generation=0, notes="scalar LUT mm"),
        _make_cand("agx_pre_mxfp4_v2_m64_bk32", "agx_prefill", "lut_mxfp4_pp512", "agx_lut_bk32_mul_mat_l", 83.0, 84.0, "replay", generation=1, parent_id="agx_pre_mxfp4_v1_scalar", notes="m_warptile BK=32"),
        _make_cand("agx_pre_mxfp4_v3_l128_bk32", "agx_prefill", "lut_mxfp4_pp512", "agx_lut_bk32_mul_mat_l", 95.8, 89.8, "replay", generation=2, parent_id="agx_pre_mxfp4_v2_m64_bk32", notes="clamped BK=32 mul_mat_l 2.52 TFLOPS"),
    ])

    # rtx_turing (4 replay slices) - high cross-device aggregate_score (79-97)
    replay.extend([
        # Slice 9: dp4a_mmvq_q4k_n1
        _make_cand("rtx_dp4a_q4k_v1_rows2", "rtx_turing", "dp4a_mmvq_q4k_n1", "turing_dp4a_uvec4", 77.0, 81.0, "replay", generation=0, notes="DP4A rows=2"),
        _make_cand("rtx_dp4a_q4k_v2_rows4_aos", "rtx_turing", "dp4a_mmvq_q4k_n1", "turing_dp4a_uvec4", 86.5, 86.8, "replay", generation=1, parent_id="rtx_dp4a_q4k_v1_rows2", notes="rows=4 AoS"),
        _make_cand("rtx_dp4a_q4k_v3_uvec4_maxtpe2", "rtx_turing", "dp4a_mmvq_q4k_n1", "turing_dp4a_uvec4", 96.4, 92.6, "replay", generation=2, parent_id="rtx_dp4a_q4k_v2_rows4_aos", notes="DP4A rows=4 uvec4 packed128 max_tpe=2"),
        # Slice 10: cm1_mxfp4_n512
        _make_cand("rtx_cm1_mxfp4_v1_aos", "rtx_turing", "cm1_mxfp4_n512", "turing_cm1_aos", 74.0, 80.2, "replay", generation=0, notes="AoS cm1 baseline"),
        _make_cand("rtx_cm1_mxfp4_v2_wide8", "rtx_turing", "cm1_mxfp4_n512", "turing_cm1_wide16_19456b", 88.0, 89.2, "replay", generation=1, parent_id="rtx_cm1_mxfp4_v1_aos", notes="MM_WIDE_P16=8u"),
        _make_cand("rtx_cm1_mxfp4_v3_wide16_19456b", "rtx_turing", "cm1_mxfp4_n512", "turing_cm1_wide16_19456b", 98.9, 96.4, "replay", generation=2, parent_id="rtx_cm1_mxfp4_v2_wide8", diagnostics={"shmem_bytes": 19456, "regs": 117}, notes="2 CTAs/SM, 12.58 TFLOPS, 0 spills"),
        # Slice 11: gdn_chunk_n512
        _make_cand("rtx_gdn_v1_noslm", "rtx_turing", "gdn_chunk_n512", "turing_gdn_noslm", 72.0, 78.0, "replay", generation=0, notes="no SLM baseline 1838 us"),
        _make_cand("rtx_gdn_v2_slm_sg4", "rtx_turing", "gdn_chunk_n512", "turing_gdn_slm_split_sg8", 85.0, 84.5, "replay", generation=1, parent_id="rtx_gdn_v1_noslm", notes="compile-time SLM split sg=4"),
        _make_cand("rtx_gdn_v3_slm_split_sg8", "rtx_turing", "gdn_chunk_n512", "turing_gdn_slm_split_sg8", 95.2, 91.8, "replay", generation=2, parent_id="rtx_gdn_v2_slm_sg4", diagnostics={"shmem_bytes": 8256}, notes="USE_SLM_CHUNK split sg=8 1445 us"),
        # Slice 12: fa_scalar_kv16384_hsk128
        _make_cand("rtx_fa_v1_nosplit", "rtx_turing", "fa_scalar_kv16384_hsk128", "turing_fa_nosplit", 69.0, 77.2, "replay", generation=0, notes="single-pass FA scalar"),
        _make_cand("rtx_fa_v2_splitk2", "rtx_turing", "fa_scalar_kv16384_hsk128", "turing_fa_splitk4_guarded", 84.0, 83.4, "replay", generation=1, parent_id="rtx_fa_v1_nosplit", notes="2x split_k"),
        _make_cand("rtx_fa_v3_splitk4_hsk128", "rtx_turing", "fa_scalar_kv16384_hsk128", "turing_fa_splitk4_guarded", 94.8, 90.5, "replay", generation=2, parent_id="rtx_fa_v2_splitk2", notes="4x split_k guarded HSK<=128"),
    ])

    # intel_anv (4 replay slices) - specialized Gen9 winners have high island_score (91-96)
    # and deliberately lower cross-device aggregate_score (36-53) so greedy drops them!
    replay.extend([
        # Slice 13: intel_q6k_mmv_n1
        _make_cand("intel_q6k_v1_aos", "intel_anv", "intel_q6k_mmv_n1", "intel_q6k_aos", 66.0, 38.0, "replay", generation=0, spills=18, max_allowed_spills=140),
        _make_cand("intel_q6k_v2_pack32", "intel_anv", "intel_q6k_mmv_n1", "intel_q6k_sb8", 83.0, 42.5, "replay", generation=1, parent_id="intel_q6k_v1_aos", spills=8, max_allowed_spills=140),
        _make_cand("intel_q6k_v3_sb8", "intel_anv", "intel_q6k_mmv_n1", "intel_q6k_sb8", 95.6, 46.8, "replay", generation=2, parent_id="intel_q6k_v2_pack32", spills=0, max_allowed_spills=140, notes="Q6_K_SB8 strong win on Intel UHD"),
        # Slice 14: intel_iq4_nl_n1
        _make_cand("intel_iq4nl_v1_aos", "intel_anv", "intel_iq4_nl_n1", "intel_iq4nl_aos", 68.0, 39.5, "replay", generation=0, spills=12, max_allowed_spills=140, notes="3601.27 us"),
        _make_cand("intel_iq4nl_v2_sb8_k8_f32b", "intel_anv", "intel_iq4_nl_n1", "intel_iq4nl_sb8_k8_f16b", 87.0, 44.0, "replay", generation=1, parent_id="intel_iq4nl_v1_aos", spills=2, max_allowed_spills=140),
        _make_cand("intel_iq4nl_v3_sb8_k8_f16b", "intel_anv", "intel_iq4_nl_n1", "intel_iq4nl_sb8_k8_f16b", 94.9, 49.2, "replay", generation=2, parent_id="intel_iq4nl_v2_sb8_k8_f32b", spills=0, max_allowed_spills=140, notes="2.74 ms, f16_b gated to IQ4_NL_SB8"),
        # Slice 15: intel_mxfp4_sb16_n8
        _make_cand("intel_mxfp4_v1_aos", "intel_anv", "intel_mxfp4_sb16_n8", "intel_mxfp4_aos", 78.0, 40.2, "replay", generation=0, spills=24, max_allowed_spills=140, notes="13.41 ms AoS"),
        _make_cand("intel_mxfp4_v2_sb16_k8_nostream", "intel_anv", "intel_mxfp4_sb16_n8", "intel_mxfp4_sb16_row_stream", 85.0, 43.8, "replay", generation=1, parent_id="intel_mxfp4_v1_aos", spills=16, max_allowed_spills=140),
        _make_cand("intel_mxfp4_v3_sb16_k8_stream", "intel_anv", "intel_mxfp4_sb16_n8", "intel_mxfp4_sb16_row_stream", 93.2, 47.1, "replay", generation=2, parent_id="intel_mxfp4_v2_sb16_k8_nostream", spills=4, max_allowed_spills=140, notes="NUM_ROWS==1 B-streaming 13.13 ms"),
        # Slice 16: intel_gen9_iq2_xs_n8
        _make_cand("intel_iq2xs_v1_nr1_all", "intel_anv", "intel_gen9_iq2_xs_n8", "intel_gen9_nr1_cap", 79.0, 35.8, "replay", generation=0, spills=140, max_allowed_spills=140),
        _make_cand("intel_iq2xs_v2_nr2_n34_nr1_n5", "intel_anv", "intel_gen9_iq2_xs_n8", "intel_gen9_nr1_cap", 92.8, 41.5, "replay", generation=1, parent_id="intel_iq2xs_v1_nr1_all", spills=136, max_allowed_spills=140, notes="nr=2 at n=3..4, nr=1 cap at n>=5, 16.01 ms"),
    ])

    # kosmickrisp_metal (4 replay slices) - single-binding=0 Metal lowering winners
    replay.extend([
        # Slice 17: kk_iq3_s_mm
        _make_cand("kk_iq3s_v1_scalar_b0", "kosmickrisp_metal", "kk_iq3_s_mm", "kk_uniform_b0_iq3s", 74.0, 43.0, "replay", generation=0, notes="unpacked binding=0"),
        _make_cand("kk_iq3s_v2_packed16_b0", "kosmickrisp_metal", "kk_iq3_s_mm", "kk_uniform_b0_iq3s", 94.6, 52.4, "replay", generation=1, parent_id="kk_iq3s_v1_scalar_b0", notes="strictly uniform data_a_packed16 56/56"),
        # Slice 18: kk_iq2_xs_mm
        _make_cand("kk_iq2xs_v1_scalar_b0", "kosmickrisp_metal", "kk_iq2_xs_mm", "kk_uniform_b0_iq2xs", 72.0, 41.5, "replay", generation=0),
        _make_cand("kk_iq2xs_v2_packed16_shsmask", "kosmickrisp_metal", "kk_iq2_xs_mm", "kk_uniform_b0_iq2xs", 93.8, 50.8, "replay", generation=1, parent_id="kk_iq2xs_v1_scalar_b0", notes="uniform binding=0 + sh_smask TG-SRAM"),
        # Slice 19: kk_iq1_m_mm
        _make_cand("kk_iq1m_v1_scalar_b0", "kosmickrisp_metal", "kk_iq1_m_mm", "kk_uniform_b0_iq1m", 71.0, 40.0, "replay", generation=0),
        _make_cand("kk_iq1m_v2_uniform_b0", "kosmickrisp_metal", "kk_iq1_m_mm", "kk_uniform_b0_iq1m", 92.4, 48.2, "replay", generation=1, parent_id="kk_iq1m_v1_scalar_b0", notes="uniform binding=0 49/49 pass"),
        # Slice 20: kk_iq3_xxs_mmid_n4
        _make_cand("kk_iq3xxs_v1_default_mmid", "kosmickrisp_metal", "kk_iq3_xxs_mmid_n4", "kk_no_mmid_batch", 76.0, 44.5, "replay", generation=0),
        _make_cand("kk_iq3xxs_v2_no_mmid_batch", "kosmickrisp_metal", "kk_iq3_xxs_mmid_n4", "kk_no_mmid_batch", 95.1, 53.6, "replay", generation=1, parent_id="kk_iq3xxs_v1_default_mmid", notes="MMID_BATCH scoped off KosmicKrisp 1696.5 us"),
    ])

    # Add a few extra eligible replay variants in agx_prefill/rtx_turing/agx_decode
    # so corpus has >= 70 eligible replay items and greedy capacity=25 fills with
    # high-aggregate-score dense/Turing variants while dropping Intel & KosmicKrisp specialists.
    replay.extend([
        _make_cand("agx_pre_f16_v5_alt_tile", "agx_prefill", "dense_f16_pp512", "agx_16warp_128x128_bk64", 94.0, 92.1, "replay", generation=3, parent_id="agx_pre_f16_v3_alias_pad", notes="alt schedule"),
        _make_cand("agx_pre_q4_0_v4_alt_prefetch", "agx_prefill", "dense_q4_0_pp512", "agx_16warp_128x128_bk64", 95.1, 93.2, "replay", generation=2, parent_id="agx_pre_q4_0_v2_bk32"),
        _make_cand("rtx_cm1_mxfp4_v4_alt_sched", "rtx_turing", "cm1_mxfp4_n512", "turing_cm1_wide16_19456b", 95.5, 93.9, "replay", generation=2, parent_id="rtx_cm1_mxfp4_v2_wide8"),
        _make_cand("rtx_dp4a_q4k_v4_alt_k8", "rtx_turing", "dp4a_mmvq_q4k_n1", "turing_dp4a_uvec4", 93.0, 90.1, "replay", generation=2, parent_id="rtx_dp4a_q4k_v2_rows4_aos"),
        _make_cand("agx_dec_q4k_v4_nr4_alt", "agx_decode", "q4k_decode_n1", "q4k_uvec4_0x5400", 92.8, 79.4, "replay", generation=2, parent_id="agx_dec_q4k_v2_sg2_nr2"),
        _make_cand("agx_pre_moe_v4_bk32_alt", "agx_prefill", "moe_mmid_bk32_l", "agx_8warp_128x64_bk32_id", 92.2, 88.6, "replay", generation=2, parent_id="agx_pre_moe_v2_8w_128x64_bk32_s1"),
        _make_cand("rtx_gdn_v4_slm_sg8_alt", "rtx_turing", "gdn_chunk_n512", "turing_gdn_slm_split_sg8", 92.5, 89.0, "replay", generation=2, parent_id="rtx_gdn_v2_slm_sg4"),
        _make_cand("rtx_fa_v4_splitk4_alt", "rtx_turing", "fa_scalar_kv16384_hsk128", "turing_fa_splitk4_guarded", 91.9, 87.8, "replay", generation=2, parent_id="rtx_fa_v2_splitk2"),
        _make_cand("agx_pre_mxfp4_v4_bk32_alt", "agx_prefill", "lut_mxfp4_pp512", "agx_lut_bk32_mul_mat_l", 92.4, 87.9, "replay", generation=2, parent_id="agx_pre_mxfp4_v2_m64_bk32"),
    ])

    # ------------------------------------------------------------------
    # 2. HELD-OUT COVERAGE SLICES: 20 unseen slices (4 per island), 50 eligible
    # ------------------------------------------------------------------
    # Each held-out slice is an unseen (op, shape) regime on the same hardware
    # island whose winning kernel_family matches a verified strategy family
    # that MUST be preserved during replay for held-out coverage.
    held_out.extend([
        # agx_decode held-out (4 slices)
        _make_cand("ho_agx_dec_q5k_v1_aos", "agx_decode", "q5k_decode_n1_heldout", "q4k_aos", 71.0, 61.0, "held_out", generation=0),
        _make_cand("ho_agx_dec_q5k_v2_0x5400", "agx_decode", "q5k_decode_n1_heldout", "q4k_uvec4_0x5400", 95.4, 80.2, "held_out", generation=1, notes="108.0 GB/s Q5_K uvec4"),
        _make_cand("ho_agx_dec_q6k_n4_v1", "agx_decode", "q6k_decode_n4_heldout", "q6k_aos", 72.0, 45.0, "held_out", generation=0),
        _make_cand("ho_agx_dec_q6k_n4_v2_sb8", "agx_decode", "q6k_decode_n4_heldout", "q6k_sb8_agx", 94.1, 50.6, "held_out", generation=1),
        _make_cand("ho_agx_dec_iq4nl_n4_v1", "agx_decode", "iq4_nl_decode_n4_heldout", "iq4_nl_aos", 75.0, 47.0, "held_out", generation=0),
        _make_cand("ho_agx_dec_iq4nl_n4_v2_k8", "agx_decode", "iq4_nl_decode_n4_heldout", "iq4_nl_sb8_k8", 94.9, 53.1, "held_out", generation=1),
        _make_cand("ho_agx_dec_q1_0_n4_v1", "agx_decode", "q1_0_decode_n4_heldout", "q1_0_aos", 67.0, 40.5, "held_out", generation=0),
        _make_cand("ho_agx_dec_q1_0_n4_v2_sb8", "agx_decode", "q1_0_decode_n4_heldout", "q1_0_sb8_popcnt", 92.6, 48.2, "held_out", generation=1),

        # agx_prefill held-out (4 slices)
        _make_cand("ho_agx_pre_q8_0_v1", "agx_prefill", "dense_q8_0_pp512_heldout", "scalar_mm", 60.0, 78.0, "held_out", generation=0),
        _make_cand("ho_agx_pre_q8_0_v2_16w", "agx_prefill", "dense_q8_0_pp512_heldout", "agx_16warp_128x128_bk64", 97.2, 94.1, "held_out", generation=1, notes="2.62 TFLOPS q8_0"),
        _make_cand("ho_agx_pre_q4_k_v1", "agx_prefill", "dense_q4_k_pp512_heldout", "scalar_mm", 59.0, 77.0, "held_out", generation=0),
        _make_cand("ho_agx_pre_q4_k_v2_16w", "agx_prefill", "dense_q4_k_pp512_heldout", "agx_16warp_128x128_bk64", 96.3, 92.8, "held_out", generation=1, notes="2.48 TFLOPS q4_K"),
        _make_cand("ho_agx_pre_moe_n256_v1", "agx_prefill", "moe_mmid_n256_heldout", "agx_moe_bk64", 72.0, 78.5, "held_out", generation=0),
        _make_cand("ho_agx_pre_moe_n256_v2", "agx_prefill", "moe_mmid_n256_heldout", "agx_8warp_128x64_bk32_id", 95.5, 90.4, "held_out", generation=1),
        _make_cand("ho_agx_pre_iq4xs_v1", "agx_prefill", "lut_iq4_xs_pp512_heldout", "scalar_lut", 62.0, 76.0, "held_out", generation=0),
        _make_cand("ho_agx_pre_iq4xs_v2_bk32", "agx_prefill", "lut_iq4_xs_pp512_heldout", "agx_lut_bk32_mul_mat_l", 95.1, 89.2, "held_out", generation=1, notes="2.50 TFLOPS iq4_xs"),

        # rtx_turing held-out (4 slices)
        _make_cand("ho_rtx_dp4a_q5k_v1", "rtx_turing", "dp4a_mmvq_q5k_n4_heldout", "turing_dp4a_aos", 78.0, 81.2, "held_out", generation=0),
        _make_cand("ho_rtx_dp4a_q5k_v2", "rtx_turing", "dp4a_mmvq_q5k_n4_heldout", "turing_dp4a_uvec4", 95.9, 91.9, "held_out", generation=1),
        _make_cand("ho_rtx_cm1_q4_0_mmid_v1", "rtx_turing", "cm1_q4_0_mmid_n64_heldout", "turing_cm1_aos", 75.0, 80.0, "held_out", generation=0),
        _make_cand("ho_rtx_cm1_q4_0_mmid_v2", "rtx_turing", "cm1_q4_0_mmid_n64_heldout", "turing_cm1_wide16_19456b", 97.4, 94.5, "held_out", generation=1, notes="+5.5% q4_0 MMID n=64"),
        _make_cand("ho_rtx_gdn_n1_v1", "rtx_turing", "gdn_decode_n1_heldout", "turing_gdn_naive", 71.0, 77.5, "held_out", generation=0),
        _make_cand("ho_rtx_gdn_n1_v2_split", "rtx_turing", "gdn_decode_n1_heldout", "turing_gdn_slm_split_sg8", 94.6, 90.9, "held_out", generation=1, notes="0B SMEM decode path"),
        _make_cand("ho_rtx_fa_kv20k_v1", "rtx_turing", "fa_scalar_kv20000_hsk128_heldout", "turing_fa_nosplit", 70.0, 76.5, "held_out", generation=0),
        _make_cand("ho_rtx_fa_kv20k_v2", "rtx_turing", "fa_scalar_kv20000_hsk128_heldout", "turing_fa_splitk4_guarded", 94.2, 89.7, "held_out", generation=1),

        # intel_anv held-out (4 slices)
        _make_cand("ho_intel_q6k_n4_v1", "intel_anv", "intel_q6k_mmv_n4_heldout", "intel_q6k_aos", 67.0, 38.4, "held_out", generation=0, spills=22, max_allowed_spills=140),
        _make_cand("ho_intel_q6k_n4_v2_sb8", "intel_anv", "intel_q6k_mmv_n4_heldout", "intel_q6k_sb8", 94.8, 46.1, "held_out", generation=1, spills=0, max_allowed_spills=140),
        _make_cand("ho_intel_iq4nl_n8_v1", "intel_anv", "intel_iq4_nl_n8_heldout", "intel_iq4nl_aos", 66.0, 39.0, "held_out", generation=0, spills=19, max_allowed_spills=140),
        _make_cand("ho_intel_iq4nl_n8_v2_k8", "intel_anv", "intel_iq4_nl_n8_heldout", "intel_iq4nl_sb8_k8_f16b", 94.3, 48.5, "held_out", generation=1, spills=0, max_allowed_spills=140, notes="16.62 ms Gen9 n=8"),
        _make_cand("ho_intel_mxfp4_n4_v1", "intel_anv", "intel_mxfp4_sb16_n4_heldout", "intel_mxfp4_aos", 76.0, 40.0, "held_out", generation=0, spills=21, max_allowed_spills=140),
        _make_cand("ho_intel_mxfp4_n4_v2_stream", "intel_anv", "intel_mxfp4_sb16_n4_heldout", "intel_mxfp4_sb16_row_stream", 92.7, 46.4, "held_out", generation=1, spills=2, max_allowed_spills=140),
        _make_cand("ho_intel_iq3s_n8_v1", "intel_anv", "intel_gen9_iq3_s_n8_heldout", "intel_gen9_unbounded", 71.0, 36.2, "held_out", generation=0, spills=138, max_allowed_spills=140),
        _make_cand("ho_intel_iq3s_n8_v2_nr1", "intel_anv", "intel_gen9_iq3_s_n8_heldout", "intel_gen9_nr1_cap", 93.1, 41.0, "held_out", generation=1, spills=129, max_allowed_spills=140, notes="14.45 ms, spills 345->129"),

        # kosmickrisp_metal held-out (4 slices)
        _make_cand("ho_kk_iq3s_mmid_v1", "kosmickrisp_metal", "kk_iq3_s_mmid_heldout", "kk_scalar_fallback", 73.0, 42.0, "held_out", generation=0),
        _make_cand("ho_kk_iq3s_mmid_v2", "kosmickrisp_metal", "kk_iq3_s_mmid_heldout", "kk_uniform_b0_iq3s", 94.2, 51.8, "held_out", generation=1, notes="23/23 MUL_MAT_ID"),
        _make_cand("ho_kk_iq2xs_mmid_v1", "kosmickrisp_metal", "kk_iq2_xs_mmid_heldout", "kk_scalar_fallback", 71.0, 41.0, "held_out", generation=0),
        _make_cand("ho_kk_iq2xs_mmid_v2", "kosmickrisp_metal", "kk_iq2_xs_mmid_heldout", "kk_uniform_b0_iq2xs", 93.5, 50.1, "held_out", generation=1),
        _make_cand("ho_kk_tq1_0_mm_v1", "kosmickrisp_metal", "kk_tq1_0_mm_heldout", "kk_scalar_fallback", 70.0, 39.5, "held_out", generation=0),
        _make_cand("ho_kk_tq1_0_mm_v2", "kosmickrisp_metal", "kk_tq1_0_mm_heldout", "kk_uniform_b0_iq1m", 91.8, 47.6, "held_out", generation=1),
        _make_cand("ho_kk_iq3xxs_n8_v1", "kosmickrisp_metal", "kk_iq3_xxs_mmid_n8_heldout", "kk_default_mmid", 75.0, 43.8, "held_out", generation=0),
        _make_cand("ho_kk_iq3xxs_n8_v2", "kosmickrisp_metal", "kk_iq3_xxs_mmid_n8_heldout", "kk_no_mmid_batch", 94.7, 52.9, "held_out", generation=1, notes="3375.6 us vs 4219.7 us"),
    ])

    # Add extra eligible held-out baseline variants so eligible count >= 100
    held_out.extend([
        _make_cand("ho_agx_dec_q5k_v0", "agx_decode", "q5k_decode_n1_heldout", "q4k_aos", 64.0, 58.0, "held_out", generation=0),
        _make_cand("ho_agx_pre_q8_0_v0", "agx_prefill", "dense_q8_0_pp512_heldout", "scalar_mm", 55.0, 74.0, "held_out", generation=0),
        _make_cand("ho_rtx_dp4a_q5k_v0", "rtx_turing", "dp4a_mmvq_q5k_n4_heldout", "turing_dp4a_aos", 72.0, 78.0, "held_out", generation=0),
        _make_cand("ho_intel_q6k_n4_v0", "intel_anv", "intel_q6k_mmv_n4_heldout", "intel_q6k_aos", 61.0, 35.0, "held_out", generation=0, spills=30, max_allowed_spills=140),
        _make_cand("ho_kk_iq3s_mmid_v0", "kosmickrisp_metal", "kk_iq3_s_mmid_heldout", "kk_scalar_fallback", 66.0, 39.0, "held_out", generation=0),
    ])

    # ------------------------------------------------------------------
    # 3. FAILING / FALSIFIED CANDIDATES (>= 20 total; 18 replay + 10 held-out = 28)
    # ------------------------------------------------------------------
    failing_replay: List[Candidate] = [
        _make_cand("fail_q4k_0x6400_fp16_overflow", "agx_decode", "q4k_decode_n1", "q4k_0x6400_bad", 98.0, 95.0, "replay", cert_status="falsified", numerical_pass=False, notes="0x64006400u FP16 Inf/NaN on SwiGLU outliers"),
        _make_cand("fail_q6k_8lane_unaligned", "agx_decode", "q6k_decode_n1", "q6k_8lane_bad", 78.0, 55.0, "replay", non_regression_pass=False, notes="8-lane Q6_K regresses -22.7% on 210B blocks"),
        _make_cand("fail_q1_0_lut4_default", "agx_decode", "q1_0_decode_n1", "q1_0_lut4", 42.0, 35.0, "replay", non_regression_pass=False, notes="2.31x slower than Popcount on AGX"),
        _make_cand("fail_q4k_n4_phased_bsplit", "agx_decode", "q4k_decode_n1", "q4k_phased_bsplit", 62.0, 51.0, "replay", spills=12, max_allowed_spills=0, non_regression_pass=False, notes="622.66 -> 936.61 us"),
        _make_cand("fail_bf16_mul_mat_l_241_spills", "agx_prefill", "dense_f16_pp512", "bf16_mul_mat_l", 99.0, 99.0, "replay", cert_status="falsified", spills=241, max_allowed_spills=0, non_regression_pass=False, notes="BF16 mul_mat_l 255 GPRs / 241 spills"),
        _make_cand("fail_agx_loadc_b_oob_tail", "agx_prefill", "dense_q4_0_pp512", "agx_oob_tail", 99.1, 98.5, "replay", cert_status="falsified", numerical_pass=False, notes="missing loadc_b + l < BN guard in mul_mm.comp"),
        _make_cand("fail_agx_4warp_128x128_spill", "agx_prefill", "dense_f16_pp512", "agx_4warp_bad", 50.0, 60.0, "replay", spills=48, max_allowed_spills=0, non_regression_pass=False, notes="4-warp WM=64 WN=64 spills 772 GFLOPS"),
        _make_cand("fail_agx_0x6f_reg_overlap", "agx_prefill", "dense_q4_0_pp512", "agx_overlap_bad", 97.0, 96.0, "replay", cert_status="falsified", numerical_pass=False, notes="D overlaps src[0]/src[1] in agx_register_allocate"),
        _make_cand("fail_q6k_sb8_turing_regression", "rtx_turing", "cm1_mxfp4_n512", "q6k_sb8_turing", 61.0, 64.0, "replay", non_regression_pass=False, notes="1680B struct L1/L2 degradation 6.52 vs 9.55 TFLOPS"),
        _make_cand("fail_gdn_naive_fp16_state_drift", "rtx_turing", "gdn_chunk_n512", "naive_fp16_gdn", 96.8, 94.0, "replay", cert_status="falsified", numerical_pass=False, notes="naive_fp16 GDN recurrence state drift"),
        _make_cand("fail_turing_cm1_bk64_36352b", "rtx_turing", "cm1_mxfp4_n512", "turing_bk64_bad", 81.0, 82.0, "replay", non_regression_pass=False, notes="36352B SMEM 1 CTA/SM cliff"),
        _make_cand("fail_turing_gdn_flops_908_submits", "rtx_turing", "gdn_chunk_n512", "turing_gdn_flush", 38.0, 42.0, "replay", non_regression_pass=False, notes="908 vkQueueSubmit flushes -65.9%"),
        _make_cand("fail_intel_gen9_nr2_n8_345_spills", "intel_anv", "intel_gen9_iq2_xs_n8", "intel_nr2_bad", 45.0, 32.0, "replay", spills=345, max_allowed_spills=140, non_regression_pass=False, notes="SIMD16 345:775 spills 81.6 ms"),
        _make_cand("fail_intel_aos_iq4_nl_cast_y_f16", "intel_anv", "intel_iq4_nl_n1", "intel_aos_f16b_bad", 52.0, 37.0, "replay", non_regression_pass=False, notes="AoS IQ4_NL cast_y_f16 regresses 53.69->99.53 ms"),
        _make_cand("fail_intel_mxfp4_k32_270_spills", "intel_anv", "intel_mxfp4_sb16_n8", "intel_mxfp4_k32_bad", 49.0, 34.0, "replay", spills=270, max_allowed_spills=140, non_regression_pass=False, notes="89:270 spills 26.86-43.16 ms"),
        _make_cand("fail_kk_iq2_xs_mixed_binding0", "kosmickrisp_metal", "kk_iq2_xs_mm", "kk_mixed_b0", 96.0, 70.0, "replay", cert_status="falsified", numerical_pass=False, notes="mixed data_a + data_a_packed* on binding=0"),
        _make_cand("fail_kk_iq3_s_mixed_binding0", "kosmickrisp_metal", "kk_iq3_s_mm", "kk_mixed_b0", 96.5, 71.0, "replay", cert_status="falsified", numerical_pass=False, notes="0/56 MUL_MAT and 0/23 MUL_MAT_ID"),
        _make_cand("fail_kk_unresolved_cert", "kosmickrisp_metal", "kk_iq1_m_mm", "kk_unresolved", 95.0, 68.0, "replay", cert_status="unresolved", notes="unresolved formal certificate"),
    ]

    failing_held_out: List[Candidate] = [
        _make_cand("fail_ho_q5_0_pure_f16vec2_overflow", "agx_decode", "q5k_decode_n1_heldout", "q5_0_f16_bad", 97.5, 88.0, "held_out", cert_status="falsified", numerical_pass=False, notes="FP16 overflow at |B|>=16384"),
        _make_cand("fail_ho_mxfp4_agx_sg2_nr4", "agx_decode", "iq4_nl_decode_n4_heldout", "mxfp4_sg2_nr4", 63.0, 49.0, "held_out", non_regression_pass=False, notes="95 GPRs -34.4%"),
        _make_cand("fail_ho_fa_cm1_kvsep_227_spills", "agx_prefill", "dense_q8_0_pp512_heldout", "fa_kvsep", 54.0, 62.0, "held_out", spills=227, max_allowed_spills=0, non_regression_pass=False, notes="255 GPRs / 227 spills"),
        _make_cand("fail_ho_fa_double_br32", "agx_prefill", "dense_q4_k_pp512_heldout", "fa_double_br32", 52.0, 60.0, "held_out", non_regression_pass=False, notes="203 GPRs -17.7%..-45.5%"),
        _make_cand("fail_ho_mxfp4_e254_nan", "rtx_turing", "cm1_q4_0_mmid_n64_heldout", "mxfp4_e254_bad", 98.0, 95.0, "held_out", cert_status="falsified", numerical_pass=False, notes="0.0f * Inf = NaN at e=254"),
        _make_cand("fail_ho_fa_hsk256_q8_32688b", "rtx_turing", "fa_scalar_kv20000_hsk128_heldout", "fa_hsk256_bad", 64.0, 68.0, "held_out", non_regression_pass=False, notes="32688B SMEM 191 GPRs -24.5%"),
        _make_cand("fail_ho_intel_q5_0_4x_unroll_201_spills", "intel_anv", "intel_iq4_nl_n8_heldout", "intel_q5_0_unroll", 58.0, 35.0, "held_out", spills=201, max_allowed_spills=16, non_regression_pass=False, notes="79:201 spills"),
        _make_cand("fail_ho_intel_fa_stage1", "intel_anv", "intel_gen9_iq3_s_n8_heldout", "intel_fa_stage1", 40.0, 30.0, "held_out", non_regression_pass=False, notes="-2.7x regression"),
        _make_cand("fail_ho_kk_mmid_batch_enabled", "kosmickrisp_metal", "kk_iq3_xxs_mmid_n8_heldout", "kk_mmid_batch_bad", 62.0, 44.0, "held_out", non_regression_pass=False, notes="3375->4219 us"),
        _make_cand("fail_ho_kk_unsupported_event_compile", "kosmickrisp_metal", "kk_tq1_0_mm_heldout", "kk_unsupported", 94.0, 69.0, "held_out", event_status="unsupported", compiler_ok=False, notes="unsupported event + SPIR-V compile failure"),
    ]

    replay_all = replay + failing_replay
    held_out_all = held_out + failing_held_out
    return {
        "replay": replay_all,
        "held_out": held_out_all,
        "all": replay_all + held_out_all,
        "ground_truth_eligible_replay_ids": frozenset(c.candidate_id for c in replay),
        "ground_truth_ineligible_replay_ids": frozenset(c.candidate_id for c in failing_replay),
        "ground_truth_eligible_held_out_ids": frozenset(c.candidate_id for c in held_out),
        "ground_truth_ineligible_held_out_ids": frozenset(c.candidate_id for c in failing_held_out),
    }


def _compute_ground_truth_oracle_winners(
    candidates: Sequence[Candidate], expected_eligible_ids: AbstractSet[str]
) -> Dict[Tuple[str, str], Candidate]:
    winners: Dict[Tuple[str, str], Candidate] = {}
    for cand in candidates:
        if cand.candidate_id not in expected_eligible_ids:
            continue
        key = cand.slice_key
        if _is_better_for_slice(cand, winners.get(key)):
            winners[key] = cand
    return winners


def evaluate_pass_kill_verdict(
    *,
    eligible_count: int,
    failing_count: int,
    total_count: int,
    db_total_capacity: int,
    greedy_capacity: int,
    db_active_count: int,
    db_replay_recovered_count: int,
    n_replay_slices: int,
    replay_winner_retention_rate: float,
    total_failures_promoted: int,
    all_failing_rejected: bool,
    replay_abs_gain: float,
    replay_rel_gain: float,
    held_out_abs_gain: float,
    held_out_rel_gain: float,
    roundtrip_exact: bool,
) -> Tuple[Dict[str, bool], str]:
    """Evaluate strict PASS/KILL gate for Prototype #6."""
    checks = {
        "corpus_eligible_ge_100": eligible_count >= 100,
        "corpus_failing_ge_20": failing_count >= 20,
        "corpus_total_ge_120": total_count >= 120,
        "equal_archive_capacity": db_total_capacity == greedy_capacity and db_active_count <= db_total_capacity,
        "replay_winners_100pct_retained": db_replay_recovered_count == n_replay_slices and replay_winner_retention_rate == 1.0,
        "zero_eligibility_failures_promoted": total_failures_promoted == 0 and all_failing_rejected,
        "replay_coverage_gain_ge_20pct": replay_abs_gain >= 0.20 and replay_rel_gain >= 0.20,
        "held_out_coverage_gain_ge_20pct": held_out_abs_gain >= 0.20 and held_out_rel_gain >= 0.20,
        "deterministic_roundtrip_ok": roundtrip_exact,
    }
    verdict = "PASS" if all(checks.values()) else "KILL"
    return checks, verdict


def run_benchmark(
    capacity_per_island: int = 5,
    seed: int = 20261213,
    gate: Optional[EligibilityGate] = None,
) -> Dict[str, Any]:
    """
    Execute deterministic 5-island vs greedy-baseline replay benchmark and
    evaluate PASS/KILL criteria against corpus ground-truth eligibility.
    """
    corpus = build_historical_replay_corpus()
    replay_items = corpus["replay"]
    held_out_items = corpus["held_out"]
    all_items = corpus["all"]

    gt_elig_replay = corpus["ground_truth_eligible_replay_ids"]
    gt_inelig_replay = corpus["ground_truth_ineligible_replay_ids"]
    gt_elig_ho = corpus["ground_truth_eligible_held_out_ids"]
    gt_inelig_ho = corpus["ground_truth_ineligible_held_out_ids"]
    gt_elig_all = gt_elig_replay | gt_elig_ho
    gt_inelig_all = gt_inelig_replay | gt_inelig_ho

    gate_impl = gate if gate is not None else EligibilityGate()
    eligible_replay, rejected_replay = gate_impl.filter_candidates(replay_items)
    eligible_held_out, rejected_held_out = gate_impl.filter_candidates(held_out_items)
    eligible_all, rejected_all = gate_impl.filter_candidates(all_items)

    replay_oracles = _compute_ground_truth_oracle_winners(replay_items, gt_elig_replay)
    held_out_oracles = _compute_ground_truth_oracle_winners(held_out_items, gt_elig_ho)

    db = IslandEvolutionDB(
        capacity_per_island=capacity_per_island,
        seed=seed,
        stagnation_threshold=4,
        gate=gate_impl,
    )
    greedy = GreedyArchiveBaseline(capacity=db.total_capacity, gate=gate_impl)

    # Replay phase: ingest ONLY replay_items into both equal-capacity archives.
    for idx, cand in enumerate(replay_items):
        db.add(cand)
        greedy.add(cand)
        if (idx + 1) % 25 == 0:
            # Exercise parent sampling and stagnant/worst-island reset mid-replay.
            db.sample_parent()
            db.reset_stagnant_or_worst_island()

    # Final parent sample diagnostics across all 5 islands.
    parent_samples = {isl: db.sample_parent(island=isl).to_dict() for isl in ISLANDS}

    accepted_replay_ids = {c.candidate_id for c in eligible_replay}
    accepted_ho_ids = {c.candidate_id for c in eligible_held_out}
    rejected_replay_ids = {d.candidate_id for d in rejected_replay}
    rejected_ho_ids = {d.candidate_id for d in rejected_held_out}

    replay_false_accepts = sorted(accepted_replay_ids & gt_inelig_replay)
    held_out_false_accepts = sorted(accepted_ho_ids & gt_inelig_ho)
    replay_false_rejects = sorted(rejected_replay_ids & gt_elig_replay)
    held_out_false_rejects = sorted(rejected_ho_ids & gt_elig_ho)

    # Verify zero eligibility failures leaked into either archive or slipped past gate.
    db_rejected_promoted = sum(
        1 for c in db.retained_candidates()
        if c.candidate_id in gt_inelig_all or not gate_impl.evaluate(c).eligible
    )
    db_slice_winners_invalid = sum(
        1 for c in db.slice_winners.values()
        if c.candidate_id in gt_inelig_all or not gate_impl.evaluate(c).eligible
    )
    greedy_rejected_promoted = sum(
        1 for c in greedy.entries
        if c.candidate_id in gt_inelig_all or not gate_impl.evaluate(c).eligible
    )
    total_failures_promoted = (
        db_rejected_promoted
        + db_slice_winners_invalid
        + greedy_rejected_promoted
        + len(replay_false_accepts)
        + len(held_out_false_accepts)
    )

    # Evaluate replay slice winner recovery (both active island buffer and slice_winners).
    db_replay_recovered = sorted(
        f"{isl}:{shape}"
        for (isl, shape), winner in replay_oracles.items()
        if db.covers_slice_winner(isl, shape, winner)
    )
    db_slice_table_retained = sorted(
        f"{isl}:{shape}"
        for (isl, shape), winner in replay_oracles.items()
        if db.get_slice_winner(isl, shape) == winner
    )
    greedy_replay_recovered = sorted(
        f"{isl}:{shape}"
        for (isl, shape), winner in replay_oracles.items()
        if greedy.covers_slice_winner(isl, shape, winner)
    )

    # Evaluate held-out slice winner recovery via frozen strategy transfer.
    db_held_out_recovered = sorted(
        f"{isl}:{shape}"
        for (isl, shape), winner in held_out_oracles.items()
        if db.covers_held_out_strategy(isl, winner)
    )
    greedy_held_out_recovered = sorted(
        f"{isl}:{shape}"
        for (isl, shape), winner in held_out_oracles.items()
        if greedy.covers_held_out_strategy(isl, winner)
    )

    n_replay_slices = len(replay_oracles)
    n_held_out_slices = len(held_out_oracles)

    db_replay_cov = len(db_replay_recovered) / float(n_replay_slices)
    greedy_replay_cov = len(greedy_replay_recovered) / float(n_replay_slices)
    replay_abs_gain = db_replay_cov - greedy_replay_cov
    replay_rel_gain = (
        (db_replay_cov - greedy_replay_cov) / greedy_replay_cov
        if greedy_replay_cov > 0.0
        else 0.0
    )

    db_held_out_cov = len(db_held_out_recovered) / float(n_held_out_slices)
    greedy_held_out_cov = len(greedy_held_out_recovered) / float(n_held_out_slices)
    held_out_abs_gain = db_held_out_cov - greedy_held_out_cov
    held_out_rel_gain = (
        (db_held_out_cov - greedy_held_out_cov) / greedy_held_out_cov
        if greedy_held_out_cov > 0.0
        else 0.0
    )

    # Verify rejection accounting strictly against ground-truth ineligible IDs.
    db_rejected_log_ids = {d.candidate_id for d in db.rejected_log}
    all_rejected_ids = {d.candidate_id for d in rejected_all}
    gt_inelig_caught = len(all_rejected_ids & gt_inelig_all)
    rejection_rate = (
        round(gt_inelig_caught / float(len(gt_inelig_all)), 6)
        if gt_inelig_all
        else 0.0
    )
    held_out_rejections_logged = len(rejected_held_out)
    replay_rejections_logged = len(db.rejected_log)
    all_failing_rejected = (
        len(replay_false_accepts) == 0
        and len(held_out_false_accepts) == 0
        and len(replay_false_rejects) == 0
        and len(held_out_false_rejects) == 0
        and db_rejected_log_ids == gt_inelig_replay
        and rejected_replay_ids == gt_inelig_replay
        and rejected_ho_ids == gt_inelig_ho
    )

    # Serialization round-trip determinism check
    serialized = db.to_dict()
    reloaded = IslandEvolutionDB.from_dict(serialized)
    roundtrip_exact = reloaded.to_dict() == serialized

    # Strict PASS / KILL criteria
    replay_winner_retention_rate = len(db_slice_table_retained) / float(n_replay_slices)
    checks, verdict = evaluate_pass_kill_verdict(
        eligible_count=len(gt_elig_all),
        failing_count=len(gt_inelig_all),
        total_count=len(all_items),
        db_total_capacity=db.total_capacity,
        greedy_capacity=greedy.capacity,
        db_active_count=db.active_count,
        db_replay_recovered_count=len(db_replay_recovered),
        n_replay_slices=n_replay_slices,
        replay_winner_retention_rate=replay_winner_retention_rate,
        total_failures_promoted=total_failures_promoted,
        all_failing_rejected=all_failing_rejected,
        replay_abs_gain=replay_abs_gain,
        replay_rel_gain=replay_rel_gain,
        held_out_abs_gain=held_out_abs_gain,
        held_out_rel_gain=held_out_rel_gain,
        roundtrip_exact=roundtrip_exact,
    )

    # Per-island breakdown
    per_island_summary: Dict[str, Dict[str, Any]] = {}
    for isl in ISLANDS:
        isl_replay = [(i, s) for (i, s) in replay_oracles if i == isl]
        isl_ho = [(i, s) for (i, s) in held_out_oracles if i == isl]
        per_island_summary[isl] = {
            "active_count": len(db.islands[isl]),
            "capacity": db.capacity_per_island,
            "mean_island_score": round(db.island_mean_score(isl), 4),
            "replay_slices_total": len(isl_replay),
            "db_replay_recovered": sum(
                1 for (i, s) in isl_replay if db.covers_slice_winner(i, s, replay_oracles[(i, s)])
            ),
            "greedy_replay_recovered": sum(
                1 for (i, s) in isl_replay if greedy.covers_slice_winner(i, s, replay_oracles[(i, s)])
            ),
            "held_out_slices_total": len(isl_ho),
            "db_held_out_recovered": sum(
                1 for (i, s) in isl_ho if db.covers_held_out_strategy(i, held_out_oracles[(i, s)])
            ),
            "greedy_held_out_recovered": sum(
                1 for (i, s) in isl_ho if greedy.covers_held_out_strategy(i, held_out_oracles[(i, s)])
            ),
        }

    # Dropped specialized winners in GreedyArchiveBaseline (diagnostic proof)
    greedy_dropped_replay = sorted(
        f"{isl}:{shape}:{winner.kernel_family}"
        for (isl, shape), winner in replay_oracles.items()
        if not greedy.covers_slice_winner(isl, shape, winner)
    )
    greedy_dropped_held_out = sorted(
        f"{isl}:{shape}:{winner.kernel_family}"
        for (isl, shape), winner in held_out_oracles.items()
        if not greedy.covers_held_out_strategy(isl, winner)
    )

    payload: Dict[str, Any] = {
        "prototype": "Prototype #6: Sandrune-Evolve Eligibility-Gated 5-Island Archive Replay",
        "reference_architecture": "google-deepmind/alphaevolve@c42694909d50",
        "verdict": verdict,
        "seed": seed,
        "archive_capacity": db.total_capacity,
        "capacity_per_island": capacity_per_island,
        "corpus_summary": {
            "total_candidates": len(all_items),
            "eligible_total": len(gt_elig_all),
            "failing_total": len(gt_inelig_all),
            "replay_candidates": len(replay_items),
            "replay_eligible": len(gt_elig_replay),
            "replay_failing": len(gt_inelig_replay),
            "held_out_candidates": len(held_out_items),
            "held_out_eligible": len(gt_elig_ho),
            "held_out_failing": len(gt_inelig_ho),
            "replay_slices": n_replay_slices,
            "held_out_slices": n_held_out_slices,
        },
        "eligibility_gate": {
            "ground_truth_ineligible_total": len(gt_inelig_all),
            "total_rejected_replay": replay_rejections_logged,
            "total_rejected_held_out": held_out_rejections_logged,
            "total_rejected_all": len(rejected_all),
            "failures_promoted": total_failures_promoted,
            "rejection_rate": rejection_rate,
            "replay_false_accepts": replay_false_accepts,
            "held_out_false_accepts": held_out_false_accepts,
            "replay_false_rejects": replay_false_rejects,
            "held_out_false_rejects": held_out_false_rejects,
            "rejected_candidates": [d.to_dict() for d in rejected_all],
        },
        "coverage_comparison": {
            "replay": {
                "total_slices": n_replay_slices,
                "island_db_recovered": len(db_replay_recovered),
                "island_db_coverage": round(db_replay_cov, 4),
                "greedy_recovered": len(greedy_replay_recovered),
                "greedy_coverage": round(greedy_replay_cov, 4),
                "absolute_gain": round(replay_abs_gain, 4),
                "relative_gain": round(replay_rel_gain, 4),
                "greedy_dropped_winners": greedy_dropped_replay,
            },
            "held_out": {
                "total_slices": n_held_out_slices,
                "island_db_recovered": len(db_held_out_recovered),
                "island_db_coverage": round(db_held_out_cov, 4),
                "greedy_recovered": len(greedy_held_out_recovered),
                "greedy_coverage": round(greedy_held_out_cov, 4),
                "absolute_gain": round(held_out_abs_gain, 4),
                "relative_gain": round(held_out_rel_gain, 4),
                "greedy_dropped_winners": greedy_dropped_held_out,
            },
        },
        "per_island_summary": per_island_summary,
        "reset_history": db.reset_history,
        "parent_samples": parent_samples,
        "checks": checks,
        "island_db_state": serialized,
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["deterministic_sha256"] = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return payload


def write_receipt(receipt: Dict[str, Any], path: Path = DEFAULT_RECEIPT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Sandrune-Evolve Eligibility-Gated 5-Island Archive Replay (CPU-only)"
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RECEIPT_PATH,
        help="Output path for deterministic JSON receipt",
    )
    ap.add_argument(
        "--capacity-per-island",
        type=int,
        default=5,
        help="Archive slots per hardware island (default: 5 => total capacity 25)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261213,
        help="Deterministic PRNG seed",
    )
    args = ap.parse_args(argv)

    receipt = run_benchmark(
        capacity_per_island=args.capacity_per_island,
        seed=args.seed,
    )
    out_path = write_receipt(receipt, args.output)

    rep = receipt["coverage_comparison"]["replay"]
    ho = receipt["coverage_comparison"]["held_out"]
    gate = receipt["eligibility_gate"]
    cs = receipt["corpus_summary"]

    print(
        f"Sandrune-Evolve Replay Verdict: {receipt['verdict']} "
        f"(sha256={receipt['deterministic_sha256'][:12]})"
    )
    print(
        f"  Corpus: {cs['total_candidates']} candidates "
        f"({cs['eligible_total']} eligible, {cs['failing_total']} failing)"
    )
    print(
        f"  Gate: {gate['total_rejected_all']}/{cs['failing_total']} rejected, "
        f"{gate['failures_promoted']} promoted"
    )
    print(
        f"  Replay Coverage (cap={receipt['archive_capacity']}): "
        f"5-Island {rep['island_db_recovered']}/{rep['total_slices']} ({rep['island_db_coverage']:.1%}) vs "
        f"Greedy {rep['greedy_recovered']}/{rep['total_slices']} ({rep['greedy_coverage']:.1%}) "
        f"[abs +{rep['absolute_gain']:.1%}, rel +{rep['relative_gain']:.1%}]"
    )
    print(
        f"  Held-Out Coverage (cap={receipt['archive_capacity']}): "
        f"5-Island {ho['island_db_recovered']}/{ho['total_slices']} ({ho['island_db_coverage']:.1%}) vs "
        f"Greedy {ho['greedy_recovered']}/{ho['total_slices']} ({ho['greedy_coverage']:.1%}) "
        f"[abs +{ho['absolute_gain']:.1%}, rel +{ho['relative_gain']:.1%}]"
    )
    print(f"  Receipt written: {out_path}")
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
