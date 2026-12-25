#!/usr/bin/env python3
"""Sandrune-Evolve: Eligibility-Gated 5-Island Archive Replay (Prototype #6)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import AbstractSet, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

ISLANDS: Tuple[str, ...] = ("agx_decode", "agx_prefill", "rtx_turing", "intel_anv", "kosmickrisp_metal")
ISLAND_SPECS: Dict[str, Dict[str, Any]] = dict(_pb.load_planner_catalog("sandrune_evolve.island_specs"))
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "sandrune_evolve_receipt.json"


def _strict_str(value: Any, name: str) -> str:
    return _pb.require_str(value, name, allow_empty=True, allow_newline=True)


def _strict_bool(value: Any, name: str) -> bool:
    return _pb.require_bool(value, name)


def _strict_int(value: Any, name: str) -> int:
    return _pb.require_int(value, name)


def _strict_float(value: Any, name: str) -> float:
    return _pb.require_finite_float(value, name)


def _strict_dict(value: Any, name: str) -> Dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{name} must be a dict, got {type(value).__name__}")
    return value


def _strict_list(value: Any, name: str) -> List[Any]:
    return _pb.require_list(value, name)


@dataclass(frozen=True)
class Candidate:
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
            "candidate_id": self.candidate_id, "island": self.island, "shape_regime": self.shape_regime,
            "kernel_family": self.kernel_family, "metrics": dict(self.metrics),
            "cert_status": self.cert_status, "event_status": self.event_status,
            "compiler_ok": self.compiler_ok, "numerical_pass": self.numerical_pass,
            "spills": self.spills, "max_allowed_spills": self.max_allowed_spills,
            "non_regression_pass": self.non_regression_pass,
            "lineage": dict(self.lineage), "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Candidate":
        obj = _strict_dict(data, "Candidate")
        raw_m = _strict_dict(obj["metrics"], "Candidate.metrics")
        return cls(
            candidate_id=_strict_str(obj["candidate_id"], "Candidate.candidate_id"),
            island=_strict_str(obj["island"], "Candidate.island"),
            shape_regime=_strict_str(obj["shape_regime"], "Candidate.shape_regime"),
            kernel_family=_strict_str(obj["kernel_family"], "Candidate.kernel_family"),
            metrics={_strict_str(k, "Candidate.metrics key"): _strict_float(v, f"Candidate.metrics[{k!r}]") for k, v in raw_m.items()},
            cert_status=_strict_str(obj["cert_status"], "Candidate.cert_status"),
            event_status=_strict_str(obj["event_status"], "Candidate.event_status"),
            compiler_ok=_strict_bool(obj["compiler_ok"], "Candidate.compiler_ok"),
            numerical_pass=_strict_bool(obj["numerical_pass"], "Candidate.numerical_pass"),
            spills=_strict_int(obj["spills"], "Candidate.spills"),
            max_allowed_spills=_strict_int(obj["max_allowed_spills"], "Candidate.max_allowed_spills"),
            non_regression_pass=_strict_bool(obj["non_regression_pass"], "Candidate.non_regression_pass"),
            lineage=dict(_strict_dict(obj.get("lineage", {}), "Candidate.lineage")),
            diagnostics=dict(_strict_dict(obj.get("diagnostics", {}), "Candidate.diagnostics")),
        )


@dataclass(frozen=True)
class GateDecision:
    candidate_id: str
    island: str
    shape_regime: str
    eligible: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"candidate_id": self.candidate_id, "island": self.island, "shape_regime": self.shape_regime, "eligible": self.eligible, "reasons": list(self.reasons)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GateDecision":
        obj = _strict_dict(data, "GateDecision")
        return cls(
            candidate_id=_strict_str(obj["candidate_id"], "GateDecision.candidate_id"),
            island=_strict_str(obj["island"], "GateDecision.island"),
            shape_regime=_strict_str(obj["shape_regime"], "GateDecision.shape_regime"),
            eligible=_strict_bool(obj["eligible"], "GateDecision.eligible"),
            reasons=tuple(_strict_str(r, "GateDecision.reasons[]") for r in _strict_list(obj.get("reasons", []), "GateDecision.reasons")),
        )


class EligibilityGate:
    """Hard fail-closed gate separating correctness/bounds from fitness."""

    def evaluate(self, c: Candidate) -> GateDecision:
        reasons: List[str] = []
        if not c.candidate_id:
            reasons.append("missing_candidate_id")
        if c.island not in ISLAND_SPECS:
            reasons.append(f"unknown_island:{c.island}")
        if not c.shape_regime:
            reasons.append("missing_shape_regime")
        if not c.kernel_family:
            reasons.append("missing_kernel_family")
        if c.cert_status != "proved":
            reasons.append(f"cert_status_not_proved:{c.cert_status}")
        if c.event_status != "proved":
            reasons.append(f"event_status_not_proved:{c.event_status}")
        if c.compiler_ok is not True:
            reasons.append("compiler_failed")
        if c.numerical_pass is not True:
            reasons.append("numerical_failed")
        if type(c.spills) is not int or c.spills < 0:
            reasons.append(f"invalid_spills:{c.spills}")
        elif type(c.max_allowed_spills) is not int or c.max_allowed_spills < 0:
            reasons.append(f"invalid_max_allowed_spills:{c.max_allowed_spills}")
        elif c.spills > c.max_allowed_spills:
            reasons.append(f"spills_exceeded:{c.spills}>{c.max_allowed_spills}")
        if c.non_regression_pass is not True:
            reasons.append("non_regression_failed")
        for key, tag in (("island_score", "invalid_island_score"), ("aggregate_score", "invalid_aggregate_score")):
            val = c.metrics.get(key)
            if type(val) not in (int, float) or not math.isfinite(float(val)) or float(val) <= 0.0:
                reasons.append(tag)
        return GateDecision(c.candidate_id, c.island, c.shape_regime, not reasons, tuple(reasons))

    def filter_candidates(self, candidates: Iterable[Candidate]) -> Tuple[List[Candidate], List[GateDecision]]:
        eligible, rejected = [], []
        for cand in candidates:
            d = self.evaluate(cand)
            (eligible.append(cand) if d.eligible else rejected.append(d))
        return eligible, rejected


@dataclass(frozen=True)
class ParentSample:
    island: str
    parent: Candidate
    inspirations: Tuple[Candidate, ...]
    evaluator_diagnostics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "island": self.island, "parent_id": self.parent.candidate_id,
            "parent_family": self.parent.kernel_family, "parent_shape_regime": self.parent.shape_regime,
            "inspiration_ids": [c.candidate_id for c in self.inspirations],
            "evaluator_diagnostics": dict(self.evaluator_diagnostics),
        }


def _candidate_rank_key(c: Candidate) -> Tuple[float, int, str]:
    return (c.island_score, -c.spills, c.candidate_id)


def _is_better_for_slice(cand: Candidate, incumbent: Optional[Candidate]) -> bool:
    return incumbent is None or _candidate_rank_key(cand) > _candidate_rank_key(incumbent)


class IslandEvolutionDB:
    """Eligibility-gated 5-island evolutionary archive modeled on AlphaEvolve."""

    def __init__(self, capacity_per_island: int = 5, seed: int = 20261213, stagnation_threshold: int = 4, gate: Optional[EligibilityGate] = None) -> None:
        if capacity_per_island < 1 or stagnation_threshold < 1:
            raise ValueError("capacity_per_island and stagnation_threshold must be >= 1")
        self.capacity_per_island, self.seed, self.stagnation_threshold = int(capacity_per_island), int(seed), int(stagnation_threshold)
        self.gate = gate if gate is not None else EligibilityGate()
        self._rng = random.Random(self.seed)
        self.islands: Dict[str, List[Candidate]] = {isl: [] for isl in ISLANDS}
        self.slice_winners: Dict[Tuple[str, str], Candidate] = {}
        self.island_donor_inspirations: Dict[str, List[Candidate]] = {isl: [] for isl in ISLANDS}
        self.stagnation_counters: Dict[str, int] = {isl: 0 for isl in ISLANDS}
        self.rejected_log: List[GateDecision] = []
        self.reset_history: List[Dict[str, Any]] = []
        self._last_reset_step: Dict[str, int] = {isl: -1 for isl in ISLANDS}
        self._step = 0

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
        if _is_better_for_slice(candidate, self.slice_winners.get(candidate.slice_key)):
            self.slice_winners[candidate.slice_key] = candidate
            self.stagnation_counters[isl] = 0
        else:
            self.stagnation_counters[isl] += 1
        self._insert_into_island(isl, candidate)
        return decision

    def _insert_into_island(self, island: str, candidate: Candidate) -> None:
        pop = [c for c in self.islands[island] if c.candidate_id != candidate.candidate_id] + [candidate]
        if len(pop) <= self.capacity_per_island:
            self.islands[island] = sorted(pop, key=_candidate_rank_key, reverse=True)
            return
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
            kept.extend(others[: self.capacity_per_island - len(kept)])
        self.islands[island] = sorted(kept, key=_candidate_rank_key, reverse=True)

    def add_batch(self, candidates: Iterable[Candidate]) -> List[GateDecision]:
        return [self.add(c) for c in candidates]

    def get_slice_winner(self, island: str, shape_regime: str) -> Optional[Candidate]:
        return self.slice_winners.get((island, shape_regime))

    def island_mean_score(self, island: str) -> float:
        native = [c.island_score for (isl, _), c in self.slice_winners.items() if isl == island]
        pool = native if native else [c.island_score for c in self.islands.get(island, [])]
        return (sum(pool) / float(len(pool))) if pool else 0.0

    def _weighted_pick(self, items: Sequence[Any], weights: Sequence[float]) -> Any:
        r, upto = self._rng.random() * sum(weights), 0.0
        for item, w in zip(items, weights):
            upto += w
            if upto >= r:
                return item
        return items[-1]

    def sample_parent(self, island: Optional[str] = None, temperature: float = 12.0, num_inspirations: int = 2) -> ParentSample:
        populated = [isl for isl in ISLANDS if self.islands[isl]]
        if not populated:
            raise ValueError("Cannot sample parent from an empty IslandEvolutionDB")
        target = island if island is not None else self._weighted_pick(
            populated, [1.0 + 0.25 * self.stagnation_counters[i] + 1.0 / max(1, sum(1 for (x, _) in self.slice_winners if x == i)) for i in populated]
        )
        pop = self.islands[target]
        if not pop:
            raise ValueError(f"Island '{target}' has no eligible programs")
        max_s, temp = max(c.island_score for c in pop), max(1e-6, float(temperature))
        parent = pop[0] if len(pop) == 1 else self._weighted_pick(pop, [math.exp((c.island_score - max_s) / temp) for c in pop])
        pool = [c for c in pop if c.candidate_id != parent.candidate_id]
        seen = {parent.candidate_id, *(c.candidate_id for c in pool)}
        for donor in self.island_donor_inspirations.get(target, []):
            if len(pool) < num_inspirations and donor.candidate_id not in seen:
                pool.append(donor)
                seen.add(donor.candidate_id)
        if len(pool) < num_inspirations:
            cross = sorted((c for isl in ISLANDS if isl != target for c in self.islands[isl] if c.candidate_id not in seen), key=_candidate_rank_key, reverse=True)
            pool.extend(cross[: num_inspirations - len(pool)])
        diag = {
            "target_island": target, "island_focus": ISLAND_SPECS[target]["focus"],
            "parent_score": parent.island_score, "parent_spills": parent.spills,
            "max_allowed_spills": parent.max_allowed_spills, "parent_diagnostics": dict(parent.diagnostics),
            "known_slices_on_island": sorted(s for (i, s) in self.slice_winners if i == target),
            "stagnation_counter": self.stagnation_counters[target],
            "recent_island_rejections": [r.to_dict() for r in self.rejected_log if r.island == target][-3:],
        }
        return ParentSample(target, parent, tuple(pool[:num_inspirations]), diag)

    def reset_island(self, island: str, reason: str = "stagnant_or_worst") -> Dict[str, Any]:
        if island not in ISLAND_SPECS:
            raise ValueError(f"Unknown island: {island}")
        before_ids = [c.candidate_id for c in self.islands[island]]
        preserved = sorted((c for (isl, _), c in sorted(self.slice_winners.items()) if isl == island and self.gate.evaluate(c).eligible), key=_candidate_rank_key, reverse=True)
        reseeded = preserved[: self.capacity_per_island]
        seen = {c.candidate_id for c in reseeded}
        donors = []
        for elite in sorted((c for (isl, _), c in self.slice_winners.items() if isl != island and self.gate.evaluate(c).eligible), key=_candidate_rank_key, reverse=True):
            if elite.candidate_id not in seen:
                donors.append(elite)
                seen.add(elite.candidate_id)
                if len(donors) >= 3:
                    break
        self.islands[island], self.island_donor_inspirations[island] = reseeded, donors
        self.stagnation_counters[island], self._last_reset_step[island] = 0, self._step
        event = {
            "step": self._step, "island": island, "reason": reason, "before_ids": before_ids,
            "preserved_slice_winner_ids": [c.candidate_id for c in preserved],
            "reseeded_ids": [c.candidate_id for c in reseeded],
            "donor_inspiration_ids": [c.candidate_id for c in donors],
        }
        self.reset_history.append(event)
        return event

    def reset_stagnant_or_worst_island(self) -> Optional[Dict[str, Any]]:
        stagnant = [isl for isl in ISLANDS if self.islands[isl] and self.stagnation_counters[isl] >= self.stagnation_threshold]
        if stagnant:
            return self.reset_island(max(stagnant, key=lambda i: (self.stagnation_counters[i], -self.island_mean_score(i))), reason="stagnation_threshold_exceeded")
        populated = [isl for isl in ISLANDS if self.islands[isl]]
        return self.reset_island(min(populated, key=lambda i: (self.island_mean_score(i), self._last_reset_step[i], i)), reason="worst_island_mean_score") if populated else None

    def retained_candidates(self) -> List[Candidate]:
        return [c for isl in ISLANDS for c in self.islands[isl]]

    def recovered_slice_keys(self) -> set[Tuple[str, str]]:
        return {c.slice_key for isl in ISLANDS for c in self.islands[isl] if c.island == isl}

    def covers_slice_winner(self, island: str, shape_regime: str, expected_winner: Candidate) -> bool:
        return any(c.island == island and c.shape_regime == shape_regime and c.candidate_id == expected_winner.candidate_id and self.gate.evaluate(c).eligible for c in self.islands[island])

    def covers_held_out_strategy(self, island: str, expected_winner: Candidate) -> bool:
        return any(c.island == island and c.kernel_family == expected_winner.kernel_family and self.gate.evaluate(c).eligible for c in self.islands[island])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capacity_per_island": self.capacity_per_island, "seed": self.seed, "stagnation_threshold": self.stagnation_threshold, "step": self._step,
            "islands": {isl: [c.to_dict() for c in self.islands[isl]] for isl in ISLANDS},
            "island_donor_inspirations": {isl: [c.to_dict() for c in self.island_donor_inspirations[isl]] for isl in ISLANDS},
            "slice_winners": [{"island": isl, "shape_regime": shape, "candidate": cand.to_dict()} for (isl, shape), cand in sorted(self.slice_winners.items())],
            "stagnation_counters": dict(self.stagnation_counters), "last_reset_step": dict(self._last_reset_step),
            "rejected_log": [r.to_dict() for r in self.rejected_log], "reset_history": list(self.reset_history),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IslandEvolutionDB":
        obj = _strict_dict(data, "IslandEvolutionDB")
        db = cls(_strict_int(obj["capacity_per_island"], "capacity_per_island"), _strict_int(obj["seed"], "seed"), _strict_int(obj["stagnation_threshold"], "stagnation_threshold"))
        db._step = _strict_int(obj.get("step", 0), "step")
        islands_obj, donors_obj = _strict_dict(obj.get("islands", {}), "islands"), _strict_dict(obj.get("island_donor_inspirations", {}), "island_donor_inspirations")
        for isl in ISLANDS:
            db.islands[isl] = [c for item in _strict_list(islands_obj.get(isl, []), f"islands[{isl!r}]") if (c := Candidate.from_dict(item)).island == isl and db.gate.evaluate(c).eligible][: db.capacity_per_island]
            db.island_donor_inspirations[isl] = [c for item in _strict_list(donors_obj.get(isl, []), f"island_donor_inspirations[{isl!r}]") if db.gate.evaluate(c := Candidate.from_dict(item)).eligible]
        for entry in _strict_list(obj.get("slice_winners", []), "slice_winners"):
            eo = _strict_dict(entry, "slice_winners[]")
            cand = Candidate.from_dict(eo["candidate"])
            if db.gate.evaluate(cand).eligible:
                db.slice_winners[(_strict_str(eo["island"], "slice_winners[].island"), _strict_str(eo["shape_regime"], "slice_winners[].shape_regime"))] = cand
        stag_obj, rst_obj = _strict_dict(obj.get("stagnation_counters", {}), "stagnation_counters"), _strict_dict(obj.get("last_reset_step", {}), "last_reset_step")
        for isl in ISLANDS:
            db.stagnation_counters[isl] = _strict_int(stag_obj.get(isl, 0), f"stagnation_counters[{isl!r}]")
            db._last_reset_step[isl] = _strict_int(rst_obj.get(isl, -1), f"last_reset_step[{isl!r}]")
        db.rejected_log = [GateDecision.from_dict(r) for r in _strict_list(obj.get("rejected_log", []), "rejected_log")]
        db.reset_history = [dict(_strict_dict(h, "reset_history[]")) for h in _strict_list(obj.get("reset_history", []), "reset_history")]
        return db


class GreedyArchiveBaseline:
    def __init__(self, capacity: int = 25, gate: Optional[EligibilityGate] = None) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.gate = gate if gate is not None else EligibilityGate()
        self.entries: List[Candidate] = []
        self.rejected_log: List[GateDecision] = []

    def add(self, candidate: Candidate) -> GateDecision:
        d = self.gate.evaluate(candidate)
        if not d.eligible:
            self.rejected_log.append(d)
            return d
        pool = [c for c in self.entries if c.candidate_id != candidate.candidate_id] + [candidate]
        pool.sort(key=lambda c: (c.aggregate_score, c.island_score, -c.spills, c.candidate_id), reverse=True)
        self.entries = pool[: self.capacity]
        return d

    def add_batch(self, candidates: Iterable[Candidate]) -> List[GateDecision]:
        return [self.add(c) for c in candidates]

    def covers_slice_winner(self, island: str, shape_regime: str, expected_winner: Candidate) -> bool:
        return any(c.island == island and c.shape_regime == shape_regime and c.candidate_id == expected_winner.candidate_id for c in self.entries)

    def covers_held_out_strategy(self, island: str, expected_winner: Candidate) -> bool:
        return any(c.island == island and c.kernel_family == expected_winner.kernel_family for c in self.entries)


def build_historical_replay_corpus() -> Dict[str, Any]:
    raw = _pb.load_planner_catalog("sandrune_evolve.replay_corpus")
    replay = [Candidate.from_dict(d) for d in raw["replay"]]
    held_out = [Candidate.from_dict(d) for d in raw["held_out"]]
    return {
        "replay": replay, "held_out": held_out, "all": replay + held_out,
        "ground_truth_eligible_replay_ids": frozenset(raw["ground_truth_eligible_replay_ids"]),
        "ground_truth_ineligible_replay_ids": frozenset(raw["ground_truth_ineligible_replay_ids"]),
        "ground_truth_eligible_held_out_ids": frozenset(raw["ground_truth_eligible_held_out_ids"]),
        "ground_truth_ineligible_held_out_ids": frozenset(raw["ground_truth_ineligible_held_out_ids"]),
    }


def _compute_ground_truth_oracle_winners(candidates: Sequence[Candidate], eligible_ids: AbstractSet[str]) -> Dict[Tuple[str, str], Candidate]:
    winners: Dict[Tuple[str, str], Candidate] = {}
    for cand in candidates:
        if cand.candidate_id in eligible_ids and _is_better_for_slice(cand, winners.get(cand.slice_key)):
            winners[cand.slice_key] = cand
    return winners


def evaluate_pass_kill_verdict(
    *, eligible_count: int, failing_count: int, total_count: int,
    db_total_capacity: int, greedy_capacity: int, db_active_count: int,
    db_replay_recovered_count: int, n_replay_slices: int, replay_winner_retention_rate: float,
    total_failures_promoted: int, all_failing_rejected: bool,
    replay_abs_gain: float, replay_rel_gain: float,
    held_out_abs_gain: float, held_out_rel_gain: float, roundtrip_exact: bool,
) -> Tuple[Dict[str, bool], str]:
    checks = {
        "corpus_eligible_ge_100": eligible_count >= 100, "corpus_failing_ge_20": failing_count >= 20,
        "corpus_total_ge_120": total_count >= 120,
        "equal_archive_capacity": db_total_capacity == greedy_capacity and db_active_count <= db_total_capacity,
        "replay_winners_100pct_retained": db_replay_recovered_count == n_replay_slices and replay_winner_retention_rate == 1.0,
        "zero_eligibility_failures_promoted": total_failures_promoted == 0 and all_failing_rejected,
        "replay_coverage_gain_ge_20pct": replay_abs_gain >= 0.20 and replay_rel_gain >= 0.20,
        "held_out_coverage_gain_ge_20pct": held_out_abs_gain >= 0.20 and held_out_rel_gain >= 0.20,
        "deterministic_roundtrip_ok": roundtrip_exact,
    }
    return checks, ("PASS" if all(checks.values()) else "KILL")


def run_benchmark(capacity_per_island: int = 5, seed: int = 20261213, gate: Optional[EligibilityGate] = None) -> Dict[str, Any]:
    corpus = build_historical_replay_corpus()
    replay_items, held_out_items, all_items = corpus["replay"], corpus["held_out"], corpus["all"]
    gt_er, gt_ir = corpus["ground_truth_eligible_replay_ids"], corpus["ground_truth_ineligible_replay_ids"]
    gt_eh, gt_ih = corpus["ground_truth_eligible_held_out_ids"], corpus["ground_truth_ineligible_held_out_ids"]
    gt_ea, gt_ia = gt_er | gt_eh, gt_ir | gt_ih

    gate_impl = gate if gate is not None else EligibilityGate()
    elig_r, rej_r = gate_impl.filter_candidates(replay_items)
    elig_h, rej_h = gate_impl.filter_candidates(held_out_items)
    _, rej_a = gate_impl.filter_candidates(all_items)
    replay_oracles = _compute_ground_truth_oracle_winners(replay_items, gt_er)
    ho_oracles = _compute_ground_truth_oracle_winners(held_out_items, gt_eh)

    db = IslandEvolutionDB(capacity_per_island=capacity_per_island, seed=seed, stagnation_threshold=4, gate=gate_impl)
    greedy = GreedyArchiveBaseline(capacity=db.total_capacity, gate=gate_impl)
    for idx, cand in enumerate(replay_items):
        db.add(cand)
        greedy.add(cand)
        if (idx + 1) % 25 == 0:
            db.sample_parent()
            db.reset_stagnant_or_worst_island()

    parent_samples = {isl: db.sample_parent(island=isl).to_dict() for isl in ISLANDS}
    r_fa, h_fa = sorted({c.candidate_id for c in elig_r} & gt_ir), sorted({c.candidate_id for c in elig_h} & gt_ih)
    r_fr, h_fr = sorted({d.candidate_id for d in rej_r} & gt_er), sorted({d.candidate_id for d in rej_h} & gt_eh)
    total_promoted = (
        sum(1 for c in db.retained_candidates() if c.candidate_id in gt_ia or not gate_impl.evaluate(c).eligible)
        + sum(1 for c in db.slice_winners.values() if c.candidate_id in gt_ia or not gate_impl.evaluate(c).eligible)
        + sum(1 for c in greedy.entries if c.candidate_id in gt_ia or not gate_impl.evaluate(c).eligible)
        + len(r_fa) + len(h_fa)
    )

    db_r_rec = [f"{i}:{s}" for (i, s), w in sorted(replay_oracles.items()) if db.covers_slice_winner(i, s, w)]
    db_st_ret = [f"{i}:{s}" for (i, s), w in sorted(replay_oracles.items()) if db.get_slice_winner(i, s) == w]
    gr_r_rec = [f"{i}:{s}" for (i, s), w in sorted(replay_oracles.items()) if greedy.covers_slice_winner(i, s, w)]
    db_h_rec = [f"{i}:{s}" for (i, s), w in sorted(ho_oracles.items()) if db.covers_held_out_strategy(i, w)]
    gr_h_rec = [f"{i}:{s}" for (i, s), w in sorted(ho_oracles.items()) if greedy.covers_held_out_strategy(i, w)]

    nr, nh = len(replay_oracles), len(ho_oracles)
    dr_cov, gr_cov = len(db_r_rec) / float(nr), len(gr_r_rec) / float(nr)
    dh_cov, gh_cov = len(db_h_rec) / float(nh), len(gr_h_rec) / float(nh)
    r_abs, r_rel = dr_cov - gr_cov, ((dr_cov - gr_cov) / gr_cov if gr_cov > 0 else 0.0)
    h_abs, h_rel = dh_cov - gh_cov, ((dh_cov - gh_cov) / gh_cov if gh_cov > 0 else 0.0)

    rej_r_ids, rej_h_ids = {d.candidate_id for d in rej_r}, {d.candidate_id for d in rej_h}
    all_failing_rej = (
        not (r_fa or h_fa or r_fr or h_fr)
        and {d.candidate_id for d in db.rejected_log} == gt_ir
        and rej_r_ids == gt_ir and rej_h_ids == gt_ih
    )
    serialized = db.to_dict()
    checks, verdict = evaluate_pass_kill_verdict(
        eligible_count=len(gt_ea), failing_count=len(gt_ia), total_count=len(all_items),
        db_total_capacity=db.total_capacity, greedy_capacity=greedy.capacity, db_active_count=db.active_count,
        db_replay_recovered_count=len(db_r_rec), n_replay_slices=nr,
        replay_winner_retention_rate=len(db_st_ret) / float(nr),
        total_failures_promoted=total_promoted, all_failing_rejected=all_failing_rej,
        replay_abs_gain=r_abs, replay_rel_gain=r_rel, held_out_abs_gain=h_abs, held_out_rel_gain=h_rel,
        roundtrip_exact=IslandEvolutionDB.from_dict(serialized).to_dict() == serialized,
    )

    per_island = {}
    for isl in ISLANDS:
        ir = [(i, s) for (i, s) in replay_oracles if i == isl]
        ih = [(i, s) for (i, s) in ho_oracles if i == isl]
        per_island[isl] = {
            "active_count": len(db.islands[isl]), "capacity": db.capacity_per_island,
            "mean_island_score": round(db.island_mean_score(isl), 4),
            "replay_slices_total": len(ir),
            "db_replay_recovered": sum(1 for (i, s) in ir if db.covers_slice_winner(i, s, replay_oracles[(i, s)])),
            "greedy_replay_recovered": sum(1 for (i, s) in ir if greedy.covers_slice_winner(i, s, replay_oracles[(i, s)])),
            "held_out_slices_total": len(ih),
            "db_held_out_recovered": sum(1 for (i, s) in ih if db.covers_held_out_strategy(i, ho_oracles[(i, s)])),
            "greedy_held_out_recovered": sum(1 for (i, s) in ih if greedy.covers_held_out_strategy(i, ho_oracles[(i, s)])),
        }

    payload: Dict[str, Any] = {
        "prototype": "Prototype #6: Sandrune-Evolve Eligibility-Gated 5-Island Archive Replay",
        "reference_architecture": "google-deepmind/alphaevolve@c42694909d50",
        "verdict": verdict, "seed": seed, "archive_capacity": db.total_capacity, "capacity_per_island": capacity_per_island,
        "corpus_summary": {
            "total_candidates": len(all_items), "eligible_total": len(gt_ea), "failing_total": len(gt_ia),
            "replay_candidates": len(replay_items), "replay_eligible": len(gt_er), "replay_failing": len(gt_ir),
            "held_out_candidates": len(held_out_items), "held_out_eligible": len(gt_eh), "held_out_failing": len(gt_ih),
            "replay_slices": nr, "held_out_slices": nh,
        },
        "eligibility_gate": {
            "ground_truth_ineligible_total": len(gt_ia), "total_rejected_replay": len(db.rejected_log),
            "total_rejected_held_out": len(rej_h), "total_rejected_all": len(rej_a),
            "failures_promoted": total_promoted,
            "rejection_rate": round(len({d.candidate_id for d in rej_a} & gt_ia) / float(len(gt_ia)), 6) if gt_ia else 0.0,
            "replay_false_accepts": r_fa, "held_out_false_accepts": h_fa,
            "replay_false_rejects": r_fr, "held_out_false_rejects": h_fr,
            "rejected_candidates": [d.to_dict() for d in rej_a],
        },
        "coverage_comparison": {
            "replay": {
                "total_slices": nr, "island_db_recovered": len(db_r_rec), "island_db_coverage": round(dr_cov, 4),
                "greedy_recovered": len(gr_r_rec), "greedy_coverage": round(gr_cov, 4),
                "absolute_gain": round(r_abs, 4), "relative_gain": round(r_rel, 4),
                "greedy_dropped_winners": sorted(f"{i}:{s}:{w.kernel_family}" for (i, s), w in replay_oracles.items() if not greedy.covers_slice_winner(i, s, w)),
            },
            "held_out": {
                "total_slices": nh, "island_db_recovered": len(db_h_rec), "island_db_coverage": round(dh_cov, 4),
                "greedy_recovered": len(gr_h_rec), "greedy_coverage": round(gh_cov, 4),
                "absolute_gain": round(h_abs, 4), "relative_gain": round(h_rel, 4),
                "greedy_dropped_winners": sorted(f"{i}:{s}:{w.kernel_family}" for (i, s), w in ho_oracles.items() if not greedy.covers_held_out_strategy(i, w)),
            },
        },
        "per_island_summary": per_island, "reset_history": db.reset_history,
        "parent_samples": parent_samples, "checks": checks, "island_db_state": serialized,
    }
    payload["deterministic_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return payload


def write_receipt(receipt: Dict[str, Any], path: Path = DEFAULT_RECEIPT_PATH) -> Path:
    _pb.atomic_write_json(path, receipt)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sandrune-Evolve Eligibility-Gated 5-Island Archive Replay (CPU-only)")
    ap.add_argument("--output", type=Path, default=DEFAULT_RECEIPT_PATH)
    ap.add_argument("--capacity-per-island", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args(argv)
    receipt = run_benchmark(capacity_per_island=args.capacity_per_island, seed=args.seed)
    out_path = write_receipt(receipt, args.output)
    rep, ho, gate, cs = receipt["coverage_comparison"]["replay"], receipt["coverage_comparison"]["held_out"], receipt["eligibility_gate"], receipt["corpus_summary"]
    print(f"Sandrune-Evolve Replay Verdict: {receipt['verdict']} (sha256={receipt['deterministic_sha256'][:12]})")
    print(f"  Corpus: {cs['total_candidates']} candidates ({cs['eligible_total']} eligible, {cs['failing_total']} failing)")
    print(f"  Gate: {gate['total_rejected_all']}/{cs['failing_total']} rejected, {gate['failures_promoted']} promoted")
    print(f"  Replay Coverage (cap={receipt['archive_capacity']}): 5-Island {rep['island_db_recovered']}/{rep['total_slices']} ({rep['island_db_coverage']:.1%}) vs Greedy {rep['greedy_recovered']}/{rep['total_slices']} ({rep['greedy_coverage']:.1%}) [abs +{rep['absolute_gain']:.1%}, rel +{rep['relative_gain']:.1%}]")
    print(f"  Held-Out Coverage (cap={receipt['archive_capacity']}): 5-Island {ho['island_db_recovered']}/{ho['total_slices']} ({ho['island_db_coverage']:.1%}) vs Greedy {ho['greedy_recovered']}/{ho['total_slices']} ({ho['greedy_coverage']:.1%}) [abs +{ho['absolute_gain']:.1%}, rel +{ho['relative_gain']:.1%}]")
    print(f"  Receipt written: {out_path}")
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
