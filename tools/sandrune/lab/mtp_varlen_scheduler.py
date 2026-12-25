#!/usr/bin/env python3
"""DeepInfer-style Confidence-Budgeted Variable-Depth MTP Token Scheduler.

Implements cumulative-confidence allocation across a batched speculative
decoding step (Prototype #7, modeled after ``deepseek-ai/DeepInfer@539348472569``),
request-keyed EMA confidence tracking across batch remapping and fresh arrivals
(``MtpBatchState``), and a deterministic CPU-only trace-replay falsification
benchmark with miscalibration kill-boundary mapping.

Pure Python stdlib only. Zero external dependencies, zero GPU usage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
from typing import Sequence

DEFAULT_RECEIPT_REL = "tools/sandrune/receipts/mtp_varlen_receipt.json"
BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16)
DRAFT_DEPTHS: tuple[int, ...] = (2, 4, 8)
DEFAULT_STEPS_PER_CONFIG = 240
HETEROGENEOUS_PASS_MIN_GAIN_PCT = 8.0


def clamp_confidence(value: float) -> float:
    """Validate finite confidence and clamp it into [0.0, 1.0]."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Confidence must be finite, got {value!r}")
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def compute_cumulative_probs(
    confidences: Sequence[Sequence[float]],
    max_depth: int | None = None,
) -> list[list[float]]:
    """Compute cumulative acceptance probabilities r_{i,j} = prod_{t=1..j} c_{i,t}.

    Args:
        confidences: Rectangular [B][D] per-request step confidences.
        max_depth: Optional explicit depth D to validate against.

    Returns:
        [B][D] matrix where entry [i][j-1] equals r_{i,j}, guaranteed
        monotonically non-increasing along j for every request i.
    """
    batch_size = len(confidences)
    if batch_size == 0:
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        return []

    inferred_depth = len(confidences[0]) if max_depth is None else max_depth
    if inferred_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {inferred_depth}")

    cumulative: list[list[float]] = []
    for row_idx, row in enumerate(confidences):
        if len(row) != inferred_depth:
            raise ValueError(
                f"Expected row {row_idx} to have length {inferred_depth}, got {len(row)}"
            )
        r_acc = 1.0
        row_cum: list[float] = []
        for col_idx, raw_c in enumerate(row):
            c_val = clamp_confidence(raw_c)
            r_acc *= c_val
            # Guard IEEE-754 invariants: r_acc must stay in [0.0, 1.0] and never increase.
            if r_acc < 0.0:
                r_acc = 0.0
            elif r_acc > 1.0:
                r_acc = 1.0
            if col_idx > 0 and r_acc > row_cum[-1]:
                r_acc = row_cum[-1]
            row_cum.append(r_acc)
        cumulative.append(row_cum)
    return cumulative


def verify_prefix_contiguity(
    selected_slots: Sequence[tuple[int, int]],
    allocated_depths: Sequence[int],
    batch_size: int,
    max_depth: int,
    expected_total: int,
) -> None:
    """Assert strict draft-prefix contiguity and exact budget conservation.

    Checks:
      1. len(allocated_depths) == batch_size and 0 <= d_i <= max_depth.
      2. sum(allocated_depths) == expected_total.
      3. No duplicate (i, j) slots.
      4. For every request i, selected j indices form {1, ..., d_i} with zero holes.
    """
    if len(allocated_depths) != batch_size:
        raise AssertionError(
            f"allocated_depths length {len(allocated_depths)} != batch_size {batch_size}"
        )

    per_req_steps: list[set[int]] = [set() for _ in range(batch_size)]
    for req_idx, depth_1based in selected_slots:
        if not (0 <= req_idx < batch_size):
            raise AssertionError(f"Selected request index out of range: {req_idx}")
        if not (1 <= depth_1based <= max_depth):
            raise AssertionError(f"Selected depth out of range: {depth_1based}")
        if depth_1based in per_req_steps[req_idx]:
            raise AssertionError(f"Duplicate slot selected: ({req_idx}, {depth_1based})")
        per_req_steps[req_idx].add(depth_1based)

    total_sum = 0
    for req_idx, depth in enumerate(allocated_depths):
        if not (0 <= depth <= max_depth):
            raise AssertionError(f"Depth {depth} out of [0, {max_depth}] for req {req_idx}")
        expected_set = set(range(1, depth + 1))
        if per_req_steps[req_idx] != expected_set:
            raise AssertionError(
                f"Prefix contiguity violated for req {req_idx}: "
                f"got {sorted(per_req_steps[req_idx])}, expected {sorted(expected_set)}"
            )
        total_sum += depth

    if total_sum != expected_total:
        raise AssertionError(
            f"Allocated token sum {total_sum} != expected budget {expected_total}"
        )


@dataclass(frozen=True)
class MtpScheduleResult:
    """Result of a single DeepInfer cumulative-confidence scheduling step."""

    batch_size: int
    max_depth: int
    total_draft_budget: int
    total_allocated: int
    allocated_depths: tuple[int, ...]
    cumulative_probs: tuple[tuple[float, ...], ...]
    selected_slots: tuple[tuple[int, int], ...]
    prefix_contiguous: bool


def schedule_mtp_varlen(
    confidences: Sequence[Sequence[float]],
    total_draft_budget: int,
    *,
    max_depth: int | None = None,
) -> MtpScheduleResult:
    """Allocate variable draft depths across a batch under an exact token budget.

    Ranks all (i, j) slots (0 <= i < B, 1 <= j <= D) by descending cumulative
    acceptance probability r_{i,j} = prod_{t=1..j} c_{i,t}, breaking ties
    deterministically by lower flattened index i * D + (j - 1).

    Because c_{i,t} in [0, 1] implies r_{i,1} >= r_{i,2} >= ... >= r_{i,D} and
    tie-breaking prefers lower j within the same request i, the top
    min(total_draft_budget, B * D) slots strictly preserve draft-prefix
    contiguity with zero holes.
    """
    if total_draft_budget < 0:
        raise ValueError(f"total_draft_budget must be >= 0, got {total_draft_budget}")

    batch_size = len(confidences)
    cum_probs = compute_cumulative_probs(confidences, max_depth=max_depth)
    resolved_depth = (
        (max_depth if max_depth is not None else 0)
        if batch_size == 0
        else len(cum_probs[0])
    )

    if batch_size == 0 or resolved_depth == 0:
        depths = [0] * batch_size
        verify_prefix_contiguity((), depths, batch_size, resolved_depth, 0)
        return MtpScheduleResult(
            batch_size=batch_size,
            max_depth=resolved_depth,
            total_draft_budget=total_draft_budget,
            total_allocated=0,
            allocated_depths=tuple(depths),
            cumulative_probs=tuple(tuple(r) for r in cum_probs),
            selected_slots=(),
            prefix_contiguous=True,
        )

    target_tokens = min(total_draft_budget, batch_size * resolved_depth)
    candidates: list[tuple[float, int, int, int]] = []
    for req_idx in range(batch_size):
        row = cum_probs[req_idx]
        for depth_idx in range(resolved_depth):
            flat_idx = req_idx * resolved_depth + depth_idx
            candidates.append((-row[depth_idx], flat_idx, req_idx, depth_idx + 1))

    # Deterministic total order: descending r_{i,j}, tie-break by lower flattened index.
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = candidates[:target_tokens]

    depths = [0] * batch_size
    selected_slots: list[tuple[int, int]] = []
    for _, _, req_idx, depth_1based in chosen:
        depths[req_idx] += 1
        selected_slots.append((req_idx, depth_1based))

    verify_prefix_contiguity(
        selected_slots=selected_slots,
        allocated_depths=depths,
        batch_size=batch_size,
        max_depth=resolved_depth,
        expected_total=target_tokens,
    )

    return MtpScheduleResult(
        batch_size=batch_size,
        max_depth=resolved_depth,
        total_draft_budget=total_draft_budget,
        total_allocated=target_tokens,
        allocated_depths=tuple(depths),
        cumulative_probs=tuple(tuple(r) for r in cum_probs),
        selected_slots=tuple(selected_slots),
        prefix_contiguous=True,
    )


def equal_depth_allocation(
    batch_size: int,
    max_depth: int,
    total_draft_budget: int,
) -> list[int]:
    """Compute equal-depth baseline allocation summing to min(budget, B * D)."""
    if batch_size < 0 or max_depth < 0 or total_draft_budget < 0:
        raise ValueError("batch_size, max_depth, and total_draft_budget must be >= 0")
    if batch_size == 0 or max_depth == 0:
        return [0] * batch_size
    target = min(total_draft_budget, batch_size * max_depth)
    base, rem = divmod(target, batch_size)
    return [base + (1 if i < rem else 0) for i in range(batch_size)]


@dataclass
class MtpRequestTrace:
    """Per-request EMA confidence history keyed by request_id."""

    request_id: str
    ema_conf: list[float]
    obs_counts: list[int]
    total_steps: int = 0


class MtpBatchState:
    """Request-keyed EMA confidence tracker across remapped batch slots.

    Handles:
      - Compaction, reordering, and eviction across decode steps while
        preserving each request's EMA confidence trace cleanly by request_id.
      - Fresh requests with zero prior observations via a deterministic,
        monotonically non-increasing bootstrap prior that probes step 1
        without starving new requests or hogging deep speculative slots.
    """

    def __init__(
        self,
        max_depth: int,
        *,
        ema_alpha: float = 0.20,
        bootstrap_step0: float = 0.95,
        bootstrap_step1: float = 0.50,
        bootstrap_decay: float = 0.80,
    ) -> None:
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha}")
        step0 = clamp_confidence(bootstrap_step0)
        step1 = clamp_confidence(bootstrap_step1)
        decay = clamp_confidence(bootstrap_decay)
        if step0 == 0.0:
            raise ValueError("bootstrap_step0 must be > 0.0 to avoid fresh-request starvation")
        if step1 > step0:
            raise ValueError("bootstrap_step1 must be <= bootstrap_step0 for prefix monotonicity")

        self.max_depth = max_depth
        self.ema_alpha = float(ema_alpha)
        self.bootstrap_step0 = step0
        self.bootstrap_step1 = step1
        self.bootstrap_decay = decay
        self._requests: dict[str, MtpRequestTrace] = {}
        self._active_order: list[str] = []

    def bootstrap_prior(self) -> list[float]:
        """Return deterministic non-increasing bootstrap prior of length max_depth."""
        prior = [self.bootstrap_step0]
        if self.max_depth >= 2:
            cur = self.bootstrap_step1
            for _ in range(1, self.max_depth):
                prior.append(clamp_confidence(cur))
                cur *= self.bootstrap_decay
        return prior

    def has_request(self, request_id: str) -> bool:
        """Return True if request_id is currently tracked."""
        return request_id in self._requests

    def tracked_request_ids(self) -> tuple[str, ...]:
        """Return currently tracked request IDs in insertion order."""
        return tuple(self._requests.keys())

    def get_trace(self, request_id: str) -> MtpRequestTrace | None:
        """Return a defensive copy of the trace for request_id, if tracked."""
        trace = self._requests.get(request_id)
        if trace is None:
            return None
        return MtpRequestTrace(
            request_id=trace.request_id,
            ema_conf=list(trace.ema_conf),
            obs_counts=list(trace.obs_counts),
            total_steps=trace.total_steps,
        )

    def evict(self, request_id: str) -> bool:
        """Evict a finished or dropped request by request_id."""
        existed = self._requests.pop(request_id, None) is not None
        if existed:
            self._active_order = [rid for rid in self._active_order if rid != request_id]
        return existed

    def sync_batch(
        self,
        active_request_ids: Sequence[str],
        *,
        evict_missing: bool = True,
    ) -> dict[str, int]:
        """Synchronize tracked state to the current slot ordering.

        Preserves EMA histories across slot remapping/compaction/reordering,
        evicts absent requests when evict_missing=True, and initializes fresh
        requests with the deterministic bootstrap prior.
        """
        seen: set[str] = set()
        slot_map: dict[str, int] = {}
        for slot_idx, rid in enumerate(active_request_ids):
            if not rid:
                raise ValueError("request_id must be a non-empty string")
            if rid in seen:
                raise ValueError(f"Duplicate request_id in batch: {rid!r}")
            seen.add(rid)
            slot_map[rid] = slot_idx

        if evict_missing:
            stale = [rid for rid in self._requests if rid not in seen]
            for rid in stale:
                del self._requests[rid]

        for rid in active_request_ids:
            if rid not in self._requests:
                self._requests[rid] = MtpRequestTrace(
                    request_id=rid,
                    ema_conf=self.bootstrap_prior(),
                    obs_counts=[0] * self.max_depth,
                    total_steps=0,
                )

        self._active_order = list(active_request_ids)
        return slot_map

    def get_confidences(
        self,
        active_request_ids: Sequence[str],
        *,
        evict_missing: bool = True,
    ) -> list[list[float]]:
        """Sync batch slots and return [B][D] confidences aligned to active_request_ids."""
        self.sync_batch(active_request_ids, evict_missing=evict_missing)
        return [list(self._requests[rid].ema_conf) for rid in active_request_ids]

    def schedule_batch(
        self,
        active_request_ids: Sequence[str],
        total_draft_budget: int,
        *,
        evict_missing: bool = True,
    ) -> MtpScheduleResult:
        """Sync batch state and schedule variable draft depths for the active batch."""
        confs = self.get_confidences(active_request_ids, evict_missing=evict_missing)
        return schedule_mtp_varlen(
            confs,
            total_draft_budget=total_draft_budget,
            max_depth=self.max_depth,
        )

    def record_verification(
        self,
        request_id: str,
        allocated_depth: int,
        accepted_count: int,
    ) -> None:
        """Update per-step EMA confidences from observed verification outcomes.

        In speculative decoding, verification stops at the first rejection.
        Therefore only positions 0 <= j < min(allocated_depth, accepted_count + 1)
        were actually verified (accepted -> 1.0, first rejection -> 0.0), yielding
        an unbiased estimate of conditional step probability c_{i,j}.
        """
        if not (0 <= allocated_depth <= self.max_depth):
            raise ValueError(
                f"allocated_depth {allocated_depth} out of [0, {self.max_depth}]"
            )
        if not (0 <= accepted_count <= allocated_depth):
            raise ValueError(
                f"accepted_count {accepted_count} out of [0, {allocated_depth}]"
            )

        if request_id not in self._requests:
            self._requests[request_id] = MtpRequestTrace(
                request_id=request_id,
                ema_conf=self.bootstrap_prior(),
                obs_counts=[0] * self.max_depth,
                total_steps=0,
            )

        trace = self._requests[request_id]
        verified_end = min(allocated_depth, accepted_count + 1)
        for j in range(verified_end):
            obs = 1.0 if j < accepted_count else 0.0
            updated = (1.0 - self.ema_alpha) * trace.ema_conf[j] + self.ema_alpha * obs
            trace.ema_conf[j] = clamp_confidence(updated)
            trace.obs_counts[j] += 1
        trace.total_steps += 1

    def record_batch_verification(
        self,
        active_request_ids: Sequence[str],
        allocated_depths: Sequence[int],
        accepted_counts: Sequence[int],
    ) -> None:
        """Record verification outcomes for every request in the active batch."""
        if not (
            len(active_request_ids) == len(allocated_depths) == len(accepted_counts)
        ):
            raise ValueError("Batch lengths must match across request_ids, depths, and accepted")
        for rid, depth, acc in zip(active_request_ids, allocated_depths, accepted_counts):
            self.record_verification(rid, depth, acc)

    def update_step_confidences(
        self,
        request_id: str,
        step_confidences: Sequence[float],
        verified_depth: int | None = None,
    ) -> None:
        """Update EMA confidences from explicit head confidence predictions."""
        if len(step_confidences) != self.max_depth:
            raise ValueError(
                f"Expected {self.max_depth} step confidences, got {len(step_confidences)}"
            )
        limit = self.max_depth if verified_depth is None else verified_depth
        if not (0 <= limit <= self.max_depth):
            raise ValueError(f"verified_depth {limit} out of [0, {self.max_depth}]")

        if request_id not in self._requests:
            self._requests[request_id] = MtpRequestTrace(
                request_id=request_id,
                ema_conf=self.bootstrap_prior(),
                obs_counts=[0] * self.max_depth,
                total_steps=0,
            )

        trace = self._requests[request_id]
        for j in range(limit):
            obs = clamp_confidence(step_confidences[j])
            updated = (1.0 - self.ema_alpha) * trace.ema_conf[j] + self.ema_alpha * obs
            trace.ema_conf[j] = clamp_confidence(updated)
            trace.obs_counts[j] += 1
        trace.total_steps += 1


# ---------------------------------------------------------------------------
# Deterministic Trace-Replay Falsification Benchmark
# ---------------------------------------------------------------------------

WORKLOAD_TIERS: dict[str, tuple[float, float, float]] = {
    # (low_p, high_p, per_step_decay)
    "code_json": (0.85, 0.95, 0.012),
    "tech_prose": (0.55, 0.75, 0.025),
    "open_reasoning": (0.20, 0.45, 0.035),
}
TIER_CYCLE: tuple[str, ...] = ("code_json", "tech_prose", "open_reasoning")


@dataclass
class _SimulatedRequest:
    request_id: str
    tier: str
    step_probs: list[float]
    remaining_steps: int


def _sample_request(
    rng: random.Random,
    req_counter: int,
    tier: str,
    max_depth: int,
    min_life: int = 24,
    max_life: int = 44,
) -> _SimulatedRequest:
    low_p, high_p, step_decay = WORKLOAD_TIERS[tier]
    base_p = rng.uniform(low_p, high_p)
    step_probs = [
        clamp_confidence(base_p - j * step_decay) for j in range(max_depth)
    ]
    return _SimulatedRequest(
        request_id=f"req-{req_counter:06d}-{tier}",
        tier=tier,
        step_probs=step_probs,
        remaining_steps=rng.randint(min_life, max_life),
    )


def _draw_realized_streak(
    rng: random.Random,
    step_probs: Sequence[float],
) -> int:
    """Draw contiguous accepted prefix length for one step (0..len(step_probs))."""
    streak = 0
    for p in step_probs:
        if rng.random() < p:
            streak += 1
        else:
            break
    return streak


def _build_trace_steps(
    *,
    batch_size: int,
    max_depth: int,
    num_steps: int,
    regime: str,
    seed: int,
    churn_enabled: bool = True,
) -> list[tuple[list[str], list[list[float]], list[int]]]:
    """Generate deterministic request traces with optional slot compaction/churn."""
    rng = random.Random(seed)
    req_counter = 0
    active: list[_SimulatedRequest] = []

    for slot_idx in range(batch_size):
        tier = (
            "tech_prose"
            if regime == "homogeneous"
            else TIER_CYCLE[slot_idx % len(TIER_CYCLE)]
        )
        req_counter += 1
        active.append(_sample_request(rng, req_counter, tier, max_depth))

    trace: list[tuple[list[str], list[list[float]], list[int]]] = []
    for step_idx in range(num_steps):
        if churn_enabled and step_idx > 0:
            surviving: list[_SimulatedRequest] = []
            for req in active:
                req.remaining_steps -= 1
                if req.remaining_steps > 0:
                    surviving.append(req)
            # Periodically rotate/compact slots to stress request_id remapping.
            if step_idx % 7 == 0 and len(surviving) > 1:
                surviving = surviving[1:] + surviving[:1]
            while len(surviving) < batch_size:
                tier = (
                    "tech_prose"
                    if regime == "homogeneous"
                    else TIER_CYCLE[req_counter % len(TIER_CYCLE)]
                )
                req_counter += 1
                surviving.append(_sample_request(rng, req_counter, tier, max_depth))
            active = surviving

        req_ids = [req.request_id for req in active]
        true_probs = [list(req.step_probs) for req in active]
        realized_streaks = [_draw_realized_streak(rng, req.step_probs) for req in active]
        trace.append((req_ids, true_probs, realized_streaks))

    return trace


def _perturb_confidences(
    confs: Sequence[Sequence[float]],
    *,
    noise_sigma: float = 0.0,
    bias: float = 0.0,
    inversion_alpha: float = 0.0,
    rng: random.Random | None = None,
) -> list[list[float]]:
    """Apply calibration noise, additive bias, and/or inversion to confidences."""
    out: list[list[float]] = []
    for row in confs:
        out_row: list[float] = []
        for c in row:
            val = (1.0 - inversion_alpha) * c + inversion_alpha * (1.0 - c)
            val += bias
            if noise_sigma > 0.0 and rng is not None:
                val += rng.gauss(0.0, noise_sigma)
            out_row.append(clamp_confidence(val))
        out.append(out_row)
    return out


def replay_trace_config(
    *,
    batch_size: int,
    max_depth: int,
    num_steps: int,
    regime: str,
    seed: int,
    noise_sigma: float = 0.0,
    bias: float = 0.0,
    inversion_alpha: float = 0.0,
    use_miscalibrated: bool = False,
) -> dict[str, object]:
    """Replay one (B, D) trace under equal_depth, confidence_budgeted, oracle, and optional miscalibrated."""
    avg_depth = max(1, max_depth // 2)
    total_budget = batch_size * avg_depth
    trace = _build_trace_steps(
        batch_size=batch_size,
        max_depth=max_depth,
        num_steps=num_steps,
        regime=regime,
        seed=seed,
        churn_enabled=(regime != "homogeneous_control"),
    )

    state_cb = MtpBatchState(max_depth=max_depth, ema_alpha=0.20)
    state_mis = MtpBatchState(max_depth=max_depth, ema_alpha=0.20) if use_miscalibrated else None
    mis_rng = random.Random(seed + 10007)

    eq_accepted = 0
    cb_accepted = 0
    oracle_accepted = 0
    mis_accepted = 0
    total_drafted_eq = 0
    total_drafted_cb = 0
    prefix_violations = 0
    tie_determinism_checks = 0
    tie_determinism_passes = 0

    eq_depths = equal_depth_allocation(batch_size, max_depth, total_budget)

    for step_idx, (req_ids, _true_probs, realized_streaks) in enumerate(trace):
        # 1. Equal depth baseline
        for i in range(batch_size):
            d_eq = eq_depths[i]
            total_drafted_eq += d_eq
            eq_accepted += min(d_eq, realized_streaks[i])

        # 2. Confidence-budgeted (DeepInfer scheduler + MtpBatchState online EMA)
        cb_confs = state_cb.get_confidences(req_ids)
        cb_res = schedule_mtp_varlen(cb_confs, total_budget, max_depth=max_depth)
        if not cb_res.prefix_contiguous or cb_res.total_allocated != min(total_budget, batch_size * max_depth):
            prefix_violations += 1
        # Verify deterministic repeatability on every 20th step
        if step_idx % 20 == 0:
            tie_determinism_checks += 1
            repeat_res = schedule_mtp_varlen(cb_confs, total_budget, max_depth=max_depth)
            if (
                repeat_res.allocated_depths == cb_res.allocated_depths
                and repeat_res.selected_slots == cb_res.selected_slots
            ):
                tie_determinism_passes += 1

        cb_step_acc: list[int] = []
        for i in range(batch_size):
            d_cb = cb_res.allocated_depths[i]
            total_drafted_cb += d_cb
            acc = min(d_cb, realized_streaks[i])
            cb_accepted += acc
            cb_step_acc.append(acc)
        state_cb.record_batch_verification(req_ids, cb_res.allocated_depths, cb_step_acc)

        # 3. Clairvoyant Oracle upper bound
        oracle_confs = [
            [1.0 if j < realized_streaks[i] else 0.0 for j in range(max_depth)]
            for i in range(batch_size)
        ]
        oracle_res = schedule_mtp_varlen(oracle_confs, total_budget, max_depth=max_depth)
        if not oracle_res.prefix_contiguous:
            prefix_violations += 1
        for i in range(batch_size):
            oracle_accepted += min(oracle_res.allocated_depths[i], realized_streaks[i])

        # 4. Miscalibrated stress regime (optional)
        if state_mis is not None:
            raw_mis_confs = state_mis.get_confidences(req_ids)
            perturbed = _perturb_confidences(
                raw_mis_confs,
                noise_sigma=noise_sigma,
                bias=bias,
                inversion_alpha=inversion_alpha,
                rng=mis_rng,
            )
            mis_res = schedule_mtp_varlen(perturbed, total_budget, max_depth=max_depth)
            if not mis_res.prefix_contiguous:
                prefix_violations += 1
            mis_step_acc: list[int] = []
            for i in range(batch_size):
                acc_m = min(mis_res.allocated_depths[i], realized_streaks[i])
                mis_accepted += acc_m
                mis_step_acc.append(acc_m)
            state_mis.record_batch_verification(req_ids, mis_res.allocated_depths, mis_step_acc)

    gain_cb_pct = (
        ((cb_accepted - eq_accepted) / eq_accepted) * 100.0 if eq_accepted > 0 else 0.0
    )
    gain_oracle_pct = (
        ((oracle_accepted - eq_accepted) / eq_accepted) * 100.0 if eq_accepted > 0 else 0.0
    )

    result: dict[str, object] = {
        "batch_size": batch_size,
        "max_depth": max_depth,
        "steps": num_steps,
        "regime": regime,
        "total_draft_budget_per_step": total_budget,
        "total_drafted_equal": total_drafted_eq,
        "total_drafted_confidence_budgeted": total_drafted_cb,
        "equal_depth_accepted": eq_accepted,
        "confidence_budgeted_accepted": cb_accepted,
        "oracle_accepted": oracle_accepted,
        "gain_vs_equal_pct": round(gain_cb_pct, 3),
        "oracle_gain_vs_equal_pct": round(gain_oracle_pct, 3),
        "prefix_violations": prefix_violations,
        "tie_determinism_checks": tie_determinism_checks,
        "tie_determinism_passes": tie_determinism_passes,
    }
    if use_miscalibrated:
        gain_mis_pct = (
            ((mis_accepted - eq_accepted) / eq_accepted) * 100.0 if eq_accepted > 0 else 0.0
        )
        result["miscalibrated_accepted"] = mis_accepted
        result["miscalibrated_gain_vs_equal_pct"] = round(gain_mis_pct, 3)
    return result


def run_miscalibration_ablation(
    *,
    batch_size: int = 8,
    max_depth: int = 4,
    num_steps: int = DEFAULT_STEPS_PER_CONFIG,
    seed: int = 20261213,
) -> dict[str, object]:
    """Sweep calibration noise, inversion, and bias to map exact KILL boundaries."""
    noise_sweep: list[dict[str, object]] = []
    noise_kill_sigma: float | None = None
    for step in range(13):
        sigma = round(step * 0.05, 2)
        res = replay_trace_config(
            batch_size=batch_size,
            max_depth=max_depth,
            num_steps=num_steps,
            regime="heterogeneous",
            seed=seed,
            noise_sigma=sigma,
            use_miscalibrated=True,
        )
        gain_mis = float(res["miscalibrated_gain_vs_equal_pct"])
        if noise_kill_sigma is None and gain_mis < 0.0:
            noise_kill_sigma = sigma
        noise_sweep.append(
            {
                "noise_sigma": sigma,
                "equal_depth_accepted": res["equal_depth_accepted"],
                "miscalibrated_accepted": res["miscalibrated_accepted"],
                "gain_vs_equal_pct": gain_mis,
            }
        )

    inversion_sweep: list[dict[str, object]] = []
    inversion_kill_alpha: float | None = None
    alphas = [round(i * 0.10, 2) for i in range(5)] + [
        round(0.45 + i * 0.02, 2) for i in range(9)
    ] + [round(0.70 + i * 0.10, 2) for i in range(4)]
    for alpha in alphas:
        res = replay_trace_config(
            batch_size=batch_size,
            max_depth=max_depth,
            num_steps=num_steps,
            regime="heterogeneous",
            seed=seed,
            inversion_alpha=alpha,
            use_miscalibrated=True,
        )
        gain_mis = float(res["miscalibrated_gain_vs_equal_pct"])
        if inversion_kill_alpha is None and gain_mis < 0.0:
            inversion_kill_alpha = alpha
        inversion_sweep.append(
            {
                "inversion_alpha": alpha,
                "equal_depth_accepted": res["equal_depth_accepted"],
                "miscalibrated_accepted": res["miscalibrated_accepted"],
                "gain_vs_equal_pct": gain_mis,
            }
        )

    bias_sweep: list[dict[str, object]] = []
    bias_kill_threshold: float | None = None
    for step in range(9):
        bias = round(step * 0.10, 2)
        res = replay_trace_config(
            batch_size=batch_size,
            max_depth=max_depth,
            num_steps=num_steps,
            regime="heterogeneous",
            seed=seed,
            bias=bias,
            use_miscalibrated=True,
        )
        gain_mis = float(res["miscalibrated_gain_vs_equal_pct"])
        if bias_kill_threshold is None and gain_mis < 0.0:
            bias_kill_threshold = bias
        bias_sweep.append(
            {
                "bias": bias,
                "equal_depth_accepted": res["equal_depth_accepted"],
                "miscalibrated_accepted": res["miscalibrated_accepted"],
                "gain_vs_equal_pct": gain_mis,
            }
        )

    return {
        "config": {"batch_size": batch_size, "max_depth": max_depth, "steps": num_steps},
        "noise_kill_sigma": noise_kill_sigma,
        "inversion_kill_alpha": inversion_kill_alpha,
        "bias_kill_threshold": bias_kill_threshold,
        "noise_sweep": noise_sweep,
        "inversion_sweep": inversion_sweep,
        "bias_sweep": bias_sweep,
    }


def run_benchmark_suite(
    *,
    num_steps: int = DEFAULT_STEPS_PER_CONFIG,
    base_seed: int = 42077,
) -> dict[str, object]:
    """Run full B x D trace-replay falsification suite and evaluate PASS/KILL."""
    if num_steps <= 200:
        raise ValueError(f"num_steps must be > 200 per spec, got {num_steps}")

    heterogeneous_rows: list[dict[str, object]] = []
    homogeneous_rows: list[dict[str, object]] = []

    total_prefix_violations = 0
    total_tie_checks = 0
    total_tie_passes = 0

    for b_idx, batch_size in enumerate(BATCH_SIZES):
        for d_idx, max_depth in enumerate(DRAFT_DEPTHS):
            cfg_seed = base_seed + b_idx * 100 + d_idx * 10
            het = replay_trace_config(
                batch_size=batch_size,
                max_depth=max_depth,
                num_steps=num_steps,
                regime="heterogeneous",
                seed=cfg_seed,
            )
            hom = replay_trace_config(
                batch_size=batch_size,
                max_depth=max_depth,
                num_steps=num_steps,
                regime="homogeneous",
                seed=cfg_seed + 5000,
            )
            heterogeneous_rows.append(het)
            homogeneous_rows.append(hom)

            for row in (het, hom):
                total_prefix_violations += int(row["prefix_violations"])
                total_tie_checks += int(row["tie_determinism_checks"])
                total_tie_passes += int(row["tie_determinism_passes"])

    # Exact uniform-prior homogeneous control (identical confidences across batch).
    uniform_exact_control = _run_uniform_exact_control(
        batch_sizes=BATCH_SIZES,
        draft_depths=DRAFT_DEPTHS,
        num_steps=num_steps,
        seed=base_seed + 9999,
    )
    total_prefix_violations += int(uniform_exact_control["prefix_violations"])

    miscalibration = run_miscalibration_ablation(
        batch_size=8,
        max_depth=4,
        num_steps=num_steps,
        seed=base_seed + 3333,
    )

    b_ge_4_gains = [
        float(r["gain_vs_equal_pct"])
        for r in heterogeneous_rows
        if int(r["batch_size"]) >= 4
    ]
    b1_neutral_ok = all(
        float(r["gain_vs_equal_pct"]) == 0.0
        for r in heterogeneous_rows + homogeneous_rows
        if int(r["batch_size"]) == 1
    )
    min_b_ge_4_gain = min(b_ge_4_gains)
    mean_b_ge_4_gain = sum(b_ge_4_gains) / len(b_ge_4_gains)
    tie_determinism_pct = (
        (total_tie_passes / total_tie_checks) * 100.0 if total_tie_checks else 100.0
    )

    criteria = {
        "heterogeneous_b_ge_4_min_gain_pct": round(min_b_ge_4_gain, 3),
        "heterogeneous_b_ge_4_mean_gain_pct": round(mean_b_ge_4_gain, 3),
        "heterogeneous_threshold_pct": HETEROGENEOUS_PASS_MIN_GAIN_PCT,
        "heterogeneous_pass": min_b_ge_4_gain >= HETEROGENEOUS_PASS_MIN_GAIN_PCT,
        "b1_neutral_baseline_pass": b1_neutral_ok,
        "prefix_violations": total_prefix_violations,
        "zero_prefix_violations_pass": total_prefix_violations == 0,
        "tie_determinism_pct": round(tie_determinism_pct, 3),
        "tie_determinism_pass": total_tie_passes == total_tie_checks,
        "miscalibration_noise_kill_sigma": miscalibration["noise_kill_sigma"],
        "miscalibration_inversion_kill_alpha": miscalibration["inversion_kill_alpha"],
        "miscalibration_bias_kill": miscalibration["bias_kill_threshold"],
        "miscalibration_kill_mapped": (
            miscalibration["noise_kill_sigma"] is not None
            and miscalibration["inversion_kill_alpha"] is not None
        ),
    }

    overall_pass = (
        bool(criteria["heterogeneous_pass"])
        and bool(criteria["b1_neutral_baseline_pass"])
        and bool(criteria["zero_prefix_violations_pass"])
        and bool(criteria["tie_determinism_pass"])
        and bool(criteria["miscalibration_kill_mapped"])
    )

    return {
        "prototype": "prototype_7_deepinfer_mtp_varlen_scheduler",
        "reference": "deepseek-ai/DeepInfer@539348472569",
        "steps_per_config": num_steps,
        "batch_sizes": list(BATCH_SIZES),
        "draft_depths": list(DRAFT_DEPTHS),
        "verdict": "PASS" if overall_pass else "KILL",
        "criteria": criteria,
        "heterogeneous_matrix": heterogeneous_rows,
        "homogeneous_ema_control": homogeneous_rows,
        "homogeneous_uniform_exact_control": uniform_exact_control,
        "miscalibration_ablation": miscalibration,
    }


def _run_uniform_exact_control(
    *,
    batch_sizes: Sequence[int],
    draft_depths: Sequence[int],
    num_steps: int,
    seed: int,
) -> dict[str, object]:
    """Verify exact 0.00% delta when all requests share identical confidences."""
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    prefix_violations = 0
    for batch_size in batch_sizes:
        for max_depth in draft_depths:
            avg_depth = max(1, max_depth // 2)
            budget = batch_size * avg_depth
            eq_depths = equal_depth_allocation(batch_size, max_depth, budget)
            uniform_probs = [clamp_confidence(0.65 - 0.025 * j) for j in range(max_depth)]
            confs = [list(uniform_probs) for _ in range(batch_size)]
            res = schedule_mtp_varlen(confs, budget, max_depth=max_depth)
            if not res.prefix_contiguous:
                prefix_violations += 1
            eq_acc = 0
            cb_acc = 0
            for _ in range(num_steps):
                for i in range(batch_size):
                    streak = _draw_realized_streak(rng, uniform_probs)
                    eq_acc += min(eq_depths[i], streak)
                    cb_acc += min(res.allocated_depths[i], streak)
            gain_pct = ((cb_acc - eq_acc) / eq_acc) * 100.0 if eq_acc > 0 else 0.0
            rows.append(
                {
                    "batch_size": batch_size,
                    "max_depth": max_depth,
                    "equal_depth_accepted": eq_acc,
                    "confidence_budgeted_accepted": cb_acc,
                    "gain_vs_equal_pct": round(gain_pct, 3),
                }
            )
    return {
        "prefix_violations": prefix_violations,
        "max_abs_gain_pct": max(abs(float(r["gain_vs_equal_pct"])) for r in rows),
        "rows": rows,
    }


def write_receipt_atomic(receipt: dict[str, object], output_path: Path) -> None:
    """Atomically write JSON receipt without leaving partial files."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    payload = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, output_path)


def _format_summary(receipt: dict[str, object]) -> str:
    lines = [
        f"DeepInfer MTP Variable-Length Scheduler | Verdict: {receipt['verdict']}",
        f"Steps/config: {receipt['steps_per_config']} | Budget: B * (D // 2)",
        "",
        "Heterogeneous Mix (B x D):",
        "  B   D   Equal   ConfBudg   Oracle   Gain%   Oracle%   PrefixViol",
    ]
    for r in receipt["heterogeneous_matrix"]:  # type: ignore[index]
        lines.append(
            f" {r['batch_size']:2d}  {r['max_depth']:2d}  "
            f"{r['equal_depth_accepted']:6d}  {r['confidence_budgeted_accepted']:8d}  "
            f"{r['oracle_accepted']:7d}  {r['gain_vs_equal_pct']:+6.2f}%  "
            f"{r['oracle_gain_vs_equal_pct']:+7.2f}%  {r['prefix_violations']:10d}"
        )
    crit = receipt["criteria"]  # type: ignore[index]
    lines.extend(
        [
            "",
            f"B>=4 min gain: {crit['heterogeneous_b_ge_4_min_gain_pct']:+.2f}% "
            f"(mean {crit['heterogeneous_b_ge_4_mean_gain_pct']:+.2f}%, "
            f"threshold >= +{crit['heterogeneous_threshold_pct']:.1f}%)",
            f"B=1 neutral pass: {crit['b1_neutral_baseline_pass']} | "
            f"Prefix violations: {crit['prefix_violations']} | "
            f"Tie determinism: {crit['tie_determinism_pct']:.1f}%",
            f"Miscalibration KILL boundary (B=8, D=4): "
            f"noise_sigma >= {crit['miscalibration_noise_kill_sigma']} | "
            f"inversion_alpha >= {crit['miscalibration_inversion_kill_alpha']}",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: run deterministic trace-replay benchmark and write receipt."""
    repo_root = Path(__file__).resolve().parents[3]
    default_out = repo_root / DEFAULT_RECEIPT_REL

    ap = argparse.ArgumentParser(
        description="Run DeepInfer MTP variable-length scheduler benchmark and write receipt."
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help=f"Output receipt JSON path (default: {DEFAULT_RECEIPT_REL})",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS_PER_CONFIG,
        help=f"Verification steps per (B, D) configuration (must be > 200, default: {DEFAULT_STEPS_PER_CONFIG})",
    )
    args = ap.parse_args(argv)

    receipt = run_benchmark_suite(num_steps=args.steps)
    write_receipt_atomic(receipt, args.out)
    print(_format_summary(receipt))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
