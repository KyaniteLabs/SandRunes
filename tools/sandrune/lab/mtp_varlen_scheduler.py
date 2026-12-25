#!/usr/bin/env python3
"""DeepInfer-style Confidence-Budgeted Variable-Depth MTP Token Scheduler."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

try:
    from . import _lab_common as _lc
except ImportError:
    import _lab_common as _lc  # type: ignore[no-redef]

DEFAULT_RECEIPT_REL = "tools/sandrune/receipts/mtp_varlen_receipt.json"
BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16)
DRAFT_DEPTHS: tuple[int, ...] = (2, 4, 8)
DEFAULT_STEPS_PER_CONFIG = 240
HETEROGENEOUS_PASS_MIN_GAIN_PCT = 8.0


def clamp_confidence(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Confidence must be finite, got {value!r}")
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def compute_cumulative_probs(confidences: Sequence[Sequence[float]], max_depth: int | None = None) -> list[list[float]]:
    if not confidences:
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        return []
    inferred_depth = len(confidences[0]) if max_depth is None else max_depth
    if inferred_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {inferred_depth}")
    cumulative: list[list[float]] = []
    for row_idx, row in enumerate(confidences):
        if len(row) != inferred_depth:
            raise ValueError(f"Expected row {row_idx} to have length {inferred_depth}, got {len(row)}")
        r_acc = 1.0
        row_cum: list[float] = []
        for col_idx, raw_c in enumerate(row):
            r_acc = max(0.0, min(1.0, r_acc * clamp_confidence(raw_c)))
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
    if len(allocated_depths) != batch_size:
        raise AssertionError(f"allocated_depths length {len(allocated_depths)} != batch_size {batch_size}")
    per_req: list[set[int]] = [set() for _ in range(batch_size)]
    for req_idx, d1 in selected_slots:
        if not (0 <= req_idx < batch_size) or not (1 <= d1 <= max_depth):
            raise AssertionError(f"Slot out of range: ({req_idx}, {d1})")
        if d1 in per_req[req_idx]:
            raise AssertionError(f"Duplicate slot selected: ({req_idx}, {d1})")
        per_req[req_idx].add(d1)
    total_sum = 0
    for req_idx, depth in enumerate(allocated_depths):
        if not (0 <= depth <= max_depth) or per_req[req_idx] != set(range(1, depth + 1)):
            raise AssertionError(f"Prefix contiguity violated for req {req_idx}: got {sorted(per_req[req_idx])}, expected depth {depth}")
        total_sum += depth
    if total_sum != expected_total:
        raise AssertionError(f"Allocated token sum {total_sum} != expected budget {expected_total}")


@dataclass(frozen=True)
class MtpScheduleResult:
    batch_size: int
    max_depth: int
    total_draft_budget: int
    total_allocated: int
    allocated_depths: tuple[int, ...]
    cumulative_probs: tuple[tuple[float, ...], ...]
    selected_slots: tuple[tuple[int, int], ...]
    prefix_contiguous: bool


def schedule_mtp_varlen(
    confidences: Sequence[Sequence[float]], total_draft_budget: int, *, max_depth: int | None = None
) -> MtpScheduleResult:
    if total_draft_budget < 0:
        raise ValueError(f"total_draft_budget must be >= 0, got {total_draft_budget}")
    batch_size = len(confidences)
    cum_probs = compute_cumulative_probs(confidences, max_depth=max_depth)
    d = (max_depth if max_depth is not None else 0) if batch_size == 0 else len(cum_probs[0])
    if batch_size == 0 or d == 0:
        depths = [0] * batch_size
        verify_prefix_contiguity((), depths, batch_size, d, 0)
        return MtpScheduleResult(batch_size, d, total_draft_budget, 0, tuple(depths), tuple(tuple(r) for r in cum_probs), (), True)
    target = min(total_draft_budget, batch_size * d)
    cands = sorted(
        ((-cum_probs[r][j], r * d + j, r, j + 1) for r in range(batch_size) for j in range(d)),
        key=lambda item: (item[0], item[1]),
    )[:target]
    depths = [0] * batch_size
    slots: list[tuple[int, int]] = []
    for _, _, r, d1 in cands:
        depths[r] += 1
        slots.append((r, d1))
    verify_prefix_contiguity(slots, depths, batch_size, d, target)
    return MtpScheduleResult(batch_size, d, total_draft_budget, target, tuple(depths), tuple(tuple(r) for r in cum_probs), tuple(slots), True)


def equal_depth_allocation(batch_size: int, max_depth: int, total_draft_budget: int) -> list[int]:
    if batch_size < 0 or max_depth < 0 or total_draft_budget < 0:
        raise ValueError("batch_size, max_depth, and total_draft_budget must be >= 0")
    if batch_size == 0 or max_depth == 0:
        return [0] * batch_size
    base, rem = divmod(min(total_draft_budget, batch_size * max_depth), batch_size)
    return [base + (1 if i < rem else 0) for i in range(batch_size)]


@dataclass
class MtpRequestTrace:
    request_id: str
    ema_conf: list[float]
    obs_counts: list[int]
    total_steps: int = 0


class MtpBatchState:
    """Request-keyed EMA confidence tracker across remapped batch slots."""

    def __init__(
        self, max_depth: int, *, ema_alpha: float = 0.20,
        bootstrap_step0: float = 0.95, bootstrap_step1: float = 0.50, bootstrap_decay: float = 0.80,
    ) -> None:
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha}")
        step0, step1, decay = clamp_confidence(bootstrap_step0), clamp_confidence(bootstrap_step1), clamp_confidence(bootstrap_decay)
        if step0 == 0.0:
            raise ValueError("bootstrap_step0 must be > 0.0 to avoid fresh-request starvation")
        if step1 > step0:
            raise ValueError("bootstrap_step1 must be <= bootstrap_step0 for prefix monotonicity")
        self.max_depth = max_depth
        self.ema_alpha = float(ema_alpha)
        self.bootstrap_step0, self.bootstrap_step1, self.bootstrap_decay = step0, step1, decay
        self._requests: dict[str, MtpRequestTrace] = {}
        self._active_order: list[str] = []

    def _ensure_trace(self, request_id: str) -> MtpRequestTrace:
        if request_id not in self._requests:
            self._requests[request_id] = MtpRequestTrace(request_id, self.bootstrap_prior(), [0] * self.max_depth, 0)
        return self._requests[request_id]

    def bootstrap_prior(self) -> list[float]:
        prior = [self.bootstrap_step0]
        cur = self.bootstrap_step1
        for _ in range(1, self.max_depth):
            prior.append(clamp_confidence(cur))
            cur *= self.bootstrap_decay
        return prior

    def has_request(self, request_id: str) -> bool:
        return request_id in self._requests

    def tracked_request_ids(self) -> tuple[str, ...]:
        return tuple(self._requests.keys())

    def get_trace(self, request_id: str) -> MtpRequestTrace | None:
        tr = self._requests.get(request_id)
        return None if tr is None else MtpRequestTrace(tr.request_id, list(tr.ema_conf), list(tr.obs_counts), tr.total_steps)

    def evict(self, request_id: str) -> bool:
        existed = self._requests.pop(request_id, None) is not None
        if existed:
            self._active_order = [rid for rid in self._active_order if rid != request_id]
        return existed

    def sync_batch(self, active_request_ids: Sequence[str], *, evict_missing: bool = True) -> dict[str, int]:
        slot_map: dict[str, int] = {}
        for slot_idx, rid in enumerate(active_request_ids):
            if not rid:
                raise ValueError("request_id must be a non-empty string")
            if rid in slot_map:
                raise ValueError(f"Duplicate request_id in batch: {rid!r}")
            slot_map[rid] = slot_idx
        if evict_missing:
            for rid in [r for r in self._requests if r not in slot_map]:
                del self._requests[rid]
        for rid in active_request_ids:
            self._ensure_trace(rid)
        self._active_order = list(active_request_ids)
        return slot_map

    def get_confidences(self, active_request_ids: Sequence[str], *, evict_missing: bool = True) -> list[list[float]]:
        self.sync_batch(active_request_ids, evict_missing=evict_missing)
        return [list(self._requests[rid].ema_conf) for rid in active_request_ids]

    def schedule_batch(self, active_request_ids: Sequence[str], total_draft_budget: int, *, evict_missing: bool = True) -> MtpScheduleResult:
        return schedule_mtp_varlen(self.get_confidences(active_request_ids, evict_missing=evict_missing), total_draft_budget=total_draft_budget, max_depth=self.max_depth)

    def record_verification(self, request_id: str, allocated_depth: int, accepted_count: int) -> None:
        if not (0 <= allocated_depth <= self.max_depth):
            raise ValueError(f"allocated_depth {allocated_depth} out of [0, {self.max_depth}]")
        if not (0 <= accepted_count <= allocated_depth):
            raise ValueError(f"accepted_count {accepted_count} out of [0, {allocated_depth}]")
        tr = self._ensure_trace(request_id)
        for j in range(min(allocated_depth, accepted_count + 1)):
            obs = 1.0 if j < accepted_count else 0.0
            tr.ema_conf[j] = clamp_confidence((1.0 - self.ema_alpha) * tr.ema_conf[j] + self.ema_alpha * obs)
            tr.obs_counts[j] += 1
        tr.total_steps += 1

    def record_batch_verification(self, active_request_ids: Sequence[str], allocated_depths: Sequence[int], accepted_counts: Sequence[int]) -> None:
        if not (len(active_request_ids) == len(allocated_depths) == len(accepted_counts)):
            raise ValueError("Batch lengths must match across request_ids, depths, and accepted")
        for rid, depth, acc in zip(active_request_ids, allocated_depths, accepted_counts):
            self.record_verification(rid, depth, acc)

    def update_step_confidences(self, request_id: str, step_confidences: Sequence[float], verified_depth: int | None = None) -> None:
        if len(step_confidences) != self.max_depth:
            raise ValueError(f"Expected {self.max_depth} step confidences, got {len(step_confidences)}")
        limit = self.max_depth if verified_depth is None else verified_depth
        if not (0 <= limit <= self.max_depth):
            raise ValueError(f"verified_depth {limit} out of [0, {self.max_depth}]")
        tr = self._ensure_trace(request_id)
        for j in range(limit):
            tr.ema_conf[j] = clamp_confidence((1.0 - self.ema_alpha) * tr.ema_conf[j] + self.ema_alpha * clamp_confidence(step_confidences[j]))
            tr.obs_counts[j] += 1
        tr.total_steps += 1


WORKLOAD_TIERS: dict[str, tuple[float, float, float]] = {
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


def _sample_request(rng: random.Random, req_counter: int, tier: str, max_depth: int, min_life: int = 24, max_life: int = 44) -> _SimulatedRequest:
    lo, hi, decay = WORKLOAD_TIERS[tier]
    base_p = rng.uniform(lo, hi)
    return _SimulatedRequest(f"req-{req_counter:06d}-{tier}", tier, [clamp_confidence(base_p - j * decay) for j in range(max_depth)], rng.randint(min_life, max_life))


def _draw_realized_streak(rng: random.Random, step_probs: Sequence[float]) -> int:
    streak = 0
    for p in step_probs:
        if rng.random() < p:
            streak += 1
        else:
            break
    return streak


def _build_trace_steps(
    *, batch_size: int, max_depth: int, num_steps: int, regime: str, seed: int, churn_enabled: bool = True
) -> list[tuple[list[str], list[list[float]], list[int]]]:
    rng = random.Random(seed)
    req_counter = 0
    active: list[_SimulatedRequest] = []
    for slot_idx in range(batch_size):
        req_counter += 1
        tier = "tech_prose" if regime == "homogeneous" else TIER_CYCLE[slot_idx % len(TIER_CYCLE)]
        active.append(_sample_request(rng, req_counter, tier, max_depth))
    trace: list[tuple[list[str], list[list[float]], list[int]]] = []
    for step_idx in range(num_steps):
        if churn_enabled and step_idx > 0:
            surviving: list[_SimulatedRequest] = []
            for r in active:
                r.remaining_steps -= 1
                if r.remaining_steps > 0:
                    surviving.append(r)
            if step_idx % 7 == 0 and len(surviving) > 1:
                surviving = surviving[1:] + surviving[:1]
            while len(surviving) < batch_size:
                tier = "tech_prose" if regime == "homogeneous" else TIER_CYCLE[req_counter % len(TIER_CYCLE)]
                req_counter += 1
                surviving.append(_sample_request(rng, req_counter, tier, max_depth))
            active = surviving
        trace.append(([r.request_id for r in active], [list(r.step_probs) for r in active], [_draw_realized_streak(rng, r.step_probs) for r in active]))
    return trace


def _perturb_confidences(
    confs: Sequence[Sequence[float]], *, noise_sigma: float = 0.0, bias: float = 0.0, inversion_alpha: float = 0.0, rng: random.Random | None = None
) -> list[list[float]]:
    return [
        [clamp_confidence((1.0 - inversion_alpha) * c + inversion_alpha * (1.0 - c) + bias + (rng.gauss(0.0, noise_sigma) if (noise_sigma > 0.0 and rng is not None) else 0.0)) for c in row]
        for row in confs
    ]


def replay_trace_config(
    *, batch_size: int, max_depth: int, num_steps: int, regime: str, seed: int,
    noise_sigma: float = 0.0, bias: float = 0.0, inversion_alpha: float = 0.0, use_miscalibrated: bool = False,
) -> dict[str, object]:
    total_budget = batch_size * max(1, max_depth // 2)
    trace = _build_trace_steps(batch_size=batch_size, max_depth=max_depth, num_steps=num_steps, regime=regime, seed=seed, churn_enabled=(regime != "homogeneous_control"))
    state_cb = MtpBatchState(max_depth=max_depth, ema_alpha=0.20)
    state_mis = MtpBatchState(max_depth=max_depth, ema_alpha=0.20) if use_miscalibrated else None
    mis_rng = random.Random(seed + 10007)
    eq_depths = equal_depth_allocation(batch_size, max_depth, total_budget)
    eq_acc = cb_acc = oracle_acc = mis_acc = drafted_eq = drafted_cb = prefix_viols = tie_chk = tie_ok = 0

    for step_idx, (req_ids, _, streaks) in enumerate(trace):
        drafted_eq += sum(eq_depths)
        eq_acc += sum(min(eq_depths[i], streaks[i]) for i in range(batch_size))
        cb_confs = state_cb.get_confidences(req_ids)
        cb_res = schedule_mtp_varlen(cb_confs, total_budget, max_depth=max_depth)
        if not cb_res.prefix_contiguous or cb_res.total_allocated != min(total_budget, batch_size * max_depth):
            prefix_viols += 1
        if step_idx % 20 == 0:
            tie_chk += 1
            rep = schedule_mtp_varlen(cb_confs, total_budget, max_depth=max_depth)
            tie_ok += int(rep.allocated_depths == cb_res.allocated_depths and rep.selected_slots == cb_res.selected_slots)
        cb_step = [min(cb_res.allocated_depths[i], streaks[i]) for i in range(batch_size)]
        drafted_cb += sum(cb_res.allocated_depths)
        cb_acc += sum(cb_step)
        state_cb.record_batch_verification(req_ids, cb_res.allocated_depths, cb_step)

        oracle_res = schedule_mtp_varlen([[1.0 if j < streaks[i] else 0.0 for j in range(max_depth)] for i in range(batch_size)], total_budget, max_depth=max_depth)
        prefix_viols += int(not oracle_res.prefix_contiguous)
        oracle_acc += sum(min(oracle_res.allocated_depths[i], streaks[i]) for i in range(batch_size))

        if state_mis is not None:
            perturbed = _perturb_confidences(state_mis.get_confidences(req_ids), noise_sigma=noise_sigma, bias=bias, inversion_alpha=inversion_alpha, rng=mis_rng)
            mis_res = schedule_mtp_varlen(perturbed, total_budget, max_depth=max_depth)
            prefix_viols += int(not mis_res.prefix_contiguous)
            mis_step = [min(mis_res.allocated_depths[i], streaks[i]) for i in range(batch_size)]
            mis_acc += sum(mis_step)
            state_mis.record_batch_verification(req_ids, mis_res.allocated_depths, mis_step)

    pct = lambda n: round(((n - eq_acc) / eq_acc) * 100.0, 3) if eq_acc > 0 else 0.0  # noqa: E731
    res_d: dict[str, object] = {
        "batch_size": batch_size, "max_depth": max_depth, "steps": num_steps, "regime": regime,
        "total_draft_budget_per_step": total_budget, "total_drafted_equal": drafted_eq,
        "total_drafted_confidence_budgeted": drafted_cb, "equal_depth_accepted": eq_acc,
        "confidence_budgeted_accepted": cb_acc, "oracle_accepted": oracle_acc,
        "gain_vs_equal_pct": pct(cb_acc), "oracle_gain_vs_equal_pct": pct(oracle_acc),
        "prefix_violations": prefix_viols, "tie_determinism_checks": tie_chk, "tie_determinism_passes": tie_ok,
    }
    if use_miscalibrated:
        res_d["miscalibrated_accepted"] = mis_acc
        res_d["miscalibrated_gain_vs_equal_pct"] = pct(mis_acc)
    return res_d


def run_miscalibration_ablation(*, batch_size: int = 8, max_depth: int = 4, num_steps: int = DEFAULT_STEPS_PER_CONFIG, seed: int = 20261213) -> dict[str, object]:
    def _sweep(param: str, values: Sequence[float]) -> tuple[list[dict[str, object]], float | None]:
        rows: list[dict[str, object]] = []
        kill_at: float | None = None
        for val in values:
            kw: dict[str, Any] = {param: val}
            res = replay_trace_config(batch_size=batch_size, max_depth=max_depth, num_steps=num_steps, regime="heterogeneous", seed=seed, use_miscalibrated=True, **kw)
            gain = float(res["miscalibrated_gain_vs_equal_pct"])
            if kill_at is None and gain < 0.0:
                kill_at = val
            rows.append({param: val, "equal_depth_accepted": res["equal_depth_accepted"], "miscalibrated_accepted": res["miscalibrated_accepted"], "gain_vs_equal_pct": gain})
        return rows, kill_at

    noise_sweep, noise_kill = _sweep("noise_sigma", [round(i * 0.05, 2) for i in range(13)])
    alphas = [round(i * 0.10, 2) for i in range(5)] + [round(0.45 + i * 0.02, 2) for i in range(9)] + [round(0.70 + i * 0.10, 2) for i in range(4)]
    inv_sweep, inv_kill = _sweep("inversion_alpha", alphas)
    bias_sweep, bias_kill = _sweep("bias", [round(i * 0.10, 2) for i in range(9)])
    return {
        "config": {"batch_size": batch_size, "max_depth": max_depth, "steps": num_steps},
        "noise_kill_sigma": noise_kill, "inversion_kill_alpha": inv_kill, "bias_kill_threshold": bias_kill,
        "noise_sweep": noise_sweep, "inversion_sweep": inv_sweep, "bias_sweep": bias_sweep,
    }


def _run_uniform_exact_control(*, batch_sizes: Sequence[int], draft_depths: Sequence[int], num_steps: int, seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    prefix_violations = 0
    for bs in batch_sizes:
        for md in draft_depths:
            budget = bs * max(1, md // 2)
            eq_d = equal_depth_allocation(bs, md, budget)
            u_probs = [clamp_confidence(0.65 - 0.025 * j) for j in range(md)]
            res = schedule_mtp_varlen([list(u_probs) for _ in range(bs)], budget, max_depth=md)
            prefix_violations += int(not res.prefix_contiguous)
            eq_acc = cb_acc = 0
            for _ in range(num_steps):
                for i in range(bs):
                    st = _draw_realized_streak(rng, u_probs)
                    eq_acc += min(eq_d[i], st)
                    cb_acc += min(res.allocated_depths[i], st)
            gain = ((cb_acc - eq_acc) / eq_acc) * 100.0 if eq_acc > 0 else 0.0
            rows.append({"batch_size": bs, "max_depth": md, "equal_depth_accepted": eq_acc, "confidence_budgeted_accepted": cb_acc, "gain_vs_equal_pct": round(gain, 3)})
    return {"prefix_violations": prefix_violations, "max_abs_gain_pct": max(abs(float(r["gain_vs_equal_pct"])) for r in rows), "rows": rows}


def run_benchmark_suite(*, num_steps: int = DEFAULT_STEPS_PER_CONFIG, base_seed: int = 42077) -> dict[str, object]:
    if num_steps <= 200:
        raise ValueError(f"num_steps must be > 200 per spec, got {num_steps}")
    het_rows: list[dict[str, object]] = []
    hom_rows: list[dict[str, object]] = []
    prefix_viols = tie_chk = tie_ok = 0
    for bi, bs in enumerate(BATCH_SIZES):
        for di, md in enumerate(DRAFT_DEPTHS):
            cs = base_seed + bi * 100 + di * 10
            het = replay_trace_config(batch_size=bs, max_depth=md, num_steps=num_steps, regime="heterogeneous", seed=cs)
            hom = replay_trace_config(batch_size=bs, max_depth=md, num_steps=num_steps, regime="homogeneous", seed=cs + 5000)
            het_rows.append(het)
            hom_rows.append(hom)
            for row in (het, hom):
                prefix_viols += int(row["prefix_violations"])
                tie_chk += int(row["tie_determinism_checks"])
                tie_ok += int(row["tie_determinism_passes"])
    ctrl = _run_uniform_exact_control(batch_sizes=BATCH_SIZES, draft_depths=DRAFT_DEPTHS, num_steps=num_steps, seed=base_seed + 9999)
    prefix_viols += int(ctrl["prefix_violations"])
    mis = run_miscalibration_ablation(batch_size=8, max_depth=4, num_steps=num_steps, seed=base_seed + 3333)
    b_ge_4 = [float(r["gain_vs_equal_pct"]) for r in het_rows if int(r["batch_size"]) >= 4]
    b1_ok = all(float(r["gain_vs_equal_pct"]) == 0.0 for r in het_rows + hom_rows if int(r["batch_size"]) == 1)
    min_g, mean_g = min(b_ge_4), sum(b_ge_4) / len(b_ge_4)
    crit = {
        "heterogeneous_b_ge_4_min_gain_pct": round(min_g, 3),
        "heterogeneous_b_ge_4_mean_gain_pct": round(mean_g, 3),
        "heterogeneous_threshold_pct": HETEROGENEOUS_PASS_MIN_GAIN_PCT,
        "heterogeneous_pass": min_g >= HETEROGENEOUS_PASS_MIN_GAIN_PCT,
        "b1_neutral_baseline_pass": b1_ok,
        "prefix_violations": prefix_viols,
        "zero_prefix_violations_pass": prefix_viols == 0,
        "tie_determinism_pct": round((tie_ok / tie_chk) * 100.0 if tie_chk else 100.0, 3),
        "tie_determinism_pass": tie_ok == tie_chk,
        "miscalibration_noise_kill_sigma": mis["noise_kill_sigma"],
        "miscalibration_inversion_kill_alpha": mis["inversion_kill_alpha"],
        "miscalibration_bias_kill": mis["bias_kill_threshold"],
        "miscalibration_kill_mapped": mis["noise_kill_sigma"] is not None and mis["inversion_kill_alpha"] is not None,
    }
    ok = all(bool(crit[k]) for k in ("heterogeneous_pass", "b1_neutral_baseline_pass", "zero_prefix_violations_pass", "tie_determinism_pass", "miscalibration_kill_mapped"))
    return {
        "prototype": "prototype_7_deepinfer_mtp_varlen_scheduler", "reference": "deepseek-ai/DeepInfer@539348472569",
        "steps_per_config": num_steps, "batch_sizes": list(BATCH_SIZES), "draft_depths": list(DRAFT_DEPTHS),
        "verdict": "PASS" if ok else "KILL", "criteria": crit, "heterogeneous_matrix": het_rows,
        "homogeneous_ema_control": hom_rows, "homogeneous_uniform_exact_control": ctrl, "miscalibration_ablation": mis,
    }


def write_receipt_atomic(receipt: dict[str, object], output_path: Path) -> None:
    _lc.atomic_write_bytes(output_path, (json.dumps(receipt, indent=2, sort_keys=False) + "\n").encode("utf-8"), mode=0o644)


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
            f" {r['batch_size']:2d}  {r['max_depth']:2d}  {r['equal_depth_accepted']:6d}  {r['confidence_budgeted_accepted']:8d}  "
            f"{r['oracle_accepted']:7d}  {r['gain_vs_equal_pct']:+6.2f}%  {r['oracle_gain_vs_equal_pct']:+7.2f}%  {r['prefix_violations']:10d}"
        )
    c = receipt["criteria"]  # type: ignore[index]
    lines.extend([
        "",
        f"B>=4 min gain: {c['heterogeneous_b_ge_4_min_gain_pct']:+.2f}% (mean {c['heterogeneous_b_ge_4_mean_gain_pct']:+.2f}%, threshold >= +{c['heterogeneous_threshold_pct']:.1f}%)",
        f"B=1 neutral pass: {c['b1_neutral_baseline_pass']} | Prefix violations: {c['prefix_violations']} | Tie determinism: {c['tie_determinism_pct']:.1f}%",
        f"Miscalibration KILL boundary (B=8, D=4): noise_sigma >= {c['miscalibration_noise_kill_sigma']} | inversion_alpha >= {c['miscalibration_inversion_kill_alpha']}",
    ])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    default_out = Path(__file__).resolve().parents[3] / DEFAULT_RECEIPT_REL
    ap = argparse.ArgumentParser(description="Run DeepInfer MTP variable-length scheduler benchmark.")
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS_PER_CONFIG)
    args = ap.parse_args(argv)
    receipt = run_benchmark_suite(num_steps=args.steps)
    write_receipt_atomic(receipt, args.out)
    print(_format_summary(receipt))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
