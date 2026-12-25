#!/usr/bin/env python3
"""
Sandrune Prototype #8: Gemma4 TVD Distillation & QWEN4_MTP_VOCAB_LIMIT Tail Audit.

Audits two linked questions for Multi-Token Prediction (MTP) speculative drafters:
  Part A (Vocabulary Tail Ceiling):
    Compares Sandrune's exact QWEN4_MTP_VOCAB_LIMIT raw ID prefix slice S_prefix=[0..M-1]
    (src/models/qwen4exp.cpp: +1000.0f bias on 0..M-1, zero-pad M..V-1) against an
    equal-cardinality corpus-frequency-sorted top-M subset S_freq across held-out
    English (wikitext-2-raw-v1) and Code (LongBench-v2) teacher distributions.
  Part B (Equal-Budget MTP Head Distillation):
    Trains lightweight low-rank MTP drafter adapters (h_t -> delta_h -> frozen lm_head)
    on lookahead t+2 targets under CE_only, KL_only, and Gemma4_TVD (0.1*L_CE + 0.9*D_TV)
    at full and restricted vocab limits, then evaluates exact D_TV(p, q), exact
    rejection-sampling acceptance 1 - D_TV(p, q), expected accepted draft tokens, and
    greedy top-1 agreement on disjoint held-out splits.

Usage:
  Pure-Python self-check (no PyTorch required):
    python3 tools/sandrune/mtp_tvd_audit.py --offline-mock

  Full CPU model audit:
    python3 tools/sandrune/mtp_tvd_audit.py --run-audit \\
      --model-path /path/to/lfm3-1.7b-base \\
      --output tools/sandrune/receipts/mtp_tvd_receipt.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

DEFAULT_VOCAB_LIMITS = (4096, 8192, 16384, 32768, 49152)
DEFAULT_TEMPERATURES = (1.0, 0.7)
QWEN4_LOGIT_BIAS = 1000.0
ASTRA_TOKENS_REL_BAR = 0.10  # +10.0% relative expected accepted draft tokens


# =============================================================================
# 1. Pure-Python Probability, TVD & Speculative Sampling Math
# =============================================================================


def serialize_json_strict(payload: Any) -> str:
    """Serialize payload as strict RFC 8259 JSON, rejecting NaN and Inf."""
    return json.dumps(payload, indent=2, allow_nan=False)


def _validate_prob_pair(
    p: Sequence[float],
    q: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Validate paired discrete distributions: non-empty, equal-length, finite, non-negative."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    if len(p) == 0:
        raise ValueError("distributions must be non-empty")
    p_out: list[float] = []
    q_out: list[float] = []
    for idx, (pi, qi) in enumerate(zip(p, q)):
        pf = float(pi)
        qf = float(qi)
        if not math.isfinite(pf) or pf < 0.0:
            raise ValueError(f"p[{idx}] must be finite and >= 0, got {pi}")
        if not math.isfinite(qf) or qf < 0.0:
            raise ValueError(f"q[{idx}] must be finite and >= 0, got {qi}")
        p_out.append(pf)
        q_out.append(qf)
    return p_out, q_out


def _clamp_unit_metric(value: float, label: str, tol: float = 1e-9) -> float:
    """Reject non-finite or out-of-range values before clamping <= tol boundary noise into [0, 1]."""
    vf = float(value)
    if not math.isfinite(vf):
        raise ValueError(f"{label}: non-finite metric {value}")
    if vf < -tol or vf > 1.0 + tol:
        raise ValueError(f"{label}: metric out of [0, 1]: {vf}")
    if vf < 0.0:
        return 0.0
    if vf > 1.0:
        return 1.0
    return vf


def validate_tvd_accept_identity(
    tvd: float,
    accept_prob: float,
    tol: float = 1e-9,
    label: str = "",
) -> None:
    """Fail closed (ValueError) if D_TV(p, q) + accept(p, q) != 1.0 or out of [0, 1]."""
    prefix = f"{label}: " if label else ""
    tvd_f = float(tvd)
    acc_f = float(accept_prob)
    if not (math.isfinite(tvd_f) and math.isfinite(acc_f)):
        raise ValueError(f"{prefix}non-finite metrics tvd={tvd}, accept_prob={accept_prob}")
    if tvd_f < -tol or tvd_f > 1.0 + tol:
        raise ValueError(f"{prefix}tvd out of [0, 1]: {tvd_f}")
    if acc_f < -tol or acc_f > 1.0 + tol:
        raise ValueError(f"{prefix}accept_prob out of [0, 1]: {acc_f}")
    residual = abs((tvd_f + acc_f) - 1.0)
    if residual > tol:
        raise ValueError(
            f"{prefix}identity violation tvd + accept_prob = {tvd_f + acc_f:.12f} "
            f"(residual={residual:.3e} > tol={tol:.3e})"
        )


def softmax_1d(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable 1D softmax with positive temperature."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 and finite, got {temperature}")
    if not logits:
        raise ValueError("logits must be non-empty")
    inv_t = 1.0 / temperature
    scaled: list[float] = []
    for idx, z in enumerate(logits):
        zf = float(z)
        if not math.isfinite(zf):
            raise ValueError(f"logits[{idx}] must be finite, got {z}")
        scaled.append(zf * inv_t)
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        raise ValueError("softmax denominator non-finite or non-positive")
    return [e / denom for e in exps]


def apply_qwen4_vocab_limit_logits(
    logits: Sequence[float],
    vocab_limit: int,
    bias: float = QWEN4_LOGIT_BIAS,
) -> list[float]:
    """
    Replicate src/models/qwen4exp.cpp lines 687-697:
      if (0 < M < V): slice [0..M-1], add +1000.0f bias, zero-pad [M..V-1].
    """
    if not logits:
        raise ValueError("logits must be non-empty")
    vocab_size = len(logits)
    if vocab_limit <= 0 or vocab_limit >= vocab_size:
        return [float(x) for x in logits]
    active = [float(logits[i]) + bias for i in range(vocab_limit)]
    tail = [0.0] * (vocab_size - vocab_limit)
    return active + tail


def apply_qwen4_vocab_limit_logits_torch(
    logits_act: Any,
    vocab_size: int,
    bias: float = QWEN4_LOGIT_BIAS,
) -> Any:
    """
    Replicate src/models/qwen4exp.cpp lines 687-697 in PyTorch float64:
      if (0 < M < V): add +bias on [0..M-1], zero-pad [M..V-1].
    """
    import torch

    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    logits_f64 = logits_act.detach().to(torch.float64)
    active_v = int(logits_f64.shape[-1])
    if active_v <= 0:
        raise ValueError(f"active vocab width must be > 0, got {active_v}")
    if active_v >= vocab_size:
        return logits_f64
    full = torch.zeros((*logits_f64.shape[:-1], vocab_size), dtype=torch.float64, device=logits_f64.device)
    full[..., :active_v] = logits_f64 + float(bias)
    return full


def exact_tvd(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact Total Variation Distance D_TV(p, q) = 0.5 * sum_i |p_i - q_i|."""
    p_vals, q_vals = _validate_prob_pair(p, q)
    return 0.5 * sum(abs(pi - qi) for pi, qi in zip(p_vals, q_vals))


def speculative_accept_prob(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact speculative rejection-sampling acceptance sum_i min(p_i, q_i) == 1 - D_TV(p, q)."""
    p_vals, q_vals = _validate_prob_pair(p, q)
    return sum(min(pi, qi) for pi, qi in zip(p_vals, q_vals))


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Forward KL divergence KL(p || q) = sum_i p_i * log(p_i / max(q_i, eps))."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    p_vals, q_vals = _validate_prob_pair(p, q)
    total = 0.0
    for pf, qi in zip(p_vals, q_vals):
        if pf > 0.0:
            qf = max(qi, eps)
            total += pf * math.log(pf / qf)
    return total


def cross_entropy_target(q: Sequence[float], target_id: int, eps: float = 1e-12) -> float:
    """Hard-label negative log-likelihood -log(max(q[target_id], eps))."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if not q:
        raise ValueError("q must be non-empty")
    for idx, val in enumerate(q):
        qf = float(val)
        if not math.isfinite(qf) or qf < 0.0:
            raise ValueError(f"q[{idx}] must be finite and >= 0, got {val}")
    if target_id < 0 or target_id >= len(q):
        raise IndexError(f"target_id {target_id} out of range [0, {len(q)})")
    return -math.log(max(float(q[target_id]), eps))


def gemma4_tvd_loss(
    p: Sequence[float],
    q: Sequence[float],
    target_id: int,
    ce_weight: float = 0.1,
    tvd_weight: float = 0.9,
    eps: float = 1e-12,
) -> float:
    """Gemma4 MTP drafter distillation objective: 0.1 * L_CE + 0.9 * D_TV(p, q)."""
    return ce_weight * cross_entropy_target(q, target_id, eps=eps) + tvd_weight * exact_tvd(p, q)


def vocab_subset_metrics(p: Sequence[float], subset_ids: set[int] | Sequence[int]) -> dict[str, float]:
    """
    Compute exact teacher vocabulary-tail ceiling metrics for a subset S:
      - subset_mass p(S) = max achievable rejection-sampling acceptance
      - excluded_tail_mass 1 - p(S) = lower bound on D_TV(p, q) for any q supported on S
      - greedy_top1_in_subset = 1.0 if argmax(p) in S else 0.0
    """
    if not p:
        raise ValueError("p must be non-empty")
    p_vals: list[float] = []
    for idx, val in enumerate(p):
        vf = float(val)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"p[{idx}] must be finite and >= 0, got {val}")
        p_vals.append(vf)
    allowed = subset_ids if isinstance(subset_ids, set) else set(subset_ids)
    mass = sum(p_vals[i] for i in allowed if 0 <= i < len(p_vals))
    mass = _clamp_unit_metric(mass, "vocab_subset_metrics.mass")
    argmax_id = max(range(len(p_vals)), key=lambda i: p_vals[i])
    return {
        "subset_mass": mass,
        "excluded_tail_mass": 1.0 - mass,
        "max_accept_prob": mass,
        "greedy_top1_in_subset": 1.0 if argmax_id in allowed else 0.0,
    }


def build_freq_subset(
    token_counts: Counter[int] | dict[int, int],
    limit: int,
    vocab_size: int,
) -> list[int]:
    """
    Build deterministic top-M token IDs sorted by descending corpus count
    (tie-broken by ascending token ID, then padded with remaining low IDs if sparse).
    """
    if limit <= 0 or limit >= vocab_size:
        return list(range(vocab_size))
    ranked = sorted(
        (tok for tok, cnt in token_counts.items() if 0 <= tok < vocab_size and cnt > 0),
        key=lambda tok: (-int(token_counts[tok]), tok),
    )
    selected = ranked[:limit]
    if len(selected) < limit:
        seen = set(selected)
        for tok in range(vocab_size):
            if tok not in seen:
                selected.append(tok)
                if len(selected) == limit:
                    break
    return selected


def build_prefix_subset(limit: int, vocab_size: int) -> list[int]:
    """Exact QWEN4_MTP_VOCAB_LIMIT raw contiguous prefix slice [0 .. M-1]."""
    m = vocab_size if (limit <= 0 or limit >= vocab_size) else limit
    return list(range(m))


def decide_astra_verdict(
    part_b_runs: dict[str, Any],
    part_a_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate Astra's PASS/KILL bar on held-out MTP distillation:
      PASS iff ALL evaluated arms in part_b_runs improve Gemma4_TVD over CE_only by
      >= +10.0% relative expected accepted draft tokens (no full-vocab override, no
      acceptance-pp bypass below +10% relative gain).
      Also classifies whether raw ID prefix QWEN4_MTP_VOCAB_LIMIT is tail-limited vs S_freq.
    """
    arm_verdicts: dict[str, Any] = {}
    all_pass = True

    for vocab_key, arm in sorted(part_b_runs.items()):
        ce = arm["CE_only"]["combined"]
        tvd = arm["Gemma4_TVD"]["combined"]
        ce_acc = float(ce["accept_prob"])
        tvd_acc = float(tvd["accept_prob"])
        ce_toks = float(ce["expected_accepted_tokens"])
        tvd_toks = float(tvd["expected_accepted_tokens"])
        for label, val in (
            ("ce_accept_prob", ce_acc),
            ("tvd_accept_prob", tvd_acc),
            ("ce_expected_accepted_tokens", ce_toks),
            ("tvd_expected_accepted_tokens", tvd_toks),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{vocab_key}: non-finite {label}={val}")

        accept_diff = tvd_acc - ce_acc
        if ce_toks <= 0.0:
            toks_rel_gain = 0.0
            passed = False
        else:
            toks_rel_gain = (tvd_toks - ce_toks) / ce_toks
            passed = (toks_rel_gain >= ASTRA_TOKENS_REL_BAR) or math.isclose(
                toks_rel_gain, ASTRA_TOKENS_REL_BAR, rel_tol=1e-12, abs_tol=1e-12
            )
        all_pass = all_pass and passed
        arm_verdicts[vocab_key] = {
            "verdict": "PASS" if passed else "KILL",
            "accept_diff_pp": round(accept_diff * 100.0, 3),
            "expected_tokens_rel_gain_pct": round(toks_rel_gain * 100.0, 3),
            "ce_accept_prob": round(ce_acc, 6),
            "tvd_accept_prob": round(tvd_acc, 6),
        }

    tail_limited_info: dict[str, Any] = {}
    if part_a_summary:
        # Validate every Part A tail entry and check prefix vs freq gaps at practical limits (16384, 32768)
        for temp_key, temp_block in part_a_summary.items():
            if not isinstance(temp_block, dict):
                raise ValueError(f"part_a_summary.{temp_key} must be a dict")
            t_gaps: dict[str, Any] = {}
            for dom, dom_rows in temp_block.items():
                if not isinstance(dom_rows, dict):
                    raise ValueError(f"part_a_summary.{temp_key}.{dom} must be a dict")
                for lim_key, row in dom_rows.items():
                    pref_tail = float(row["prefix"]["excluded_tail_mass"])
                    freq_tail = float(row["freq"]["excluded_tail_mass"])
                    for strat_name, tval in (("prefix", pref_tail), ("freq", freq_tail)):
                        if not math.isfinite(tval) or tval < 0.0 or tval > 1.0:
                            raise ValueError(
                                f"part_a_summary.{temp_key}.{dom}.{lim_key}.{strat_name}: "
                                f"invalid excluded_tail_mass={tval}"
                            )
                    if dom in ("english", "code") and lim_key in ("16384", "32768"):
                        t_gaps[f"{dom}_M{lim_key}"] = {
                            "prefix_tail_mass": round(pref_tail, 6),
                            "freq_tail_mass": round(freq_tail, 6),
                            "prefix_extra_tail_pp": round((pref_tail - freq_tail) * 100.0, 3),
                            "prefix_tail_limited": pref_tail > 0.05 and (pref_tail - freq_tail) > 0.01,
                        }
            tail_limited_info[temp_key] = t_gaps

    overall_verdict = "PASS" if (all_pass and len(arm_verdicts) > 0) else "KILL"
    return {
        "overall_verdict": overall_verdict,
        "all_arms_pass": all_pass and len(arm_verdicts) > 0,
        "criteria": {
            "expected_tokens_rel_pct_bar": ASTRA_TOKENS_REL_BAR * 100.0,
            "all_arms_must_pass": True,
        },
        "arm_verdicts": arm_verdicts,
        "qwen4_prefix_tail_analysis": tail_limited_info,
    }


def validate_receipt_consistency(
    receipt: dict[str, Any],
    rounded_tol: float = 1.01e-6,
) -> None:
    """
    Independently verify structural, identity, aggregation, and verdict invariants
    on a serialized sandrune.mtp_tvd_audit.v1 receipt (works identically under -O).
    """
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a dict")

    part_a = receipt.get("part_a_vocab_tail_ceiling")
    if not isinstance(part_a, dict) or not part_a:
        raise ValueError("part_a_vocab_tail_ceiling must be a non-empty dict")

    for temp_key, temp_block in part_a.items():
        if not isinstance(temp_block, dict):
            raise ValueError(f"Part A {temp_key}: block must be a dict")
        for dom in ("english", "code", "combined"):
            if dom not in temp_block or not isinstance(temp_block[dom], dict):
                raise ValueError(f"Part A {temp_key}: missing domain {dom}")
        eng_block = temp_block["english"]
        code_block = temp_block["code"]
        comb_block = temp_block["combined"]
        if set(eng_block.keys()) != set(code_block.keys()) or set(eng_block.keys()) != set(comb_block.keys()):
            raise ValueError(f"Part A {temp_key}: domain limit keys mismatch")
        for lkey in eng_block:
            for dom in ("english", "code", "combined"):
                lrow = temp_block[dom][lkey]
                for strat in ("prefix", "freq"):
                    if strat not in lrow:
                        raise ValueError(f"Part A {temp_key}.{dom}.{lkey}: missing {strat}")
                    row = lrow[strat]
                    npos = row.get("n_positions")
                    if not isinstance(npos, int) or npos <= 0:
                        raise ValueError(f"Part A {temp_key}.{dom}.{lkey}.{strat}: bad n_positions={npos}")
                    for field in ("max_accept_prob", "excluded_tail_mass", "greedy_top1_in_subset"):
                        val = float(row[field])
                        if not math.isfinite(val) or val < 0.0 or val > 1.0:
                            raise ValueError(
                                f"Part A {temp_key}.{dom}.{lkey}.{strat}.{field} out of [0,1]: {val}"
                            )
                    validate_tvd_accept_identity(
                        float(row["excluded_tail_mass"]),
                        float(row["max_accept_prob"]),
                        tol=rounded_tol,
                        label=f"Part A {temp_key}.{dom}.{lkey}.{strat}",
                    )
            for strat in ("prefix", "freq"):
                e_row = eng_block[lkey][strat]
                c_row = code_block[lkey][strat]
                m_row = comb_block[lkey][strat]
                n_e = int(e_row["n_positions"])
                n_c = int(c_row["n_positions"])
                n_m = int(m_row["n_positions"])
                if n_m != n_e + n_c:
                    raise ValueError(
                        f"Part A {temp_key}.combined.{lkey}.{strat}: n_positions {n_m} != {n_e}+{n_c}"
                    )
                for field in ("max_accept_prob", "excluded_tail_mass", "greedy_top1_in_subset"):
                    weighted = (float(e_row[field]) * n_e + float(c_row[field]) * n_c) / float(n_m)
                    if abs(weighted - float(m_row[field])) > 2e-6:
                        raise ValueError(
                            f"Part A {temp_key}.combined.{lkey}.{strat}.{field}: "
                            f"aggregation mismatch {m_row[field]} vs {weighted:.6f}"
                        )

    part_b = receipt.get("part_b_mtp_distillation")
    if not isinstance(part_b, dict) or not part_b:
        raise ValueError("part_b_mtp_distillation must be a non-empty dict")

    for vkey, arm in part_b.items():
        if not isinstance(arm, dict) or not arm:
            raise ValueError(f"Part B {vkey}: arm must be a non-empty dict")
        for obj, metrics in arm.items():
            for dom in ("english", "code", "combined"):
                if dom not in metrics:
                    raise ValueError(f"Part B {vkey}.{obj}: missing domain {dom}")
                row = metrics[dom]
                npos = row.get("n_positions")
                if not isinstance(npos, int) or npos <= 0:
                    raise ValueError(f"Part B {vkey}.{obj}.{dom}: bad n_positions={npos}")
                tvd_val = float(row["tvd"])
                acc_val = float(row["accept_prob"])
                toks_val = float(row["expected_accepted_tokens"])
                top1_val = float(row["greedy_top1_agreement"])
                ce_val = float(row["eval_ce_nats"])
                for fname, val in (
                    ("tvd", tvd_val),
                    ("accept_prob", acc_val),
                    ("expected_accepted_tokens", toks_val),
                    ("greedy_top1_agreement", top1_val),
                    ("eval_ce_nats", ce_val),
                ):
                    if not math.isfinite(val):
                        raise ValueError(f"Part B {vkey}.{obj}.{dom}.{fname}: non-finite {val}")
                if top1_val < 0.0 or top1_val > 1.0:
                    raise ValueError(f"Part B {vkey}.{obj}.{dom}.greedy_top1_agreement out of [0,1]: {top1_val}")
                if abs(toks_val - acc_val) > 1e-12:
                    raise ValueError(
                        f"Part B {vkey}.{obj}.{dom}: expected_accepted_tokens {toks_val} != accept_prob {acc_val}"
                    )
                validate_tvd_accept_identity(
                    tvd_val,
                    acc_val,
                    tol=rounded_tol,
                    label=f"Part B {vkey}.{obj}.{dom}",
                )

            e_row = metrics["english"]
            c_row = metrics["code"]
            m_row = metrics["combined"]
            n_e = int(e_row["n_positions"])
            n_c = int(c_row["n_positions"])
            n_m = int(m_row["n_positions"])
            if n_m != n_e + n_c:
                raise ValueError(f"Part B {vkey}.{obj}.combined: n_positions {n_m} != {n_e}+{n_c}")
            for field, tol in (
                ("tvd", 2e-6),
                ("accept_prob", 2e-6),
                ("greedy_top1_agreement", 2e-6),
                ("eval_ce_nats", 2e-4),
            ):
                weighted = (float(e_row[field]) * n_e + float(c_row[field]) * n_c) / float(n_m)
                if abs(weighted - float(m_row[field])) > tol:
                    raise ValueError(
                        f"Part B {vkey}.{obj}.combined.{field}: aggregation mismatch {m_row[field]} vs {weighted}"
                    )

    expected_verdict = decide_astra_verdict(part_b, part_a)
    if receipt.get("verdict") != expected_verdict:
        raise ValueError("receipt verdict does not match decide_astra_verdict(part_b, part_a)")


# =============================================================================
# 2. Pure-Python Synthetic Self-Check / Offline Mock (--offline-mock)
# =============================================================================


def _make_synthetic_dataset(
    n_samples: int,
    dim: int,
    vocab_size: int,
    seed: int,
    teacher_seed: int = 777,
) -> tuple[list[list[float]], list[list[float]], list[int], list[str]]:
    """
    Generate a deterministic synthetic lookahead dataset with two domains ('english', 'code')
    sharing a fixed teacher projection (teacher_seed) so train/eval splits are aligned.
    """
    teacher_rng = random.Random(teacher_seed)
    w_true = [[teacher_rng.gauss(0.0, 1.4) for _ in range(dim)] for _ in range(vocab_size)]
    rng = random.Random(seed)
    hs: list[list[float]] = []
    probs: list[list[float]] = []
    targets: list[int] = []
    domains: list[str] = []

    for idx in range(n_samples):
        dom = "english" if (idx % 2 == 0) else "code"
        h = [rng.gauss(0.0, 0.8) for _ in range(dim)]
        # Domain-specific latent bias pushing code tokens into upper IDs
        if dom == "code":
            h[0] += 1.6
            h[1] -= 1.1
        else:
            h[0] -= 1.4
            h[1] += 1.3

        logits = [0.0] * vocab_size
        for v in range(vocab_size):
            dot = sum(w_true[v][d] * h[d] for d in range(dim))
            if dom == "code" and v >= vocab_size // 2:
                dot += 2.2
            elif dom == "english" and v < vocab_size // 2:
                dot += 2.0
            logits[v] = dot
        p = softmax_1d(logits, temperature=1.0)
        # Sample target y from p
        u = rng.random()
        cdf = 0.0
        y = vocab_size - 1
        for v, pv in enumerate(p):
            cdf += pv
            if u <= cdf:
                y = v
                break
        hs.append(h)
        probs.append(p)
        targets.append(y)
        domains.append(dom)
    return hs, probs, targets, domains


def train_linear_drafter_pure_python(
    train_h: list[list[float]],
    train_p: list[list[float]],
    train_y: list[int],
    eval_h: list[list[float]],
    eval_p: list[list[float]],
    eval_y: list[int],
    eval_domains: list[str],
    objective: str,
    vocab_limit: int,
    steps: int = 80,
    lr: float = 0.08,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Pure-Python softmax linear drafter trainer (Adam) for --offline-mock & unit tests.
    Verifies objective convergence without PyTorch.
    """
    rng = random.Random(seed)
    dim = len(train_h[0])
    vocab_size = len(train_p[0])
    active_v = vocab_size if (vocab_limit <= 0 or vocab_limit >= vocab_size) else vocab_limit
    w = [[0.0 for _ in range(dim)] for _ in range(active_v)]
    b = [0.0 for _ in range(active_v)]
    mw = [[0.0 for _ in range(dim)] for _ in range(active_v)]
    vw = [[0.0 for _ in range(dim)] for _ in range(active_v)]
    mb = [0.0 for _ in range(active_v)]
    vb = [0.0 for _ in range(active_v)]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_tr = len(train_h)
    bs = min(batch_size, n_tr)

    for step in range(1, steps + 1):
        grad_w = [[0.0 for _ in range(dim)] for _ in range(active_v)]
        grad_b = [0.0 for _ in range(active_v)]
        for _ in range(bs):
            idx = rng.randrange(n_tr)
            h = train_h[idx]
            p = train_p[idx]
            y = train_y[idx]

            logits = [sum(w[v][d] * h[d] for d in range(dim)) + b[v] for v in range(active_v)]
            q_act = softmax_1d(logits, temperature=1.0)

            grad_z = [0.0] * active_v
            if objective == "CE_only":
                if y < active_v:
                    for v in range(active_v):
                        grad_z[v] = q_act[v] - (1.0 if v == y else 0.0)
            elif objective == "KL_only":
                p_mass = sum(p[:active_v])
                if p_mass > 1e-12:
                    for v in range(active_v):
                        grad_z[v] = q_act[v] - (p[v] / p_mass)
            elif objective == "Gemma4_TVD":
                signs = [1.0 if q_act[v] > p[v] else (-1.0 if q_act[v] < p[v] else 0.0) for v in range(active_v)]
                q_dot_s = sum(q_act[v] * signs[v] for v in range(active_v))
                for v in range(active_v):
                    g_tvd = 0.5 * q_act[v] * (signs[v] - q_dot_s)
                    g_ce = (q_act[v] - (1.0 if v == y else 0.0)) if y < active_v else 0.0
                    grad_z[v] = 0.1 * g_ce + 0.9 * g_tvd
            else:
                raise ValueError(f"Unknown objective: {objective}")

            for v in range(active_v):
                gv = grad_z[v]
                if gv == 0.0:
                    continue
                grad_b[v] += gv
                gw_v = grad_w[v]
                for d in range(dim):
                    gw_v[d] += gv * h[d]

        inv_bs = 1.0 / float(bs)
        bc1 = 1.0 - (beta1 ** step)
        bc2 = 1.0 - (beta2 ** step)
        step_lr = lr * math.sqrt(bc2) / bc1
        for v in range(active_v):
            gb = grad_b[v] * inv_bs
            mb[v] = beta1 * mb[v] + (1.0 - beta1) * gb
            vb[v] = beta2 * vb[v] + (1.0 - beta2) * (gb * gb)
            b[v] -= step_lr * mb[v] / (math.sqrt(vb[v]) + eps)

            wv = w[v]
            mw_v = mw[v]
            vw_v = vw[v]
            gw_v = grad_w[v]
            for d in range(dim):
                gd = gw_v[d] * inv_bs
                mw_v[d] = beta1 * mw_v[d] + (1.0 - beta1) * gd
                vw_v[d] = beta2 * vw_v[d] + (1.0 - beta2) * (gd * gd)
                wv[d] -= step_lr * mw_v[d] / (math.sqrt(vw_v[d]) + eps)

    # Evaluate on held-out split
    by_dom: dict[str, dict[str, float]] = {
        "english": {"tvd": 0.0, "accept": 0.0, "top1": 0.0, "n": 0.0},
        "code": {"tvd": 0.0, "accept": 0.0, "top1": 0.0, "n": 0.0},
        "combined": {"tvd": 0.0, "accept": 0.0, "top1": 0.0, "n": 0.0},
    }
    for h, p, dom in zip(eval_h, eval_p, eval_domains):
        logits_act = [sum(w[v][d] * h[d] for d in range(dim)) + b[v] for v in range(active_v)]
        if active_v < vocab_size:
            shifted = apply_qwen4_vocab_limit_logits(logits_act + [0.0] * (vocab_size - active_v), active_v)
            q = softmax_1d(shifted, temperature=1.0)
        else:
            q = softmax_1d(logits_act, temperature=1.0)
        tvd = exact_tvd(p, q)
        acc = speculative_accept_prob(p, q)
        validate_tvd_accept_identity(tvd, acc, tol=1e-9, label="pure_python_eval")
        p_top = max(range(vocab_size), key=lambda i: p[i])
        q_top = max(range(vocab_size), key=lambda i: q[i])
        top1 = 1.0 if p_top == q_top else 0.0
        for bucket in (dom, "combined"):
            by_dom[bucket]["tvd"] += tvd
            by_dom[bucket]["accept"] += acc
            by_dom[bucket]["top1"] += top1
            by_dom[bucket]["n"] += 1.0

    out: dict[str, Any] = {}
    for bucket, sums in by_dom.items():
        n = max(sums["n"], 1.0)
        mean_tvd = sums["tvd"] / n
        mean_acc = sums["accept"] / n
        validate_tvd_accept_identity(mean_tvd, mean_acc, tol=1e-9, label=f"pure_python_{bucket}")
        out[bucket] = {
            "n": int(sums["n"]),
            "tvd": mean_tvd,
            "accept_prob": mean_acc,
            "expected_accepted_tokens": mean_acc,
            "greedy_top1_agreement": sums["top1"] / n,
        }
    return out


def run_offline_mock() -> dict[str, Any]:
    """Run deterministic pure-Python offline math + synthetic convergence verification."""
    hs_tr, ps_tr, ys_tr, _ = _make_synthetic_dataset(n_samples=160, dim=8, vocab_size=32, seed=101)
    hs_ev, ps_ev, ys_ev, doms_ev = _make_synthetic_dataset(n_samples=120, dim=8, vocab_size=32, seed=202)

    # Part A mock check
    counts: Counter[int] = Counter(ys_tr)
    pref_ids = set(build_prefix_subset(16, 32))
    freq_ids = set(build_freq_subset(counts, 16, 32))
    eng_pref = [vocab_subset_metrics(p, pref_ids) for p, d in zip(ps_ev, doms_ev) if d == "english"]
    eng_freq = [vocab_subset_metrics(p, freq_ids) for p, d in zip(ps_ev, doms_ev) if d == "english"]
    code_pref = [vocab_subset_metrics(p, pref_ids) for p, d in zip(ps_ev, doms_ev) if d == "code"]
    code_freq = [vocab_subset_metrics(p, freq_ids) for p, d in zip(ps_ev, doms_ev) if d == "code"]

    def _avg_sub(rows: list[dict[str, float]]) -> dict[str, float]:
        n = float(len(rows))
        return {k: sum(r[k] for r in rows) / n for k in rows[0]}

    part_a_mock = {
        "T=1.0": {
            "english": {"16384": {"prefix": _avg_sub(eng_pref), "freq": _avg_sub(eng_freq)}},
            "code": {"16384": {"prefix": _avg_sub(code_pref), "freq": _avg_sub(code_freq)}},
        }
    }

    part_b_mock: dict[str, Any] = {}
    for vkey, vlim in (("full_32", 0), ("limit_16", 16)):
        part_b_mock[vkey] = {}
        for obj in ("CE_only", "KL_only", "Gemma4_TVD"):
            part_b_mock[vkey][obj] = train_linear_drafter_pure_python(
                hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev,
                objective=obj, vocab_limit=vlim, steps=80, lr=0.08, batch_size=32, seed=7,
            )

    verdict = decide_astra_verdict(part_b_mock, part_a_mock)
    return {
        "mode": "offline_mock",
        "part_a": part_a_mock,
        "part_b": part_b_mock,
        "verdict": verdict,
    }


# =============================================================================
# 3. Real Model Audit Runner (PyTorch CPU on Local Cached Assets)
# =============================================================================


def _sha256_is_odd(text: str) -> bool:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    return (digest[0] & 1) == 1


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_windows_sha256(windows_by_domain: dict[str, list[list[int]]]) -> str:
    """Compute a deterministic SHA-256 fingerprint of packed token windows per domain."""
    normalized = {
        dom: [[int(tok) for tok in win] for win in windows_by_domain[dom]]
        for dom in sorted(windows_by_domain.keys())
    }
    return _canonical_json_sha256(normalized)


def partition_code_contexts_disjoint(
    code_rows: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, int]]:
    """
    Deduplicate code contexts by SHA-256 of whitespace-stripped text and partition
    unique contexts into train (even hash parity) vs eval (odd hash parity).
    """
    seen_hashes: set[str] = set()
    train_hashes: set[str] = set()
    eval_hashes: set[str] = set()
    code_train_texts: list[str] = []
    code_eval_texts: list[str] = []
    empty_skipped = 0
    duplicates_skipped = 0

    for row in code_rows:
        ctx = str(row.get("context") or "")
        norm = ctx.strip()
        if not norm:
            empty_skipped += 1
            continue
        ctx_hash = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
        if ctx_hash in seen_hashes:
            duplicates_skipped += 1
            continue
        seen_hashes.add(ctx_hash)
        if _sha256_is_odd(ctx_hash):
            eval_hashes.add(ctx_hash)
            code_eval_texts.append(ctx)
        else:
            train_hashes.add(ctx_hash)
            code_train_texts.append(ctx)

    if not train_hashes.isdisjoint(eval_hashes):
        raise RuntimeError("Code context partition violated train/eval disjointness")

    stats = {
        "raw_rows": len(code_rows),
        "empty_skipped": empty_skipped,
        "unique_contexts": len(seen_hashes),
        "duplicates_skipped": duplicates_skipped,
        "train_contexts": len(code_train_texts),
        "eval_contexts": len(code_eval_texts),
    }
    return code_train_texts, code_eval_texts, stats


def build_cache_provenance(
    model_config_dict: dict[str, Any],
    corpora: dict[str, Any],
    *,
    vocab_size: int,
    hidden_size: int,
    seq_len: int,
    warmup: int,
    train_windows_per_domain: int,
    eval_windows_per_domain: int,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Build strict cache provenance metadata without embedding local filesystem paths."""
    clean_cfg = {k: v for k, v in model_config_dict.items() if k != "_name_or_path"}
    return {
        "cache_schema_version": "sandrune.mtp_tvd_cache.v1",
        "model_config_sha256": _canonical_json_sha256(clean_cfg),
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "seq_len": int(seq_len),
        "warmup": int(warmup),
        "train_windows_per_domain": int(train_windows_per_domain),
        "eval_windows_per_domain": int(eval_windows_per_domain),
        "dtype": str(dtype),
        "train_windows_sha256": compute_windows_sha256(corpora["train_windows"]),
        "eval_windows_sha256": compute_windows_sha256(corpora["eval_windows"]),
    }


def validate_cache_payload(
    cached: Any,
    expected_provenance: dict[str, Any],
) -> None:
    """
    Validate cached hidden-state payload provenance and tensor shapes; fail closed
    with ValueError on any missing, stale, or mismatched metadata.
    """
    if not isinstance(cached, dict):
        raise ValueError("cache payload must be a dict")
    prov = cached.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("cache payload missing provenance metadata")

    mismatches: list[str] = []
    all_keys = sorted(set(expected_provenance.keys()) | set(prov.keys()))
    for key in all_keys:
        if key not in prov:
            mismatches.append(f"missing:{key}")
        elif key not in expected_provenance:
            mismatches.append(f"unexpected:{key}")
        elif prov[key] != expected_provenance[key]:
            mismatches.append(f"{key}({prov[key]!r}!={expected_provenance[key]!r})")
    if mismatches:
        raise ValueError("cache provenance mismatch: " + ", ".join(mismatches))

    positions_per_window = int(expected_provenance["seq_len"]) - int(expected_provenance["warmup"]) - 2
    if positions_per_window <= 0:
        raise ValueError(f"invalid positions_per_window={positions_per_window}")
    expected_hidden = int(expected_provenance["hidden_size"])

    for split_name, count_key in (
        ("train_data", "train_windows_per_domain"),
        ("eval_data", "eval_windows_per_domain"),
    ):
        split_obj = cached.get(split_name)
        if not isinstance(split_obj, dict):
            raise ValueError(f"cache missing {split_name} dict")
        expected_rows = int(expected_provenance[count_key]) * positions_per_window
        for dom in ("english", "code"):
            dom_obj = split_obj.get(dom)
            if not isinstance(dom_obj, dict):
                raise ValueError(f"cache {split_name} missing domain {dom}")
            expected_shapes = {
                "h_t": (expected_rows, expected_hidden),
                "h_next": (expected_rows, expected_hidden),
                "y_next1": (expected_rows,),
                "y_next2": (expected_rows,),
            }
            for tensor_key, exp_shape in expected_shapes.items():
                if tensor_key not in dom_obj:
                    raise ValueError(f"cache {split_name}.{dom} missing tensor {tensor_key}")
                tensor = dom_obj[tensor_key]
                if not hasattr(tensor, "shape"):
                    raise ValueError(f"cache {split_name}.{dom}.{tensor_key} has no shape")
                actual_shape = tuple(int(dim) for dim in tensor.shape)
                if actual_shape != exp_shape:
                    raise ValueError(
                        f"cache {split_name}.{dom}.{tensor_key} shape mismatch: "
                        f"{actual_shape} != {exp_shape}"
                    )


def _apply_transformers_compat_shims() -> None:
    """
    Provide minimal runtime shims when loading newer local LFM3 remote-code
    modeling files under slightly older transformers 5.5.x CPU environments.
    """
    sys.modules.setdefault("torchao", None)  # type: ignore[arg-type]
    import transformers.utils.import_utils as iu
    import transformers.integrations as ti
    import transformers.integrations.accelerate as ta
    import transformers.masking_utils as tm
    import torch

    iu.is_torchao_available = lambda *a, **kw: False
    if not hasattr(ti, "use_kernel_func_from_hub_with_fallback"):
        ti.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: (lambda fn: fn)
    if not hasattr(ta, "force_accelerate_hooks"):
        ta.force_accelerate_hooks = lambda *a, **kw: (lambda fn: fn)
    if not hasattr(tm, "create_recurrent_attention_mask"):
        def create_recurrent_attention_mask(
            config: Any = None,
            inputs_embeds: Any = None,
            attention_mask: Any = None,
            **kwargs: Any,
        ) -> Any:
            if attention_mask is None:
                return None
            if attention_mask.ndim == 2 and bool(torch.all(attention_mask == 1)):
                return None
            return attention_mask

        tm.create_recurrent_attention_mask = create_recurrent_attention_mask

    orig_ccm = tm.create_causal_mask
    orig_swm = tm.create_sliding_window_causal_mask

    import inspect
    if "layer_idx" not in inspect.signature(orig_ccm).parameters:
        tm.create_causal_mask = lambda *a, layer_idx=None, **kw: orig_ccm(*a, **kw)
    if "layer_idx" not in inspect.signature(orig_swm).parameters:
        tm.create_sliding_window_causal_mask = lambda *a, layer_idx=None, **kw: orig_swm(*a, **kw)


def _pack_token_windows(
    token_stream: list[int],
    window_len: int,
    n_windows: int,
    start_offset: int = 0,
) -> list[list[int]]:
    windows: list[list[int]] = []
    pos = start_offset
    while len(windows) < n_windows and pos + window_len <= len(token_stream):
        windows.append(token_stream[pos : pos + window_len])
        pos += window_len
    if len(windows) < n_windows:
        raise RuntimeError(
            f"Insufficient tokens for {n_windows} windows of len {window_len} (got {len(windows)})"
        )
    return windows


def _load_disjoint_corpora(
    tokenizer: Any,
    seq_len: int,
    warmup: int,
    train_windows_per_domain: int,
    eval_windows_per_domain: int,
    vocab_size: int,
) -> dict[str, Any]:
    """
    Load strictly disjoint train and held-out windows from cached:
      - English: Salesforce/wikitext (wikitext-2-raw-v1, train vs test)
      - Code: zai-org/LongBench-v2 (Code rows partitioned by SHA-256 parity)
    Also computes balanced train corpus token frequencies for S_freq without test leakage.
    """
    from datasets import load_dataset

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    lb2 = load_dataset("zai-org/LongBench-v2", split="train")

    eos = tokenizer.eos_token_id

    def tokenize_texts(
        texts: list[str],
        max_tokens: int,
        per_doc_char_cap: int = 0,
    ) -> list[int]:
        stream: list[int] = []
        for txt in texts:
            if not txt or not txt.strip():
                continue
            chunk = txt[:per_doc_char_cap] if per_doc_char_cap > 0 else txt
            ids = tokenizer.encode(chunk, add_special_tokens=False)
            stream.extend(ids)
            if eos is not None:
                stream.append(int(eos))
            if len(stream) >= max_tokens:
                break
        return stream

    need_train_toks = (train_windows_per_domain + 4) * seq_len
    need_eval_toks = (eval_windows_per_domain + 2) * seq_len

    eng_train_texts = [r["text"] for r in wt_train if r.get("text", "").strip()]
    eng_eval_texts = [r["text"] for r in wt_test if r.get("text", "").strip()]

    code_rows = [
        r for r in lb2
        if "Code" in str(r.get("domain", "")) or "Code" in str(r.get("sub_domain", ""))
    ]
    code_train_texts, code_eval_texts, code_dedup_stats = partition_code_contexts_disjoint(code_rows)

    # Tokenize multi-repo calibration slice (up to 1M tokens/domain) for S_freq
    # and cap chars per repo so train/eval windows span multiple distinct repos.
    cal_eng = tokenize_texts(eng_train_texts, max(1_000_000, need_train_toks))
    cal_code = tokenize_texts(code_train_texts, max(1_000_000, need_train_toks), per_doc_char_cap=160_000)
    eval_eng = tokenize_texts(eng_eval_texts, need_eval_toks)
    eval_code = tokenize_texts(code_eval_texts, need_eval_toks, per_doc_char_cap=4_000)

    balanced_cal_len = min(len(cal_eng), len(cal_code), 1_000_000)
    freq_counts: Counter[int] = Counter(cal_eng[:balanced_cal_len])
    freq_counts.update(cal_code[:balanced_cal_len])
    # Also compute domain-specific counts for diagnostics
    eng_counts: Counter[int] = Counter(cal_eng[:balanced_cal_len])
    code_counts: Counter[int] = Counter(cal_code[:balanced_cal_len])

    return {
        "train_windows": {
            "english": _pack_token_windows(cal_eng, seq_len, train_windows_per_domain),
            "code": _pack_token_windows(cal_code, seq_len, train_windows_per_domain),
        },
        "eval_windows": {
            "english": _pack_token_windows(eval_eng, seq_len, eval_windows_per_domain),
            "code": _pack_token_windows(eval_code, seq_len, eval_windows_per_domain),
        },
        "code_dedup_stats": code_dedup_stats,
        "freq_counts_balanced": freq_counts,
        "freq_counts_english": eng_counts,
        "freq_counts_code": code_counts,
        "calibration_tokens_per_domain": balanced_cal_len,
        "warmup": warmup,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
    }


def _extract_hidden_states(
    model: Any,
    windows_by_domain: dict[str, list[list[int]]],
    warmup: int,
    batch_size: int = 4,
) -> dict[str, dict[str, Any]]:
    """
    Extract real penultimate hidden states h_t paired with h_{t+1} (for p_{t+2}) and
    target token IDs x_{t+1}, x_{t+2}. Each window of length L yields (L - warmup - 2) positions.
    """
    import torch

    extracted: dict[str, dict[str, Any]] = {}
    for dom, windows in windows_by_domain.items():
        h_t_list: list[torch.Tensor] = []
        h_next_list: list[torch.Tensor] = []
        y1_list: list[torch.Tensor] = []
        y2_list: list[torch.Tensor] = []

        for i in range(0, len(windows), batch_size):
            batch_win = windows[i : i + batch_size]
            x = torch.tensor(batch_win, dtype=torch.long)
            with torch.no_grad():
                out = model.model(x, use_cache=False)
                hs = out.last_hidden_state.cpu()  # (B, L, D) bfloat16
            # Position t in [warmup, L - 3] predicts x_{t+1}, and t+1 predicts x_{t+2}
            end_t = hs.shape[1] - 2
            h_t_list.append(hs[:, warmup:end_t, :].reshape(-1, hs.shape[-1]).contiguous())
            h_next_list.append(hs[:, warmup + 1 : end_t + 1, :].reshape(-1, hs.shape[-1]).contiguous())
            y1_list.append(x[:, warmup + 1 : end_t + 1].reshape(-1).contiguous())
            y2_list.append(x[:, warmup + 2 : end_t + 2].reshape(-1).contiguous())
            print(f"  [extract:{dom}] processed {min(i + batch_size, len(windows))}/{len(windows)} windows", flush=True)

        extracted[dom] = {
            "h_t": torch.cat(h_t_list, dim=0),
            "h_next": torch.cat(h_next_list, dim=0),
            "y_next1": torch.cat(y1_list, dim=0),
            "y_next2": torch.cat(y2_list, dim=0),
        }
    return extracted


def _run_part_a_audit(
    lm_head_weight: Any,
    eval_data: dict[str, dict[str, Any]],
    freq_counts: Counter[int],
    vocab_limits: tuple[int, ...],
    temperatures: tuple[float, ...],
) -> dict[str, Any]:
    """
    Part A: Compute exact teacher vocabulary-tail ceiling across M and T=1.0, 0.7
    for S_prefix = [0..M-1] (QWEN4_MTP_VOCAB_LIMIT) vs frequency-sorted top-M S_freq.
    """
    import torch
    import torch.nn.functional as F

    vocab_size = int(lm_head_weight.shape[0])
    w_f32 = lm_head_weight.detach().float()

    # Precompute boolean masks for each limit and strategy
    masks: dict[int, dict[str, torch.Tensor]] = {}
    for lim in vocab_limits:
        if lim >= vocab_size:
            continue
        pref_mask = torch.zeros(vocab_size, dtype=torch.bool)
        pref_mask[:lim] = True

        freq_ids = build_freq_subset(freq_counts, lim, vocab_size)
        freq_mask = torch.zeros(vocab_size, dtype=torch.bool)
        freq_mask[torch.tensor(freq_ids, dtype=torch.long)] = True

        masks[lim] = {"prefix": pref_mask, "freq": freq_mask}

    results: dict[str, Any] = {}
    for temp in temperatures:
        tkey = f"T={temp:.1f}"
        results[tkey] = {}
        domain_totals: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        domain_counts: dict[str, int] = {}

        for dom in ("english", "code"):
            h_t = eval_data[dom]["h_t"].float()
            n_pos = int(h_t.shape[0])
            if n_pos <= 0:
                raise ValueError(f"part_a.{tkey}.{dom}: empty eval_data")
            domain_counts[dom] = n_pos
            accum: dict[str, dict[str, dict[str, float]]] = {}
            for lim in masks:
                accum[str(lim)] = {
                    "prefix": {"mass": 0.0, "top1": 0.0},
                    "freq": {"mass": 0.0, "top1": 0.0},
                }
            accum["full"] = {
                "prefix": {"mass": float(n_pos), "top1": float(n_pos)},
                "freq": {"mass": float(n_pos), "top1": float(n_pos)},
            }

            chunk_size = 128
            with torch.no_grad():
                for start in range(0, n_pos, chunk_size):
                    hc = h_t[start : start + chunk_size]
                    logits_f64 = F.linear(hc, w_f32).to(torch.float64)
                    if temp != 1.0:
                        logits_f64 = logits_f64 / float(temp)
                    probs = F.softmax(logits_f64, dim=-1)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if (
                        not bool(torch.isfinite(hc).all().item())
                        or not bool(torch.isfinite(logits_f64).all().item())
                        or not bool(torch.isfinite(probs).all().item())
                    ):
                        raise ValueError(f"part_a.{tkey}.{dom}: non-finite hidden state, logits, or probs")
                    top1_ids = logits_f64.argmax(dim=-1)

                    for lim, mpair in masks.items():
                        lkey = str(lim)
                        for strat in ("prefix", "freq"):
                            mask = mpair[strat]
                            mass_sum = float(probs[:, mask].sum().item())
                            top1_hits = float(mask[top1_ids].sum().item())
                            accum[lkey][strat]["mass"] += mass_sum
                            accum[lkey][strat]["top1"] += top1_hits

            domain_totals[dom] = accum
            dom_out: dict[str, Any] = {}
            for lkey, strats in accum.items():
                dom_out[lkey] = {}
                for strat, sums in strats.items():
                    raw_mass = sums["mass"] / float(n_pos)
                    raw_top1 = sums["top1"] / float(n_pos)
                    mean_mass = _clamp_unit_metric(
                        raw_mass,
                        label=f"part_a.{tkey}.{dom}.{lkey}.{strat}.mass",
                    )
                    mean_top1 = _clamp_unit_metric(
                        raw_top1,
                        label=f"part_a.{tkey}.{dom}.{lkey}.{strat}.top1",
                    )
                    mean_tail = 1.0 - mean_mass
                    validate_tvd_accept_identity(
                        mean_tail,
                        mean_mass,
                        tol=1e-9,
                        label=f"part_a.{tkey}.{dom}.{lkey}.{strat}",
                    )
                    r_mass = round(mean_mass, 6)
                    r_tail = round(mean_tail, 6)
                    validate_tvd_accept_identity(
                        r_tail,
                        r_mass,
                        tol=1.01e-6,
                        label=f"part_a.{tkey}.{dom}.{lkey}.{strat}.rounded",
                    )
                    dom_out[lkey][strat] = {
                        "n_positions": n_pos,
                        "max_accept_prob": r_mass,
                        "excluded_tail_mass": r_tail,
                        "greedy_top1_in_subset": round(mean_top1, 6),
                    }
            results[tkey][dom] = dom_out

        # Combined average directly from unrounded english + code sums
        combined_out: dict[str, Any] = {}
        n_e = domain_counts["english"]
        n_c = domain_counts["code"]
        n_tot = n_e + n_c
        for lkey in domain_totals["english"]:
            combined_out[lkey] = {}
            for strat in ("prefix", "freq"):
                e_sums = domain_totals["english"][lkey][strat]
                c_sums = domain_totals["code"][lkey][strat]
                raw_mass = (e_sums["mass"] + c_sums["mass"]) / float(n_tot)
                raw_top1 = (e_sums["top1"] + c_sums["top1"]) / float(n_tot)
                mean_mass = _clamp_unit_metric(
                    raw_mass,
                    label=f"part_a.{tkey}.combined.{lkey}.{strat}.mass",
                )
                mean_top1 = _clamp_unit_metric(
                    raw_top1,
                    label=f"part_a.{tkey}.combined.{lkey}.{strat}.top1",
                )
                mean_tail = 1.0 - mean_mass
                validate_tvd_accept_identity(
                    mean_tail,
                    mean_mass,
                    tol=1e-9,
                    label=f"part_a.{tkey}.combined.{lkey}.{strat}",
                )
                r_mass = round(mean_mass, 6)
                r_tail = round(mean_tail, 6)
                validate_tvd_accept_identity(
                    r_tail,
                    r_mass,
                    tol=1.01e-6,
                    label=f"part_a.{tkey}.combined.{lkey}.{strat}.rounded",
                )
                combined_out[lkey][strat] = {
                    "n_positions": n_tot,
                    "max_accept_prob": r_mass,
                    "excluded_tail_mass": r_tail,
                    "greedy_top1_in_subset": round(mean_top1, 6),
                }
        results[tkey]["combined"] = combined_out

    return results


def _train_and_eval_mtp_adapter(
    lm_head_weight: Any,
    train_data: dict[str, dict[str, Any]],
    eval_data: dict[str, dict[str, Any]],
    objective: str,
    vocab_limit: int,
    *,
    rank: int = 256,
    steps: int = 160,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Part B: Train a lightweight low-rank MTP drafter adapter (h_t -> delta_h -> frozen lm_head[:M])
    on real LFM3-1.7B-Base hidden states predicting t+2 teacher distributions under:
      - CE_only
      - KL_only
      - Gemma4_TVD = 0.1 * L_CE + 0.9 * D_TV(p, q)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    w_full = lm_head_weight.detach().float()
    vocab_size, hidden_size = int(w_full.shape[0]), int(w_full.shape[1])
    active_v = vocab_size if (vocab_limit <= 0 or vocab_limit >= vocab_size) else vocab_limit
    w_act = w_full[:active_v]

    class MTPDrafterAdapter(nn.Module):
        def __init__(self, d_model: int, r: int) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(d_model, eps=1e-5)
            self.down = nn.Linear(d_model, r, bias=False)
            self.up = nn.Linear(r, d_model, bias=False)
            nn.init.normal_(self.down.weight, std=0.02)
            nn.init.zeros_(self.up.weight)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.up(F.silu(self.down(self.norm(h))))

    adapter = MTPDrafterAdapter(hidden_size, rank)
    adapter_params = sum(p.numel() for p in adapter.parameters())
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    tr_h = torch.cat([train_data["english"]["h_t"], train_data["code"]["h_t"]], dim=0).float()
    tr_hn = torch.cat([train_data["english"]["h_next"], train_data["code"]["h_next"]], dim=0).float()
    tr_y2 = torch.cat([train_data["english"]["y_next2"], train_data["code"]["y_next2"]], dim=0)
    n_tr = int(tr_h.shape[0])

    gen = torch.Generator().manual_seed(seed)
    adapter.train()
    last_loss = 0.0

    for step in range(steps):
        perm = torch.randint(0, n_tr, (batch_size,), generator=gen)
        hb = tr_h[perm]
        hnb = tr_hn[perm]
        yb = tr_y2[perm]

        with torch.no_grad():
            p_logits = F.linear(hnb, w_full)
            p_full = F.softmax(p_logits, dim=-1)

        dh = adapter(hb)
        q_logits_act = F.linear(dh, w_act)
        q_logprobs_act = F.log_softmax(q_logits_act, dim=-1)
        q_act = q_logprobs_act.exp()

        if objective == "CE_only":
            if active_v < vocab_size:
                in_mask = yb < active_v
                if bool(in_mask.any()):
                    loss = F.nll_loss(q_logprobs_act[in_mask], yb[in_mask])
                else:
                    loss = q_logits_act.sum() * 0.0
            else:
                loss = F.nll_loss(q_logprobs_act, yb)
        elif objective == "KL_only":
            p_act = p_full[:, :active_v]
            if active_v < vocab_size:
                p_mass = p_act.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                p_tgt = p_act / p_mass
            else:
                p_tgt = p_act
            loss = F.kl_div(q_logprobs_act, p_tgt, reduction="batchmean")
        elif objective == "Gemma4_TVD":
            p_act = p_full[:, :active_v]
            tail_tvd = 0.5 * (1.0 - p_act.sum(dim=-1)) if active_v < vocab_size else 0.0
            d_tv = 0.5 * (p_act - q_act).abs().sum(dim=-1) + tail_tvd
            if active_v < vocab_size:
                in_mask = yb < active_v
                if bool(in_mask.any()):
                    l_ce_mean = F.nll_loss(q_logprobs_act[in_mask], yb[in_mask])
                else:
                    l_ce_mean = q_logits_act.sum() * 0.0
            else:
                l_ce_mean = F.nll_loss(q_logprobs_act, yb)
            loss = 0.1 * l_ce_mean + 0.9 * d_tv.mean()
        else:
            raise ValueError(f"Unknown objective: {objective}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

        if (step + 1) % 40 == 0 or step == steps - 1:
            print(
                f"  [train:M={active_v}:{objective}] step {step + 1}/{steps} loss={last_loss:.4f}",
                flush=True,
            )

    # Disjoint held-out evaluation
    adapter.eval()
    eval_metrics: dict[str, Any] = {
        "adapter_params": adapter_params,
        "steps": steps,
        "batch_size": batch_size,
        "vocab_limit": active_v,
        "final_train_loss": round(last_loss, 6),
    }

    comb_tvd = 0.0
    comb_acc = 0.0
    comb_top1 = 0.0
    comb_ce = 0.0
    comb_n = 0

    chunk_size = 128
    with torch.no_grad():
        for dom in ("english", "code"):
            eh = eval_data[dom]["h_t"].float()
            ehn = eval_data[dom]["h_next"].float()
            ey2 = eval_data[dom]["y_next2"]
            n_ev = int(eh.shape[0])

            s_tvd = 0.0
            s_acc = 0.0
            s_top1 = 0.0
            s_ce = 0.0

            for start in range(0, n_ev, chunk_size):
                hb = eh[start : start + chunk_size]
                hnb = ehn[start : start + chunk_size]
                yb = ey2[start : start + chunk_size]

                p_logits_f64 = F.linear(hnb, w_full).to(torch.float64)
                p_full = F.softmax(p_logits_f64, dim=-1)
                p_full = p_full / p_full.sum(dim=-1, keepdim=True)
                p_top1 = p_logits_f64.argmax(dim=-1)

                dh = adapter(hb)
                q_logits_act = F.linear(dh, w_act)
                q_logits_full = apply_qwen4_vocab_limit_logits_torch(
                    q_logits_act,
                    vocab_size=vocab_size,
                    bias=QWEN4_LOGIT_BIAS,
                )
                q_full = F.softmax(q_logits_full, dim=-1)
                q_full = q_full / q_full.sum(dim=-1, keepdim=True)
                q_top1 = q_logits_full.argmax(dim=-1)
                if (
                    not bool(torch.isfinite(hb).all().item())
                    or not bool(torch.isfinite(hnb).all().item())
                    or not bool(torch.isfinite(p_logits_f64).all().item())
                    or not bool(torch.isfinite(q_logits_full).all().item())
                    or not bool(torch.isfinite(p_full).all().item())
                    or not bool(torch.isfinite(q_full).all().item())
                ):
                    raise ValueError(
                        f"part_b.{active_v}.{objective}.{dom}: non-finite hidden state, logits, or probs"
                    )

                tvd_vec = 0.5 * (p_full - q_full).abs().sum(dim=-1)
                acc_vec = torch.minimum(p_full, q_full).sum(dim=-1)
                chunk_res = float((tvd_vec + acc_vec - 1.0).abs().max().item())
                if not math.isfinite(chunk_res) or chunk_res > 1e-9:
                    raise RuntimeError(
                        f"Float64 TVD + accept identity gate failed ({dom}:{objective}): max_res={chunk_res}"
                    )

                top1_vec = (p_top1 == q_top1).to(torch.float64)
                q_y = q_full.gather(1, yb.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
                ce_vec = -torch.log(q_y)

                s_tvd += float(tvd_vec.sum().item())
                s_acc += float(acc_vec.sum().item())
                s_top1 += float(top1_vec.sum().item())
                s_ce += float(ce_vec.sum().item())

            mean_tvd = s_tvd / float(n_ev)
            mean_acc = s_acc / float(n_ev)
            validate_tvd_accept_identity(
                mean_tvd,
                mean_acc,
                tol=1e-9,
                label=f"part_b.{active_v}.{objective}.{dom}",
            )
            r_tvd = round(mean_tvd, 6)
            r_acc = round(mean_acc, 6)
            validate_tvd_accept_identity(
                r_tvd,
                r_acc,
                tol=1.01e-6,
                label=f"part_b.{active_v}.{objective}.{dom}.rounded",
            )
            eval_metrics[dom] = {
                "n_positions": n_ev,
                "tvd": r_tvd,
                "accept_prob": r_acc,
                "expected_accepted_tokens": r_acc,
                "greedy_top1_agreement": round(s_top1 / float(n_ev), 6),
                "eval_ce_nats": round(s_ce / float(n_ev), 4),
            }
            comb_tvd += s_tvd
            comb_acc += s_acc
            comb_top1 += s_top1
            comb_ce += s_ce
            comb_n += n_ev

    mean_comb_tvd = comb_tvd / float(comb_n)
    mean_comb_acc = comb_acc / float(comb_n)
    validate_tvd_accept_identity(
        mean_comb_tvd,
        mean_comb_acc,
        tol=1e-9,
        label=f"part_b.{active_v}.{objective}.combined",
    )
    r_comb_tvd = round(mean_comb_tvd, 6)
    r_comb_acc = round(mean_comb_acc, 6)
    validate_tvd_accept_identity(
        r_comb_tvd,
        r_comb_acc,
        tol=1.01e-6,
        label=f"part_b.{active_v}.{objective}.combined.rounded",
    )
    eval_metrics["combined"] = {
        "n_positions": comb_n,
        "tvd": r_comb_tvd,
        "accept_prob": r_comb_acc,
        "expected_accepted_tokens": r_comb_acc,
        "greedy_top1_agreement": round(comb_top1 / float(comb_n), 6),
        "eval_ce_nats": round(comb_ce / float(comb_n), 4),
    }
    return eval_metrics


def run_full_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run full CPU-only LFM3-1.7B-Base Part A + Part B audit and emit sanitized receipt."""
    _apply_transformers_compat_shims()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    vocab_size = int(model.lm_head.weight.shape[0])
    hidden_size = int(model.lm_head.weight.shape[1])

    corpora = _load_disjoint_corpora(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        warmup=args.warmup,
        train_windows_per_domain=args.train_windows_per_domain,
        eval_windows_per_domain=args.eval_windows_per_domain,
        vocab_size=vocab_size,
    )

    expected_provenance = build_cache_provenance(
        model.config.to_dict(),
        corpora,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        seq_len=args.seq_len,
        warmup=args.warmup,
        train_windows_per_domain=args.train_windows_per_domain,
        eval_windows_per_domain=args.eval_windows_per_domain,
        dtype="bfloat16",
    )

    cache_file = Path(args.cache_file) if args.cache_file else None
    if cache_file and cache_file.is_file():
        print(f"[audit] Loading cached hidden states from {cache_file.name}", flush=True)
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        validate_cache_payload(cached, expected_provenance)
        train_data = cached["train_data"]
        eval_data = cached["eval_data"]
    else:
        print("[audit] Extracting train hidden states...", flush=True)
        train_data = _extract_hidden_states(model, corpora["train_windows"], args.warmup, batch_size=args.extract_batch_size)
        print("[audit] Extracting held-out eval hidden states...", flush=True)
        eval_data = _extract_hidden_states(model, corpora["eval_windows"], args.warmup, batch_size=args.extract_batch_size)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"provenance": expected_provenance, "train_data": train_data, "eval_data": eval_data},
                cache_file,
            )

    lm_head_weight = model.lm_head.weight.detach().clone()
    del model

    print("[audit] Running Part A vocabulary tail sweep...", flush=True)
    part_a = _run_part_a_audit(
        lm_head_weight=lm_head_weight,
        eval_data=eval_data,
        freq_counts=corpora["freq_counts_balanced"],
        vocab_limits=DEFAULT_VOCAB_LIMITS,
        temperatures=DEFAULT_TEMPERATURES,
    )

    print("[audit] Running Part B equal-budget MTP distillation...", flush=True)
    part_b: dict[str, Any] = {}
    restricted_list = [int(x.strip()) for x in str(args.restricted_vocabs).split(",") if x.strip()]
    vocab_arms = [("full", 0)] + [(f"prefix_{m}", m) for m in restricted_list]
    for vkey, vlim in vocab_arms:
        part_b[vkey] = {}
        for obj in ("CE_only", "KL_only", "Gemma4_TVD"):
            part_b[vkey][obj] = _train_and_eval_mtp_adapter(
                lm_head_weight=lm_head_weight,
                train_data=train_data,
                eval_data=eval_data,
                objective=obj,
                vocab_limit=vlim,
                rank=args.rank,
                steps=args.steps,
                batch_size=args.train_batch_size,
                lr=args.lr,
                seed=args.seed,
            )

    verdict = decide_astra_verdict(part_b, part_a)

    n_eval_eng = int(eval_data["english"]["h_t"].shape[0])
    n_eval_code = int(eval_data["code"]["h_t"].shape[0])
    n_train_eng = int(train_data["english"]["h_t"].shape[0])
    n_train_code = int(train_data["code"]["h_t"].shape[0])

    receipt = {
        "schema_version": "sandrune.mtp_tvd_audit.v1",
        "prototype": "prototype_8_gemma4_mtp_tvd_vocab_tail",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "family": "LFM3-1.7B-Base",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "dtype": "bfloat16_backbone_float32_head",
        },
        "design": {
            "sandrune_vocab_limit_semantics": "src/models/qwen4exp.cpp: prefix [0..M-1] with +1000.0f bias, zero-pad [M..V-1]",
            "corpora": {
                "english_train": "Salesforce/wikitext:wikitext-2-raw-v1:train",
                "english_eval": "Salesforce/wikitext:wikitext-2-raw-v1:test",
                "code_train": "zai-org/LongBench-v2:Code_repo_QA:dedup_ctx_even_sha256",
                "code_eval": "zai-org/LongBench-v2:Code_repo_QA:dedup_ctx_odd_sha256",
            },
            "code_dedup_stats": corpora["code_dedup_stats"],
            "split_fingerprints": {
                "train_windows_sha256": expected_provenance["train_windows_sha256"],
                "eval_windows_sha256": expected_provenance["eval_windows_sha256"],
            },
            "eval_positions": {"english": n_eval_eng, "code": n_eval_code, "total": n_eval_eng + n_eval_code},
            "train_positions": {"english": n_train_eng, "code": n_train_code, "total": n_train_eng + n_train_code},
            "calibration_tokens_per_domain": corpora["calibration_tokens_per_domain"],
            "seq_len": args.seq_len,
            "warmup_tokens": args.warmup,
            "adapter_rank": args.rank,
            "optimizer_steps": args.steps,
            "train_batch_size": args.train_batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
        },
        "part_a_vocab_tail_ceiling": part_a,
        "part_b_mtp_distillation": part_b,
        "verdict": verdict,
    }
    validate_receipt_consistency(receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Sandrune Gemma4 TVD & QWEN4_MTP_VOCAB_LIMIT audit")
    ap.add_argument("--offline-mock", action="store_true", help="Run pure-Python synthetic math & convergence self-check")
    ap.add_argument("--run-audit", action="store_true", help="Run full CPU model audit against local cached model")
    ap.add_argument("--model-path", type=str, default="", help="Local model directory for --run-audit")
    ap.add_argument("--cache-file", type=str, default="", help="Optional .pt cache file for extracted hidden states")
    ap.add_argument("--output", type=str, default="", help="Path to write JSON receipt")
    ap.add_argument("--seq-len", type=int, default=544)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--train-windows-per-domain", type=int, default=4)
    ap.add_argument("--eval-windows-per-domain", type=int, default=8)
    ap.add_argument("--extract-batch-size", type=int, default=4)
    ap.add_argument("--restricted-vocabs", type=str, default="16384,32768")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--train-batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.offline_mock:
        res = run_offline_mock()
        print(serialize_json_strict(res))
        return 0

    if args.run_audit:
        if not args.model_path:
            ap.error("--model-path is required with --run-audit")
        receipt = run_full_audit(args)
        payload = serialize_json_strict(receipt) + "\n"
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding="utf-8")
            print(f"[audit] Wrote receipt to {out_path}", flush=True)
        else:
            print(payload)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
