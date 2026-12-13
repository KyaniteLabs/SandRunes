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
      --output tools/sandrune/mtp_tvd_receipt.json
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
ASTRA_ACCEPT_PP_BAR = 0.05  # +5.0 percentage points rejection-sampling acceptance
ASTRA_TOKENS_REL_BAR = 0.10  # +10.0% relative expected accepted draft tokens


# =============================================================================
# 1. Pure-Python Probability, TVD & Speculative Sampling Math
# =============================================================================


def softmax_1d(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable 1D softmax with positive temperature."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not logits:
        raise ValueError("logits must be non-empty")
    inv_t = 1.0 / temperature
    scaled = [float(z) * inv_t for z in logits]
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
    vocab_size = len(logits)
    if vocab_limit <= 0 or vocab_limit >= vocab_size:
        return [float(x) for x in logits]
    active = [float(logits[i]) + bias for i in range(vocab_limit)]
    tail = [0.0] * (vocab_size - vocab_limit)
    return active + tail


def exact_tvd(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact Total Variation Distance D_TV(p, q) = 0.5 * sum_i |p_i - q_i|."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    return 0.5 * sum(abs(float(pi) - float(qi)) for pi, qi in zip(p, q))


def speculative_accept_prob(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact speculative rejection-sampling acceptance sum_i min(p_i, q_i) == 1 - D_TV(p, q)."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    return sum(min(float(pi), float(qi)) for pi, qi in zip(p, q))


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Forward KL divergence KL(p || q) = sum_i p_i * log(p_i / max(q_i, eps))."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    total = 0.0
    for pi, qi in zip(p, q):
        pf = float(pi)
        if pf > 0.0:
            qf = max(float(qi), eps)
            total += pf * math.log(pf / qf)
    return total


def cross_entropy_target(q: Sequence[float], target_id: int, eps: float = 1e-12) -> float:
    """Hard-label negative log-likelihood -log(max(q[target_id], eps))."""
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
    allowed = subset_ids if isinstance(subset_ids, set) else set(subset_ids)
    mass = sum(float(p[i]) for i in allowed if 0 <= i < len(p))
    mass = max(0.0, min(1.0, mass))
    argmax_id = max(range(len(p)), key=lambda i: float(p[i]))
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
      PASS if Gemma4_TVD improves over CE_only by >= +5.0 pp rejection-sampling
      acceptance OR >= +10.0% relative expected accepted draft tokens (evaluated on
      combined held-out across full vocab and/or restricted vocab arms).
      Also classifies whether raw ID prefix QWEN4_MTP_VOCAB_LIMIT is tail-limited vs S_freq.
    """
    arm_verdicts: dict[str, Any] = {}
    any_pass = False
    all_pass = True

    for vocab_key, arm in sorted(part_b_runs.items()):
        ce = arm["CE_only"]["combined"]
        tvd = arm["Gemma4_TVD"]["combined"]
        accept_diff = float(tvd["accept_prob"]) - float(ce["accept_prob"])
        ce_toks = max(float(ce["expected_accepted_tokens"]), 1e-12)
        toks_rel_gain = (float(tvd["expected_accepted_tokens"]) - ce_toks) / ce_toks
        passed = (accept_diff >= ASTRA_ACCEPT_PP_BAR) or (toks_rel_gain >= ASTRA_TOKENS_REL_BAR)
        any_pass = any_pass or passed
        all_pass = all_pass and passed
        arm_verdicts[vocab_key] = {
            "verdict": "PASS" if passed else "KILL",
            "accept_diff_pp": round(accept_diff * 100.0, 3),
            "expected_tokens_rel_gain_pct": round(toks_rel_gain * 100.0, 3),
            "ce_accept_prob": round(float(ce["accept_prob"]), 6),
            "tvd_accept_prob": round(float(tvd["accept_prob"]), 6),
        }

    tail_limited_info: dict[str, Any] = {}
    if part_a_summary:
        # Check prefix vs frequency ceiling gap across practical limits (16384, 32768)
        for temp_key, temp_block in part_a_summary.items():
            t_gaps: dict[str, Any] = {}
            for dom in ("english", "code"):
                dom_rows = temp_block.get(dom, {})
                for lim_key in ("16384", "32768"):
                    if lim_key in dom_rows:
                        row = dom_rows[lim_key]
                        pref_tail = float(row["prefix"]["excluded_tail_mass"])
                        freq_tail = float(row["freq"]["excluded_tail_mass"])
                        t_gaps[f"{dom}_M{lim_key}"] = {
                            "prefix_tail_mass": round(pref_tail, 6),
                            "freq_tail_mass": round(freq_tail, 6),
                            "prefix_extra_tail_pp": round((pref_tail - freq_tail) * 100.0, 3),
                            "prefix_tail_limited": pref_tail > 0.05 and (pref_tail - freq_tail) > 0.01,
                        }
            tail_limited_info[temp_key] = t_gaps

    overall_verdict = "PASS" if all_pass and len(arm_verdicts) > 0 else "KILL"
    if not all_pass and any_pass and "full" in arm_verdicts and arm_verdicts["full"]["verdict"] == "PASS":
        overall_verdict = "PASS"
    return {
        "overall_verdict": overall_verdict,
        "all_arms_pass": all_pass and len(arm_verdicts) > 0,
        "criteria": {
            "accept_pp_bar": ASTRA_ACCEPT_PP_BAR * 100.0,
            "expected_tokens_rel_pct_bar": ASTRA_TOKENS_REL_BAR * 100.0,
        },
        "arm_verdicts": arm_verdicts,
        "qwen4_prefix_tail_analysis": tail_limited_info,
    }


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
        mean_acc = sums["accept"] / n
        out[bucket] = {
            "n": int(sums["n"]),
            "tvd": sums["tvd"] / n,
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
    code_train_texts: list[str] = []
    code_eval_texts: list[str] = []
    for row in code_rows:
        key = str(row.get("_id") or row.get("context", "")[:256])
        ctx = str(row.get("context") or "")
        if not ctx.strip():
            continue
        if _sha256_is_odd(key):
            code_eval_texts.append(ctx)
        else:
            code_train_texts.append(ctx)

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
        for dom in ("english", "code"):
            h_t = eval_data[dom]["h_t"].float()
            n_pos = int(h_t.shape[0])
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

            chunk_size = 256
            with torch.no_grad():
                for start in range(0, n_pos, chunk_size):
                    hc = h_t[start : start + chunk_size]
                    logits = F.linear(hc, w_f32)
                    if temp != 1.0:
                        logits = logits / temp
                    probs = F.softmax(logits, dim=-1)
                    top1_ids = logits.argmax(dim=-1)

                    for lim, mpair in masks.items():
                        lkey = str(lim)
                        for strat in ("prefix", "freq"):
                            mask = mpair[strat]
                            mass_sum = float(probs[:, mask].sum().item())
                            top1_hits = float(mask[top1_ids].sum().item())
                            accum[lkey][strat]["mass"] += mass_sum
                            accum[lkey][strat]["top1"] += top1_hits

            dom_out: dict[str, Any] = {}
            for lkey, strats in accum.items():
                dom_out[lkey] = {}
                for strat, sums in strats.items():
                    mean_mass = sums["mass"] / n_pos
                    dom_out[lkey][strat] = {
                        "n_positions": n_pos,
                        "max_accept_prob": round(mean_mass, 6),
                        "excluded_tail_mass": round(1.0 - mean_mass, 6),
                        "greedy_top1_in_subset": round(sums["top1"] / n_pos, 6),
                    }
            results[tkey][dom] = dom_out

        # Combined average across english + code
        combined_out: dict[str, Any] = {}
        for lkey in results[tkey]["english"]:
            combined_out[lkey] = {}
            for strat in ("prefix", "freq"):
                e = results[tkey]["english"][lkey][strat]
                c = results[tkey]["code"][lkey][strat]
                n_e = e["n_positions"]
                n_c = c["n_positions"]
                n_tot = n_e + n_c
                mean_mass = (e["max_accept_prob"] * n_e + c["max_accept_prob"] * n_c) / n_tot
                mean_top1 = (e["greedy_top1_in_subset"] * n_e + c["greedy_top1_in_subset"] * n_c) / n_tot
                combined_out[lkey][strat] = {
                    "n_positions": n_tot,
                    "max_accept_prob": round(mean_mass, 6),
                    "excluded_tail_mass": round(1.0 - mean_mass, 6),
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

    chunk_size = 256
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

                p_logits = F.linear(hnb, w_full)
                p_full = F.softmax(p_logits, dim=-1)
                p_top1 = p_logits.argmax(dim=-1)

                dh = adapter(hb)
                q_logits_act = F.linear(dh, w_act)
                if active_v < vocab_size:
                    # Exact QWEN4_MTP_VOCAB_LIMIT semantics: +1000.0 bias on 0..M-1, 0.0 on M..V-1
                    q_act = F.softmax(q_logits_act, dim=-1)
                    q_full = F.pad(q_act, (0, vocab_size - active_v), value=0.0)
                    q_top1 = q_logits_act.argmax(dim=-1)
                else:
                    q_full = F.softmax(q_logits_act, dim=-1)
                    q_top1 = q_logits_act.argmax(dim=-1)

                tvd_vec = 0.5 * (p_full - q_full).abs().sum(dim=-1)
                acc_vec = torch.minimum(p_full, q_full).sum(dim=-1)
                top1_vec = (p_top1 == q_top1).float()
                q_y = q_full.gather(1, yb.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
                ce_vec = -torch.log(q_y)

                s_tvd += float(tvd_vec.sum().item())
                s_acc += float(acc_vec.sum().item())
                s_top1 += float(top1_vec.sum().item())
                s_ce += float(ce_vec.sum().item())

            mean_acc = s_acc / n_ev
            eval_metrics[dom] = {
                "n_positions": n_ev,
                "tvd": round(s_tvd / n_ev, 6),
                "accept_prob": round(mean_acc, 6),
                "expected_accepted_tokens": round(mean_acc, 6),
                "greedy_top1_agreement": round(s_top1 / n_ev, 6),
                "eval_ce_nats": round(s_ce / n_ev, 4),
            }
            comb_tvd += s_tvd
            comb_acc += s_acc
            comb_top1 += s_top1
            comb_ce += s_ce
            comb_n += n_ev

    mean_comb_acc = comb_acc / comb_n
    eval_metrics["combined"] = {
        "n_positions": comb_n,
        "tvd": round(comb_tvd / comb_n, 6),
        "accept_prob": round(mean_comb_acc, 6),
        "expected_accepted_tokens": round(mean_comb_acc, 6),
        "greedy_top1_agreement": round(comb_top1 / comb_n, 6),
        "eval_ce_nats": round(comb_ce / comb_n, 4),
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

    cache_file = Path(args.cache_file) if args.cache_file else None
    if cache_file and cache_file.is_file():
        print(f"[audit] Loading cached hidden states from {cache_file.name}", flush=True)
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        train_data = cached["train_data"]
        eval_data = cached["eval_data"]
    else:
        print("[audit] Extracting train hidden states...", flush=True)
        train_data = _extract_hidden_states(model, corpora["train_windows"], args.warmup, batch_size=args.extract_batch_size)
        print("[audit] Extracting held-out eval hidden states...", flush=True)
        eval_data = _extract_hidden_states(model, corpora["eval_windows"], args.warmup, batch_size=args.extract_batch_size)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train_data": train_data, "eval_data": eval_data}, cache_file)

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
                "code_train": "zai-org/LongBench-v2:Code_repo_QA:even_sha256",
                "code_eval": "zai-org/LongBench-v2:Code_repo_QA:odd_sha256",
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
        print(json.dumps(res, indent=2))
        return 0

    if args.run_audit:
        if not args.model_path:
            ap.error("--model-path is required with --run-audit")
        receipt = run_full_audit(args)
        payload = json.dumps(receipt, indent=2) + "\n"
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
