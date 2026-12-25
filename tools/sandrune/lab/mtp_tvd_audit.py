#!/usr/bin/env python3
"""Sandrune Prototype #8: Gemma4 TVD Distillation & QWEN4_MTP_VOCAB_LIMIT Tail Audit."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import inspect
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

try:
    from . import _lab_common as _lc
except ImportError:
    import _lab_common as _lc  # type: ignore[no-redef]

DEFAULT_VOCAB_LIMITS = (4096, 8192, 16384, 32768, 49152)
DEFAULT_TEMPERATURES = (1.0, 0.7)
QWEN4_LOGIT_BIAS = 1000.0
ASTRA_TOKENS_REL_BAR = 0.10


def serialize_json_strict(payload: Any) -> str:
    return _lc.serialize_json_strict(payload, indent=2, trailing_nl=False)


def _canonical_json_sha256(obj: Any) -> str:
    import json
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")).hexdigest()


def _validate_prob_pair(p: Sequence[float], q: Sequence[float]) -> tuple[list[float], list[float]]:
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} vs {len(q)}")
    if not p:
        raise ValueError("distributions must be non-empty")
    p_out, q_out = [], []
    for idx, (pi, qi) in enumerate(zip(p, q)):
        pf, qf = float(pi), float(qi)
        if not math.isfinite(pf) or pf < 0.0:
            raise ValueError(f"p[{idx}] must be finite and >= 0, got {pi}")
        if not math.isfinite(qf) or qf < 0.0:
            raise ValueError(f"q[{idx}] must be finite and >= 0, got {qi}")
        p_out.append(pf)
        q_out.append(qf)
    return p_out, q_out


def _clamp_unit_metric(value: float, label: str, tol: float = 1e-9) -> float:
    vf = float(value)
    if not math.isfinite(vf):
        raise ValueError(f"{label}: non-finite metric {value}")
    if vf < -tol or vf > 1.0 + tol:
        raise ValueError(f"{label}: metric out of [0, 1]: {vf}")
    return 0.0 if vf < 0.0 else (1.0 if vf > 1.0 else vf)


def validate_tvd_accept_identity(tvd: float, accept_prob: float, tol: float = 1e-9, label: str = "") -> None:
    pfx = f"{label}: " if label else ""
    tvd_f, acc_f = float(tvd), float(accept_prob)
    if not (math.isfinite(tvd_f) and math.isfinite(acc_f)):
        raise ValueError(f"{pfx}non-finite metrics tvd={tvd}, accept_prob={accept_prob}")
    if tvd_f < -tol or tvd_f > 1.0 + tol:
        raise ValueError(f"{pfx}tvd out of [0, 1]: {tvd_f}")
    if acc_f < -tol or acc_f > 1.0 + tol:
        raise ValueError(f"{pfx}accept_prob out of [0, 1]: {acc_f}")
    residual = abs((tvd_f + acc_f) - 1.0)
    if residual > tol:
        raise ValueError(f"{pfx}identity violation tvd + accept_prob = {tvd_f + acc_f:.12f} (residual={residual:.3e} > tol={tol:.3e})")


def _round_and_validate_pair(tvd: float, acc: float, label: str) -> tuple[float, float]:
    validate_tvd_accept_identity(tvd, acc, tol=1e-9, label=label)
    r_tvd, r_acc = round(tvd, 6), round(acc, 6)
    validate_tvd_accept_identity(r_tvd, r_acc, tol=1.01e-6, label=f"{label}.rounded")
    return r_tvd, r_acc


def softmax_1d(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 and finite, got {temperature}")
    if not logits:
        raise ValueError("logits must be non-empty")
    inv_t = 1.0 / temperature
    scaled = []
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


def apply_qwen4_vocab_limit_logits(logits: Sequence[float], vocab_limit: int, bias: float = QWEN4_LOGIT_BIAS) -> list[float]:
    if not logits:
        raise ValueError("logits must be non-empty")
    vocab_size = len(logits)
    if vocab_limit <= 0 or vocab_limit >= vocab_size:
        return [float(x) for x in logits]
    return [float(logits[i]) + bias for i in range(vocab_limit)] + [0.0] * (vocab_size - vocab_limit)


def apply_qwen4_vocab_limit_logits_torch(logits_act: Any, vocab_size: int, bias: float = QWEN4_LOGIT_BIAS) -> Any:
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
    pv, qv = _validate_prob_pair(p, q)
    return 0.5 * sum(abs(pi - qi) for pi, qi in zip(pv, qv))


def speculative_accept_prob(p: Sequence[float], q: Sequence[float]) -> float:
    pv, qv = _validate_prob_pair(p, q)
    return sum(min(pi, qi) for pi, qi in zip(pv, qv))


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    pv, qv = _validate_prob_pair(p, q)
    return sum(pf * math.log(pf / max(qi, eps)) for pf, qi in zip(pv, qv) if pf > 0.0)


def cross_entropy_target(q: Sequence[float], target_id: int, eps: float = 1e-12) -> float:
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


def gemma4_tvd_loss(p: Sequence[float], q: Sequence[float], target_id: int, ce_weight: float = 0.1, tvd_weight: float = 0.9, eps: float = 1e-12) -> float:
    return ce_weight * cross_entropy_target(q, target_id, eps=eps) + tvd_weight * exact_tvd(p, q)


def vocab_subset_metrics(p: Sequence[float], subset_ids: set[int] | Sequence[int]) -> dict[str, float]:
    if not p:
        raise ValueError("p must be non-empty")
    pv = []
    for idx, val in enumerate(p):
        vf = float(val)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"p[{idx}] must be finite and >= 0, got {val}")
        pv.append(vf)
    allowed = subset_ids if isinstance(subset_ids, set) else set(subset_ids)
    mass = _clamp_unit_metric(sum(pv[i] for i in allowed if 0 <= i < len(pv)), "vocab_subset_metrics.mass")
    argmax_id = max(range(len(pv)), key=lambda i: pv[i])
    return {"subset_mass": mass, "excluded_tail_mass": 1.0 - mass, "max_accept_prob": mass, "greedy_top1_in_subset": 1.0 if argmax_id in allowed else 0.0}


def build_freq_subset(token_counts: Counter[int] | dict[int, int], limit: int, vocab_size: int) -> list[int]:
    if limit <= 0 or limit >= vocab_size:
        return list(range(vocab_size))
    ranked = sorted((tok for tok, cnt in token_counts.items() if 0 <= tok < vocab_size and cnt > 0), key=lambda tok: (-int(token_counts[tok]), tok))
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
    return list(range(vocab_size if (limit <= 0 or limit >= vocab_size) else limit))


def decide_astra_verdict(part_b_runs: dict[str, Any], part_a_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    arm_verdicts: dict[str, Any] = {}
    all_pass = True
    for vkey, arm in sorted(part_b_runs.items()):
        ce, tvd = arm["CE_only"]["combined"], arm["Gemma4_TVD"]["combined"]
        ce_acc, tvd_acc = float(ce["accept_prob"]), float(tvd["accept_prob"])
        ce_toks, tvd_toks = float(ce["expected_accepted_tokens"]), float(tvd["expected_accepted_tokens"])
        for lbl, val in (("ce_accept_prob", ce_acc), ("tvd_accept_prob", tvd_acc), ("ce_expected_accepted_tokens", ce_toks), ("tvd_expected_accepted_tokens", tvd_toks)):
            if not math.isfinite(val):
                raise ValueError(f"{vkey}: non-finite {lbl}={val}")
        if ce_toks <= 0.0:
            toks_rel_gain, passed = 0.0, False
        else:
            toks_rel_gain = (tvd_toks - ce_toks) / ce_toks
            passed = (toks_rel_gain >= ASTRA_TOKENS_REL_BAR) or math.isclose(toks_rel_gain, ASTRA_TOKENS_REL_BAR, rel_tol=1e-12, abs_tol=1e-12)
        all_pass = all_pass and passed
        arm_verdicts[vkey] = {
            "verdict": "PASS" if passed else "KILL",
            "accept_diff_pp": round((tvd_acc - ce_acc) * 100.0, 3),
            "expected_tokens_rel_gain_pct": round(toks_rel_gain * 100.0, 3),
            "ce_accept_prob": round(ce_acc, 6),
            "tvd_accept_prob": round(tvd_acc, 6),
        }

    tail_info: dict[str, Any] = {}
    if part_a_summary:
        for tkey, tblock in part_a_summary.items():
            if not isinstance(tblock, dict):
                raise ValueError(f"part_a_summary.{tkey} must be a dict")
            t_gaps: dict[str, Any] = {}
            for dom, dom_rows in tblock.items():
                if not isinstance(dom_rows, dict):
                    raise ValueError(f"part_a_summary.{tkey}.{dom} must be a dict")
                for lkey, row in dom_rows.items():
                    pt, ft = float(row["prefix"]["excluded_tail_mass"]), float(row["freq"]["excluded_tail_mass"])
                    for sn, tv in (("prefix", pt), ("freq", ft)):
                        if not math.isfinite(tv) or tv < 0.0 or tv > 1.0:
                            raise ValueError(f"part_a_summary.{tkey}.{dom}.{lkey}.{sn}: invalid excluded_tail_mass={tv}")
                    if dom in ("english", "code") and lkey in ("16384", "32768"):
                        t_gaps[f"{dom}_M{lkey}"] = {
                            "prefix_tail_mass": round(pt, 6), "freq_tail_mass": round(ft, 6),
                            "prefix_extra_tail_pp": round((pt - ft) * 100.0, 3),
                            "prefix_tail_limited": pt > 0.05 and (pt - ft) > 0.01,
                        }
            tail_info[tkey] = t_gaps

    ok = all_pass and len(arm_verdicts) > 0
    return {
        "overall_verdict": "PASS" if ok else "KILL",
        "all_arms_pass": ok,
        "criteria": {"expected_tokens_rel_pct_bar": ASTRA_TOKENS_REL_BAR * 100.0, "all_arms_must_pass": True},
        "arm_verdicts": arm_verdicts,
        "qwen4_prefix_tail_analysis": tail_info,
    }


def _check_weighted_comb(e_row: dict[str, Any], c_row: dict[str, Any], m_row: dict[str, Any], fields: Sequence[tuple[str, float]], label: str) -> None:
    ne, nc, nm = int(e_row["n_positions"]), int(c_row["n_positions"]), int(m_row["n_positions"])
    if nm != ne + nc:
        raise ValueError(f"{label}: n_positions {nm} != {ne}+{nc}")
    for field, tol in fields:
        w = (float(e_row[field]) * ne + float(c_row[field]) * nc) / float(nm)
        if abs(w - float(m_row[field])) > tol:
            raise ValueError(f"{label}.{field}: aggregation mismatch {m_row[field]} vs {w}")


def validate_receipt_consistency(receipt: dict[str, Any], rounded_tol: float = 1.01e-6) -> None:
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a dict")
    part_a = receipt.get("part_a_vocab_tail_ceiling")
    if not isinstance(part_a, dict) or not part_a:
        raise ValueError("part_a_vocab_tail_ceiling must be a non-empty dict")
    for tkey, tblock in part_a.items():
        if not isinstance(tblock, dict):
            raise ValueError(f"Part A {tkey}: block must be a dict")
        for dom in ("english", "code", "combined"):
            if dom not in tblock or not isinstance(tblock[dom], dict):
                raise ValueError(f"Part A {tkey}: missing domain {dom}")
        eng, code, comb = tblock["english"], tblock["code"], tblock["combined"]
        if set(eng) != set(code) or set(eng) != set(comb):
            raise ValueError(f"Part A {tkey}: domain limit keys mismatch")
        for lkey in eng:
            for dom in ("english", "code", "combined"):
                for strat in ("prefix", "freq"):
                    if strat not in tblock[dom][lkey]:
                        raise ValueError(f"Part A {tkey}.{dom}.{lkey}: missing {strat}")
                    row = tblock[dom][lkey][strat]
                    if not isinstance(row.get("n_positions"), int) or row["n_positions"] <= 0:
                        raise ValueError(f"Part A {tkey}.{dom}.{lkey}.{strat}: bad n_positions")
                    for fld in ("max_accept_prob", "excluded_tail_mass", "greedy_top1_in_subset"):
                        v = float(row[fld])
                        if not math.isfinite(v) or v < 0.0 or v > 1.0:
                            raise ValueError(f"Part A {tkey}.{dom}.{lkey}.{strat}.{fld} out of [0,1]: {v}")
                    validate_tvd_accept_identity(float(row["excluded_tail_mass"]), float(row["max_accept_prob"]), tol=rounded_tol, label=f"Part A {tkey}.{dom}.{lkey}.{strat}")
            for strat in ("prefix", "freq"):
                _check_weighted_comb(eng[lkey][strat], code[lkey][strat], comb[lkey][strat], (("max_accept_prob", 2e-6), ("excluded_tail_mass", 2e-6), ("greedy_top1_in_subset", 2e-6)), f"Part A {tkey}.combined.{lkey}.{strat}")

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
                if not isinstance(row.get("n_positions"), int) or row["n_positions"] <= 0:
                    raise ValueError(f"Part B {vkey}.{obj}.{dom}: bad n_positions")
                for fn in ("tvd", "accept_prob", "expected_accepted_tokens", "greedy_top1_agreement", "eval_ce_nats"):
                    if not math.isfinite(float(row[fn])):
                        raise ValueError(f"Part B {vkey}.{obj}.{dom}.{fn}: non-finite")
                if not (0.0 <= float(row["greedy_top1_agreement"]) <= 1.0):
                    raise ValueError(f"Part B {vkey}.{obj}.{dom}.greedy_top1_agreement out of [0,1]")
                if abs(float(row["expected_accepted_tokens"]) - float(row["accept_prob"])) > 1e-12:
                    raise ValueError(f"Part B {vkey}.{obj}.{dom}: expected_accepted_tokens != accept_prob")
                validate_tvd_accept_identity(float(row["tvd"]), float(row["accept_prob"]), tol=rounded_tol, label=f"Part B {vkey}.{obj}.{dom}")
            _check_weighted_comb(metrics["english"], metrics["code"], metrics["combined"], (("tvd", 2e-6), ("accept_prob", 2e-6), ("greedy_top1_agreement", 2e-6), ("eval_ce_nats", 2e-4)), f"Part B {vkey}.{obj}.combined")

    if receipt.get("verdict") != decide_astra_verdict(part_b, part_a):
        raise ValueError("receipt verdict does not match decide_astra_verdict(part_b, part_a)")


def _make_synthetic_dataset(n_samples: int, dim: int, vocab_size: int, seed: int, teacher_seed: int = 777) -> tuple[list[list[float]], list[list[float]], list[int], list[str]]:
    trng = random.Random(teacher_seed)
    w_true = [[trng.gauss(0.0, 1.4) for _ in range(dim)] for _ in range(vocab_size)]
    rng = random.Random(seed)
    hs, probs, targets, domains = [], [], [], []
    for idx in range(n_samples):
        dom = "english" if (idx % 2 == 0) else "code"
        h = [rng.gauss(0.0, 0.8) for _ in range(dim)]
        h[0] += 1.6 if dom == "code" else -1.4
        h[1] += -1.1 if dom == "code" else 1.3
        logits = [
            sum(w_true[v][d] * h[d] for d in range(dim)) + (2.2 if (dom == "code" and v >= vocab_size // 2) else (2.0 if (dom == "english" and v < vocab_size // 2) else 0.0))
            for v in range(vocab_size)
        ]
        p = softmax_1d(logits, temperature=1.0)
        u, cdf, y = rng.random(), 0.0, vocab_size - 1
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
    train_h: list[list[float]], train_p: list[list[float]], train_y: list[int],
    eval_h: list[list[float]], eval_p: list[list[float]], eval_y: list[int], eval_domains: list[str],
    objective: str, vocab_limit: int, steps: int = 80, lr: float = 0.08, batch_size: int = 32, seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    dim, vocab_size = len(train_h[0]), len(train_p[0])
    active_v = vocab_size if (vocab_limit <= 0 or vocab_limit >= vocab_size) else vocab_limit
    w = [[0.0] * dim for _ in range(active_v)]
    b = [0.0] * active_v
    mw, vw = [[0.0] * dim for _ in range(active_v)], [[0.0] * dim for _ in range(active_v)]
    mb, vb = [0.0] * active_v, [0.0] * active_v
    beta1, beta2, eps, bs = 0.9, 0.999, 1e-8, min(batch_size, len(train_h))

    for step in range(1, steps + 1):
        gw = [[0.0] * dim for _ in range(active_v)]
        gb = [0.0] * active_v
        for _ in range(bs):
            idx = rng.randrange(len(train_h))
            h, p, y = train_h[idx], train_p[idx], train_y[idx]
            q_act = softmax_1d([sum(w[v][d] * h[d] for d in range(dim)) + b[v] for v in range(active_v)])
            gz = [0.0] * active_v
            if objective == "CE_only":
                if y < active_v:
                    gz = [q_act[v] - (1.0 if v == y else 0.0) for v in range(active_v)]
            elif objective == "KL_only":
                pm = sum(p[:active_v])
                if pm > 1e-12:
                    gz = [q_act[v] - (p[v] / pm) for v in range(active_v)]
            elif objective == "Gemma4_TVD":
                signs = [1.0 if q_act[v] > p[v] else (-1.0 if q_act[v] < p[v] else 0.0) for v in range(active_v)]
                qds = sum(q_act[v] * signs[v] for v in range(active_v))
                gz = [0.1 * ((q_act[v] - (1.0 if v == y else 0.0)) if y < active_v else 0.0) + 0.9 * (0.5 * q_act[v] * (signs[v] - qds)) for v in range(active_v)]
            else:
                raise ValueError(f"Unknown objective: {objective}")
            for v, gv in enumerate(gz):
                if gv != 0.0:
                    gb[v] += gv
                    for d in range(dim):
                        gw[v][d] += gv * h[d]
        inv_bs = 1.0 / float(bs)
        step_lr = lr * math.sqrt(1.0 - beta2 ** step) / (1.0 - beta1 ** step)
        for v in range(active_v):
            g_b = gb[v] * inv_bs
            mb[v], vb[v] = beta1 * mb[v] + (1.0 - beta1) * g_b, beta2 * vb[v] + (1.0 - beta2) * (g_b * g_b)
            b[v] -= step_lr * mb[v] / (math.sqrt(vb[v]) + eps)
            for d in range(dim):
                gd = gw[v][d] * inv_bs
                mw[v][d], vw[v][d] = beta1 * mw[v][d] + (1.0 - beta1) * gd, beta2 * vw[v][d] + (1.0 - beta2) * (gd * gd)
                w[v][d] -= step_lr * mw[v][d] / (math.sqrt(vw[v][d]) + eps)

    by_dom = {k: {"tvd": 0.0, "accept": 0.0, "top1": 0.0, "n": 0.0} for k in ("english", "code", "combined")}
    for h, p, dom in zip(eval_h, eval_p, eval_domains):
        la = [sum(w[v][d] * h[d] for d in range(dim)) + b[v] for v in range(active_v)]
        q = softmax_1d(apply_qwen4_vocab_limit_logits(la + [0.0] * (vocab_size - active_v), active_v) if active_v < vocab_size else la)
        tvd, acc = exact_tvd(p, q), speculative_accept_prob(p, q)
        validate_tvd_accept_identity(tvd, acc, tol=1e-9, label="pure_python_eval")
        top1 = 1.0 if max(range(vocab_size), key=lambda i: p[i]) == max(range(vocab_size), key=lambda i: q[i]) else 0.0
        for bucket in (dom, "combined"):
            by_dom[bucket]["tvd"] += tvd
            by_dom[bucket]["accept"] += acc
            by_dom[bucket]["top1"] += top1
            by_dom[bucket]["n"] += 1.0
    out: dict[str, Any] = {}
    for bucket, s in by_dom.items():
        n = max(s["n"], 1.0)
        mt, ma = s["tvd"] / n, s["accept"] / n
        validate_tvd_accept_identity(mt, ma, tol=1e-9, label=f"pure_python_{bucket}")
        out[bucket] = {"n": int(s["n"]), "tvd": mt, "accept_prob": ma, "expected_accepted_tokens": ma, "greedy_top1_agreement": s["top1"] / n}
    return out


def run_offline_mock() -> dict[str, Any]:
    hs_tr, ps_tr, ys_tr, _ = _make_synthetic_dataset(160, 8, 32, 101)
    hs_ev, ps_ev, ys_ev, doms_ev = _make_synthetic_dataset(120, 8, 32, 202)
    counts = Counter(ys_tr)
    pref_ids, freq_ids = set(build_prefix_subset(16, 32)), set(build_freq_subset(counts, 16, 32))

    def _avg(dom: str, ids: set[int]) -> dict[str, float]:
        rows = [vocab_subset_metrics(p, ids) for p, d in zip(ps_ev, doms_ev) if d == dom]
        return {k: sum(r[k] for r in rows) / float(len(rows)) for k in rows[0]}

    part_a = {"T=1.0": {dom: {"16384": {"prefix": _avg(dom, pref_ids), "freq": _avg(dom, freq_ids)}} for dom in ("english", "code")}}
    part_b = {
        vk: {obj: train_linear_drafter_pure_python(hs_tr, ps_tr, ys_tr, hs_ev, ps_ev, ys_ev, doms_ev, obj, vlim, 80, 0.08, 32, 7) for obj in ("CE_only", "KL_only", "Gemma4_TVD")}
        for vk, vlim in (("full_32", 0), ("limit_16", 16))
    }
    return {"mode": "offline_mock", "part_a": part_a, "part_b": part_b, "verdict": decide_astra_verdict(part_b, part_a)}


def _sha256_is_odd(text: str) -> bool:
    return (hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()[0] & 1) == 1


def compute_windows_sha256(windows_by_domain: dict[str, list[list[int]]]) -> str:
    return _canonical_json_sha256({dom: [[int(t) for t in w] for w in windows_by_domain[dom]] for dom in sorted(windows_by_domain)})


def partition_code_contexts_disjoint(code_rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[str], dict[str, int]]:
    seen: set[str] = set()
    train_h: set[str] = set()
    eval_h: set[str] = set()
    train_t: list[str] = []
    eval_t: list[str] = []
    empty_skip = dup_skip = 0
    for row in code_rows:
        norm = str(row.get("context") or "").strip()
        if not norm:
            empty_skip += 1
            continue
        h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen:
            dup_skip += 1
            continue
        seen.add(h)
        if _sha256_is_odd(h):
            eval_h.add(h)
            eval_t.append(norm)
        else:
            train_h.add(h)
            train_t.append(norm)
    if not train_h.isdisjoint(eval_h):
        raise RuntimeError("Code context partition violated train/eval disjointness")
    return train_t, eval_t, {"raw_rows": len(code_rows), "empty_skipped": empty_skip, "unique_contexts": len(seen), "duplicates_skipped": dup_skip, "train_contexts": len(train_t), "eval_contexts": len(eval_t)}


def build_cache_provenance(
    model_config_dict: dict[str, Any], corpora: dict[str, Any], *,
    vocab_size: int, hidden_size: int, seq_len: int, warmup: int,
    train_windows_per_domain: int, eval_windows_per_domain: int, dtype: str = "bfloat16",
) -> dict[str, Any]:
    clean_cfg = {k: v for k, v in model_config_dict.items() if k != "_name_or_path"}
    return {
        "cache_schema_version": "sandrune.mtp_tvd_cache.v1",
        "model_config_sha256": _canonical_json_sha256(clean_cfg),
        "vocab_size": int(vocab_size), "hidden_size": int(hidden_size),
        "seq_len": int(seq_len), "warmup": int(warmup),
        "train_windows_per_domain": int(train_windows_per_domain),
        "eval_windows_per_domain": int(eval_windows_per_domain), "dtype": str(dtype),
        "train_windows_sha256": compute_windows_sha256(corpora["train_windows"]),
        "eval_windows_sha256": compute_windows_sha256(corpora["eval_windows"]),
    }


def validate_cache_payload(cached: Any, expected_provenance: dict[str, Any]) -> None:
    if not isinstance(cached, dict) or not isinstance(cached.get("provenance"), dict):
        raise ValueError("cache payload missing provenance metadata")
    prov = cached["provenance"]
    mismatches = [
        f"missing:{k}" if k not in prov else (f"unexpected:{k}" if k not in expected_provenance else f"{k}({prov[k]!r}!={expected_provenance[k]!r})")
        for k in sorted(set(expected_provenance) | set(prov)) if prov.get(k) != expected_provenance.get(k) or (k not in prov) or (k not in expected_provenance)
    ]
    if mismatches:
        raise ValueError("cache provenance mismatch: " + ", ".join(mismatches))
    pos_pw = int(expected_provenance["seq_len"]) - int(expected_provenance["warmup"]) - 2
    if pos_pw <= 0:
        raise ValueError(f"invalid positions_per_window={pos_pw}")
    eh = int(expected_provenance["hidden_size"])
    for split_name, count_key in (("train_data", "train_windows_per_domain"), ("eval_data", "eval_windows_per_domain")):
        split_obj = cached.get(split_name)
        if not isinstance(split_obj, dict):
            raise ValueError(f"cache missing {split_name} dict")
        er = int(expected_provenance[count_key]) * pos_pw
        for dom in ("english", "code"):
            dom_obj = split_obj.get(dom)
            if not isinstance(dom_obj, dict):
                raise ValueError(f"cache {split_name} missing domain {dom}")
            for tk, exp in (("h_t", (er, eh)), ("h_next", (er, eh)), ("y_next1", (er,)), ("y_next2", (er,))):
                t = dom_obj.get(tk)
                if t is None or not hasattr(t, "shape"):
                    raise ValueError(f"cache {split_name}.{dom}.{tk} missing or has no shape")
                if tuple(int(d) for d in t.shape) != exp:
                    raise ValueError(f"cache {split_name}.{dom}.{tk} shape mismatch: {tuple(int(d) for d in t.shape)} != {exp}")


def _apply_transformers_compat_shims() -> None:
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
        def _crm(config: Any = None, inputs_embeds: Any = None, attention_mask: Any = None, **kwargs: Any) -> Any:
            return None if (attention_mask is None or (attention_mask.ndim == 2 and bool(torch.all(attention_mask == 1)))) else attention_mask
        tm.create_recurrent_attention_mask = _crm
    orig_ccm, orig_swm = tm.create_causal_mask, tm.create_sliding_window_causal_mask
    if "layer_idx" not in inspect.signature(orig_ccm).parameters:
        tm.create_causal_mask = lambda *a, layer_idx=None, **kw: orig_ccm(*a, **kw)
    if "layer_idx" not in inspect.signature(orig_swm).parameters:
        tm.create_sliding_window_causal_mask = lambda *a, layer_idx=None, **kw: orig_swm(*a, **kw)


def _pack_token_windows(token_stream: list[int], window_len: int, n_windows: int, start_offset: int = 0) -> list[list[int]]:
    windows = [token_stream[start_offset + i * window_len : start_offset + (i + 1) * window_len] for i in range(n_windows) if start_offset + (i + 1) * window_len <= len(token_stream)]
    if len(windows) < n_windows:
        raise RuntimeError(f"Insufficient tokens for {n_windows} windows of len {window_len} (got {len(windows)})")
    return windows


def _load_disjoint_corpora(tokenizer: Any, seq_len: int, warmup: int, train_windows_per_domain: int, eval_windows_per_domain: int, vocab_size: int) -> dict[str, Any]:
    from datasets import load_dataset
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    lb2 = load_dataset("zai-org/LongBench-v2", split="train")
    eos = tokenizer.eos_token_id

    def _tok(texts: list[str], max_tokens: int, cap: int = 0) -> list[int]:
        stream: list[int] = []
        for txt in texts:
            if not txt or not txt.strip():
                continue
            stream.extend(tokenizer.encode(txt[:cap] if cap > 0 else txt, add_special_tokens=False))
            if eos is not None:
                stream.append(int(eos))
            if len(stream) >= max_tokens:
                break
        return stream

    need_tr, need_ev = (train_windows_per_domain + 4) * seq_len, (eval_windows_per_domain + 2) * seq_len
    eng_tr = [r["text"] for r in wt_train if r.get("text", "").strip()]
    eng_ev = [r["text"] for r in wt_test if r.get("text", "").strip()]
    code_rows = [r for r in lb2 if "Code" in str(r.get("domain", "")) or "Code" in str(r.get("sub_domain", ""))]
    code_tr, code_ev, dedup_stats = partition_code_contexts_disjoint(code_rows)
    cal_eng, cal_code = _tok(eng_tr, max(1_000_000, need_tr)), _tok(code_tr, max(1_000_000, need_tr), 160_000)
    ev_eng, ev_code = _tok(eng_ev, need_ev), _tok(code_ev, need_ev, 4_000)
    bal = min(len(cal_eng), len(cal_code), 1_000_000)
    eng_c, code_c = Counter(cal_eng[:bal]), Counter(cal_code[:bal])
    return {
        "train_windows": {"english": _pack_token_windows(cal_eng, seq_len, train_windows_per_domain), "code": _pack_token_windows(cal_code, seq_len, train_windows_per_domain)},
        "eval_windows": {"english": _pack_token_windows(ev_eng, seq_len, eval_windows_per_domain), "code": _pack_token_windows(ev_code, seq_len, eval_windows_per_domain)},
        "code_dedup_stats": dedup_stats, "freq_counts_balanced": eng_c + code_c, "freq_counts_english": eng_c, "freq_counts_code": code_c,
        "calibration_tokens_per_domain": bal, "warmup": warmup, "seq_len": seq_len, "vocab_size": vocab_size,
    }


def _extract_hidden_states(model: Any, windows_by_domain: dict[str, list[list[int]]], warmup: int, batch_size: int = 4) -> dict[str, dict[str, Any]]:
    import torch
    extracted: dict[str, dict[str, Any]] = {}
    for dom, windows in windows_by_domain.items():
        ht, hn, y1, y2 = [], [], [], []
        for i in range(0, len(windows), batch_size):
            x = torch.tensor(windows[i : i + batch_size], dtype=torch.long)
            with torch.no_grad():
                hs = model.model(x, use_cache=False).last_hidden_state.cpu()
            end_t = hs.shape[1] - 2
            ht.append(hs[:, warmup:end_t, :].reshape(-1, hs.shape[-1]).contiguous())
            hn.append(hs[:, warmup + 1 : end_t + 1, :].reshape(-1, hs.shape[-1]).contiguous())
            y1.append(x[:, warmup + 1 : end_t + 1].reshape(-1).contiguous())
            y2.append(x[:, warmup + 2 : end_t + 2].reshape(-1).contiguous())
        extracted[dom] = {"h_t": torch.cat(ht, 0), "h_next": torch.cat(hn, 0), "y_next1": torch.cat(y1, 0), "y_next2": torch.cat(y2, 0)}
    return extracted


def _run_part_a_audit(lm_head_weight: Any, eval_data: dict[str, dict[str, Any]], freq_counts: Counter[int], vocab_limits: tuple[int, ...], temperatures: tuple[float, ...]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    vocab_size = int(lm_head_weight.shape[0])
    w_f32 = lm_head_weight.detach().float()
    masks: dict[int, dict[str, torch.Tensor]] = {}
    for lim in vocab_limits:
        if lim < vocab_size:
            pm = torch.zeros(vocab_size, dtype=torch.bool)
            pm[:lim] = True
            fm = torch.zeros(vocab_size, dtype=torch.bool)
            fm[torch.tensor(build_freq_subset(freq_counts, lim, vocab_size), dtype=torch.long)] = True
            masks[lim] = {"prefix": pm, "freq": fm}
    results: dict[str, Any] = {}
    for temp in temperatures:
        tkey = f"T={temp:.1f}"
        results[tkey] = {}
        totals: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        counts: dict[str, int] = {}
        for dom in ("english", "code"):
            h_t = eval_data[dom]["h_t"].float()
            n_pos = int(h_t.shape[0])
            if n_pos <= 0:
                raise ValueError(f"part_a.{tkey}.{dom}: empty eval_data")
            counts[dom] = n_pos
            acc = {str(lim): {"prefix": {"mass": 0.0, "top1": 0.0}, "freq": {"mass": 0.0, "top1": 0.0}} for lim in masks}
            acc["full"] = {"prefix": {"mass": float(n_pos), "top1": float(n_pos)}, "freq": {"mass": float(n_pos), "top1": float(n_pos)}}
            with torch.no_grad():
                for st in range(0, n_pos, 128):
                    hc = h_t[st : st + 128]
                    logits = F.linear(hc, w_f32).to(torch.float64) / (float(temp) if temp != 1.0 else 1.0)
                    probs = F.softmax(logits, dim=-1)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                    if not (bool(torch.isfinite(hc).all().item()) and bool(torch.isfinite(logits).all().item()) and bool(torch.isfinite(probs).all().item())):
                        raise ValueError(f"part_a.{tkey}.{dom}: non-finite tensor")
                    top1 = logits.argmax(dim=-1)
                    for lim, mp in masks.items():
                        for strat in ("prefix", "freq"):
                            acc[str(lim)][strat]["mass"] += float(probs[:, mp[strat]].sum().item())
                            acc[str(lim)][strat]["top1"] += float(mp[strat][top1].sum().item())
            totals[dom] = acc
            results[tkey][dom] = {
                lk: {
                    st: {
                        "n_positions": n_pos,
                        "max_accept_prob": r[1],
                        "excluded_tail_mass": r[0],
                        "greedy_top1_in_subset": round(_clamp_unit_metric(s["top1"] / float(n_pos), f"part_a.{tkey}.{dom}.{lk}.{st}.top1"), 6),
                    }
                    for st, s in strats.items()
                    for mm in (_clamp_unit_metric(s["mass"] / float(n_pos), f"part_a.{tkey}.{dom}.{lk}.{st}.mass"),)
                    for r in (_round_and_validate_pair(1.0 - mm, mm, f"part_a.{tkey}.{dom}.{lk}.{st}"),)
                }
                for lk, strats in acc.items()
            }
        n_tot = counts["english"] + counts["code"]
        results[tkey]["combined"] = {
            lk: {
                st: {
                    "n_positions": n_tot,
                    "max_accept_prob": r[1],
                    "excluded_tail_mass": r[0],
                    "greedy_top1_in_subset": round(_clamp_unit_metric((totals["english"][lk][st]["top1"] + totals["code"][lk][st]["top1"]) / float(n_tot), f"part_a.{tkey}.combined.{lk}.{st}.top1"), 6),
                }
                for st in ("prefix", "freq")
                for mm in (_clamp_unit_metric((totals["english"][lk][st]["mass"] + totals["code"][lk][st]["mass"]) / float(n_tot), f"part_a.{tkey}.combined.{lk}.{st}.mass"),)
                for r in (_round_and_validate_pair(1.0 - mm, mm, f"part_a.{tkey}.combined.{lk}.{st}"),)
            }
            for lk in totals["english"]
        }
    return results


def _train_and_eval_mtp_adapter(
    lm_head_weight: Any, train_data: dict[str, dict[str, Any]], eval_data: dict[str, dict[str, Any]],
    objective: str, vocab_limit: int, *, rank: int = 256, steps: int = 160, batch_size: int = 128, lr: float = 3e-4, seed: int = 42,
) -> dict[str, Any]:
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
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    tr_h = torch.cat([train_data["english"]["h_t"], train_data["code"]["h_t"]], 0).float()
    tr_hn = torch.cat([train_data["english"]["h_next"], train_data["code"]["h_next"]], 0).float()
    tr_y2 = torch.cat([train_data["english"]["y_next2"], train_data["code"]["y_next2"]], 0)
    gen = torch.Generator().manual_seed(seed)
    adapter.train()
    last_loss = 0.0
    for _ in range(steps):
        perm = torch.randint(0, int(tr_h.shape[0]), (batch_size,), generator=gen)
        hb, hnb, yb = tr_h[perm], tr_hn[perm], tr_y2[perm]
        with torch.no_grad():
            p_full = F.softmax(F.linear(hnb, w_full), dim=-1)
        q_logits_act = F.linear(adapter(hb), w_act)
        q_logp = F.log_softmax(q_logits_act, dim=-1)
        in_mask = yb < active_v
        l_ce = F.nll_loss(q_logp[in_mask], yb[in_mask]) if (active_v < vocab_size and bool(in_mask.any())) else (q_logits_act.sum() * 0.0 if active_v < vocab_size else F.nll_loss(q_logp, yb))
        if objective == "CE_only":
            loss = l_ce
        elif objective == "KL_only":
            p_act = p_full[:, :active_v]
            loss = F.kl_div(q_logp, p_act / p_act.sum(dim=-1, keepdim=True).clamp_min(1e-12) if active_v < vocab_size else p_act, reduction="batchmean")
        elif objective == "Gemma4_TVD":
            p_act = p_full[:, :active_v]
            tail = 0.5 * (1.0 - p_act.sum(dim=-1)) if active_v < vocab_size else 0.0
            loss = 0.1 * l_ce + 0.9 * (0.5 * (p_act - q_logp.exp()).abs().sum(dim=-1) + tail).mean()
        else:
            raise ValueError(f"Unknown objective: {objective}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    adapter.eval()
    eval_metrics: dict[str, Any] = {"adapter_params": sum(p.numel() for p in adapter.parameters()), "steps": steps, "batch_size": batch_size, "vocab_limit": active_v, "final_train_loss": round(last_loss, 6)}
    comb = [0.0, 0.0, 0.0, 0.0, 0]
    with torch.no_grad():
        for dom in ("english", "code"):
            eh, ehn, ey2 = eval_data[dom]["h_t"].float(), eval_data[dom]["h_next"].float(), eval_data[dom]["y_next2"]
            n_ev = int(eh.shape[0])
            st_tvd = st_acc = st_top1 = st_ce = 0.0
            for st in range(0, n_ev, 128):
                hb, hnb, yb = eh[st : st + 128], ehn[st : st + 128], ey2[st : st + 128]
                p_logits = F.linear(hnb, w_full).to(torch.float64)
                p_full = F.softmax(p_logits, dim=-1)
                p_full = p_full / p_full.sum(dim=-1, keepdim=True)
                q_logits = apply_qwen4_vocab_limit_logits_torch(F.linear(adapter(hb), w_act), vocab_size, QWEN4_LOGIT_BIAS)
                q_full = F.softmax(q_logits, dim=-1)
                q_full = q_full / q_full.sum(dim=-1, keepdim=True)
                if not all(bool(torch.isfinite(x).all().item()) for x in (hb, hnb, p_logits, q_logits, p_full, q_full)):
                    raise ValueError(f"part_b.{active_v}.{objective}.{dom}: non-finite tensor")
                tvd_v = 0.5 * (p_full - q_full).abs().sum(dim=-1)
                acc_v = torch.minimum(p_full, q_full).sum(dim=-1)
                res = float((tvd_v + acc_v - 1.0).abs().max().item())
                if not math.isfinite(res) or res > 1e-9:
                    raise RuntimeError(f"Float64 TVD + accept identity gate failed ({dom}:{objective}): max_res={res}")
                st_tvd += float(tvd_v.sum().item())
                st_acc += float(acc_v.sum().item())
                st_top1 += float((p_logits.argmax(-1) == q_logits.argmax(-1)).to(torch.float64).sum().item())
                st_ce += float((-torch.log(q_full.gather(1, yb.unsqueeze(1)).squeeze(1).clamp_min(1e-12))).sum().item())
            rt, ra = _round_and_validate_pair(st_tvd / n_ev, st_acc / n_ev, f"part_b.{active_v}.{objective}.{dom}")
            eval_metrics[dom] = {"n_positions": n_ev, "tvd": rt, "accept_prob": ra, "expected_accepted_tokens": ra, "greedy_top1_agreement": round(st_top1 / n_ev, 6), "eval_ce_nats": round(st_ce / n_ev, 4)}
            comb = [comb[0] + st_tvd, comb[1] + st_acc, comb[2] + st_top1, comb[3] + st_ce, comb[4] + n_ev]
    ct, ca = _round_and_validate_pair(comb[0] / comb[4], comb[1] / comb[4], f"part_b.{active_v}.{objective}.combined")
    eval_metrics["combined"] = {"n_positions": comb[4], "tvd": ct, "accept_prob": ca, "expected_accepted_tokens": ca, "greedy_top1_agreement": round(comb[2] / comb[4], 6), "eval_ce_nats": round(comb[3] / comb[4], 4)}
    return eval_metrics


def run_full_audit(args: argparse.Namespace) -> dict[str, Any]:
    _apply_transformers_compat_shims()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_dir = Path(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vocab_size, hidden_size = int(model.lm_head.weight.shape[0]), int(model.lm_head.weight.shape[1])
    corpora = _load_disjoint_corpora(tokenizer, args.seq_len, args.warmup, args.train_windows_per_domain, args.eval_windows_per_domain, vocab_size)
    exp_prov = build_cache_provenance(model.config.to_dict(), corpora, vocab_size=vocab_size, hidden_size=hidden_size, seq_len=args.seq_len, warmup=args.warmup, train_windows_per_domain=args.train_windows_per_domain, eval_windows_per_domain=args.eval_windows_per_domain)
    cache_file = Path(args.cache_file) if args.cache_file else None
    if cache_file and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        validate_cache_payload(cached, exp_prov)
        train_data, eval_data = cached["train_data"], cached["eval_data"]
    else:
        train_data = _extract_hidden_states(model, corpora["train_windows"], args.warmup, args.extract_batch_size)
        eval_data = _extract_hidden_states(model, corpora["eval_windows"], args.warmup, args.extract_batch_size)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"provenance": exp_prov, "train_data": train_data, "eval_data": eval_data}, cache_file)
    lm_head_weight = model.lm_head.weight.detach().clone()
    del model
    part_a = _run_part_a_audit(lm_head_weight, eval_data, corpora["freq_counts_balanced"], DEFAULT_VOCAB_LIMITS, DEFAULT_TEMPERATURES)
    restricted = [int(x.strip()) for x in str(args.restricted_vocabs).split(",") if x.strip()]
    part_b = {
        vk: {obj: _train_and_eval_mtp_adapter(lm_head_weight, train_data, eval_data, obj, vlim, rank=args.rank, steps=args.steps, batch_size=args.train_batch_size, lr=args.lr, seed=args.seed) for obj in ("CE_only", "KL_only", "Gemma4_TVD")}
        for vk, vlim in [("full", 0)] + [(f"prefix_{m}", m) for m in restricted]
    }
    n_ee, n_ec = int(eval_data["english"]["h_t"].shape[0]), int(eval_data["code"]["h_t"].shape[0])
    n_te, n_tc = int(train_data["english"]["h_t"].shape[0]), int(train_data["code"]["h_t"].shape[0])
    receipt = {
        "schema_version": "sandrune.mtp_tvd_audit.v1",
        "prototype": "prototype_8_gemma4_mtp_tvd_vocab_tail",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"family": "LFM3-1.7B-Base", "vocab_size": vocab_size, "hidden_size": hidden_size, "dtype": "bfloat16_backbone_float32_head"},
        "design": {
            "sandrune_vocab_limit_semantics": "src/models/qwen4exp.cpp: prefix [0..M-1] with +1000.0f bias, zero-pad [M..V-1]",
            "corpora": {"english_train": "Salesforce/wikitext:wikitext-2-raw-v1:train", "english_eval": "Salesforce/wikitext:wikitext-2-raw-v1:test", "code_train": "zai-org/LongBench-v2:Code_repo_QA:dedup_ctx_even_sha256", "code_eval": "zai-org/LongBench-v2:Code_repo_QA:dedup_ctx_odd_sha256"},
            "code_dedup_stats": corpora["code_dedup_stats"],
            "split_fingerprints": {"train_windows_sha256": exp_prov["train_windows_sha256"], "eval_windows_sha256": exp_prov["eval_windows_sha256"]},
            "eval_positions": {"english": n_ee, "code": n_ec, "total": n_ee + n_ec},
            "train_positions": {"english": n_te, "code": n_tc, "total": n_te + n_tc},
            "calibration_tokens_per_domain": corpora["calibration_tokens_per_domain"],
            "seq_len": args.seq_len, "warmup_tokens": args.warmup, "adapter_rank": args.rank,
            "optimizer_steps": args.steps, "train_batch_size": args.train_batch_size, "learning_rate": args.lr, "seed": args.seed,
        },
        "part_a_vocab_tail_ceiling": part_a, "part_b_mtp_distillation": part_b, "verdict": decide_astra_verdict(part_b, part_a),
    }
    validate_receipt_consistency(receipt)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Sandrune Gemma4 TVD & QWEN4_MTP_VOCAB_LIMIT audit")
    ap.add_argument("--offline-mock", action="store_true")
    ap.add_argument("--run-audit", action="store_true")
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--cache-file", type=str, default="")
    ap.add_argument("--output", type=str, default="")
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
        print(serialize_json_strict(run_offline_mock()))
        return 0
    if args.run_audit:
        if not args.model_path:
            ap.error("--model-path is required with --run-audit")
        payload = serialize_json_strict(run_full_audit(args)) + "\n"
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
