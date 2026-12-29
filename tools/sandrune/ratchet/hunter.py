#!/usr/bin/env python3
"""Off-Peak Autonomous Multiplier Hunter, Critical-Path DAG & Synergy Engine.

Closes Astra M10 and implements 10x Upgrades #3, #4, and #9:
  - Counterfactual Critical-Path DAG rejecting non-finite/negative/bool inputs.
  - Hardware-scoped constrained interaction design with canonicalized factor
    values encoding verified FALSIFICATIONS.md collisions (incl. Honeykrisp
    IQ2_XS MMID_BATCH, RDNA2 IQ2_XS sdot4, DSpark <100 GB/s, Q4 KV + draft).
  - Pairwise interaction estimator that explicitly reports invalid trials
    rather than silently skipping NaN/bad repeats.
  - Smith's-rule verification scheduler that NEVER drops mandatory checks
    during PR preemption and validates positive finite costs and catch rates.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

SCHEMA = "sandrune.ratchet.hunter.v1"


def _require_nonneg_finite(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be non-negative finite non-bool float, got {v!r}")
    fv = float(v)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be non-negative finite non-bool float, got {v!r}")
    return fv


def _require_pos_finite(name: str, v: Any) -> float:
    fv = _require_nonneg_finite(name, v)
    if fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return fv


def _canon_str(v: Any) -> str:
    return str(v).strip().lower() if v is not None else ""


def _canon_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) != 0.0
    return False


def rank_counterfactual_critical_path(
    stages: Sequence[dict[str, Any]],
    *,
    accepted_tokens_per_step: float = 1.0,
) -> dict[str, Any]:
    """Rank bottlenecks by true recoverable delta_T_critical = T_obs - T_counterfactual."""
    tok_per_step = _require_pos_finite("accepted_tokens_per_step", accepted_tokens_per_step)
    if not stages:
        raise ValueError("stages must be non-empty")

    obs_map: dict[str, float] = {}
    cf_vals: dict[str, float] = {}
    weights: dict[str, float] = {}
    for idx, st in enumerate(stages):
        nm = str(st.get("name", "")).strip()
        if not nm:
            raise ValueError(f"stages[{idx}].name must be non-empty")
        if nm in obs_map:
            raise ValueError(f"duplicate stage name: {nm!r}")
        obs_map[nm] = _require_nonneg_finite(f"stages[{nm}].observed_ms", st.get("observed_ms"))
        cf_vals[nm] = _require_nonneg_finite(f"stages[{nm}].counterfactual_ms", st.get("counterfactual_ms"))
        weights[nm] = _require_nonneg_finite(f"stages[{nm}].workload_weight", st.get("workload_weight", 1.0))

    def _total_step_ms(ms_map: dict[str, float]) -> float:
        groups: dict[str, list[float]] = {}
        serial_total = 0.0
        for st in stages:
            nm = str(st["name"]).strip()
            val = ms_map[nm]
            grp = st.get("overlap_group")
            if grp:
                groups.setdefault(str(grp), []).append(val)
            else:
                serial_total += val
        return serial_total + sum(max(vs) for vs in groups.values())

    t_obs = _total_step_ms(obs_map)
    ranked: list[dict[str, Any]] = []
    for st in stages:
        nm = str(st["name"]).strip()
        cf_val = cf_vals[nm]
        weight = weights[nm]
        cf_map = dict(obs_map)
        cf_map[nm] = cf_val
        t_cf = _total_step_ms(cf_map)
        delta_ms = max(0.0, t_obs - t_cf)
        ms_per_tok = delta_ms / tok_per_step
        ranked.append({
            "name": nm,
            "observed_ms": obs_map[nm],
            "counterfactual_ms": cf_val,
            "delta_critical_ms": round(delta_ms, 4),
            "recoverable_ms_per_accepted_tok": round(ms_per_tok, 4),
            "weighted_priority": round(ms_per_tok * weight, 4),
            "on_critical_path": delta_ms > 0.0,
        })
    ranked.sort(key=lambda r: r["weighted_priority"], reverse=True)
    return {
        "schema": SCHEMA,
        "observed_step_ms": round(t_obs, 4),
        "ranked_targets": ranked,
    }


def generate_constrained_interaction_design(
    factors: dict[str, Sequence[Any]],
    *,
    bw_gbs: float = 120.0,
    is_moe: bool = False,
    device_arch: str = "",
) -> dict[str, Any]:
    """Generate a constrained interaction grid pruning hardware-scoped FALSIFICATIONS.md collisions."""
    bw = _require_pos_finite("bw_gbs", bw_gbs)
    if type(is_moe) is not bool:
        raise ValueError(f"is_moe must be bool, got {is_moe!r}")
    arch = _canon_str(device_arch)

    names = sorted(factors.keys())
    levels = [list(factors[k]) for k in names]
    if not names or any(len(lv) == 0 for lv in levels):
        raise ValueError("factors must be non-empty with non-empty level lists")

    admitted: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    for combo in itertools.product(*levels):
        cfg = dict(zip(names, combo))
        canon = {_canon_str(k): v for k, v in cfg.items()}
        kv_type = _canon_str(canon.get("kv_type"))
        drafter = _canon_str(canon.get("drafter"))
        quant = _canon_str(canon.get("quant"))
        cfg_arch = _canon_str(canon.get("device_arch") or canon.get("backend") or arch)
        draft_n_max = int(canon.get("draft_n_max", 0)) if canon.get("draft_n_max") is not None else 0
        mmid_batch = _canon_bool(canon.get("mmid_batch", False))
        sdot4 = _canon_bool(canon.get("sdot4", False))
        iq4_sb4 = _canon_bool(canon.get("iq4_nl_sb4", False))

        reason = None
        if kv_type == "q4_0" and draft_n_max > 0:
            reason = "FALSIFIED_COLLISION: q4_0 KV broke early EOS stop with speculative drafting"
        elif is_moe and draft_n_max > 3:
            reason = "FALSIFIED_COLLISION: MoE draft_n_max > 3 amplifies active expert DRAM reads"
        elif is_moe and bw < 100.0 and drafter == "dspark":
            reason = "FALSIFIED_COLLISION: DSpark on <100 GB/s looped MoE regresses decode across all tasks"
        elif ("honeykrisp" in cfg_arch or "agx" in cfg_arch or "m1" in cfg_arch) and mmid_batch and quant in ("iq1_m", "iq2_xxs", "iq2_xs", "iq2_s"):
            reason = "FALSIFIED_COLLISION: Honeykrisp MMID_BATCH on IQ1_M/IQ2_* regresses 1.84x (FALSIFICATIONS.md:54)"
        elif ("rdna2" in cfg_arch or "vangogh" in cfg_arch or "steamdeck" in cfg_arch) and sdot4 and quant == "iq2_xs":
            reason = "FALSIFIED_COLLISION: RDNA2 IQ2_XS Q8_1 sdot4 regresses live tg64 by -12.9%"
        elif ("honeykrisp" in cfg_arch or "agx" in cfg_arch or "m1" in cfg_arch) and iq4_sb4 and quant == "iq4_nl":
            reason = "FALSIFIED_COLLISION: Honeykrisp IQ4_NL_SB4 default-on regresses tg64/tg128 (-1.66%..-4.9%)"

        if reason:
            pruned.append({"config": cfg, "reason": reason})
        else:
            admitted.append(cfg)
    return {
        "schema": SCHEMA,
        "factors": names,
        "total_combinations": len(admitted) + len(pruned),
        "admitted_count": len(admitted),
        "pruned_count": len(pruned),
        "admitted": admitted,
        "pruned": pruned,
    }


def estimate_pairwise_interactions(
    trials: Sequence[dict[str, Any]],
    factor_a: str,
    factor_b: str,
    *,
    low_a: Any,
    high_a: Any,
    low_b: Any,
    high_b: Any,
    metric_key: str = "step_ms",
) -> dict[str, Any]:
    """Estimate main effects and pairwise interaction I_AB from a 2x2 factorial slice."""
    buckets: dict[tuple[int, int], list[float]] = {(0, 0): [], (1, 0): [], (0, 1): [], (1, 1): []}
    invalid_trials: list[dict[str, Any]] = []
    for idx, tr in enumerate(trials):
        if not isinstance(tr, dict):
            invalid_trials.append({"index": idx, "reason": "trial_not_dict"})
            continue
        va, vb = tr.get(factor_a), tr.get(factor_b)
        ia = 0 if va == low_a else (1 if va == high_a else -1)
        ib = 0 if vb == low_b else (1 if vb == high_b else -1)
        if ia < 0 or ib < 0:
            continue
        val = tr.get(metric_key)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            invalid_trials.append({"index": idx, "cell": [ia, ib], "value": repr(val)})
            continue
        buckets[(ia, ib)].append(math.log(float(val)))

    if invalid_trials:
        return {
            "ok": False,
            "reason": f"invalid or non-finite trial measurement(s): {len(invalid_trials)}",
            "invalid_trials": invalid_trials,
        }
    if any(not vs for vs in buckets.values()):
        return {"ok": False, "reason": "incomplete 2x2 factorial cells", "invalid_trials": []}

    means = {k: sum(vs) / len(vs) for k, vs in buckets.items()}
    main_a = 0.5 * ((means[(1, 0)] - means[(0, 0)]) + (means[(1, 1)] - means[(0, 1)]))
    main_b = 0.5 * ((means[(0, 1)] - means[(0, 0)]) + (means[(1, 1)] - means[(1, 0)]))
    i_ab = means[(1, 1)] - means[(1, 0)] - means[(0, 1)] + means[(0, 0)]
    return {
        "ok": True,
        "factor_a": factor_a,
        "factor_b": factor_b,
        "main_effect_a_log": round(main_a, 6),
        "main_effect_b_log": round(main_b, 6),
        "interaction_i_ab_log": round(i_ab, 6),
        "classification": "cannibalizing" if i_ab > 0.03 else ("synergistic" if i_ab < -0.03 else "independent"),
        "invalid_trials": [],
    }


def schedule_verification_plan(
    checks: Sequence[dict[str, Any]],
    *,
    pr_queue_nonempty: bool = False,
) -> dict[str, Any]:
    """Order verification checks by Smith's rule (catch_rate / expected_s) without dropping mandatory checks."""
    if type(pr_queue_nonempty) is not bool:
        raise ValueError(f"pr_queue_nonempty must be bool, got {pr_queue_nonempty!r}")

    scored: list[dict[str, Any]] = []
    deferred_hunter: list[str] = []
    for idx, chk in enumerate(checks):
        cid = str(chk.get("check_id", "")).strip()
        if not cid:
            raise ValueError(f"checks[{idx}].check_id must be non-empty")
        raw_hunter = chk.get("is_hunter", False)
        raw_mandatory = chk.get("mandatory", True)
        if type(raw_hunter) is not bool:
            raise ValueError(f"checks[{cid}].is_hunter must be bool, got {raw_hunter!r}")
        if type(raw_mandatory) is not bool:
            raise ValueError(f"checks[{cid}].mandatory must be bool, got {raw_mandatory!r}")

        dur = _require_pos_finite(f"checks[{cid}].expected_seconds", chk.get("expected_seconds", 10.0))
        det = _require_nonneg_finite(f"checks[{cid}].historical_catch_rate", chk.get("historical_catch_rate", 0.1))
        if det > 1.0:
            raise ValueError(f"checks[{cid}].historical_catch_rate must be in [0, 1], got {det!r}")

        # Only non-mandatory off-peak hunter tasks may be preempted when a PR is queued.
        if raw_hunter and (not raw_mandatory) and pr_queue_nonempty:
            deferred_hunter.append(cid)
            continue

        eff_det = max(0.001, det)
        priority = (1000.0 if raw_mandatory else 0.0) + (eff_det / dur)
        scored.append({
            "check_id": cid,
            "mandatory": raw_mandatory,
            "is_hunter": raw_hunter,
            "expected_seconds": dur,
            "historical_catch_rate": det,
            "score": round(priority, 6),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return {
        "schema": SCHEMA,
        "ordered_checks": scored,
        "preempted_hunter_jobs": deferred_hunter,
        "total_expected_seconds": round(sum(c["expected_seconds"] for c in scored), 2),
    }
