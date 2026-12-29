#!/usr/bin/env python3
"""Longitudinal EWMA/CUSUM Change-Point Detection & Causal Localization (Closes Astra M9).

Catches gradual sub-threshold performance decay across consecutive PRs (e.g.,
boiling-frog -0.6% creep) with strict parameter/observation validation,
per-alert captured start indices (preventing reversed bisect ranges), and
explicit source-identity requirements for causal layer attribution.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

SCHEMA = "sandrune.ratchet.longitudinal.v1"


def _require_finite_float(name: str, v: Any, *, min_val: float | None = None, gt_zero: bool = False, max_val: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be finite non-bool float, got {v!r}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite non-bool float, got {v!r}")
    if gt_zero and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {v!r}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {v!r}")
    return fv


def detect_cusum_ewma_drift(
    series: Sequence[dict[str, Any]],
    *,
    higher_is_better: bool = True,
    baseline_window: int = 5,
    slack_sigma: float = 0.5,
    cusum_threshold_sigma: float = 4.0,
    ewma_lambda: float = 0.3,
    ewma_limit_sigma: float = 3.0,
) -> dict[str, Any]:
    """Run one-sided degradation CUSUM and EWMA over longitudinal commit observations.

    Each entry in `series` must have {"commit": str, "value": float}.
    """
    if type(higher_is_better) is not bool:
        raise ValueError(f"higher_is_better must be bool, got {higher_is_better!r}")
    if type(baseline_window) is not int or baseline_window < 2:
        raise ValueError(f"baseline_window must be exact int >= 2, got {baseline_window!r}")
    slack = _require_finite_float("slack_sigma", slack_sigma, min_val=0.0)
    cusum_th = _require_finite_float("cusum_threshold_sigma", cusum_threshold_sigma, gt_zero=True)
    lam = _require_finite_float("ewma_lambda", ewma_lambda, gt_zero=True, max_val=1.0)
    ewma_lim = _require_finite_float("ewma_limit_sigma", ewma_limit_sigma, gt_zero=True)

    # Always validate observations even when series is short.
    vals: list[float] = []
    commits: list[str] = []
    for idx, item in enumerate(series):
        if not isinstance(item, dict):
            raise ValueError(f"series[{idx}] must be a dict")
        v = _require_finite_float(f"series[{idx}].value", item.get("value"), gt_zero=True)
        vals.append(v)
        commits.append(str(item.get("commit", f"idx-{idx}")))

    if len(vals) < baseline_window + 1:
        return {"schema": SCHEMA, "status": "INSUFFICIENT_HISTORY", "degradation_detected": False, "alerts": []}

    logs = [math.log(v) if higher_is_better else -math.log(v) for v in vals]
    base = logs[:baseline_window]
    mu = sum(base) / len(base)
    var = sum((x - mu) ** 2 for x in base) / max(1, len(base) - 1)
    sigma = max(math.sqrt(var), 0.0025)

    cusum_neg = 0.0
    ewma = mu
    alerts: list[dict[str, Any]] = []
    current_excursion_start: int | None = None

    for idx in range(baseline_window, len(logs)):
        z = (logs[idx] - mu) / sigma
        cusum_neg = max(0.0, cusum_neg - z - slack)
        ewma = lam * logs[idx] + (1.0 - lam) * ewma
        ewma_sd = sigma * math.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * (idx - baseline_window + 1))))
        ewma_z = (ewma - mu) / max(ewma_sd, 1e-12)

        if cusum_neg > 0.0 and current_excursion_start is None:
            current_excursion_start = idx
        elif cusum_neg == 0.0:
            current_excursion_start = None

        if cusum_neg >= cusum_th or ewma_z <= -ewma_lim:
            start_idx = current_excursion_start if (current_excursion_start is not None and current_excursion_start <= idx) else idx
            alerts.append({
                "index": idx,
                "commit": commits[idx],
                "value": vals[idx],
                "cusum_neg_sigma": round(cusum_neg, 3),
                "ewma_z": round(ewma_z, 3),
                "suspect_start_index": start_idx,
                "suspect_start_commit": commits[start_idx],
            })

    suspect_range = None
    if alerts:
        first_alert = alerts[0]
        start_idx = int(first_alert["suspect_start_index"])
        good_idx = max(0, min(start_idx - 1, int(first_alert["index"]) - 1))
        suspect_range = {
            "last_known_good_index": good_idx,
            "first_alert_index": int(first_alert["index"]),
            "last_known_good": commits[good_idx],
            "first_alert_commit": first_alert["commit"],
            "bisect_cmd": f"git bisect start {first_alert['commit']} {commits[good_idx]}",
        }

    return {
        "schema": SCHEMA,
        "status": "DEGRADATION_DETECTED" if alerts else "STABLE",
        "degradation_detected": bool(alerts),
        "baseline_mean": round(math.exp(mu) if higher_is_better else math.exp(-mu), 4),
        "baseline_log_sigma": round(sigma, 6),
        "alerts": alerts,
        "suspect_range": suspect_range,
    }


def _nonempty_str(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def localize_causal_layer(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Classify the primary causal layer between pre-change and post-change artifacts."""
    evidence: list[str] = []
    b_src = _nonempty_str(before.get("source_tree_sha"))
    a_src = _nonempty_str(after.get("source_tree_sha"))
    driver_changed = (
        before.get("driver_fingerprint") != after.get("driver_fingerprint")
        or before.get("toolchain_fingerprint") != after.get("toolchain_fingerprint")
    )
    if driver_changed:
        if b_src is not None and a_src is not None and b_src == a_src:
            return {
                "cause": "DRIVER_OR_TOOLCHAIN",
                "evidence": ["verified identical source_tree_sha with changed driver or toolchain fingerprint"],
            }
        if b_src is None or a_src is None:
            evidence.append("driver/toolchain changed but source_tree_sha missing (cannot attribute solely to driver)")
        else:
            evidence.append("driver/toolchain also changed alongside source")

    if int(after.get("submit_count", 0)) > int(before.get("submit_count", 0)) or int(after.get("cont_copy_count", 0)) > int(before.get("cont_copy_count", 0)):
        evidence.append(
            f"dispatch/graph change: submits {before.get('submit_count')}->{after.get('submit_count')}, copies {before.get('cont_copy_count')}->{after.get('cont_copy_count')}"
        )
        return {"cause": "DISPATCH_OR_FUSION", "evidence": evidence}

    b_isa = _nonempty_str(before.get("isa_sha256"))
    a_isa = _nonempty_str(after.get("isa_sha256"))
    if (b_isa is not None and a_isa is not None and b_isa != a_isa) or int(after.get("spill_count", 0)) > int(before.get("spill_count", 0)):
        evidence.append(
            f"shader/ISA change: spills {before.get('spill_count')}->{after.get('spill_count')}"
        )
        return {"cause": "SOURCE_KERNEL", "evidence": evidence}

    if float(after.get("max_temp_c", 0.0)) - float(before.get("max_temp_c", 0.0)) >= 8.0:
        evidence.append(f"thermal jump: {before.get('max_temp_c')}C -> {after.get('max_temp_c')}C")
        return {"cause": "THERMAL_OR_ENV", "evidence": evidence}

    return {"cause": "UNDETERMINED_NEEDS_BISECT", "evidence": evidence or ["no single layer delta isolated"]}
