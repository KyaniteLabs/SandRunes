#!/usr/bin/env python3
"""Trusted Evidence Compiler for SandRunes monotonic ratchet promotion gates.

Strict fail-closed replacement for caller-trusted summary validation:
  - Requires a complete, typed, independently supplied expected-cell manifest
    binding commits, cell identity (device/backend/model/quant/metric/direction),
    quality track, minimum executable coverage, and EOS/token parity policy.
  - Requires positive, finite, non-bool raw observations for every arm.
  - Recomputes direction-normalized paired log-ratio statistics (combined
    Wilcoxon + sign-test non-inferiority IUT + full 2*m Holm regression and
    promotion families) directly from raw observations.
  - Rejects unknown fields, duplicate cell IDs, out-of-domain quality metrics,
    contradictory caller verdicts, and unverified/missing telemetry.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import roofline_ceiling  # noqa: E402
import stat_bench  # noqa: E402

SCHEMA = "sandrune.ratchet.evidence.v1"
MANIFEST_SCHEMA = "sandrune.ratchet.manifest.v1"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_MANIFEST_KEYS = frozenset({
    "schema", "expected_candidate_commit", "expected_parent_commit", "expected_hwm_commit",
    "required_cells",
})
ALLOWED_MANIFEST_CELL_KEYS = frozenset({
    "cell_id", "device_id", "backend", "model_id", "model_sha256", "quant", "metric",
    "higher_is_better", "quality_track", "min_executables", "require_eos_parity",
    "expected_eos_tokens", "expected_greedy_token_sha256",
})
ALLOWED_BUNDLE_KEYS = frozenset({
    "schema", "epoch_id", "candidate_commit", "parent_commit", "hwm_commit",
    "driver_fingerprint", "toolchain_fingerprint", "cells",
})
ALLOWED_CELL_KEYS = frozenset({
    "cell_id", "device_id", "backend", "model_id", "model_sha256", "quant",
    "metric", "higher_is_better", "raw_arms", "telemetry", "quality",
    "claimed_geomean_speedup", "claimed_verdict",
})
ALLOWED_TELEMETRY_KEYS = frozenset({
    "measurement_status", "executables_expected", "executables_observed",
    "spill_count", "stack_bytes", "reg_count", "uma_dup_pages",
})
ALLOWED_QUALITY_KEYS = frozenset({
    "track", "kld", "ppl_delta_pct", "niah", "eos_tokens_expected", "eos_tokens_observed",
    "greedy_token_sha256", "expected_greedy_token_sha256",
})
VALID_TELEMETRY_STATUSES = frozenset({"OBSERVED", "PARTIAL", "UNSUPPORTED"})
VALID_CLAIMED_VERDICTS = frozenset({"PROMOTE", "NON_INFERIOR", "REGRESSION", "INCONCLUSIVE"})


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_allowed_keys(obj: dict[str, Any], allowed: frozenset[str], label: str, errors: list[str]) -> None:
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        errors.append(f"{label}: unknown field(s) rejected: {', '.join(extra)}")


def _validate_manifest(manifest: Any) -> tuple[list[str], dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        return [], {}, ["invalid expected_manifest schema"]
    _check_allowed_keys(manifest, ALLOWED_MANIFEST_KEYS, "manifest", errors)
    for key in ("expected_candidate_commit", "expected_parent_commit", "expected_hwm_commit"):
        val = manifest.get(key)
        if not isinstance(val, str) or not HEX40_RE.fullmatch(val):
            errors.append(f"manifest.{key} must be 40-hex lowercase commit SHA")
    raw = manifest.get("required_cells")
    if not isinstance(raw, list) or not raw:
        errors.append("expected_manifest.required_cells must be non-empty")
        return [], {}, errors
    ids: list[str] = []
    meta: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append(f"manifest.required_cells[{idx}]: must be an object")
            continue
        _check_allowed_keys(item, ALLOWED_MANIFEST_CELL_KEYS, f"manifest.required_cells[{idx}]", errors)
        cid = item.get("cell_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"manifest.required_cells[{idx}]: missing cell_id")
            continue
        if cid in meta:
            errors.append(f"duplicate manifest cell_id: {cid}")
            continue
        for sfield in ("device_id", "backend", "model_id", "quant", "metric", "quality_track"):
            sv = item.get(sfield)
            if not isinstance(sv, str) or not sv.strip():
                errors.append(f"manifest[{cid}].{sfield}: required non-empty string")
        msha = item.get("model_sha256")
        if not isinstance(msha, str) or not HEX64_RE.fullmatch(msha):
            errors.append(f"manifest[{cid}].model_sha256: required 64-hex lowercase")
        if not isinstance(item.get("higher_is_better"), bool):
            errors.append(f"manifest[{cid}].higher_is_better: required bool")
        min_ex = item.get("min_executables")
        if not (_is_strict_int(min_ex) and min_ex > 0):
            errors.append(f"manifest[{cid}].min_executables: required positive int")
        if not isinstance(item.get("require_eos_parity"), bool):
            errors.append(f"manifest[{cid}].require_eos_parity: required bool")
        if item.get("require_eos_parity") is True:
            ee = item.get("expected_eos_tokens")
            if not (_is_strict_int(ee) and ee > 0):
                errors.append(f"manifest[{cid}].expected_eos_tokens: required positive int when require_eos_parity=True")
        if "expected_greedy_token_sha256" in item and item["expected_greedy_token_sha256"] is not None:
            gh = item["expected_greedy_token_sha256"]
            if not (isinstance(gh, str) and HEX64_RE.fullmatch(gh)):
                errors.append(f"manifest[{cid}].expected_greedy_token_sha256: must be 64-hex lowercase")
        ids.append(cid)
        meta[cid] = item
    return ids, meta, errors


def _validate_positive_array(raw: Any, label: str, min_pairs: int, errors: list[str]) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) < min_pairs:
        errors.append(f"{label}: must be a list of length >= {min_pairs}")
        return None
    out: list[float] = []
    for idx, val in enumerate(raw):
        if not _is_strict_finite(val) or float(val) <= 0.0:
            errors.append(f"{label}[{idx}]: must be positive finite non-bool float, got {val!r}")
            return None
        out.append(float(val))
    return out


def _validate_telemetry(
    tel: Any,
    label: str,
    *,
    min_executables: int,
    require_zero_spills: bool,
    errors: list[str],
) -> bool:
    if not isinstance(tel, dict):
        errors.append(f"{label}.telemetry: must be an object")
        return False
    _check_allowed_keys(tel, ALLOWED_TELEMETRY_KEYS, f"{label}.telemetry", errors)
    status = tel.get("measurement_status")
    if status not in VALID_TELEMETRY_STATUSES:
        errors.append(f"{label}.telemetry.measurement_status: must be one of {sorted(VALID_TELEMETRY_STATUSES)}, got {status!r}")
        return False
    if status != "OBSERVED":
        errors.append(f"{label}.telemetry: measurement_status={status!r} cannot authorize promotion")
        return False
    exp_ex = tel.get("executables_expected")
    obs_ex = tel.get("executables_observed")
    if not (_is_strict_int(exp_ex) and exp_ex >= min_executables and _is_strict_int(obs_ex) and obs_ex >= exp_ex):
        errors.append(
            f"{label}.telemetry: require executables_observed >= executables_expected >= manifest.min_executables ({min_executables})"
        )
        return False
    spills = tel.get("spill_count")
    stack = tel.get("stack_bytes")
    if not _is_strict_int(spills) or spills < 0:
        errors.append(f"{label}.telemetry.spill_count: must be observed non-negative int, got {spills!r}")
        return False
    if not _is_strict_int(stack) or stack < 0:
        errors.append(f"{label}.telemetry.stack_bytes: must be observed non-negative int, got {stack!r}")
        return False
    if require_zero_spills and (spills > 0 or stack > 0):
        errors.append(f"{label}.telemetry: register spills detected (spill_count={spills}, stack_bytes={stack})")
        return False
    if "uma_dup_pages" in tel and tel["uma_dup_pages"] is not None:
        dup = tel["uma_dup_pages"]
        if not _is_strict_int(dup) or dup != 0:
            errors.append(f"{label}.telemetry.uma_dup_pages: must be 0 when present, got {dup!r}")
            return False
    return True


def _validate_quality(qual: Any, label: str, m_req: dict[str, Any], errors: list[str]) -> bool:
    if not isinstance(qual, dict):
        errors.append(f"{label}.quality: missing or non-object quality evidence")
        return False
    _check_allowed_keys(qual, ALLOWED_QUALITY_KEYS, f"{label}.quality", errors)
    req_track = m_req["quality_track"]
    track = qual.get("track")
    if track != req_track:
        errors.append(f"{label}.quality.track={track!r} does not match manifest quality_track={req_track!r}")
        return False
    kld = qual.get("kld")
    ppl = qual.get("ppl_delta_pct")
    niah = qual.get("niah")
    if not (_is_strict_finite(kld) and _is_strict_finite(ppl) and _is_strict_finite(niah)):
        errors.append(f"{label}.quality: kld, ppl_delta_pct, and niah must all be finite non-bool numbers")
        return False
    fkld, fppl, fniah = float(kld), float(ppl), float(niah)
    if fkld < 0.0:
        errors.append(f"{label}.quality.kld must be >= 0.0, got {fkld!r}")
        return False
    if not (0.0 <= fniah <= 1.0):
        errors.append(f"{label}.quality.niah must be in [0.0, 1.0], got {fniah!r}")
        return False
    if fppl < -100.0:
        errors.append(f"{label}.quality.ppl_delta_pct must be >= -100.0, got {fppl!r}")
        return False
    try:
        res = roofline_ceiling.evaluate_quality_gate(req_track, kld=fkld, ppl_delta_pct=fppl, niah=fniah)
    except roofline_ceiling.RoofModelError as exc:
        errors.append(f"{label}.quality: {exc}")
        return False
    if res.get("verdict") != "PASS":
        errors.append(f"{label}.quality: gate failed ({res.get('verdict')}: {res.get('failures') or res.get('missing')})")
        return False
    if m_req["require_eos_parity"]:
        exp_eos = m_req["expected_eos_tokens"]
        obs_eos = qual.get("eos_tokens_observed")
        rep_exp = qual.get("eos_tokens_expected")
        if rep_exp is not None and rep_exp != exp_eos:
            errors.append(f"{label}.quality.eos_tokens_expected={rep_exp!r} != manifest={exp_eos!r}")
            return False
        if not (_is_strict_int(obs_eos) and obs_eos == exp_eos):
            errors.append(f"{label}.quality: EOS token parity mismatch (manifest={exp_eos!r}, observed={obs_eos!r})")
            return False
    exp_greedy = m_req.get("expected_greedy_token_sha256")
    if exp_greedy is not None:
        obs_h = qual.get("greedy_token_sha256")
        if obs_h != exp_greedy:
            errors.append(f"{label}.quality: greedy token SHA-256 mismatch against manifest")
            return False
    return True


def compile_and_verify_evidence(
    bundle: Any,
    expected_manifest: Any,
    *,
    alpha: float = 0.05,
    parent_floor_ratio: float = 0.990,
    hwm_floor_ratio: float = 0.985,
    promotion_ratio: float = 1.015,
    min_pairs: int = 5,
    require_zero_spills: bool = True,
    n_resamples: int = 2000,
) -> dict[str, Any]:
    """Independently compile and verify a promotion evidence bundle against a trusted manifest."""
    expected_ids, expected_meta, m_errors = _validate_manifest(expected_manifest)
    if m_errors:
        return {"ok": False, "decision": "BLOCK_INVALID_EVIDENCE", "errors": m_errors, "cells": {}}

    errors: list[str] = []
    if not isinstance(bundle, dict):
        return {"ok": False, "decision": "BLOCK_INVALID_EVIDENCE", "errors": ["bundle must be a JSON object"], "cells": {}}
    _check_allowed_keys(bundle, ALLOWED_BUNDLE_KEYS, "bundle", errors)
    if bundle.get("schema") != SCHEMA:
        errors.append(f"bundle.schema must be {SCHEMA!r}, got {bundle.get('schema')!r}")
    for bkey, mkey in (
        ("candidate_commit", "expected_candidate_commit"),
        ("parent_commit", "expected_parent_commit"),
        ("hwm_commit", "expected_hwm_commit"),
    ):
        val = bundle.get(bkey)
        if not isinstance(val, str) or not HEX40_RE.fullmatch(val):
            errors.append(f"bundle.{bkey} must be 40-hex lowercase commit SHA, got {val!r}")
        elif val != expected_manifest[mkey]:
            errors.append(f"bundle.{bkey}={val} does not match manifest.{mkey}={expected_manifest[mkey]}")
    for str_key in ("epoch_id", "driver_fingerprint", "toolchain_fingerprint"):
        val = bundle.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"bundle.{str_key} must be a non-empty string")

    raw_cells = bundle.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        errors.append("bundle.cells must be a non-empty list")
        return {"ok": False, "decision": "BLOCK_INVALID_EVIDENCE", "errors": errors, "cells": {}}

    seen: dict[str, dict[str, Any]] = {}
    for idx, cell in enumerate(raw_cells):
        if not isinstance(cell, dict):
            errors.append(f"cells[{idx}]: must be an object")
            continue
        cid = cell.get("cell_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"cells[{idx}]: missing cell_id")
            continue
        if cid in seen:
            errors.append(f"duplicate cell_id in bundle: {cid}")
            continue
        _check_allowed_keys(cell, ALLOWED_CELL_KEYS, f"cell[{cid}]", errors)
        seen[cid] = cell

    missing_cells = sorted(set(expected_ids) - set(seen.keys()))
    unexpected_cells = sorted(set(seen.keys()) - set(expected_ids))
    if missing_cells:
        errors.append(f"missing required cell(s): {', '.join(missing_cells)}")
    if unexpected_cells:
        errors.append(f"unexpected undeclared cell(s): {', '.join(unexpected_cells)}")
    if errors:
        return {"ok": False, "decision": "BLOCK_INVALID_EVIDENCE", "errors": errors, "cells": {}}

    telemetry_ok = True
    quality_ok = True
    compiled_cells: dict[str, dict[str, Any]] = {}
    reg_pvals: list[float] = []
    promo_pvals: list[float] = []
    cell_order: list[str] = []

    for cid in expected_ids:
        cell = seen[cid]
        m_req = expected_meta[cid]
        label = f"cell[{cid}]"
        # Bind every identity attribute strictly to the trusted manifest.
        for id_key in ("device_id", "backend", "model_id", "model_sha256", "quant", "metric", "higher_is_better"):
            if cell.get(id_key) != m_req[id_key]:
                errors.append(f"{label}.{id_key}={cell.get(id_key)!r} does not match manifest={m_req[id_key]!r}")
        if errors:
            continue

        hib = bool(m_req["higher_is_better"])
        raw_arms = cell.get("raw_arms")
        if not isinstance(raw_arms, dict) or set(raw_arms.keys()) != {"parent", "hwm", "candidate"}:
            errors.append(f"{label}.raw_arms must be an object with exact keys parent, hwm, candidate")
            continue

        arr_parent = _validate_positive_array(raw_arms.get("parent"), f"{label}.raw_arms.parent", min_pairs, errors)
        arr_hwm = _validate_positive_array(raw_arms.get("hwm"), f"{label}.raw_arms.hwm", min_pairs, errors)
        arr_cand = _validate_positive_array(raw_arms.get("candidate"), f"{label}.raw_arms.candidate", min_pairs, errors)
        if arr_parent is None or arr_hwm is None or arr_cand is None:
            continue
        if not (len(arr_parent) == len(arr_hwm) == len(arr_cand)):
            errors.append(f"{label}.raw_arms length mismatch: parent={len(arr_parent)} hwm={len(arr_hwm)} candidate={len(arr_cand)}")
            continue

        if not _validate_telemetry(
            cell.get("telemetry"), label,
            min_executables=int(m_req["min_executables"]),
            require_zero_spills=require_zero_spills,
            errors=errors,
        ):
            telemetry_ok = False
        if not _validate_quality(cell.get("quality"), label, m_req, errors):
            quality_ok = False

        vs_parent = stat_bench.evaluate_non_inferiority_log_ratio(
            arr_parent, arr_cand,
            higher_is_better=hib, floor_ratio=parent_floor_ratio, promotion_ratio=promotion_ratio,
            alpha=alpha, n_resamples=n_resamples,
        )
        vs_hwm = stat_bench.evaluate_non_inferiority_log_ratio(
            arr_hwm, arr_cand,
            higher_is_better=hib, floor_ratio=hwm_floor_ratio, promotion_ratio=promotion_ratio,
            alpha=alpha, n_resamples=n_resamples,
        )

        if "claimed_geomean_speedup" in cell:
            claimed = cell["claimed_geomean_speedup"]
            if not _is_strict_finite(claimed) or abs(float(claimed) - vs_parent["geomean_speedup"]) > 1e-3:
                errors.append(
                    f"{label}.claimed_geomean_speedup={claimed!r} != recomputed={vs_parent['geomean_speedup']:.6f}"
                )

        compiled_cells[cid] = {
            "vs_parent": vs_parent,
            "vs_hwm": vs_hwm,
            "non_inferior_both": bool(vs_parent["non_inferior"] and vs_hwm["non_inferior"]),
            "_claimed_verdict": cell.get("claimed_verdict") if "claimed_verdict" in cell else None,
        }
        cell_order.append(cid)
        # Full 2*m Holm families: both parent and hwm comparators adjusted independently (no pre-Holm min()).
        reg_pvals.extend((vs_parent["p_regression"], vs_hwm["p_regression"]))
        promo_pvals.extend((vs_parent["p_promotion"], vs_hwm["p_promotion"]))

    if not telemetry_ok:
        return {"ok": False, "decision": "BLOCK_TELEMETRY", "errors": errors, "cells": compiled_cells}
    if not quality_ok:
        return {"ok": False, "decision": "BLOCK_QUALITY", "errors": errors, "cells": compiled_cells}
    if errors:
        return {"ok": False, "decision": "BLOCK_INVALID_EVIDENCE", "errors": errors, "cells": compiled_cells}

    holm_reg = stat_bench.holm_bonferroni(reg_pvals)
    holm_promo = stat_bench.holm_bonferroni(promo_pvals)
    any_regression = False
    all_non_inferior = True
    any_promoted = False
    contradiction_errors: list[str] = []

    for idx, cid in enumerate(cell_order):
        entry = compiled_cells[cid]
        pr_parent, pr_hwm = holm_reg[2 * idx], holm_reg[2 * idx + 1]
        pp_parent, pp_hwm = holm_promo[2 * idx], holm_promo[2 * idx + 1]
        entry["p_regression_holm_parent"] = pr_parent
        entry["p_regression_holm_hwm"] = pr_hwm
        entry["p_promotion_holm_parent"] = pp_parent
        entry["p_promotion_holm_hwm"] = pp_hwm

        vs_p, vs_h = entry["vs_parent"], entry["vs_hwm"]
        reg_p = pr_parent < alpha and (vs_p["median_speedup"] < parent_floor_ratio or vs_p["geomean_speedup"] < parent_floor_ratio)
        reg_h = pr_hwm < alpha and (vs_h["median_speedup"] < hwm_floor_ratio or vs_h["geomean_speedup"] < hwm_floor_ratio)
        cell_reg = reg_p or reg_h
        cell_promo = (
            not cell_reg
            and entry["non_inferior_both"]
            and pp_parent < alpha
            and pp_hwm < alpha
            and vs_p["verdict"] == "PROMOTION_ELIGIBLE"
            and vs_h["verdict"] == "PROMOTION_ELIGIBLE"
        )
        if cell_reg:
            cell_final = "REGRESSION"
            any_regression = True
        elif cell_promo:
            cell_final = "PROMOTE"
            any_promoted = True
        elif entry["non_inferior_both"]:
            cell_final = "NON_INFERIOR"
        else:
            cell_final = "INCONCLUSIVE"
        if not entry["non_inferior_both"]:
            all_non_inferior = False
        entry["final_cell_verdict"] = cell_final

        cv = entry.pop("_claimed_verdict")
        if cv is not None:
            if not isinstance(cv, str) or cv not in VALID_CLAIMED_VERDICTS or cv != cell_final:
                contradiction_errors.append(f"cell[{cid}].claimed_verdict={cv!r} != final_cell_verdict={cell_final!r}")

    def _emit_result(ok: bool, decision: str, errs: list[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": ok,
            "decision": decision,
            "candidate_commit": bundle["candidate_commit"],
            "parent_commit": bundle["parent_commit"],
            "hwm_commit": bundle["hwm_commit"],
            "epoch_id": bundle["epoch_id"],
            "driver_fingerprint": bundle["driver_fingerprint"],
            "toolchain_fingerprint": bundle["toolchain_fingerprint"],
            "errors": errs,
            "cells": compiled_cells,
        }
        payload["evidence_digest"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return payload

    if contradiction_errors:
        return _emit_result(False, "BLOCK_INVALID_EVIDENCE", contradiction_errors)
    if any_regression:
        return _emit_result(False, "BLOCK_REGRESSION", ["Holm-adjusted regression detected"])
    if not all_non_inferior:
        return _emit_result(False, "BLOCK_INCONCLUSIVE", ["one or more required cells failed non-inferiority proof"])
    if any_promoted:
        return _emit_result(True, "PROMOTE", [])
    return _emit_result(True, "NON_INFERIOR", [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SandRunes Trusted Evidence Compiler")
    ap.add_argument("bundle", help="Path to evidence bundle JSON")
    ap.add_argument("--manifest", required=True, help="Path to independently supplied expected-cell manifest JSON")
    ap.add_argument("--min-pairs", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    res = compile_and_verify_evidence(bundle, manifest, min_pairs=args.min_pairs)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"RATCHET_EVIDENCE={'PASS' if res['ok'] else 'FAIL'} decision={res['decision']} cells={len(res['cells'])}")
        for err in res["errors"]:
            print(f"  FAIL: {err}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
