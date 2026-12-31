#!/usr/bin/env python3
"""Deterministic benchmark ledger, exact Wilcoxon/Holm, and matrix validator.

Validates either:
  1. An aggregated statistical ledger JSON containing ``rows`` (and optional
     ``oecp``, ``receipt_holm_family_sizes``, ``arena_holm_family_sizes``), or
  2. A per-arena Option B receipt JSON containing ``comparisons`` and ``cells``.

Zero third-party dependencies (Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ALPHA = 0.05
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TOL = 1e-5

# Public-artifact privacy/leak patterns matching preflight_check.py discipline.
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cgnat_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    (
        "home_path",
        re.compile(
            r"/(?:Users|home)/(?!runner\b|ubuntu\b|user\b|alice\b|bob\b|devcontainer\b|secret-user\b|abc\b|REDACTED\b)[A-Za-z0-9._-]{3,}/",
            re.IGNORECASE,
        ),
    ),
    ("private_marker", re.compile(r"t3[_-][t]hread|t3[-][c]ode|\bw[o]rld[-_]?[ab]\b|:4681[0]\b|:4685[0]\b", re.IGNORECASE)),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,})\b")),
)
_CGNAT_ALLOW_RE = re.compile(r"^100\.64\.(?:0|1|2|10)\.\d{1,2}$")
_QUANT_SUFFIX_RE = re.compile(
    r"[_-](?:ud[_-])?(?:q[0-9]+(?:_[0-9a-z]+)*|iq[0-9]+(?:_[0-9a-z]+)*|f16|bf16|f32|tq[0-9]+_[0-9a-z]+|fq[0-9]+(?:_[a-z]+)?|mxfp4|fp8)$",
    re.IGNORECASE,
)


def exact_wilcoxon_signed_rank(diffs: list[float]) -> tuple[float, int]:
    """Exact two-sided Wilcoxon signed-rank p-value via doubled-rank DP."""
    nz = [d for d in diffs if not math.isclose(d, 0.0, rel_tol=0.0, abs_tol=1e-15)]
    k = len(nz)
    if k == 0:
        return 1.0, 0
    if k > 20:
        raise ValueError(f"exact enumeration limited to k<=20, got {k}")
    indexed = sorted(enumerate(abs(d) for d in nz), key=lambda kv: kv[1])
    ranks = [0.0] * k
    i = 0
    while i < k:
        j = i
        while j + 1 < k and math.isclose(indexed[j + 1][1], indexed[i][1], rel_tol=1e-12, abs_tol=1e-15):
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0.0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(nz) if d < 0.0)
    w_obs = min(w_pos, w_neg)
    r2 = [int(round(r * 2.0)) for r in ranks]
    obs2 = int(round(w_obs * 2.0))
    dist: dict[int, int] = {0: 1}
    for rv in r2:
        nxt = dict(dist)
        for s, cnt in dist.items():
            ns = s + rv
            nxt[ns] = nxt.get(ns, 0) + cnt
        dist = nxt
    sum2 = sum(r2)
    tail = sum(cnt for s, cnt in dist.items() if min(s, sum2 - s) <= obs2)
    return min(1.0, float(tail) / float(1 << k)), k


def holm_bonferroni(pvals: list[float], family_m: int | None = None) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving planned family_m."""
    if not pvals:
        return []
    m_eff = max(len(pvals), int(family_m or 0))
    order = sorted(range(len(pvals)), key=lambda idx: pvals[idx])
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, float(max(1, m_eff - rank)) * float(pvals[idx]))
        if scaled > running:
            running = scaled
        adj[idx] = running
    return adj


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _scan_leaks(payload: Any, errors: list[str]) -> None:
    text = json.dumps(payload, sort_keys=True)
    for name, pat in _LEAK_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0)
            if name == "cgnat_ip" and _CGNAT_ALLOW_RE.match(val):
                continue
            errors.append(f"leak_scan: {name} match detected ({val[:12]}...)")
            break


def _check_digest_fields(row: dict[str, Any], label: str, errors: list[str]) -> None:
    for key in ("patch_digest", "patch_sha256"):
        if key not in row or row[key] is None:
            continue
        val = row[key]
        if not isinstance(val, str) or not HEX64_RE.fullmatch(val):
            errors.append(f"{label}: {key} must be 64-hex lowercase or null, got {val!r}")


def _check_oecp(oecp: Any, errors: list[str]) -> None:
    if not isinstance(oecp, dict) or not oecp:
        errors.append("oecp: must be a non-empty object when present")
        return
    for key, val in oecp.items():
        if not isinstance(val, dict) or not val:
            errors.append(f"oecp.{key}: empty or non-object entry rejected")
            continue
        if "kv_splice" in val:
            ks = val["kv_splice"]
            if not isinstance(ks, list) or not ks:
                errors.append(f"oecp.{key}.kv_splice: must be a non-empty list")


def _extract_model_quant(row: dict[str, Any]) -> tuple[str, str]:
    arena = str(row.get("arena", "")).strip()
    model_raw = str(row.get("model_norm") or row.get("model") or "").strip().lower()
    explicit_q = str(row.get("quant") or "").strip().lower()
    if explicit_q:
        return f"{arena}|{model_raw}", explicit_q
    m = _QUANT_SUFFIX_RE.search(model_raw)
    if m:
        base = model_raw[: m.start()]
        quant = m.group(0).lstrip("_-")
        return f"{arena}|{base}", quant
    return f"{arena}|{model_raw}", ""


def _check_pair_arrays(
    label: str,
    n_pairs: int,
    raw_a: Any,
    raw_b: Any,
    stored_p_log: Any,
    stored_p_raw: Any,
    errors: list[str],
) -> None:
    if not isinstance(raw_a, list) or not isinstance(raw_b, list):
        errors.append(f"{label}: raw_a and raw_b must be lists")
        return
    if len(raw_a) != len(raw_b) or len(raw_a) != n_pairs:
        errors.append(f"{label}: pair count mismatch (n_pairs={n_pairs}, raw_a={len(raw_a)}, raw_b={len(raw_b)})")
        return
    if not all(_is_finite_num(x) for x in raw_a) or not all(_is_finite_num(x) for x in raw_b):
        errors.append(f"{label}: non-finite values in raw_a/raw_b")
        return
    fa = [float(x) for x in raw_a]
    fb = [float(x) for x in raw_b]
    if _is_finite_num(stored_p_raw):
        p_raw, _ = exact_wilcoxon_signed_rank([b - a for a, b in zip(fa, fb)])
        if abs(p_raw - float(stored_p_raw)) > TOL:
            errors.append(f"{label}: p_wilcoxon_raw_diff mismatch (stored={stored_p_raw}, exact={p_raw:.8f})")
    if _is_finite_num(stored_p_log):
        if any(a <= 0.0 or b <= 0.0 for a, b in zip(fa, fb)):
            errors.append(f"{label}: non-positive values prevent log-ratio Wilcoxon")
        else:
            p_log, _ = exact_wilcoxon_signed_rank([math.log(b / a) for a, b in zip(fa, fb)])
            if abs(p_log - float(stored_p_log)) > TOL:
                errors.append(f"{label}: p_wilcoxon_log_ratio mismatch (stored={stored_p_log}, exact={p_log:.8f})")


def _check_verdict(label: str, row: dict[str, Any], p_primary: float, errors: list[str]) -> None:
    verdict = str(row.get("verdict") or "")
    if not verdict or verdict in ("SUPERSEDED", "DIAGNOSTIC_GATE_FAIL"):
        return
    if p_primary < ALPHA and verdict in ("INCONCLUSIVE", "EQUIVALENT_2PCT", "UNDERPOWERED"):
        errors.append(f"{label}: verdict={verdict} contradicts significant p_holm_primary={p_primary:.6g}")
    if p_primary >= ALPHA and verdict in ("WIN", "REGRESSION", "SIGN_DISCORDANT"):
        errors.append(f"{label}: verdict={verdict} contradicts non-significant p_holm_primary={p_primary:.6g}")
    if verdict in ("WIN", "REGRESSION") and _is_finite_num(row.get("geomean_ratio")):
        gm = float(row["geomean_ratio"])
        lower_is_better = bool(row.get("lower_is_better", False))
        # lower_is_better rows store candidate/baseline ratio < 1 for WIN.
        is_better = (gm < 1.0) if lower_is_better else (gm > 1.0)
        if verdict == "WIN" and not is_better:
            errors.append(f"{label}: WIN verdict contradicts geomean_ratio={gm} (lower_is_better={lower_is_better})")
        if verdict == "REGRESSION" and is_better:
            errors.append(f"{label}: REGRESSION verdict contradicts geomean_ratio={gm} (lower_is_better={lower_is_better})")


def _validate_aggregated_ledger(data: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        errors.append("rows: must be a non-empty list")
        return {"mode": "ledger", "n_rows": 0, "n_cells_with_gt1_quant": 0, "multi_quant_cells": []}

    if "oecp" in data:
        _check_oecp(data["oecp"], errors)

    arena_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    receipt_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cell_quants: dict[str, set[str]] = defaultdict(set)

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"rows[{idx}]: row must be an object")
            continue
        label = f"rows[{idx}] ({row.get('arena')}/{row.get('workload')})"
        if not _is_pos_int(row.get("n_pairs")):
            errors.append(f"{label}: n_pairs must be positive int, got {row.get('n_pairs')!r}")
        else:
            if "raw_a" in row or "raw_b" in row:
                _check_pair_arrays(
                    label,
                    int(row["n_pairs"]),
                    row.get("raw_a"),
                    row.get("raw_b"),
                    row.get("p_wilcoxon_log_ratio"),
                    row.get("p_wilcoxon_raw_diff"),
                    errors,
                )
        _check_digest_fields(row, label, errors)

        superseded = bool(row.get("is_superseded", False))
        tier = str(row.get("endpoint_tier") or "primary")
        if row.get("receipt_family_id"):
            receipt_groups[str(row["receipt_family_id"])].append(row)
        if superseded:
            continue
        if tier != "secondary_load":
            key = f"{row.get('arena')}|{row.get('regime')}|{row.get('baseline_type')}|{row.get('candidate_arm')}"
            arena_groups[key].append(row)
        if str(row.get("regime") or "") != "diagnostic_gate_failed":
            cell_key, quant = _extract_model_quant(row)
            if quant:
                cell_quants[cell_key].add(quant)

    declared_arena_sizes = data.get("arena_holm_family_sizes")
    for key, grp in sorted(arena_groups.items()):
        if isinstance(declared_arena_sizes, dict) and key in declared_arena_sizes:
            dec = declared_arena_sizes[key]
            # Secondary endpoints (e.g. cold_first64_warmup) can be outside primary arena Holm family.
            primary_cnt = sum(1 for r in grp if str(r.get("endpoint_tier") or "primary") == "primary")
            if dec not in (len(grp), primary_cnt):
                errors.append(f"arena_family[{key}]: declared size={dec} != rows={len(grp)} (primary={primary_cnt})")
        m_vals = [int(r["holm_family_m"]) for r in grp if _is_pos_int(r.get("holm_family_m"))]
        family_m = max(m_vals) if m_vals else len(grp)
        if all(_is_finite_num(r.get("p_wilcoxon_log_ratio")) for r in grp):
            adj_log = holm_bonferroni([float(r["p_wilcoxon_log_ratio"]) for r in grp], family_m=family_m)
            for r, exp in zip(grp, adj_log):
                got = r.get("p_holm_arena_log")
                if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                    errors.append(f"arena_family[{key}] ({r.get('workload')}): p_holm_arena_log stored={got} != recomputed={exp:.6f}")
        if all(_is_finite_num(r.get("p_wilcoxon_raw_diff")) for r in grp):
            adj_raw = holm_bonferroni([float(r["p_wilcoxon_raw_diff"]) for r in grp], family_m=family_m)
            for r, exp in zip(grp, adj_raw):
                got = r.get("p_holm_arena_raw")
                if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                    errors.append(f"arena_family[{key}] ({r.get('workload')}): p_holm_arena_raw stored={got} != recomputed={exp:.6f}")

    declared_rf_sizes = data.get("receipt_holm_family_sizes")
    for fid, grp in sorted(receipt_groups.items()):
        if isinstance(declared_rf_sizes, dict) and fid in declared_rf_sizes:
            dec = declared_rf_sizes[fid]
            if dec != len(grp):
                errors.append(f"receipt_family[{fid}]: declared size={dec} != rows={len(grp)}")
        m_vals = [int(r["receipt_family_m"]) for r in grp if _is_pos_int(r.get("receipt_family_m"))]
        family_m = max(m_vals) if m_vals else len(grp)
        if all(_is_finite_num(r.get("p_wilcoxon_log_ratio")) for r in grp):
            adj_log = holm_bonferroni([float(r["p_wilcoxon_log_ratio"]) for r in grp], family_m=family_m)
            for r, exp in zip(grp, adj_log):
                if r.get("is_superseded"):
                    continue
                got = r.get("p_holm_receipt_log")
                if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                    errors.append(f"receipt_family[{fid}] ({r.get('workload')}): p_holm_receipt_log stored={got} != recomputed={exp:.6f}")
                if r.get("receipt_p_holm_scale") == "log" and _is_finite_num(r.get("receipt_p_holm_stored")):
                    if abs(float(r["receipt_p_holm_stored"]) - exp) > TOL:
                        errors.append(f"receipt_family[{fid}] ({r.get('workload')}): receipt_p_holm_stored={r['receipt_p_holm_stored']} != log holm={exp:.6f}")
        if all(_is_finite_num(r.get("p_wilcoxon_raw_diff")) for r in grp):
            adj_raw = holm_bonferroni([float(r["p_wilcoxon_raw_diff"]) for r in grp], family_m=family_m)
            for r, exp in zip(grp, adj_raw):
                if r.get("is_superseded"):
                    continue
                got = r.get("p_holm_receipt_raw")
                if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                    errors.append(f"receipt_family[{fid}] ({r.get('workload')}): p_holm_receipt_raw stored={got} != recomputed={exp:.6f}")
                if r.get("receipt_p_holm_scale") == "raw" and _is_finite_num(r.get("receipt_p_holm_stored")):
                    if abs(float(r["receipt_p_holm_stored"]) - exp) > TOL:
                        errors.append(f"receipt_family[{fid}] ({r.get('workload')}): receipt_p_holm_stored={r['receipt_p_holm_stored']} != raw holm={exp:.6f}")

    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("is_superseded"):
            continue
        if str(row.get("endpoint_tier") or "primary") == "secondary_load":
            continue
        label = f"rows[{idx}] ({row.get('arena')}/{row.get('workload')})"
        p_pri = row.get("p_holm_primary")
        if _is_finite_num(p_pri):
            src = str(row.get("p_holm_primary_source") or "")
            if src == "receipt_confirmatory_family" and _is_finite_num(row.get("p_holm_receipt_log")):
                if abs(float(p_pri) - float(row["p_holm_receipt_log"])) > TOL:
                    errors.append(f"{label}: p_holm_primary={p_pri} != p_holm_receipt_log={row['p_holm_receipt_log']}")
            elif src == "receipt_confirmatory_family_raw" and _is_finite_num(row.get("p_holm_receipt_raw")):
                if abs(float(p_pri) - float(row["p_holm_receipt_raw"])) > TOL:
                    errors.append(f"{label}: p_holm_primary={p_pri} != p_holm_receipt_raw={row['p_holm_receipt_raw']}")
            elif src == "arena_regime_baseline_active" and _is_finite_num(row.get("p_holm_arena_log")):
                if abs(float(p_pri) - float(row["p_holm_arena_log"])) > TOL:
                    errors.append(f"{label}: p_holm_primary={p_pri} != p_holm_arena_log={row['p_holm_arena_log']}")
            _check_verdict(label, row, float(p_pri), errors)

    multi_quant = sorted(k for k, qs in cell_quants.items() if len(qs) > 1)
    return {
        "mode": "ledger",
        "n_rows": len(rows),
        "n_arena_families": len(arena_groups),
        "n_receipt_families": len(receipt_groups),
        "n_cells_with_gt1_quant": len(multi_quant),
        "multi_quant_cells": multi_quant,
    }


def _validate_optb_receipt(data: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    comps = data.get("comparisons")
    if not isinstance(comps, list) or not comps:
        errors.append("comparisons: must be a non-empty list")
        return {"mode": "optb_receipt", "n_rows": 0, "n_cells_with_gt1_quant": 0, "multi_quant_cells": []}

    cell_map: dict[str, dict[str, Any]] = {}
    for c in data.get("cells") or []:
        if isinstance(c, dict) and c.get("cell_id"):
            cell_map[str(c["cell_id"])] = c

    cell_quants: dict[str, set[str]] = defaultdict(set)
    planned_m = int(data["planned_holm_family_m"]) if _is_pos_int(data.get("planned_holm_family_m")) else len(comps)
    for idx, comp in enumerate(comps):
        if not isinstance(comp, dict):
            errors.append(f"comparisons[{idx}]: must be an object")
            continue
        label = f"comparisons[{idx}] ({comp.get('cell_id')}/{comp.get('metric')}/{comp.get('baseline_type')})"
        if not _is_pos_int(comp.get("n_pairs")):
            errors.append(f"{label}: n_pairs must be positive int, got {comp.get('n_pairs')!r}")
        _check_digest_fields(comp, label, errors)
        cid = str(comp.get("cell_id") or "")
        metric = str(comp.get("metric") or "")
        btype = str(comp.get("baseline_type") or "")
        if cid in cell_map and _is_pos_int(comp.get("n_pairs")):
            raw = cell_map[cid].get("raw") or {}
            base_arm = "v0103" if btype == "v0.10.3" else "stock"
            mkey = "pp_tps" if metric.startswith("pp") else ("tg_tps" if metric.startswith("tg") else "")
            if mkey and base_arm in raw and "head" in raw:
                _check_pair_arrays(
                    label,
                    int(comp["n_pairs"]),
                    raw[base_arm].get(mkey),
                    raw["head"].get(mkey),
                    comp.get("p_wilcoxon_log_ratio"),
                    comp.get("p_wilcoxon_raw_diff"),
                    errors,
                )
        cell_key, quant = _extract_model_quant(comp)
        if quant:
            cell_quants[cell_key].add(quant)

    if all(_is_finite_num(c.get("p_wilcoxon_log_ratio")) for c in comps):
        adj_log = holm_bonferroni([float(c["p_wilcoxon_log_ratio"]) for c in comps], family_m=planned_m)
        for c, exp in zip(comps, adj_log):
            got = c.get("p_holm_log")
            if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                errors.append(f"{c.get('cell_id')}/{c.get('metric')}: p_holm_log stored={got} != recomputed={exp:.6f}")
            pri = c.get("p_holm_primary")
            if _is_finite_num(pri):
                if abs(float(pri) - exp) > TOL:
                    errors.append(f"{c.get('cell_id')}/{c.get('metric')}: p_holm_primary stored={pri} != recomputed={exp:.6f}")
                _check_verdict(f"{c.get('cell_id')}/{c.get('metric')}", c, float(pri), errors)

    if all(_is_finite_num(c.get("p_wilcoxon_raw_diff")) for c in comps):
        adj_raw = holm_bonferroni([float(c["p_wilcoxon_raw_diff"]) for c in comps], family_m=planned_m)
        for c, exp in zip(comps, adj_raw):
            got = c.get("p_holm_raw")
            if _is_finite_num(got) and abs(float(got) - exp) > TOL:
                errors.append(f"{c.get('cell_id')}/{c.get('metric')}: p_holm_raw stored={got} != recomputed={exp:.6f}")

    multi_quant = sorted(k for k, qs in cell_quants.items() if len(qs) > 1)
    return {
        "mode": "optb_receipt",
        "n_rows": len(comps),
        "planned_holm_family_m": planned_m,
        "n_cells_with_gt1_quant": len(multi_quant),
        "multi_quant_cells": multi_quant,
    }


VALID_CELL_KINDS = frozenset({"end_to_end_model", "microkernel_op", "task_arena"})


def validate_stratified_and_runtime_proof(data: dict[str, Any], errors: list[str]) -> dict[str, int]:
    """Enforce stratification, raw wall_ratio on task_arena, runtime_counter_proof, and unconfounded host."""
    cells: list[dict[str, Any]] = []
    if isinstance(data.get("stratified_cells"), list):
        cells.extend(c for c in data["stratified_cells"] if isinstance(c, dict))
    for key in ("cells", "rows", "comparisons"):
        arr = data.get(key)
        if isinstance(arr, list):
            for c in arr:
                if isinstance(c, dict) and (
                    "kind" in c or "sec_per_solved_task" in c or "claimed_feature" in c or "claim_feature" in c
                ):
                    cells.append(c)
    if not cells:
        return {"n_stratified_checked": 0}

    headline = data.get("headline_summary")
    if isinstance(headline, dict):
        pooled = headline.get("pooled_kinds") or []
        if isinstance(pooled, list) and "microkernel_op" in pooled and "end_to_end_model" in pooled:
            errors.append("stratified_pool_violation: headline_summary pools microkernel_op with end_to_end_model")
        if headline.get("kind") == "end_to_end_model":
            src_ids = set(str(x) for x in (headline.get("source_cell_ids") or []))
            op_ids = {str(c.get("cell_id")) for c in cells if c.get("kind") == "microkernel_op" and c.get("cell_id")}
            leaked = sorted(src_ids & op_ids)
            if leaked:
                errors.append(f"stratified_pool_violation: end_to_end_model headline includes microkernel_op cell(s): {leaked}")

    for idx, cell in enumerate(cells):
        cid = str(cell.get("cell_id") or cell.get("workload") or f"cell[{idx}]")
        kind = cell.get("kind")
        if kind not in VALID_CELL_KINDS:
            errors.append(f"{cid}: invalid or missing kind={kind!r} (expected one of {sorted(VALID_CELL_KINDS)})")
        if kind == "task_arena" and "sec_per_solved_task" in cell:
            if not _is_finite_num(cell.get("wall_ratio")) or float(cell["wall_ratio"]) <= 0.0:
                errors.append(f"{cid}: task_arena sec_per_solved_task requires positive finite raw iso-task wall_ratio")
        claims_feat = bool(cell.get("claim_feature")) or bool(str(cell.get("claimed_feature") or "").strip())
        if claims_feat:
            proof = cell.get("runtime_counter_proof")
            proof_ok = (isinstance(proof, str) and bool(proof.strip())) or (isinstance(proof, dict) and bool(proof))
            if not proof_ok:
                errors.append(f"{cid}: feature-claim cell requires non-empty runtime_counter_proof")
            if cell.get("host_unconfounded") is not True:
                errors.append(f"{cid}: feature-claim cell requires host_unconfounded=true")

    return {"n_stratified_checked": len(cells)}


def validate_ledger(data: Any, *, allow_single_quant: bool = False) -> dict[str, Any]:
    """Validate a ledger or Option B receipt object and return a structured report."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return {"ok": False, "errors": ["root JSON value must be an object"], "n_cells_with_gt1_quant": 0}
    _scan_leaks(data, errors)
    if "rows" in data:
        summary = _validate_aggregated_ledger(data, errors)
    elif "comparisons" in data:
        summary = _validate_optb_receipt(data, errors)
    elif "stratified_cells" in data:
        summary = {"mode": "stratified", "n_rows": len(data.get("stratified_cells") or []), "n_cells_with_gt1_quant": 0, "multi_quant_cells": []}
    else:
        errors.append("unrecognized schema: expected top-level 'rows', 'comparisons', or 'stratified_cells'")
        summary = {"mode": "unknown", "n_rows": 0, "n_cells_with_gt1_quant": 0, "multi_quant_cells": []}
    summary.update(validate_stratified_and_runtime_proof(data, errors))
    if not allow_single_quant and summary.get("mode") != "stratified" and summary.get("n_cells_with_gt1_quant", 0) == 0:
        errors.append(
            "single_quant_confound: n_cells_with_gt1_quant=0 (pass --allow-single-quant only for pre-sweep audits)"
        )
    summary["ok"] = len(errors) == 0
    summary["errors"] = errors
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic SandRunes benchmark ledger and Holm validator")
    ap.add_argument("ledger_path", help="Path to ledger JSON or Option B receipt JSON")
    ap.add_argument("--allow-single-quant", action="store_true", help="Do not fail when n_cells_with_gt1_quant == 0")
    ap.add_argument("--matrix-report", action="store_true", help="Print multi-quant cell details")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    path = Path(args.ledger_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: could not load {path}: {exc}", file=sys.stderr)
        return 1

    res = validate_ledger(data, allow_single_quant=args.allow_single_quant)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"LEDGER_VALIDATE={'PASS' if res['ok'] else 'FAIL'} "
            f"mode={res.get('mode')} n_rows={res.get('n_rows')} "
            f"n_cells_with_gt1_quant={res.get('n_cells_with_gt1_quant')}"
        )
        if args.matrix_report and res.get("multi_quant_cells"):
            for cell in res["multi_quant_cells"]:
                print(f"  multi_quant: {cell}")
        for err in res["errors"][:30]:
            print(f"  FAIL: {err}")
        if len(res["errors"]) > 30:
            print(f"  ... ({len(res['errors']) - 30} more error(s))")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
