#!/usr/bin/env python3
"""
Trace-driven offline MoE expert pruning and similarity-based expert merging
planner (MO-02).

Consumes a per-layer expert-routing trace (expert hit counts, optional expert
signature vectors, ``n_experts``, ``top_k``, per-expert bytes and shared bytes)
and plans an offline shrink of every MoE layer:

  1. Rank experts by routing frequency (hits descending, id ascending) and keep
     the hottest ``target_keep_ratio`` share, never fewer than ``top_k``
     active experts per layer (``min_experts_per_layer`` can only raise the floor).
  2. Each at-risk expert is either merged into its most similar surviving
     partner (cosine similarity >= ``merge_sim_threshold``) using the
     frequency-weighted average ``(w_a * E_a + w_b * E_b) / (w_a + w_b)``, or
     pruned outright (dead/cold expert with no similar partner). Every
     tie-break is deterministic (higher cosine, then higher routing weight,
     then lower expert id). When two at-risk experts only match each other,
     they fold into one survivor, so a layer may keep slightly more than the
     target share (never more than ``n_experts``, never fewer than ``top_k``).
  3. Emit the router remap table (old id -> new id / merged_into / pruned),
     the router renormalization recipe (drop pruned logits, redirect merged
     logits, renormalize the surviving top-k weights), bytes saved, RAM/VRAM
     compression ratio and the exact retained routing mass ratio.
  4. Fail-closed quality gate: ``PASS`` only with a measured KLD receipt
     ``kld_measured <= kld_max``; ``FAIL_KLD_EXCEEDED`` when over;
     ``HOLD_UNVERIFIED`` when unmeasured. Nothing is promoted without a receipt.

Scope fence (docs/sandrune/FALSIFICATIONS.md): this planner implements plain
offline trace-driven pruning, cosine merging and router renormalization only.
Sinkhorn 2-switch gating and DeepSelect expander routing are falsified and are
neither implemented nor emitted here.

Pure Python 3 standard library, strictly ASCII, zero bare ``assert``, zero
subprocess execution. Every malformed input fails closed with ``ValueError``.

Usage:
  python3 -m tools.sandrune.moe_pruner plan --trace trace.json [--json]
  python3 -m tools.sandrune.moe_pruner export --plan plan.json \\
      --base-gguf base.gguf --out-gguf out.gguf [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "sandrune.moe_pruner_mo02.v1"
PLANNER_ID = "mo02_trace_prune_cosine_merge_v1"
EXPORT_PLAN_KIND = "moe_pruner_healing_export_plan"

VERDICT_PASS = "PASS"
VERDICT_FAIL_KLD = "FAIL_KLD_EXCEEDED"
VERDICT_HOLD = "HOLD_UNVERIFIED"
VERDICTS = (VERDICT_PASS, VERDICT_FAIL_KLD, VERDICT_HOLD)

ACTION_KEPT = "kept"
ACTION_MERGED = "merged_into"
ACTION_PRUNED = "pruned"

DEFAULT_TARGET_KEEP_RATIO = 0.75
DEFAULT_MERGE_SIM_THRESHOLD = 0.92
DEFAULT_KLD_MAX = 0.05

MAX_FINITE_FLOAT = 1e12
MAX_INT64 = (1 << 63) - 1
MAX_EXPERTS = 4096
MAX_SIG_DIM = 16384
RATIO_EPSILON = 1e-9
COSINE_DECIMALS = 12
RATIO_DECIMALS = 12

MERGE_FORMULA = "(w_a * E_a + w_b * E_b) / (w_a + w_b)"
RENORM_MODE = "drop_pruned_logits_then_renormalize_top_k"
RENORM_FORMULA = "w'_i = w_i / sum_j w_j over the surviving top-k experts after redirecting merged logits"

_TRACE_KEYS = frozenset({"schema", "layers"})
_LAYER_KEYS = frozenset(
    {"layer", "n_experts", "top_k", "expert_hits", "expert_sigs", "expert_bytes", "shared_bytes"}
)
_EXPERT_KEY_RE = re.compile(r"0|[1-9][0-9]*\Z")
_UTF8_BOM = b"\xef\xbb\xbf"


# --- Validation helpers ---------------------------------------------------------------


def _short(value: object) -> str:
    """Compact repr that never dumps a 400-digit integer into an error line."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10**20:
        return "<huge int>"
    return repr(value)


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that value is an integer (not bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__}: {_short(value)})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {value})")
    return value


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_finite_float(value: object, name: str) -> float:
    """Validate that value is a finite, bounded real number (not bool, not 10**400)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__}: {_short(value)})")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large for a finite float (got {_short(value)})") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite (got {result!r})")
    if abs(result) > MAX_FINITE_FLOAT:
        raise ValueError(f"{name} must be within +/- {MAX_FINITE_FLOAT:g} (got {result!r})")
    return _normalize_zero(result)


def _require_unit_interval(value: object, name: str, *, allow_zero: bool = False) -> float:
    result = _require_finite_float(value, name)
    lower_ok = result >= 0.0 if allow_zero else result > 0.0
    if not lower_ok or result > 1.0:
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bound} (got {result!r})")
    return result


def _require_field(entry: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in entry:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return entry[key]


def _has_control_chars(text: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7F for c in text)


def _safe_ratio(numerator: int, denominator: int, ctx: str) -> float:
    if denominator == 0:
        return 0.0
    try:
        ratio = numerator / denominator
    except OverflowError as exc:
        raise ValueError(f"{ctx}: numeric overflow computing a ratio") from exc
    if not math.isfinite(ratio):
        raise ValueError(f"{ctx}: non-finite ratio")
    return ratio


# --- Hardened JSON loading --------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _parse_json_float(token: str) -> float:
    try:
        value = float(token)
    except OverflowError as exc:
        raise ValueError(f"non-finite JSON number {token!r} is not allowed") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token!r} is not allowed")
    return value


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r} is not allowed")
        obj[key] = value
    return obj


def load_json_document(path: str | os.PathLike[str], what: str) -> object:
    """Read a JSON document fail-closed: no BOM, strict UTF-8, no duplicate keys,
    no NaN/Inf/1e400, bounded nesting. Any violation becomes ValueError."""
    if isinstance(path, (bytes, bytearray)) or not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"{what} path must be a string or path-like (got {type(path).__name__})")
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {what} file {os.fspath(path)!r}: {exc}") from exc
    if raw.startswith(_UTF8_BOM):
        raise ValueError(f"{what} file {os.fspath(path)!r} starts with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{what} file {os.fspath(path)!r} is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_float=_parse_json_float,
            object_pairs_hook=_object_without_duplicates,
        )
    except RecursionError as exc:
        raise ValueError(f"{what} file {os.fspath(path)!r} is nested too deeply") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} file {os.fspath(path)!r} is not valid JSON: {exc}") from exc
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{what} file {os.fspath(path)!r} was rejected: {exc}") from exc


# --- Trace validation ------------------------------------------------------------------

@dataclass(frozen=True)
class LayerInput:
    """Validated per-layer routing counts, optional signatures and byte geometry."""

    layer: int
    n_experts: int
    top_k: int
    expert_bytes: int
    shared_bytes: int
    hits: tuple[int, ...]
    sigs: tuple[tuple[float, ...], ...] | None


def _parse_expert_map(raw: object, ctx: str, n_experts: int) -> dict[int, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ctx} must be a JSON object (got {type(raw).__name__})")
    parsed: dict[int, Any] = {}
    for key, value in raw.items():
        if type(key) is not str or _EXPERT_KEY_RE.fullmatch(key) is None:
            raise ValueError(f"{ctx} keys must be canonical decimal expert ids (got {key!r})")
        expert = int(key)
        if expert >= n_experts:
            raise ValueError(f"{ctx} key {key} is out of range for n_experts={n_experts}")
        parsed[expert] = value
    missing = [e for e in range(n_experts) if e not in parsed]
    if missing:
        shown = ", ".join(str(e) for e in missing[:8])
        raise ValueError(f"{ctx} must cover all {n_experts} experts (missing {shown})")
    return parsed


def _parse_signatures(raw: object, ctx: str, n_experts: int) -> tuple[tuple[float, ...], ...]:
    parsed = _parse_expert_map(raw, ctx, n_experts)
    sigs: list[tuple[float, ...]] = []
    dim: int | None = None
    for expert in range(n_experts):
        vec = parsed[expert]
        if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence):
            raise ValueError(f"{ctx}[{expert!r}] must be a list (got {type(vec).__name__})")
        if len(vec) == 0:
            raise ValueError(f"{ctx}[{expert!r}] must not be empty")
        if len(vec) > MAX_SIG_DIM:
            raise ValueError(f"{ctx}[{expert!r}] has {len(vec)} dimensions (max {MAX_SIG_DIM})")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise ValueError(f"{ctx}[{expert!r}] has {len(vec)} dimensions (expected {dim})")
        sigs.append(
            tuple(_require_finite_float(x, f"{ctx}[{expert!r}][{i}]") for i, x in enumerate(vec))
        )
    return tuple(sigs)


def _parse_layer_entry(entry: object, idx: int) -> LayerInput:
    ctx = f"layers[{idx}]"
    if not isinstance(entry, Mapping):
        raise ValueError(f"{ctx} must be a JSON object (got {type(entry).__name__})")
    unknown = sorted(str(k) for k in entry if k not in _LAYER_KEYS)
    if unknown:
        raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")
    layer = _require_int(_require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0, max_value=MAX_INT64)
    n_experts = _require_int(
        _require_field(entry, "n_experts", ctx), f"{ctx}.n_experts", min_value=1, max_value=MAX_EXPERTS
    )
    top_k = _require_int(_require_field(entry, "top_k", ctx), f"{ctx}.top_k", min_value=1, max_value=n_experts)
    expert_bytes = _require_int(
        _require_field(entry, "expert_bytes", ctx), f"{ctx}.expert_bytes", min_value=1, max_value=MAX_INT64
    )
    shared_bytes = _require_int(entry.get("shared_bytes", 0), f"{ctx}.shared_bytes", min_value=0, max_value=MAX_INT64)

    hits_map = _parse_expert_map(_require_field(entry, "expert_hits", ctx), f"{ctx}.expert_hits", n_experts)
    hits = tuple(
        _require_int(hits_map[e], f"{ctx}.expert_hits[{e!r}]", min_value=0, max_value=MAX_INT64)
        for e in range(n_experts)
    )
    sigs: tuple[tuple[float, ...], ...] | None = None
    if "expert_sigs" in entry:
        sigs = _parse_signatures(entry["expert_sigs"], f"{ctx}.expert_sigs", n_experts)
    return LayerInput(
        layer=layer,
        n_experts=n_experts,
        top_k=top_k,
        expert_bytes=expert_bytes,
        shared_bytes=shared_bytes,
        hits=hits,
        sigs=sigs,
    )


def _validate_layers(layers: object) -> list[LayerInput]:
    """Validate a routing trace; entries may be a bare list or {"layers": [...]}."""
    if isinstance(layers, Mapping):
        unknown = sorted(str(k) for k in layers if k not in _TRACE_KEYS)
        if unknown:
            raise ValueError(f"trace has unknown key(s): {', '.join(unknown)}")
        if "schema" in layers and layers["schema"] != SCHEMA:
            raise ValueError(f"trace.schema must be {SCHEMA!r} (got {layers['schema']!r})")
        entries: object = _require_field(layers, "layers", "trace")
    else:
        entries = layers
    if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Sequence):
        raise ValueError(f"layers must be a list (got {type(entries).__name__})")
    if len(entries) == 0:
        raise ValueError("layers must contain at least one layer entry")
    parsed: list[LayerInput] = []
    seen: set[int] = set()
    for idx, entry in enumerate(entries):
        li = _parse_layer_entry(entry, idx)
        if li.layer in seen:
            raise ValueError(f"duplicate layer index {li.layer} in layers")
        seen.add(li.layer)
        parsed.append(li)
    parsed.sort(key=lambda li: li.layer)
    return parsed


# --- Cosine similarity -----------------------------------------------------------------


def _signature_norms(sigs: tuple[tuple[float, ...], ...], ctx: str) -> list[float]:
    norms: list[float] = []
    for expert, vec in enumerate(sigs):
        try:
            norm = math.sqrt(sum(x * x for x in vec))
        except OverflowError as exc:
            raise ValueError(f"{ctx}[{expert!r}]: numeric overflow computing the signature norm") from exc
        if not math.isfinite(norm):
            raise ValueError(f"{ctx}[{expert!r}]: non-finite signature norm")
        norms.append(norm)
    return norms


def _cosine(
    a: tuple[float, ...], b: tuple[float, ...], norm_a: float, norm_b: float, ctx: str
) -> float:
    """Cosine similarity rounded to COSINE_DECIMALS; a zero vector has no direction (0.0)."""
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    try:
        dot = sum(x * y for x, y in zip(a, b))
        cos = dot / (norm_a * norm_b)
    except OverflowError as exc:
        raise ValueError(f"{ctx}: numeric overflow computing cosine similarity") from exc
    if not math.isfinite(cos):
        raise ValueError(f"{ctx}: non-finite cosine similarity")
    return _normalize_zero(round(max(-1.0, min(1.0, cos)), COSINE_DECIMALS))


def _best_partner(
    e: int,
    *,
    n_experts: int,
    excluded: set[int],
    sigs: tuple[tuple[float, ...], ...],
    norms: list[float],
    acc: list[int],
    threshold: float,
    ctx: str,
) -> int | None:
    """Most similar merge partner for e, or None. Ties: higher cosine, higher weight, lower id."""
    if norms[e] <= 0.0:
        return None
    best_id: int | None = None
    best_key = (-2.0, -1, 0)
    for p in range(n_experts):
        if p == e or p in excluded or norms[p] <= 0.0:
            continue
        cos = _cosine(sigs[e], sigs[p], norms[e], norms[p], f"{ctx} experts {e}/{p}")
        if cos < threshold:
            continue
        key = (cos, acc[p], -p)
        if key > best_key:
            best_id, best_key = p, key
    return best_id


# --- Per-layer planning ----------------------------------------------------------------


def _plan_layer(
    li: LayerInput,
    *,
    target_keep_ratio: float,
    min_experts_per_layer: int,
    merge_sim_threshold: float,
) -> dict[str, Any]:
    n = li.n_experts
    hits = li.hits
    ctx = f"layer {li.layer}"
    total_hits = sum(hits)
    ranked = sorted(range(n), key=lambda e: (-hits[e], e))
    keep_floor = min(n, max(li.top_k, min_experts_per_layer))
    target_keep = max(keep_floor, min(n, math.floor(target_keep_ratio * n + RATIO_EPSILON)))

    at_risk = sorted(ranked[target_keep:], key=lambda e: (hits[e], e))
    members: dict[int, list[int]] = {e: [e] for e in ranked[:target_keep]}
    acc = list(hits)
    absorbed: set[int] = set()
    pruned: list[int] = []
    pruned_set: set[int] = set()
    merges: list[dict[str, Any]] = []
    norms = _signature_norms(li.sigs, f"{ctx}.expert_sigs") if li.sigs is not None else None

    for e in at_risk:
        if e in absorbed:
            continue
        if li.sigs is None or norms is None:
            if e not in members:
                pruned.append(e)
                pruned_set.add(e)
            continue
        partner = _best_partner(
            e,
            n_experts=n,
            excluded=absorbed | pruned_set,
            sigs=li.sigs,
            norms=norms,
            acc=acc,
            threshold=merge_sim_threshold,
            ctx=ctx,
        )
        if partner is None:
            if e not in members:
                pruned.append(e)
                pruned_set.add(e)
            continue
        cos = _cosine(li.sigs[e], li.sigs[partner], norms[e], norms[partner], f"{ctx} experts {e}/{partner}")
        survivor, other = (partner, e) if (acc[partner], -partner) >= (acc[e], -e) else (e, partner)
        absorbed.add(other)
        members[survivor] = members.get(survivor, [survivor]) + members.pop(other, [other])
        acc[survivor] += acc[other]
        merges.append({"survivor": survivor, "absorbed": other, "cosine": cos})

    survivors = sorted(members)
    if len(survivors) < li.top_k:
        raise RuntimeError(f"internal invariant violation: {ctx} keeps {len(survivors)} experts < top_k {li.top_k}")
    new_id = {s: i for i, s in enumerate(survivors)}
    owner = {m: s for s in survivors for m in members[s] if m != s}
    survivor_set = set(survivors)
    for m in merges:
        m["survivor"] = owner[m["absorbed"]]

    merge_groups: list[dict[str, Any]] = []
    for s in survivors:
        group = sorted(members[s])
        if len(group) == 1:
            continue
        group_hits = {m: hits[m] for m in group}
        weight_total = sum(group_hits.values())
        if weight_total > 0:
            weights = {str(m): round(h / weight_total, RATIO_DECIMALS) for m, h in group_hits.items()}
        else:
            weights = {str(m): round(1.0 / len(group), RATIO_DECIMALS) for m in group}
        merge_groups.append(
            {
                "survivor_old_id": s,
                "survivor_new_id": new_id[s],
                "members": group,
                "routing_counts": {str(m): h for m, h in group_hits.items()},
                "weights": weights,
                "formula": MERGE_FORMULA,
                "degenerate_uniform_fallback": weight_total == 0,
            }
        )

    remap: list[dict[str, Any]] = []
    for e in range(n):
        if e in owner:
            s = owner[e]
            remap.append(
                {"old_id": e, "action": ACTION_MERGED, "new_id": new_id[s], "merged_into": s,
                 "absorbs": [], "hits": hits[e], "reason": "high_cosine"}
            )
        elif e in survivor_set:
            remap.append(
                {"old_id": e, "action": ACTION_KEPT, "new_id": new_id[e], "merged_into": None,
                 "absorbs": sorted(m for m in members[e] if m != e), "hits": hits[e], "reason": "hot"}
            )
        else:
            if hits[e] == 0:
                reason = "dead"
            elif hits[e] * n < total_hits:
                reason = "cold"
            else:
                reason = "low_rank"
            remap.append(
                {"old_id": e, "action": ACTION_PRUNED, "new_id": None, "merged_into": None,
                 "absorbs": [], "hits": hits[e], "reason": reason}
            )

    pruned_hits = sum(hits[e] for e in pruned)
    retained_hits = total_hits - pruned_hits
    retained_ratio = _safe_ratio(retained_hits, total_hits, f"{ctx} retained routing mass")
    kept = len(survivors)
    original_bytes = n * li.expert_bytes + li.shared_bytes
    new_bytes = kept * li.expert_bytes + li.shared_bytes
    if new_bytes <= 0:
        raise RuntimeError(f"internal invariant violation: {ctx} has non-positive pruned size")
    compression = _safe_ratio(original_bytes, new_bytes, f"{ctx} compression ratio")

    merges.sort(key=lambda m: (m["absorbed"], m["survivor"]))
    pruned = sorted(pruned)
    return {
        "layer": li.layer,
        "n_experts": n,
        "top_k": li.top_k,
        "keep_floor": keep_floor,
        "target_keep": target_keep,
        "total_hits": total_hits,
        "experts_kept": kept,
        "experts_pruned": len(pruned),
        "experts_merged": len(owner),
        "dead_experts": [e for e in pruned if hits[e] == 0],
        "cold_experts": [e for e in pruned if hits[e] > 0 and hits[e] * n < total_hits],
        "pruned": pruned,
        "merged": merges,
        "merge_groups": merge_groups,
        "router_remap": remap,
        "router_renormalization": {
            "mode": RENORM_MODE,
            "formula": RENORM_FORMULA,
            "dropped_logit_ids": sorted(pruned),
            "redirected_logits": sorted([m, s] for m, s in owner.items()),
            "total_hits": total_hits,
            "retained_hits": retained_hits,
            "pruned_hits": pruned_hits,
            "retained_routing_mass_ratio": round(retained_ratio, RATIO_DECIMALS),
            "renormalization_scale": round(1.0 / retained_ratio, RATIO_DECIMALS) if retained_ratio > 0.0 else None,
        },
        "expert_bytes": li.expert_bytes,
        "shared_bytes": li.shared_bytes,
        "original_bytes": original_bytes,
        "new_bytes": new_bytes,
        "bytes_saved": original_bytes - new_bytes,
        "expert_compression_ratio": round(_safe_ratio(n, kept, f"{ctx} expert ratio"), RATIO_DECIMALS),
        "compression_ratio": round(compression, RATIO_DECIMALS),
        "retained_routing_mass_ratio": round(retained_ratio, RATIO_DECIMALS),
    }


# --- Quality gate ----------------------------------------------------------------------


def _quality_gate(kld_measured: float | None, kld_max: float) -> dict[str, Any]:
    if kld_measured is None:
        verdict = VERDICT_HOLD
    elif kld_measured <= kld_max:
        verdict = VERDICT_PASS
    else:
        verdict = VERDICT_FAIL_KLD
    return {
        "verdict": verdict,
        "kld_measured": kld_measured,
        "kld_max": kld_max,
        "promotable": verdict == VERDICT_PASS,
        "policy": "PASS requires a measured KLD receipt <= kld_max; unmeasured plans stay HOLD_UNVERIFIED and are never promotable",
        "niah": "unmeasured; run the NIAH checklist step before shipping",
    }


# --- Public planning API ----------------------------------------------------------------


def plan_expert_pruning(
    layers: object,
    *,
    target_keep_ratio: float = DEFAULT_TARGET_KEEP_RATIO,
    min_experts_per_layer: int | None = None,
    merge_sim_threshold: float = DEFAULT_MERGE_SIM_THRESHOLD,
    kld_measured: float | None = None,
    kld_max: float = DEFAULT_KLD_MAX,
) -> dict[str, Any]:
    """Plan offline dead/cold expert pruning and cosine-similarity merging.

    Never prunes a layer below ``top_k`` active experts. Fails closed (ValueError) on
    any invalid input. The returned document is strictly JSON-serializable (allow_nan=False).
    """
    ratio = _require_unit_interval(target_keep_ratio, "target_keep_ratio")
    threshold = _require_unit_interval(merge_sim_threshold, "merge_sim_threshold", allow_zero=True)
    if min_experts_per_layer is not None:
        min_experts = _require_int(min_experts_per_layer, "min_experts_per_layer", min_value=1, max_value=MAX_EXPERTS)
    else:
        min_experts = 0
    gate_max = _require_finite_float(kld_max, "kld_max")
    if gate_max <= 0.0:
        raise ValueError(f"kld_max must be > 0 (got {gate_max!r})")
    if kld_measured is None:
        gate_kld: float | None = None
    else:
        gate_kld = _require_finite_float(kld_measured, "kld_measured")
        if gate_kld < 0.0:
            raise ValueError(f"kld_measured must be >= 0 (got {gate_kld!r})")

    parsed = _validate_layers(layers)
    planned = [_plan_layer(li, target_keep_ratio=ratio, min_experts_per_layer=min_experts, merge_sim_threshold=threshold) for li in parsed]

    experts = sum(p["n_experts"] for p in planned)
    kept = sum(p["experts_kept"] for p in planned)
    pruned = sum(p["experts_pruned"] for p in planned)
    merged = sum(p["experts_merged"] for p in planned)
    original_bytes = sum(p["original_bytes"] for p in planned)
    new_bytes = sum(p["new_bytes"] for p in planned)
    total_hits = sum(p["total_hits"] for p in planned)
    retained_hits = sum(p["router_renormalization"]["retained_hits"] for p in planned)
    compression = _safe_ratio(original_bytes, new_bytes, "totals compression ratio")
    retained_ratio = _safe_ratio(retained_hits, total_hits, "totals retained routing mass")
    compression = round(compression, RATIO_DECIMALS)

    return {
        "schema": SCHEMA,
        "planner_id": PLANNER_ID,
        "params": {
            "target_keep_ratio": ratio,
            "min_experts_per_layer": min_experts_per_layer,
            "merge_sim_threshold": threshold,
            "kld_max": gate_max,
        },
        "layers": planned,
        "totals": {
            "layers": len(planned),
            "experts": experts,
            "experts_kept": kept,
            "experts_pruned": pruned,
            "experts_merged": merged,
            "original_bytes": original_bytes,
            "new_bytes": new_bytes,
            "bytes_saved": original_bytes - new_bytes,
            "expert_compression_ratio": round(_safe_ratio(experts, kept, "totals expert ratio"), RATIO_DECIMALS),
            "compression_ratio": {"ram": compression, "vram": compression},
            "total_hits": total_hits,
            "retained_hits": retained_hits,
            "retained_routing_mass_ratio": round(retained_ratio, RATIO_DECIMALS),
        },
        "quality_gate": _quality_gate(gate_kld, gate_max),
    }


def format_plan(doc: Mapping[str, Any]) -> str:
    """Human-readable plan summary."""
    lines = [f"schema: {doc['schema']}", f"planner: {doc['planner_id']}"]
    for lay in doc["layers"]:
        lines.append(
            f"layer {lay['layer']}: experts {lay['n_experts']} -> {lay['experts_kept']} "
            f"(pruned {lay['experts_pruned']}, merged {lay['experts_merged']}, top_k {lay['top_k']}) "
            f"bytes_saved {lay['bytes_saved']} compression {lay['compression_ratio']:.4f}x "
            f"retained_mass {lay['retained_routing_mass_ratio']:.6f}"
        )
    tot = doc["totals"]
    gate = doc["quality_gate"]
    lines.append(
        f"totals: experts {tot['experts']} -> {tot['experts_kept']} bytes_saved {tot['bytes_saved']} "
        f"compression {tot['compression_ratio']['vram']:.4f}x retained_mass {tot['retained_routing_mass_ratio']:.6f}"
    )
    lines.append(
        f"quality gate: {gate['verdict']} (kld_measured={gate['kld_measured']}, kld_max={gate['kld_max']}, "
        f"promotable={gate['promotable']})"
    )
    return "\n".join(lines)


# --- Healing / export plan -------------------------------------------------------------


def _validate_gguf_path(value: object, name: str) -> str:
    """Validate a GGUF filesystem path: no control chars, no '..' traversal, no leading '-',
    no symlinks anywhere on the path, no backslashes. Returns the absolute path."""
    if isinstance(value, (bytes, bytearray, bool)) or not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a string or path-like (got {type(value).__name__})")
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise ValueError(f"{name} is not a valid path: {exc}") from exc
    if not isinstance(raw, str) or raw == "":
        raise ValueError(f"{name} must be a non-empty string path")
    if raw != raw.strip():
        raise ValueError(f"{name} must not start or end with whitespace (got {raw!r})")
    if _has_control_chars(raw):
        raise ValueError(f"{name} must not contain control characters")
    if "\\" in raw:
        raise ValueError(f"{name} must use '/' path separators only (got {raw!r})")
    if raw.startswith("-"):
        raise ValueError(f"{name} must not start with '-' (got {raw!r})")
    if raw.endswith("/"):
        raise ValueError(f"{name} must not end with '/' (got {raw!r})")
    if ".." in raw.split("/"):
        raise ValueError(f"{name} must not contain '..' path traversal (got {raw!r})")
    abs_path = os.path.abspath(raw)
    try:
        path = Path(abs_path)
        if path.is_symlink():
            raise ValueError(f"{name} must not be a symlink (got {raw!r})")
        for parent in path.parents:
            if parent.is_symlink():
                raise ValueError(f"{name} must not traverse a symlinked directory (got {raw!r})")
    except OSError as exc:
        raise ValueError(f"{name} cannot be inspected for symlinks: {exc}") from exc
    return abs_path


def _reject_path_collision(base_abs: str, out_abs: str, backup_abs: str, intermediate_abs: str) -> None:
    if base_abs == out_abs:
        raise ValueError("out_gguf_path must not overwrite base_gguf_path (self-overwrite rejected)")
    if out_abs == backup_abs:
        raise ValueError("out_gguf_path collides with the automatic backup path of base_gguf_path")
    if intermediate_abs == base_abs:
        raise ValueError("intermediate export path collides with base_gguf_path")
    if intermediate_abs == backup_abs:
        raise ValueError("intermediate export path collides with the automatic backup path of base_gguf_path")
    labeled_paths = (
        ("base_gguf_path", base_abs),
        ("out_gguf_path", out_abs),
        ("backup_gguf_path", backup_abs),
        ("intermediate_gguf_path", intermediate_abs),
    )
    for label, path in labeled_paths:
        try:
            if Path(path).is_symlink():
                raise ValueError(f"{label} must not be a symlink (got {path!r})")
        except OSError as exc:
            raise ValueError(f"{label} cannot be inspected for symlinks: {exc}") from exc
        if os.path.isdir(path):
            raise ValueError(f"{label} must be a file path, not a directory (got {path!r})")
    samefile_pairs = (
        (base_abs, out_abs, "out_gguf_path must not overwrite base_gguf_path (same file)"),
        (base_abs, backup_abs, "backup_gguf_path collides with base_gguf_path (same file)"),
        (out_abs, backup_abs, "out_gguf_path collides with backup_gguf_path (same file)"),
        (intermediate_abs, base_abs, "intermediate_gguf_path collides with base_gguf_path (same file)"),
        (intermediate_abs, out_abs, "intermediate_gguf_path collides with out_gguf_path (same file)"),
        (intermediate_abs, backup_abs, "intermediate_gguf_path collides with backup_gguf_path (same file)"),
    )
    for path_a, path_b, message in samefile_pairs:
        try:
            if os.path.samefile(path_a, path_b):
                raise ValueError(message)
        except OSError:
            pass


def _validate_plan_document(prune_plan: object) -> tuple[list[Mapping[str, Any]], dict[str, Any], dict[str, Any]]:
    if not isinstance(prune_plan, Mapping):
        raise ValueError(f"prune_plan must be a JSON object (got {type(prune_plan).__name__})")
    if prune_plan.get("schema") != SCHEMA:
        raise ValueError(f"prune_plan.schema must be {SCHEMA!r} (got {prune_plan.get('schema')!r})")
    layers = _require_field(prune_plan, "layers", "prune_plan")
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence) or len(layers) == 0:
        raise ValueError("prune_plan.layers must be a non-empty list")
    seen_layers: set[int] = set()
    for idx, entry in enumerate(layers):
        ctx = f"prune_plan.layers[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{ctx} must be a JSON object (got {type(entry).__name__})")
        layer_id = _require_int(_require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0, max_value=MAX_INT64)
        if layer_id in seen_layers:
            raise ValueError(f"duplicate layer index {layer_id} in prune_plan.layers")
        seen_layers.add(layer_id)
        remap = _require_field(entry, "router_remap", ctx)
        if isinstance(remap, (str, bytes, bytearray)) or not isinstance(remap, Sequence) or len(remap) == 0:
            raise ValueError(f"{ctx}.router_remap must be a non-empty list")
        groups = _require_field(entry, "merge_groups", ctx)
        if isinstance(groups, (str, bytes, bytearray)) or not isinstance(groups, Sequence):
            raise ValueError(f"{ctx}.merge_groups must be a list")
        renorm = _require_field(entry, "router_renormalization", ctx)
        if not isinstance(renorm, Mapping):
            raise ValueError(f"{ctx}.router_renormalization must be a JSON object")
        if "compression_ratio" in entry:
            lay_comp = _require_finite_float(entry["compression_ratio"], f"{ctx}.compression_ratio")
            if lay_comp <= 0.0:
                raise ValueError(f"{ctx}.compression_ratio must be > 0 (got {lay_comp!r})")
    gate_raw = _require_field(prune_plan, "quality_gate", "prune_plan")
    if not isinstance(gate_raw, Mapping):
        raise ValueError("prune_plan.quality_gate must be a JSON object")
    gate = dict(gate_raw)
    verdict = _require_field(gate, "verdict", "prune_plan.quality_gate")
    if verdict not in VERDICTS:
        raise ValueError(f"prune_plan.quality_gate.verdict must be one of {', '.join(VERDICTS)} (got {verdict!r})")
    kld_max = _require_finite_float(_require_field(gate, "kld_max", "prune_plan.quality_gate"), "prune_plan.quality_gate.kld_max")
    if kld_max <= 0.0:
        raise ValueError(f"prune_plan.quality_gate.kld_max must be > 0 (got {kld_max!r})")
    raw_kld = _require_field(gate, "kld_measured", "prune_plan.quality_gate")
    if raw_kld is None:
        kld_measured: float | None = None
    else:
        kld_measured = _require_finite_float(raw_kld, "prune_plan.quality_gate.kld_measured")
        if kld_measured < 0.0:
            raise ValueError(f"prune_plan.quality_gate.kld_measured must be >= 0 (got {kld_measured!r})")
    if kld_measured is None:
        expected_verdict = VERDICT_HOLD
    elif kld_measured <= kld_max:
        expected_verdict = VERDICT_PASS
    else:
        expected_verdict = VERDICT_FAIL_KLD
    if verdict != expected_verdict:
        raise ValueError(
            f"prune_plan.quality_gate.verdict {verdict!r} does not match "
            f"kld_measured={kld_measured!r} and kld_max={kld_max!r} (expected {expected_verdict!r})"
        )
    if "promotable" in gate:
        promotable_flag = gate["promotable"]
        if not isinstance(promotable_flag, bool):
            raise ValueError(
                f"prune_plan.quality_gate.promotable must be a bool (got {type(promotable_flag).__name__})"
            )
        if promotable_flag != (expected_verdict == VERDICT_PASS):
            raise ValueError(
                f"prune_plan.quality_gate.promotable={promotable_flag!r} contradicts verdict {expected_verdict!r}"
            )
    gate["kld_max"] = kld_max
    gate["kld_measured"] = kld_measured
    totals = _require_field(prune_plan, "totals", "prune_plan")
    if not isinstance(totals, Mapping):
        raise ValueError("prune_plan.totals must be a JSON object")
    compression = totals.get("compression_ratio")
    if not isinstance(compression, Mapping) or "vram" not in compression:
        raise ValueError("prune_plan.totals.compression_ratio must be an object with a 'vram' entry")
    for axis in ("ram", "vram"):
        if axis in compression:
            axis_val = _require_finite_float(compression[axis], f"prune_plan.totals.compression_ratio.{axis}")
            if axis_val <= 0.0:
                raise ValueError(f"prune_plan.totals.compression_ratio.{axis} must be > 0 (got {axis_val!r})")
    if expected_verdict == VERDICT_FAIL_KLD:
        raise ValueError("refusing to build an export plan: quality gate is FAIL_KLD_EXCEEDED (measured KLD exceeds kld_max)")
    return list(layers), gate, dict(totals)


def _export_step(step: int, sid: str, argv: list[str] | None, checklist: str, *, manual: bool, required: bool) -> dict[str, Any]:
    return {"step": step, "id": sid, "manual": manual, "required": required, "argv": argv, "checklist": checklist}


def build_healing_export_plan(prune_plan: object, *, base_gguf_path: object, out_gguf_path: object) -> dict[str, Any]:
    """Deterministic plain-argv offline healing + GGUF export checklist for a prune plan.

    Rejects self-overwrite, '..' traversal, leading '-', symlinks and control chars in
    either path, and refuses plans whose quality gate is FAIL_KLD_EXCEEDED. HOLD plans are
    planned but never marked promotable. Every argv list is meant for ``shell=False``.
    """
    layers, gate, totals = _validate_plan_document(prune_plan)
    base_abs = _validate_gguf_path(base_gguf_path, "base_gguf_path")
    out_abs = _validate_gguf_path(out_gguf_path, "out_gguf_path")
    backup_abs = base_abs + ".mo02.bak"
    intermediate_abs = out_abs + ".mo02.partial"
    _reject_path_collision(base_abs, out_abs, backup_abs, intermediate_abs)

    summary = {
        "layers": len(layers),
        "experts": _require_int(_require_field(totals, "experts", "prune_plan.totals"), "prune_plan.totals.experts", min_value=0),
        "experts_kept": _require_int(_require_field(totals, "experts_kept", "prune_plan.totals"), "prune_plan.totals.experts_kept", min_value=0),
        "experts_pruned": _require_int(_require_field(totals, "experts_pruned", "prune_plan.totals"), "prune_plan.totals.experts_pruned", min_value=0),
        "experts_merged": _require_int(_require_field(totals, "experts_merged", "prune_plan.totals"), "prune_plan.totals.experts_merged", min_value=0),
        "bytes_saved": _require_int(_require_field(totals, "bytes_saved", "prune_plan.totals"), "prune_plan.totals.bytes_saved", min_value=0),
    }
    compression = totals["compression_ratio"]
    summary["compression_ratio"] = _normalize_zero(
        round(_require_finite_float(compression["vram"], "prune_plan.totals.compression_ratio.vram"), RATIO_DECIMALS)
    )

    verdict = str(gate["verdict"])
    promotable = verdict == VERDICT_PASS
    blockers: list[str] = []
    if verdict == VERDICT_HOLD:
        blockers.append("KLD unmeasured (HOLD_UNVERIFIED): run step 3 and re-plan with --kld-measured; require PASS before promotion")

    recipes = [
        {
            "layer": lay["layer"],
            "merge_groups": lay["merge_groups"],
            "router_remap": lay["router_remap"],
            "router_renormalization": lay["router_renormalization"],
        }
        for lay in layers
    ]
    steps = [
        _export_step(1, "backup_base", ["cp", "--", base_abs, backup_abs], "Verify the byte-for-byte backup exists before any surgery on the base GGUF.", manual=False, required=True),
        _export_step(
            2, "apply_prune_merge_and_heal_router", None,
            "Offline tensor surgery per plan recipe: delete pruned expert tensors, replace each merge group's survivor with its frequency-weighted average, rewrite router rows to survivor order, drop pruned logits and renormalize top-k weights. Write the intermediate GGUF; never write in place.",
            manual=True, required=True,
        ),
        _export_step(
            3, "measure_kld",
            ["llama-perplexity", "-m", intermediate_abs, "-f", "<eval-data>", "--kl-divergence-base", base_abs, "-t", "<threads>", "-c", "<ctx>"],
            "Record 'Mean KLD' from the log, re-run moe_pruner plan with --kld-measured <value> and require PASS before promotion.",
            manual=False, required=True,
        ),
        _export_step(4, "measure_niah", None, "Advisory: run the NIAH benchmark on base and pruned GGUF and compare recall.", manual=True, required=False),
        _export_step(5, "finalize_export", ["mv", "--", intermediate_abs, out_abs], "Atomic rename of the verified intermediate into the export path.", manual=False, required=True),
        _export_step(6, "verify_export", ["python3", "gguf-py/gguf/scripts/gguf_dump.py", "--no-tensors", out_abs], "Confirm expert counts and router shapes match the plan.", manual=False, required=True),
    ]
    return {
        "schema": SCHEMA,
        "kind": EXPORT_PLAN_KIND,
        "shell": False,
        "argv_policy": "plain argv lists only; run with shell=False and never join them into a shell string",
        "promotable": promotable,
        "promotion": verdict,
        "promotion_blockers": blockers,
        "quality_gate": {k: gate[k] for k in ("verdict", "kld_measured", "kld_max", "promotable") if k in gate},
        "base_gguf": base_abs,
        "out_gguf": out_abs,
        "intermediate_gguf": intermediate_abs,
        "backup_gguf": backup_abs,
        "summary": summary,
        "recipes": recipes,
        "steps": steps,
        "guardrails": [
            "never writes the base GGUF in place",
            "out_gguf_path must differ from base_gguf_path and its backup",
            "no '..' traversal, leading '-', symlinks, control chars or backslashes in paths",
            "promotion requires a measured KLD receipt (PASS); HOLD_UNVERIFIED and FAIL_KLD_EXCEEDED never promote",
        ],
    }


def format_export_plan(doc: Mapping[str, Any]) -> str:
    """Human-readable export checklist (argv shown via shlex for display only)."""
    lines = [
        f"schema: {doc['schema']}",
        f"kind: {doc['kind']}",
        f"base: {doc['base_gguf']}",
        f"out: {doc['out_gguf']}",
        f"promotion: {doc['promotion']} promotable={doc['promotable']}",
    ]
    for blocker in doc["promotion_blockers"]:
        lines.append(f"blocker: {blocker}")
    for step in doc["steps"]:
        flag = "manual" if step["manual"] else "argv"
        req = "required" if step["required"] else "advisory"
        cmd = shlex.join(step["argv"]) if step["argv"] is not None else "(manual step)"
        lines.append(f"{step['step']}. [{flag}/{req}] {step['id']}: {cmd}")
        lines.append(f"   {step['checklist']}")
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="moe_pruner", description="MO-02 trace-driven offline MoE expert pruning and similarity merging planner")
    sub = ap.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Plan dead/cold expert pruning and cosine merging from a routing trace")
    plan.add_argument("--trace", required=True, help="Path to routing trace JSON ({\"layers\": [...]} or a bare list)")
    plan.add_argument("--target-keep-ratio", type=float, default=DEFAULT_TARGET_KEEP_RATIO, help="Fraction of experts to keep per layer in (0, 1] (default 0.75)")
    plan.add_argument("--min-experts-per-layer", type=int, default=None, help="Keep at least N experts per layer (never below top_k)")
    plan.add_argument("--merge-sim-threshold", type=float, default=DEFAULT_MERGE_SIM_THRESHOLD, help="Cosine similarity needed to merge in [0, 1] (default 0.92)")
    plan.add_argument("--kld-measured", type=float, default=None, help="Measured mean KLD receipt; omitted => HOLD_UNVERIFIED")
    plan.add_argument("--kld-max", type=float, default=DEFAULT_KLD_MAX, help="Maximum accepted KLD (default 0.05)")
    plan.add_argument("--json", action="store_true", help="Emit the JSON plan document")

    export = sub.add_parser("export", help="Build the offline healing + GGUF export checklist for a plan")
    export.add_argument("--plan", required=True, help="Path to a plan JSON produced by `moe_pruner plan --json`")
    export.add_argument("--base-gguf", required=True, help="Source GGUF (never overwritten)")
    export.add_argument("--out-gguf", required=True, help="Export GGUF path (must differ from the base)")
    export.add_argument("--json", action="store_true", help="Emit the JSON export plan document")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            trace = load_json_document(args.trace, "trace")
            doc = plan_expert_pruning(
                trace,
                target_keep_ratio=args.target_keep_ratio,
                min_experts_per_layer=args.min_experts_per_layer,
                merge_sim_threshold=args.merge_sim_threshold,
                kld_measured=args.kld_measured,
                kld_max=args.kld_max,
            )
            out = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) if args.json else format_plan(doc)
        else:
            prune_plan = load_json_document(args.plan, "plan")
            doc = build_healing_export_plan(prune_plan, base_gguf_path=args.base_gguf, out_gguf_path=args.out_gguf)
            out = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) if args.json else format_export_plan(doc)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"ERROR: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
