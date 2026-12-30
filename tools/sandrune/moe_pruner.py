#!/usr/bin/env python3
"""MO-02: Trace-driven offline MoE expert pruning and cosine-similarity merging planner."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.moe_pruner_mo02.v1"
PLANNER_ID = "mo02_trace_prune_cosine_merge_v1"
EXPORT_PLAN_KIND = "moe_pruner_healing_export_plan"
VERDICT_PASS, VERDICT_FAIL_KLD, VERDICT_HOLD = "PASS", "FAIL_KLD_EXCEEDED", "HOLD_UNVERIFIED"
VERDICTS = (VERDICT_PASS, VERDICT_FAIL_KLD, VERDICT_HOLD)
ACTION_KEPT, ACTION_MERGED, ACTION_PRUNED = "kept", "merged_into", "pruned"
DEFAULT_TARGET_KEEP_RATIO, DEFAULT_MERGE_SIM_THRESHOLD, DEFAULT_KLD_MAX = 0.75, 0.92, 0.05
MAX_FINITE_FLOAT, MAX_INT64, MAX_EXPERTS, MAX_SIG_DIM = 1e12, (1 << 63) - 1, 4096, 16384
RATIO_EPSILON, COSINE_DECIMALS, RATIO_DECIMALS = 1e-9, 12, 12
MERGE_FORMULA = "(w_a * E_a + w_b * E_b) / (w_a + w_b)"
RENORM_MODE = "drop_pruned_logits_then_renormalize_top_k"
RENORM_FORMULA = "w'_i = w_i / sum_j w_j over the surviving top-k experts after redirecting merged logits"
_TRACE_KEYS = frozenset({"schema", "layers"})
_LAYER_KEYS = frozenset({"layer", "n_experts", "top_k", "expert_hits", "expert_sigs", "expert_bytes", "shared_bytes"})
_EXPERT_KEY_RE = re.compile(r"0|[1-9][0-9]*\Z")
_UTF8_BOM = b"\xef\xbb\xbf"


def _norm_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value)


def _require_finite_float(value: object, name: str) -> float:
    try:
        res = _pb.require_finite_float(value, name)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large for a finite float") from exc
    if abs(res) > MAX_FINITE_FLOAT:
        raise ValueError(f"{name} must be within +/- {MAX_FINITE_FLOAT:g} (got {res!r})")
    return _norm_zero(res)


def _require_unit_interval(value: object, name: str, *, allow_zero: bool = False) -> float:
    res = _require_finite_float(value, name)
    if (res < 0.0 if allow_zero else res <= 0.0) or res > 1.0:
        raise ValueError(f"{name} must be in {'[0, 1]' if allow_zero else '(0, 1]'} (got {res!r})")
    return res


def _require_field(entry: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in entry:
        raise ValueError(f"{ctx} missing required field {key!r}")
    return entry[key]


def _safe_ratio(num: int, den: int, ctx: str) -> float:
    if den == 0:
        return 0.0
    try:
        ratio = num / den
    except OverflowError as exc:
        raise ValueError(f"{ctx}: numeric overflow computing a ratio") from exc
    if not math.isfinite(ratio):
        raise ValueError(f"{ctx}: non-finite ratio")
    return ratio


def _parse_json_float(token: str) -> float:
    try:
        val = float(token)
    except OverflowError as exc:
        raise ValueError(f"non-finite JSON number {token!r} is not allowed") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON number {token!r} is not allowed")
    return val


def load_json_document(path: str | os.PathLike[str], what: str) -> object:
    """Read a JSON document fail-closed: no BOM, strict UTF-8, no duplicate keys, no NaN/Inf."""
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
        _pb.check_json_nesting_depth(text)
        return json.loads(text, parse_constant=_pb.reject_json_constant, parse_float=_parse_json_float, object_pairs_hook=_pb.reject_duplicate_json_keys)
    except (UnicodeDecodeError, RecursionError, json.JSONDecodeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{what} file {os.fspath(path)!r} was rejected: {exc}") from exc


@dataclass(frozen=True)
class LayerInput:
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
        exp = int(key)
        if exp >= n_experts:
            raise ValueError(f"{ctx} key {key} is out of range for n_experts={n_experts}")
        parsed[exp] = value
    missing = [e for e in range(n_experts) if e not in parsed]
    if missing:
        raise ValueError(f"{ctx} must cover all {n_experts} experts (missing {', '.join(str(e) for e in missing[:8])})")
    return parsed


def _parse_signatures(raw: object, ctx: str, n_experts: int) -> tuple[tuple[float, ...], ...]:
    parsed = _parse_expert_map(raw, ctx, n_experts)
    sigs: list[tuple[float, ...]] = []
    dim: int | None = None
    for exp in range(n_experts):
        vec = parsed[exp]
        if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence) or not vec:
            raise ValueError(f"{ctx}[{exp!r}] must be a non-empty list")
        if len(vec) > MAX_SIG_DIM:
            raise ValueError(f"{ctx}[{exp!r}] has {len(vec)} dimensions (max {MAX_SIG_DIM})")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise ValueError(f"{ctx}[{exp!r}] has {len(vec)} dimensions (expected {dim})")
        sigs.append(tuple(_require_finite_float(x, f"{ctx}[{exp!r}][{i}]") for i, x in enumerate(vec)))
    return tuple(sigs)


def _validate_layers(layers: object) -> list[LayerInput]:
    if isinstance(layers, Mapping):
        unknown = sorted(str(k) for k in layers if k not in _TRACE_KEYS)
        if unknown:
            raise ValueError(f"trace has unknown key(s): {', '.join(unknown)}")
        if "schema" in layers and layers["schema"] != SCHEMA:
            raise ValueError(f"trace.schema must be {SCHEMA!r} (got {layers['schema']!r})")
        entries: object = _require_field(layers, "layers", "trace")
    else:
        entries = layers
    if isinstance(entries, (str, bytes, bytearray)) or not isinstance(entries, Sequence) or not entries:
        raise ValueError("layers must be a non-empty list")
    parsed: list[LayerInput] = []
    seen: set[int] = set()
    for idx, entry in enumerate(entries):
        ctx = f"layers[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{ctx} must be a JSON object")
        unknown = sorted(str(k) for k in entry if k not in _LAYER_KEYS)
        if unknown:
            raise ValueError(f"{ctx} has unknown key(s): {', '.join(unknown)}")
        layer = _require_int(_require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0, max_value=MAX_INT64)
        if layer in seen:
            raise ValueError(f"duplicate layer index {layer} in layers")
        seen.add(layer)
        n_exp = _require_int(_require_field(entry, "n_experts", ctx), f"{ctx}.n_experts", min_value=1, max_value=MAX_EXPERTS)
        top_k = _require_int(_require_field(entry, "top_k", ctx), f"{ctx}.top_k", min_value=1, max_value=n_exp)
        exp_b = _require_int(_require_field(entry, "expert_bytes", ctx), f"{ctx}.expert_bytes", min_value=1, max_value=MAX_INT64)
        sh_b = _require_int(entry.get("shared_bytes", 0), f"{ctx}.shared_bytes", min_value=0, max_value=MAX_INT64)
        hm = _parse_expert_map(_require_field(entry, "expert_hits", ctx), f"{ctx}.expert_hits", n_exp)
        hits = tuple(_require_int(hm[e], f"{ctx}.expert_hits[{e!r}]", min_value=0, max_value=MAX_INT64) for e in range(n_exp))
        sigs = _parse_signatures(entry["expert_sigs"], f"{ctx}.expert_sigs", n_exp) if "expert_sigs" in entry else None
        parsed.append(LayerInput(layer, n_exp, top_k, exp_b, sh_b, hits, sigs))
    parsed.sort(key=lambda li: li.layer)
    return parsed


def _cosine(a: tuple[float, ...], b: tuple[float, ...], na: float, nb: float, ctx: str) -> float:
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    try:
        cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
    except OverflowError as exc:
        raise ValueError(f"{ctx}: numeric overflow computing cosine similarity") from exc
    if not math.isfinite(cos):
        raise ValueError(f"{ctx}: non-finite cosine similarity")
    return _norm_zero(round(max(-1.0, min(1.0, cos)), COSINE_DECIMALS))


def _plan_layer(li: LayerInput, *, target_keep_ratio: float, min_experts_per_layer: int, merge_sim_threshold: float) -> dict[str, Any]:
    n, hits, ctx = li.n_experts, li.hits, f"layer {li.layer}"
    total_hits = sum(hits)
    ranked = sorted(range(n), key=lambda e: (-hits[e], e))
    keep_floor = min(n, max(li.top_k, min_experts_per_layer))
    target_keep = max(keep_floor, min(n, math.floor(target_keep_ratio * n + RATIO_EPSILON)))
    at_risk = sorted(ranked[target_keep:], key=lambda e: (hits[e], e))
    members: dict[int, list[int]] = {e: [e] for e in ranked[:target_keep]}
    acc, absorbed, pruned, pruned_set, merges = list(hits), set(), [], set(), []
    norms: list[float] | None = None
    if li.sigs is not None:
        norms = []
        for e, vec in enumerate(li.sigs):
            try:
                nv = math.sqrt(sum(x * x for x in vec))
            except OverflowError as exc:
                raise ValueError(f"{ctx}.expert_sigs[{e!r}]: numeric overflow computing norm") from exc
            if not math.isfinite(nv):
                raise ValueError(f"{ctx}.expert_sigs[{e!r}]: non-finite signature norm")
            norms.append(nv)

    for e in at_risk:
        if e in absorbed:
            continue
        partner: int | None = None
        if li.sigs is not None and norms is not None and norms[e] > 0.0:
            best_key = (-2.0, -1, 0)
            excluded = absorbed | pruned_set
            for p in range(n):
                if p == e or p in excluded or norms[p] <= 0.0:
                    continue
                cos = _cosine(li.sigs[e], li.sigs[p], norms[e], norms[p], f"{ctx} experts {e}/{p}")
                if cos >= merge_sim_threshold and (cos, acc[p], -p) > best_key:
                    partner, best_key = p, (cos, acc[p], -p)
        if partner is None:
            if e not in members:
                pruned.append(e)
                pruned_set.add(e)
            continue
        cos = _cosine(li.sigs[e], li.sigs[partner], norms[e], norms[partner], f"{ctx} experts {e}/{partner}")
        surv, other = (partner, e) if (acc[partner], -partner) >= (acc[e], -e) else (e, partner)
        absorbed.add(other)
        members[surv] = members.get(surv, [surv]) + members.pop(other, [other])
        acc[surv] += acc[other]
        merges.append({"survivor": surv, "absorbed": other, "cosine": cos})

    survivors = sorted(members)
    if len(survivors) < li.top_k:
        raise RuntimeError(f"internal invariant violation: {ctx} keeps {len(survivors)} < top_k {li.top_k}")
    new_id = {s: i for i, s in enumerate(survivors)}
    owner = {m: s for s in survivors for m in members[s] if m != s}
    surv_set = set(survivors)
    for m in merges:
        m["survivor"] = owner[m["absorbed"]]

    merge_groups = []
    for s in survivors:
        group = sorted(members[s])
        if len(group) == 1:
            continue
        gh = {m: hits[m] for m in group}
        wt = sum(gh.values())
        weights = {str(m): round((h / wt) if wt > 0 else (1.0 / len(group)), RATIO_DECIMALS) for m, h in gh.items()}
        merge_groups.append({
            "survivor_old_id": s, "survivor_new_id": new_id[s], "members": group,
            "routing_counts": {str(m): h for m, h in gh.items()}, "weights": weights,
            "formula": MERGE_FORMULA, "degenerate_uniform_fallback": wt == 0,
        })

    remap = []
    for e in range(n):
        if e in owner:
            s = owner[e]
            remap.append({"old_id": e, "action": ACTION_MERGED, "new_id": new_id[s], "merged_into": s, "absorbs": [], "hits": hits[e], "reason": "high_cosine"})
        elif e in surv_set:
            remap.append({"old_id": e, "action": ACTION_KEPT, "new_id": new_id[e], "merged_into": None, "absorbs": sorted(m for m in members[e] if m != e), "hits": hits[e], "reason": "hot"})
        else:
            reason = "dead" if hits[e] == 0 else ("cold" if hits[e] * n < total_hits else "low_rank")
            remap.append({"old_id": e, "action": ACTION_PRUNED, "new_id": None, "merged_into": None, "absorbs": [], "hits": hits[e], "reason": reason})

    pruned.sort()
    merges.sort(key=lambda m: (m["absorbed"], m["survivor"]))
    pruned_hits = sum(hits[e] for e in pruned)
    retained_hits = total_hits - pruned_hits
    retained_ratio = _safe_ratio(retained_hits, total_hits, f"{ctx} retained routing mass")
    kept = len(survivors)
    orig_b, new_b = n * li.expert_bytes + li.shared_bytes, kept * li.expert_bytes + li.shared_bytes
    if new_b <= 0:
        raise RuntimeError(f"internal invariant violation: {ctx} has non-positive pruned size")
    return {
        "layer": li.layer, "n_experts": n, "top_k": li.top_k, "keep_floor": keep_floor, "target_keep": target_keep,
        "total_hits": total_hits, "experts_kept": kept, "experts_pruned": len(pruned), "experts_merged": len(owner),
        "dead_experts": [e for e in pruned if hits[e] == 0],
        "cold_experts": [e for e in pruned if hits[e] > 0 and hits[e] * n < total_hits],
        "pruned": pruned, "merged": merges, "merge_groups": merge_groups, "router_remap": remap,
        "router_renormalization": {
            "mode": RENORM_MODE, "formula": RENORM_FORMULA, "dropped_logit_ids": list(pruned),
            "redirected_logits": sorted([m, s] for m, s in owner.items()),
            "total_hits": total_hits, "retained_hits": retained_hits, "pruned_hits": pruned_hits,
            "retained_routing_mass_ratio": round(retained_ratio, RATIO_DECIMALS),
            "renormalization_scale": round(1.0 / retained_ratio, RATIO_DECIMALS) if retained_ratio > 0.0 else None,
        },
        "expert_bytes": li.expert_bytes, "shared_bytes": li.shared_bytes,
        "original_bytes": orig_b, "new_bytes": new_b, "bytes_saved": orig_b - new_b,
        "expert_compression_ratio": round(_safe_ratio(n, kept, f"{ctx} expert ratio"), RATIO_DECIMALS),
        "compression_ratio": round(_safe_ratio(orig_b, new_b, f"{ctx} compression ratio"), RATIO_DECIMALS),
        "retained_routing_mass_ratio": round(retained_ratio, RATIO_DECIMALS),
    }


def _gate_verdict(kld_measured: float | None, kld_max: float) -> str:
    return VERDICT_HOLD if kld_measured is None else (VERDICT_PASS if kld_measured <= kld_max else VERDICT_FAIL_KLD)


def plan_expert_pruning(
    layers: object,
    *,
    target_keep_ratio: float = DEFAULT_TARGET_KEEP_RATIO,
    min_experts_per_layer: int | None = None,
    merge_sim_threshold: float = DEFAULT_MERGE_SIM_THRESHOLD,
    kld_measured: float | None = None,
    kld_max: float = DEFAULT_KLD_MAX,
) -> dict[str, Any]:
    """Plan offline dead/cold expert pruning and cosine-similarity merging."""
    ratio = _require_unit_interval(target_keep_ratio, "target_keep_ratio")
    threshold = _require_unit_interval(merge_sim_threshold, "merge_sim_threshold", allow_zero=True)
    min_exp = _require_int(min_experts_per_layer, "min_experts_per_layer", min_value=1, max_value=MAX_EXPERTS) if min_experts_per_layer is not None else 0
    gate_max = _require_finite_float(kld_max, "kld_max")
    if gate_max <= 0.0:
        raise ValueError(f"kld_max must be > 0 (got {gate_max!r})")
    gate_kld = None if kld_measured is None else _require_finite_float(kld_measured, "kld_measured")
    if gate_kld is not None and gate_kld < 0.0:
        raise ValueError(f"kld_measured must be >= 0 (got {gate_kld!r})")

    planned = [_plan_layer(li, target_keep_ratio=ratio, min_experts_per_layer=min_exp, merge_sim_threshold=threshold) for li in _validate_layers(layers)]
    experts = sum(p["n_experts"] for p in planned)
    kept = sum(p["experts_kept"] for p in planned)
    orig_b = sum(p["original_bytes"] for p in planned)
    new_b = sum(p["new_bytes"] for p in planned)
    total_hits = sum(p["total_hits"] for p in planned)
    retained_hits = sum(p["router_renormalization"]["retained_hits"] for p in planned)
    comp = round(_safe_ratio(orig_b, new_b, "totals compression ratio"), RATIO_DECIMALS)
    verdict = _gate_verdict(gate_kld, gate_max)
    return {
        "schema": SCHEMA, "planner_id": PLANNER_ID,
        "params": {"target_keep_ratio": ratio, "min_experts_per_layer": min_experts_per_layer, "merge_sim_threshold": threshold, "kld_max": gate_max},
        "layers": planned,
        "totals": {
            "layers": len(planned), "experts": experts, "experts_kept": kept,
            "experts_pruned": sum(p["experts_pruned"] for p in planned),
            "experts_merged": sum(p["experts_merged"] for p in planned),
            "original_bytes": orig_b, "new_bytes": new_b, "bytes_saved": orig_b - new_b,
            "expert_compression_ratio": round(_safe_ratio(experts, kept, "totals expert ratio"), RATIO_DECIMALS),
            "compression_ratio": {"ram": comp, "vram": comp},
            "total_hits": total_hits, "retained_hits": retained_hits,
            "retained_routing_mass_ratio": round(_safe_ratio(retained_hits, total_hits, "totals retained routing mass"), RATIO_DECIMALS),
        },
        "quality_gate": {
            "verdict": verdict, "kld_measured": gate_kld, "kld_max": gate_max, "promotable": verdict == VERDICT_PASS,
            "policy": "PASS requires a measured KLD receipt <= kld_max; unmeasured plans stay HOLD_UNVERIFIED and are never promotable",
            "niah": "unmeasured; run the NIAH checklist step before shipping",
        },
    }


def format_plan(doc: Mapping[str, Any]) -> str:
    tot, gate = doc["totals"], doc["quality_gate"]
    lines = [f"schema: {doc['schema']}", f"planner: {doc['planner_id']}"]
    lines.extend(
        f"layer {l['layer']}: experts {l['n_experts']} -> {l['experts_kept']} (pruned {l['experts_pruned']}, merged {l['experts_merged']}, top_k {l['top_k']}) bytes_saved {l['bytes_saved']} compression {l['compression_ratio']:.4f}x retained_mass {l['retained_routing_mass_ratio']:.6f}"
        for l in doc["layers"]
    )
    lines.append(f"totals: experts {tot['experts']} -> {tot['experts_kept']} bytes_saved {tot['bytes_saved']} compression {tot['compression_ratio']['vram']:.4f}x retained_mass {tot['retained_routing_mass_ratio']:.6f}")
    lines.append(f"quality gate: {gate['verdict']} (kld_measured={gate['kld_measured']}, kld_max={gate['kld_max']}, promotable={gate['promotable']})")
    return "\n".join(lines)


def _validate_gguf_path(value: object, name: str) -> str:
    if isinstance(value, (bytes, bytearray, bool)) or not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a string or path-like")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{name} must be a non-empty string path")
    if raw != raw.strip():
        raise ValueError(f"{name} must not start or end with whitespace (got {raw!r})")
    _pb.reject_control_chars(raw, name)
    for bad, msg in (("\\", "must use '/' path separators only"), ("-", "must not start with '-'"), ("..", "must not contain '..' path traversal")):
        if (bad in raw if bad == "\\" else (raw.startswith(bad) if bad == "-" else bad in raw.split("/"))):
            raise ValueError(f"{name} {msg} (got {raw!r})")
    if raw.endswith("/"):
        raise ValueError(f"{name} must not end with '/' (got {raw!r})")
    abs_path = os.path.abspath(raw)
    try:
        p = Path(abs_path)
        if p.is_symlink():
            raise ValueError(f"{name} must not be a symlink (got {raw!r})")
        for parent in p.parents:
            if parent.is_symlink() and not _pb.is_macos_os_root_symlink(parent):
                raise ValueError(f"{name} must not traverse a symlinked directory (got {raw!r})")
    except OSError as exc:
        raise ValueError(f"{name} cannot be inspected for symlinks: {exc}") from exc
    return abs_path


def _reject_path_collision(base_abs: str, out_abs: str, backup_abs: str, inter_abs: str) -> None:
    if base_abs == out_abs:
        raise ValueError("out_gguf_path must not overwrite base_gguf_path (self-overwrite rejected)")
    for a, b, msg in (
        (out_abs, backup_abs, "out_gguf_path collides with the automatic backup path"),
        (inter_abs, base_abs, "intermediate export path collides with base_gguf_path"),
        (inter_abs, backup_abs, "intermediate export path collides with the automatic backup path"),
    ):
        if a == b:
            raise ValueError(msg)
    labeled = (("base_gguf_path", base_abs), ("out_gguf_path", out_abs), ("backup_gguf_path", backup_abs), ("intermediate_gguf_path", inter_abs))
    for lbl, p in labeled:
        if Path(p).is_symlink():
            raise ValueError(f"{lbl} must not be a symlink (got {p!r})")
        if os.path.isdir(p):
            raise ValueError(f"{lbl} must be a file path, not a directory (got {p!r})")
    for i, (la, pa) in enumerate(labeled):
        for lb, pb in labeled[i + 1 :]:
            try:
                if os.path.samefile(pa, pb):
                    raise ValueError(f"{lb} collides with {la} (same file)")
            except OSError:
                pass


def _validate_plan_document(prune_plan: object) -> tuple[list[Mapping[str, Any]], dict[str, Any], dict[str, Any]]:
    if not isinstance(prune_plan, Mapping) or prune_plan.get("schema") != SCHEMA:
        raise ValueError(f"prune_plan must be a JSON object with schema {SCHEMA!r}")
    layers = _require_field(prune_plan, "layers", "prune_plan")
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence) or not layers:
        raise ValueError("prune_plan.layers must be a non-empty list")
    seen: set[int] = set()
    for idx, entry in enumerate(layers):
        ctx = f"prune_plan.layers[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{ctx} must be a JSON object")
        lid = _require_int(_require_field(entry, "layer", ctx), f"{ctx}.layer", min_value=0, max_value=MAX_INT64)
        if lid in seen:
            raise ValueError(f"duplicate layer index {lid} in prune_plan.layers")
        seen.add(lid)
        remap = _require_field(entry, "router_remap", ctx)
        groups = _require_field(entry, "merge_groups", ctx)
        if isinstance(remap, (str, bytes, bytearray)) or not isinstance(remap, Sequence) or not remap:
            raise ValueError(f"{ctx}.router_remap must be a non-empty list")
        if isinstance(groups, (str, bytes, bytearray)) or not isinstance(groups, Sequence):
            raise ValueError(f"{ctx}.merge_groups must be a list")
        if not isinstance(_require_field(entry, "router_renormalization", ctx), Mapping):
            raise ValueError(f"{ctx}.router_renormalization must be a JSON object")
        if "compression_ratio" in entry and _require_finite_float(entry["compression_ratio"], f"{ctx}.compression_ratio") <= 0.0:
            raise ValueError(f"{ctx}.compression_ratio must be > 0")
    gate_raw = _require_field(prune_plan, "quality_gate", "prune_plan")
    if not isinstance(gate_raw, Mapping):
        raise ValueError("prune_plan.quality_gate must be a JSON object")
    gate = dict(gate_raw)
    verdict = _require_field(gate, "verdict", "prune_plan.quality_gate")
    if verdict not in VERDICTS:
        raise ValueError(f"prune_plan.quality_gate.verdict must be one of {', '.join(VERDICTS)}")
    kld_max = _require_finite_float(_require_field(gate, "kld_max", "prune_plan.quality_gate"), "prune_plan.quality_gate.kld_max")
    if kld_max <= 0.0:
        raise ValueError("prune_plan.quality_gate.kld_max must be > 0")
    raw_kld = _require_field(gate, "kld_measured", "prune_plan.quality_gate")
    kld_m = None if raw_kld is None else _require_finite_float(raw_kld, "prune_plan.quality_gate.kld_measured")
    if kld_m is not None and kld_m < 0.0:
        raise ValueError("prune_plan.quality_gate.kld_measured must be >= 0")
    expected = _gate_verdict(kld_m, kld_max)
    if verdict != expected:
        raise ValueError(f"prune_plan.quality_gate.verdict {verdict!r} does not match expected {expected!r}")
    if "promotable" in gate:
        _pb.require_bool(gate["promotable"], "prune_plan.quality_gate.promotable")
        if gate["promotable"] != (expected == VERDICT_PASS):
            raise ValueError(f"prune_plan.quality_gate.promotable contradicts verdict {expected!r}")
    gate["kld_max"], gate["kld_measured"] = kld_max, kld_m
    totals = _require_field(prune_plan, "totals", "prune_plan")
    if not isinstance(totals, Mapping):
        raise ValueError("prune_plan.totals must be a JSON object")
    comp = totals.get("compression_ratio")
    if not isinstance(comp, Mapping) or "vram" not in comp:
        raise ValueError("prune_plan.totals.compression_ratio must be an object with a 'vram' entry")
    for axis in ("ram", "vram"):
        if axis in comp and _require_finite_float(comp[axis], f"prune_plan.totals.compression_ratio.{axis}") <= 0.0:
            raise ValueError(f"prune_plan.totals.compression_ratio.{axis} must be > 0")
    if expected == VERDICT_FAIL_KLD:
        raise ValueError("refusing to build an export plan: quality gate is FAIL_KLD_EXCEEDED")
    return list(layers), gate, dict(totals)


def _export_step(step: int, sid: str, argv: list[str] | None, checklist: str, *, manual: bool, required: bool) -> dict[str, Any]:
    return {"step": step, "id": sid, "manual": manual, "required": required, "argv": argv, "checklist": checklist}


def build_healing_export_plan(prune_plan: object, *, base_gguf_path: object, out_gguf_path: object) -> dict[str, Any]:
    """Deterministic plain-argv offline healing + GGUF export checklist for a prune plan."""
    layers, gate, totals = _validate_plan_document(prune_plan)
    base_abs = _validate_gguf_path(base_gguf_path, "base_gguf_path")
    out_abs = _validate_gguf_path(out_gguf_path, "out_gguf_path")
    backup_abs, inter_abs = base_abs + ".mo02.bak", out_abs + ".mo02.partial"
    _reject_path_collision(base_abs, out_abs, backup_abs, inter_abs)
    summary = {k: _require_int(_require_field(totals, k, "prune_plan.totals"), f"prune_plan.totals.{k}", min_value=0)
               for k in ("experts", "experts_kept", "experts_pruned", "experts_merged", "bytes_saved")}
    summary["layers"] = len(layers)
    summary["compression_ratio"] = _norm_zero(round(_require_finite_float(totals["compression_ratio"]["vram"], "prune_plan.totals.compression_ratio.vram"), RATIO_DECIMALS))
    verdict = str(gate["verdict"])
    blockers = ["KLD unmeasured (HOLD_UNVERIFIED): run step 3 and re-plan with --kld-measured; require PASS before promotion"] if verdict == VERDICT_HOLD else []
    return {
        "schema": SCHEMA, "kind": EXPORT_PLAN_KIND, "shell": False,
        "argv_policy": "plain argv lists only; run with shell=False and never join them into a shell string",
        "promotable": verdict == VERDICT_PASS, "promotion": verdict, "promotion_blockers": blockers,
        "quality_gate": {k: gate[k] for k in ("verdict", "kld_measured", "kld_max", "promotable") if k in gate},
        "base_gguf": base_abs, "out_gguf": out_abs, "intermediate_gguf": inter_abs, "backup_gguf": backup_abs,
        "summary": summary,
        "recipes": [{"layer": l["layer"], "merge_groups": l["merge_groups"], "router_remap": l["router_remap"], "router_renormalization": l["router_renormalization"]} for l in layers],
        "steps": [
            _export_step(1, "backup_base", ["cp", "--", base_abs, backup_abs], "Verify the byte-for-byte backup exists before any surgery on the base GGUF.", manual=False, required=True),
            _export_step(2, "apply_prune_merge_and_heal_router", None, "Offline tensor surgery per plan recipe: delete pruned experts, replace survivors with weighted averages, rewrite router rows and renormalize top-k weights. Never write in place.", manual=True, required=True),
            _export_step(3, "measure_kld", ["llama-perplexity", "-m", inter_abs, "-f", "<eval-data>", "--kl-divergence-base", base_abs, "-t", "<threads>", "-c", "<ctx>"], "Record 'Mean KLD' and re-plan with --kld-measured; require PASS before promotion.", manual=False, required=True),
            _export_step(4, "measure_niah", None, "Advisory: run the NIAH benchmark on base and pruned GGUF and compare recall.", manual=True, required=False),
            _export_step(5, "finalize_export", ["mv", "--", inter_abs, out_abs], "Atomic rename of the verified intermediate into the export path.", manual=False, required=True),
            _export_step(6, "verify_export", ["python3", "gguf-py/gguf/scripts/gguf_dump.py", "--no-tensors", out_abs], "Confirm expert counts and router shapes match the plan.", manual=False, required=True),
        ],
        "guardrails": [
            "never writes the base GGUF in place",
            "out_gguf_path must differ from base_gguf_path and its backup",
            "no '..' traversal, leading '-', symlinks, control chars or backslashes in paths",
            "promotion requires a measured KLD receipt (PASS); HOLD_UNVERIFIED and FAIL_KLD_EXCEEDED never promote",
        ],
    }


def format_export_plan(doc: Mapping[str, Any]) -> str:
    lines = [f"schema: {doc['schema']}", f"kind: {doc['kind']}", f"base: {doc['base_gguf']}", f"out: {doc['out_gguf']}", f"promotion: {doc['promotion']} promotable={doc['promotable']}"]
    lines.extend(f"blocker: {b}" for b in doc["promotion_blockers"])
    for s in doc["steps"]:
        cmd = shlex.join(s["argv"]) if s["argv"] is not None else "(manual step)"
        lines.append(f"{s['step']}. [{'manual' if s['manual'] else 'argv'}/{'required' if s['required'] else 'advisory'}] {s['id']}: {cmd}")
        lines.append(f"   {s['checklist']}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="moe_pruner", description="MO-02 trace-driven offline MoE expert pruning and similarity merging planner")
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Plan dead/cold expert pruning and cosine merging from a routing trace")
    for flag, kw in (
        ("--trace", {"required": True}), ("--target-keep-ratio", {"type": float, "default": DEFAULT_TARGET_KEEP_RATIO}),
        ("--min-experts-per-layer", {"type": int, "default": None}), ("--merge-sim-threshold", {"type": float, "default": DEFAULT_MERGE_SIM_THRESHOLD}),
        ("--kld-measured", {"type": float, "default": None}), ("--kld-max", {"type": float, "default": DEFAULT_KLD_MAX}),
        ("--json", {"action": "store_true"}),
    ):
        plan.add_argument(flag, **kw)
    export = sub.add_parser("export", help="Build the offline healing + GGUF export checklist for a plan")
    for flag, kw in (
        ("--plan", {"required": True}), ("--base-gguf", {"required": True}),
        ("--out-gguf", {"required": True}), ("--json", {"action": "store_true"}),
    ):
        export.add_argument(flag, **kw)
    return ap


def _dispatch(args: argparse.Namespace) -> Any:
    if args.command == "plan":
        doc = plan_expert_pruning(
            load_json_document(args.trace, "trace"), target_keep_ratio=args.target_keep_ratio,
            min_experts_per_layer=args.min_experts_per_layer, merge_sim_threshold=args.merge_sim_threshold,
            kld_measured=args.kld_measured, kld_max=args.kld_max,
        )
        return doc if args.json else format_plan(doc)
    doc = build_healing_export_plan(load_json_document(args.plan, "plan"), base_gguf_path=args.base_gguf, out_gguf_path=args.out_gguf)
    return doc if args.json else format_export_plan(doc)


def main(argv: Sequence[str] | None = None) -> int:
    return _pb.run_planner_cli(_build_parser, _dispatch, error_cls=(OSError, ValueError, OverflowError, RecursionError), argv=argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
