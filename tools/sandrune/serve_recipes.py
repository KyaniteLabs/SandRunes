#!/usr/bin/env python3
"""Versioned, receipt-backed per-model/per-device serve recipes (TP-05 / SV-13)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import re
from pathlib import Path
from typing import Any, Iterable

import sys
try:
    from . import drafter_catalog as dc
    from . import moe_placement as mp
    from . import planner_base as _pb
    from . import roofline_ceiling as rc
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import drafter_catalog as dc  # type: ignore[no-redef]
    import moe_placement as mp  # type: ignore[no-redef]
    import planner_base as _pb  # type: ignore[no-redef]
    import roofline_ceiling as rc  # type: ignore[no-redef]

RECIPE_SCHEMA_VERSION = "sandrune.serve.recipes.v1"
RECIPE_REGISTRY_VERSION = 1
RECIPE_LABELS: tuple[str, ...] = ("lossless", "kld_gated")
RECEIPT_STATUSES: tuple[str, ...] = ("receipted", "unreceipted", "not_applicable", "fallback")
SELECTION_STATUSES: tuple[str, ...] = ("receipted", "policy", "fallback")
FALLBACK_RECIPE_ID = "fallback-sv01-defaults"

RECIPE_DEVICE_IDS: tuple[str, ...] = (
    "m1pro_hk_0x6f",
    "m4_metal",
    "steamdeck_rdna2",
    "rtx2060_maxq",
    "intel_gen9",
)
RECIPE_DEVICE_BACKENDS: dict[str, str] = {
    "m1pro_hk_0x6f": "apple_linux_vk",
    "m4_metal": "apple_metal",
    "steamdeck_rdna2": "amd_vk",
    "rtx2060_maxq": "nvidia_vk",
    "intel_gen9": "intel_vk",
}
_DEVICE_DEFAULT_PROFILE: dict[str, tuple[float, float, bool]] = {
    "m1pro_hk_0x6f": (166.9, 16.0, True),
    "m4_metal": (120.0, 24.0, True),
    "steamdeck_rdna2": (84.1, 16.0, True),
    "rtx2060_maxq": (247.12, 32.0, False),
    "intel_gen9": (32.0, 16.0, True),
}
CTX_LADDER: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
DEFAULT_UBATCH = 128
LEVER_ORDER: tuple[str, ...] = ("quant", "kv", "coopmat", "draft", "moe_cache", "slots_batch_ubatch", "context")
_RECIPE_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,63}")


class RecipeError(ValueError):
    """Raised for invalid recipe registries, refusals, and memory-guard failures."""


@dataclass(frozen=True)
class QualityReceipt:
    track: str
    kld: float | None
    ppl_delta_pct: float | None
    niah: float | None
    source: str


@dataclass(frozen=True)
class ThroughputReceipt:
    id: str
    source: str
    device: str
    model: str
    kv: str
    coopmat: bool
    depth: int
    pp512_tps: float | None
    tg64_tps: float | None


@dataclass
class ServeRecipe:
    id: str
    version: int
    device: str
    label: str
    models: tuple[str, ...]
    match: tuple[tuple[str, ...], ...]
    exclude: tuple[str, ...]
    quant: str
    kv_type: str
    coopmat: bool
    ctx: int
    ctx_overflow: str
    parallel: int
    batch: int | None
    ubatch: int | None
    draft_vocab_limit: int | None
    moe_cache_mib: int | None
    moe_cache_cpu_share: float | None
    cache_ram: str | None
    quality: QualityReceipt | None
    throughput: tuple[ThroughputReceipt, ...]
    receipt_status: dict[str, str]
    summary: str
    note: str = ""


@dataclass
class RecipeSelection:
    recipe: ServeRecipe | None
    status: str
    reason: str
    device_id: str | None
    gate: dict[str, Any] | None = None
    model_matched: bool = True


def _st(status: str, text: str) -> str:
    return f"{status}: {text}"


def _build_recipe(entry: dict[str, Any]) -> ServeRecipe:
    q = entry["quality"]
    return ServeRecipe(
        **{
            **entry,
            "models": tuple(entry["models"]),
            "match": tuple(tuple(g) for g in entry["match"]),
            "exclude": tuple(entry["exclude"]),
            "quality": QualityReceipt(**q) if q is not None else None,
            "throughput": tuple(ThroughputReceipt(**tp) for tp in entry["throughput"]),
            "receipt_status": dict(entry["receipt_status"]),
        }
    )


SERVE_RECIPES: tuple[ServeRecipe, ...] = tuple(
    _build_recipe(e) for e in _pb.load_planner_catalog("serve_recipes.serve_recipes")
)


def fallback_recipe(device_id: str | None, ctx: int) -> ServeRecipe:
    return ServeRecipe(
        id=FALLBACK_RECIPE_ID, version=RECIPE_REGISTRY_VERSION, device=device_id or "unknown", label="lossless",
        models=(), match=(), exclude=(), quant="auto", kv_type="auto", coopmat=False, ctx=ctx,
        ctx_overflow="error", parallel=1, batch=None, ubatch=None, draft_vocab_limit=None,
        moe_cache_mib=None, moe_cache_cpu_share=None, cache_ram=None, quality=None, throughput=(),
        receipt_status={name: _st("fallback", "no receipt-backed recipe; SV-01 defaults retained") for name in LEVER_ORDER},
        summary="Fallback: SV-01 safe defaults with the worst-case ctx x slots memory guard applied.",
    )


def re_fullmatch_id(value: str) -> bool:
    return _RECIPE_ID_RE.fullmatch(value) is not None


def validate_recipe(recipe: ServeRecipe, *, anchors: dict[str, rc.DeviceAnchor], catalog: dict[str, rc.ModelSpec]) -> list[str]:
    """Return schema violations for one recipe (empty list = valid)."""
    errors: list[str] = []
    if not recipe.id or not re_fullmatch_id(recipe.id):
        errors.append(f"{recipe.id!r}: id must match [a-z0-9][a-z0-9-]+")
    if recipe.version != RECIPE_REGISTRY_VERSION:
        errors.append(f"{recipe.id}: version {recipe.version} != registry version {RECIPE_REGISTRY_VERSION}")
    if recipe.device not in RECIPE_DEVICE_IDS:
        errors.append(f"{recipe.id}: unknown device {recipe.device!r}")
    elif recipe.device not in anchors:
        errors.append(f"{recipe.id}: device {recipe.device!r} has no anchor in roof_device_anchors.json")
    if recipe.label not in RECIPE_LABELS:
        errors.append(f"{recipe.id}: label {recipe.label!r} must be one of {', '.join(RECIPE_LABELS)}")
    for mid in recipe.models:
        if mid not in catalog:
            errors.append(f"{recipe.id}: model {mid!r} not in roof_model_catalog.json")
    for group in recipe.match:
        if not group or not all(tok and tok == tok.lower() for tok in group):
            errors.append(f"{recipe.id}: match groups must be non-empty lowercase token tuples")
    if recipe.kv_type not in ("auto", "f16", "q8_0", "iq4_nl", "q4_0", "sph3_kv", "sph2_kv"):
        errors.append(f"{recipe.id}: unsupported kv_type {recipe.kv_type!r}")
    if recipe.ctx_overflow not in ("error", "shift"):
        errors.append(f"{recipe.id}: ctx_overflow must be error or shift")
    if not (1 <= recipe.parallel <= rc.SERVE_MAX_PARALLEL):
        errors.append(f"{recipe.id}: parallel {recipe.parallel} out of range")
    if recipe.ctx < CTX_LADDER[0] or recipe.ctx > CTX_LADDER[-1]:
        errors.append(f"{recipe.id}: ctx {recipe.ctx} outside the ladder")
    if set(recipe.receipt_status) != set(LEVER_ORDER):
        errors.append(f"{recipe.id}: receipt_status must cover exactly {', '.join(LEVER_ORDER)}")
    for lever, status in recipe.receipt_status.items():
        if status.split(":", 1)[0].strip() not in RECEIPT_STATUSES:
            errors.append(f"{recipe.id}: lever {lever} has unknown receipt status {status!r}")
    if recipe.label == "lossless":
        if recipe.quality is not None:
            errors.append(f"{recipe.id}: lossless recipes must not carry a quality receipt")
        if recipe.kv_type not in ("auto", "f16"):
            errors.append(f"{recipe.id}: lossless recipes may only use lossless KV (got {recipe.kv_type!r})")
    else:
        if recipe.quality is not None and recipe.quality.track not in rc.QUALITY_GATE_REGISTRY:
            errors.append(f"{recipe.id}: quality track {recipe.quality.track!r} is not registered")
        if recipe.kv_type in ("auto", "f16"):
            errors.append(f"{recipe.id}: kld_gated recipes must name a lossy KV type (got {recipe.kv_type!r})")
    for tp in recipe.throughput:
        if tp.device != recipe.device:
            errors.append(f"{recipe.id}: receipt {tp.id} targets device {tp.device!r}")
        if tp.kv not in rc.KV_BYTES_PER_ELEM:
            errors.append(f"{recipe.id}: receipt {tp.id} names unknown KV type {tp.kv!r}")
        if tp.depth < 0:
            errors.append(f"{recipe.id}: receipt {tp.id} has a negative bench depth")
    if recipe.throughput and recipe.kv_type != "auto" and not any(
        tp.kv == recipe.kv_type and tp.coopmat == recipe.coopmat for tp in recipe.throughput
    ):
        errors.append(f"{recipe.id}: no receipt covers the recipe's own kv={recipe.kv_type} coopmat={recipe.coopmat} arm")
    return errors


def load_recipe_registry(
    recipes: Iterable[ServeRecipe] = SERVE_RECIPES,
    *,
    anchors: dict[str, rc.DeviceAnchor] | None = None,
    catalog: dict[str, rc.ModelSpec] | None = None,
) -> dict[str, ServeRecipe]:
    anchors = anchors if anchors is not None else rc.load_device_anchors(required_ids=RECIPE_DEVICE_IDS)
    catalog = catalog if catalog is not None else rc.load_model_catalog()
    registry: dict[str, ServeRecipe] = {}
    errors: list[str] = []
    for recipe in recipes:
        if recipe.id in registry:
            errors.append(f"duplicate recipe id {recipe.id!r}")
            continue
        errors.extend(validate_recipe(recipe, anchors=anchors, catalog=catalog))
        registry[recipe.id] = recipe
    if errors:
        raise RecipeError("invalid serve recipe registry: " + "; ".join(errors))
    return registry


def detect_recipe_device(backend: str | None) -> str | None:
    target = str(backend or "").strip()
    return next((d for d, b in RECIPE_DEVICE_BACKENDS.items() if b == target), None)


def recipe_matches_filename(recipe: ServeRecipe, filename: str | Path) -> bool:
    name = Path(str(filename)).name.lower()
    return not any(tok in name for tok in recipe.exclude) and all(any(tok in name for tok in g) for g in recipe.match)


def evaluate_recipe_gate(recipe: ServeRecipe, *, registry: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if recipe.label == "lossless":
        return None
    if recipe.quality is None:
        return rc.evaluate_quality_gate("default", kld=None, ppl_delta_pct=None, niah=None, registry=registry)
    return rc.evaluate_quality_gate(
        recipe.quality.track,
        kld=recipe.quality.kld, ppl_delta_pct=recipe.quality.ppl_delta_pct, niah=recipe.quality.niah,
        registry=registry,
    )


def recipe_is_promotable(recipe: ServeRecipe, *, registry: dict[str, Any] | None = None) -> bool:
    if recipe.label == "lossless":
        return True
    gate = evaluate_recipe_gate(recipe, registry=registry)
    return bool(gate and gate.get("verdict") == "PASS")


def recipe_selection_status(recipe: ServeRecipe) -> str:
    return "receipted" if recipe.throughput else "policy"


def select_recipe(
    model_filename: str | Path,
    device_id: str | None,
    *,
    mode: str = "auto",
    recipe_id: str | None = None,
    registry: dict[str, ServeRecipe] | None = None,
) -> RecipeSelection:
    reg = registry if registry is not None else load_recipe_registry()
    fname = Path(str(model_filename)).name
    if mode not in ("auto", "explicit"):
        raise RecipeError(f"unknown recipe mode {mode!r}")
    if mode == "explicit":
        if not recipe_id:
            raise RecipeError("explicit recipe selection requires a recipe id")
        recipe = reg.get(recipe_id)
        if recipe is None:
            raise RecipeError(f"unknown recipe {recipe_id!r} (known: {', '.join(sorted(reg))}; use `sandrune recipes` to list)")
        if device_id is not None and recipe.device != device_id:
            raise RecipeError(f"recipe {recipe.id} targets device {recipe.device}; this host is {device_id} (use --recipe auto or a recipe for this device)")
        gate = evaluate_recipe_gate(recipe)
        if gate is not None and gate.get("verdict") != "PASS":
            raise RecipeError(
                f"recipe {recipe.id} is kld_gated but its quality gate verdict is {gate['verdict']} "
                f"(missing={','.join(gate.get('missing', []))} failures={','.join(gate.get('failures', []))}); "
                "refusing to apply a lossy KV recipe without a passing gate"
            )
        matched = recipe_matches_filename(recipe, fname)
        reason = "explicit selection" if matched else f"explicit selection; {fname} is not covered by this recipe's receipts (device-level policy only)"
        return RecipeSelection(recipe, recipe_selection_status(recipe), reason, device_id, gate, matched)

    if device_id is None:
        return RecipeSelection(None, "fallback", f"no recipe device profile for this host; {fname} keeps SV-01 defaults", device_id)
    matches = [r for r in reg.values() if r.device == device_id and recipe_matches_filename(r, fname)]
    if not matches:
        return RecipeSelection(None, "fallback", f"no receipt-backed recipe for {fname} on {device_id}; SV-01 defaults retained", device_id)
    lossless = [r for r in matches if r.label == "lossless"]
    if lossless:
        return RecipeSelection(lossless[0], recipe_selection_status(lossless[0]), "matched lossless recipe", device_id)
    gated = matches[0]
    gate = evaluate_recipe_gate(gated)
    if gate is not None and gate.get("verdict") == "PASS":
        return RecipeSelection(gated, recipe_selection_status(gated), "promoted kld_gated recipe (quality gate PASS)", device_id, gate)
    return RecipeSelection(
        None, "fallback",
        f"kld_gated recipe {gated.id} not promoted: quality gate {gate['verdict'] if gate else 'n/a'}; SV-01 defaults retained",
        device_id, gate,
    )


def plan_recipe_memory(
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx: int,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
) -> dict[str, Any]:
    ctx_i, par = max(1, int(ctx)), max(1, int(parallel))
    kv_slot = rc.estimate_gguf_kv_gib(meta, ctx_i, kv_type, ubatch=ubatch, n_seq=par)
    worst_ctx = ctx_i * par
    kv_worst = rc.estimate_gguf_kv_gib(meta, worst_ctx, kv_type, ubatch=ubatch, n_seq=par)
    weights = float(model_gib) + float(draft_gib)
    overhead = rc.serve_overhead_gib(weights)
    moe = max(0, int(moe_cache_mib)) / 1024.0
    need_worst = weights + kv_worst + overhead + moe
    return {
        "ctx": ctx_i, "parallel": par, "worst_ctx": worst_ctx,
        "weights_gib": round(weights, 4), "kv_slot_shared_gib": round(kv_slot, 4),
        "kv_worst_gib": round(kv_worst, 4), "overhead_gib": round(overhead, 4),
        "moe_cache_gib": round(moe, 4), "need_worst_gib": round(need_worst, 4),
        "budget_gib": round(float(budget_gib), 4),
        "headroom_gib": round(float(budget_gib) - need_worst, 4),
        "fits": bool(need_worst <= float(budget_gib)),
    }


def resolve_recipe_ctx(
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx_target: int,
    ctx_fixed: bool,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
) -> tuple[int, str, dict[str, Any]]:
    resolved_ctx, reason = ctx_target, "fixed"
    if not ctx_fixed:
        candidates = [c for c in CTX_LADDER if c <= ctx_target] or [CTX_LADDER[0]]
        for ctx in reversed(candidates):
            mem = plan_recipe_memory(
                meta, model_gib, ctx=ctx, parallel=parallel, kv_type=kv_type, budget_gib=budget_gib,
                ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
            )
            if mem["fits"]:
                return ctx, ("target" if ctx == ctx_target else f"stepped_down_from_{ctx_target}"), mem
        resolved_ctx, reason = candidates[0], f"refused_at_{ctx_target}"
    mem = plan_recipe_memory(
        meta, model_gib, ctx=resolved_ctx, parallel=parallel, kv_type=kv_type, budget_gib=budget_gib,
        ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
    )
    return resolved_ctx, reason, mem


def _format_refusal(mem: dict[str, Any], recipe: ServeRecipe, kv_type: str) -> str:
    return (
        f"recipe {recipe.id}: worst-case ctx x slots ({mem['worst_ctx']} = {mem['ctx']} x {mem['parallel']}) needs "
        f"~{mem['need_worst_gib']:.2f} GiB (weights {mem['weights_gib']:.2f} + KV {mem['kv_worst_gib']:.2f} [{kv_type}] + "
        f"overhead {mem['overhead_gib']:.2f} + moe-cache {mem['moe_cache_gib']:.2f}) > safe budget {mem['budget_gib']:.2f} GiB; "
        "lower --ctx/--parallel, use a smaller --kv-type, or pass --recipe off for SV-01 behaviour"
    )


def _roof_estimate(device_anchor: rc.DeviceAnchor | None, model_spec: rc.ModelSpec | None, ctx: int, kv_type: str) -> tuple[float | None, str]:
    if device_anchor is None or model_spec is None:
        return None, "n/a (no device anchor or catalog geometry for this model)"
    try:
        res = rc.evaluate_roof(device_anchor, model_spec, {"ctx": int(ctx), "kv_type": kv_type})
    except rc.RoofModelError:
        return None, "n/a (roof model rejected this KV type)"
    return float(res["coupled_roof_tps"]), f"coupled W/K/A roof on anchor {device_anchor.id} at ctx {ctx}"


def plan_serve_recipe(
    selection: RecipeSelection,
    meta: dict[str, Any],
    model_gib: float,
    *,
    ctx: int,
    parallel: int,
    kv_type: str,
    budget_gib: float,
    ubatch: int = DEFAULT_UBATCH,
    draft_gib: float = 0.0,
    moe_cache_mib: int = 0,
    coopmat: bool = False,
    vendor: str = rc.KV_VENDOR_VULKAN,
    is_metal: bool = False,
    ctx_fixed: bool,
    kv_fixed: bool = False,
    batch: int | None = None,
    device_anchor: rc.DeviceAnchor | None = None,
    model_spec: rc.ModelSpec | None = None,
    model_filename: str = "",
    active_gib: float | None = None,
    host_ram_gib: float | None = None,
    host_bw_gbs: float | None = None,
    is_uma: bool | None = None,
    lora_active: bool = False,
    lora_adapted_drafter: bool = False,
    explicit_draft: bool = False,
    draft_spec_type: str | None = None,
) -> dict[str, Any]:
    recipe = selection.recipe if selection.recipe is not None else fallback_recipe(selection.device_id, ctx)
    fallback = selection.recipe is None
    kv_requested = str(kv_type or "auto")
    quality_metrics = None
    quality_track = "default"
    if recipe.quality is not None and kv_requested == recipe.kv_type:
        quality_metrics = {"kld": recipe.quality.kld, "ppl_delta_pct": recipe.quality.ppl_delta_pct, "niah": recipe.quality.niah}
        quality_track = recipe.quality.track

    def _kv_plan_at(ctx_at: int) -> tuple[dict[str, Any] | None, str, float, str]:
        if kv_requested == "auto":
            kv_eff, kv_gib, kv_reason = rc.recommend_serve_kv_type(
                meta, model_gib, ctx_at, budget_gib, requested_kv="auto", ubatch=ubatch, n_seq=parallel,
            )
            return None, kv_eff, kv_gib, kv_reason
        try:
            plan = rc.plan_serve_kv_policy(
                meta, model_gib, ctx_at, budget_gib,
                requested_kv=kv_requested, vendor=vendor, is_metal=is_metal,
                quality=quality_metrics, quality_track=quality_track, ubatch=ubatch, n_seq=parallel,
            )
        except rc.RoofModelError as exc:
            if not kv_fixed:
                raise
            kv_gib = rc.estimate_gguf_kv_gib(meta, ctx_at, kv_requested, ubatch=ubatch, n_seq=parallel)
            return None, kv_requested, kv_gib, f"explicit {kv_requested} kept (policy planner: {exc})"
        if kv_fixed and str(plan["kv_type"]) != kv_requested:
            kv_gib = rc.estimate_gguf_kv_gib(meta, ctx_at, kv_requested, ubatch=ubatch, n_seq=parallel)
            return None, kv_requested, kv_gib, f"explicit {kv_requested} kept (policy planner proposed {plan['kv_type']}: {plan['reason']})"
        return plan, str(plan["kv_type"]), float(plan["kv_gib"]), f"{plan['reason']} ({kv_requested} requested)"

    arch = str(meta.get("general.architecture") or "").strip().lower()
    n_layers = int(meta.get(f"{arch}.block_count") or 0) or None
    is_moe = (
        int(meta.get(f"{arch}.expert_count") or 0) > 1
        or (model_spec is not None and model_spec.arch == "moe")
        or (bool(arch) and dc.is_moe_target(arch))
    )
    def_bw, def_host_ram, def_uma = _DEVICE_DEFAULT_PROFILE.get(recipe.device, (100.0, 16.0, True))
    if device_anchor is not None:
        def_bw = float(device_anchor.bw_gbs)
        if def_uma and device_anchor.ram_gib > 0:
            def_host_ram = float(device_anchor.ram_gib)
    eff_bw = float(host_bw_gbs) if host_bw_gbs is not None else def_bw
    eff_uma = bool(is_uma) if is_uma is not None else def_uma
    eff_host_ram = float(host_ram_gib) if host_ram_gib is not None else (float(budget_gib) if (eff_uma and recipe.device not in _DEVICE_DEFAULT_PROFILE) else def_host_ram)
    eff_active_gib = (
        float(active_gib)
        if active_gib is not None
        else ((rc.active_weight_gb(model_spec) * rc.GB / rc.GIB) if model_spec is not None else None)
    )

    kv_plan, kv_eff, kv_gib, kv_reason = _kv_plan_at(int(ctx))
    ctx_final, ctx_reason, mem = resolve_recipe_ctx(
        meta, model_gib, ctx_target=int(ctx), ctx_fixed=ctx_fixed or fallback, parallel=parallel, kv_type=kv_eff,
        budget_gib=budget_gib, ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
    )
    if ctx_final != int(ctx):
        kv_plan, kv_eff, kv_gib, kv_reason = _kv_plan_at(ctx_final)
        mem = plan_recipe_memory(
            meta, model_gib, ctx=ctx_final, parallel=parallel, kv_type=kv_eff,
            budget_gib=budget_gib, ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=moe_cache_mib,
        )

    moe_cache_plan: dict[str, Any] | None = None
    if is_moe:
        if not mem["fits"] and moe_cache_mib <= 0:
            cand_ctxs = [int(ctx)] if (ctx_fixed or fallback) else ([c for c in reversed(CTX_LADDER) if c <= int(ctx)] or [CTX_LADDER[0]])
            for cand_c in cand_ctxs:
                c_kv_plan, c_kv_eff, c_kv_gib, c_kv_reason = _kv_plan_at(cand_c)
                c_mem = plan_recipe_memory(
                    meta, model_gib, ctx=cand_c, parallel=parallel, kv_type=c_kv_eff,
                    budget_gib=budget_gib, ubatch=ubatch, draft_gib=draft_gib, moe_cache_mib=0,
                )
                c_fit = mp.plan_moe_cache_fit(
                    float(model_gib) + float(draft_gib), float(c_mem["kv_worst_gib"]),
                    vram_budget_gib=float(budget_gib), host_ram_gib=eff_host_ram,
                    is_uma=eff_uma, active_gib=eff_active_gib, n_layers=n_layers,
                )
                if c_fit["fits"] and c_fit["moe_cache_fit"]:
                    kv_plan, kv_eff, kv_gib, kv_reason = c_kv_plan, c_kv_eff, c_kv_gib, c_kv_reason
                    ctx_final = cand_c
                    ctx_reason = "fixed_moe_cache_fit" if (ctx_fixed or fallback) else ("target_moe_cache_fit" if cand_c == int(ctx) else f"stepped_down_from_{int(ctx)}_moe_cache_fit")
                    mem = {**c_mem, "fits": True, "fits_via_moe_cache_fit": True}
                    moe_cache_plan = c_fit
                    break
        if moe_cache_plan is None:
            moe_cache_plan = mp.plan_moe_cache_fit(
                float(model_gib) + float(draft_gib), float(mem["kv_worst_gib"]),
                vram_budget_gib=float(budget_gib), host_ram_gib=eff_host_ram,
                is_uma=eff_uma, active_gib=eff_active_gib, n_layers=n_layers,
            )

    if not mem["fits"]:
        raise RecipeError(_format_refusal(mem, recipe, kv_eff))

    vocab_est = model_spec.vocab if model_spec is not None else int(meta.get(f"{arch}.vocab_size") or 0)
    target_hint = Path(str(model_filename)).name if model_filename else (model_spec.name if model_spec is not None else (arch or "dense"))
    speculative_plan = dc.plan_speculative_draft(
        target_hint,
        host_bw_gbs=eff_bw,
        is_uma=eff_uma,
        is_moe=is_moe,
        spec_type=draft_spec_type,
        lora_active=lora_active,
        lora_adapted_drafter=lora_adapted_drafter,
        explicit_request=explicit_draft or (draft_gib > 0.0),
        vocab_size=vocab_est if vocab_est > 0 else None,
        draft_vocab_limit=recipe.draft_vocab_limit,
    )
    recommended_flags: list[str] = []
    advisories: list[str] = []
    if moe_cache_plan is not None and moe_cache_plan.get("moe_cache_fit"):
        recommended_flags.extend(moe_cache_plan["flags"])
        advisories.append(str(moe_cache_plan["guidance"]))
    if speculative_plan.get("enabled") and draft_gib <= 0.0:
        recommended_flags.extend(speculative_plan["flags"])
    advisories.extend(str(a) for a in speculative_plan.get("advisories", []) if a)

    roof_tps, roof_source = _roof_estimate(device_anchor, model_spec, ctx_final, kv_eff)
    receipts = [] if fallback else [tp for tp in recipe.throughput if tp.kv == kv_eff and tp.coopmat == bool(coopmat)]
    gate = selection.gate if selection.gate is not None else (evaluate_recipe_gate(recipe) if recipe.label == "kld_gated" else None)
    return {
        "schema": RECIPE_SCHEMA_VERSION, "status": selection.status, "reason": selection.reason,
        "model": Path(str(model_filename)).name if model_filename else "",
        "model_gib": round(float(model_gib), 4), "device": recipe.device,
        "device_label": device_anchor.label if device_anchor is not None else recipe.device,
        "recipe": recipe_to_dict(recipe), "label": recipe.label,
        "promotable": recipe_is_promotable(recipe) if not fallback else False,
        "quality_gate": gate, "ctx": ctx_final, "ctx_reason": ctx_reason,
        "parallel": int(parallel), "ubatch": int(ubatch), "batch": batch,
        "coopmat": bool(coopmat) and not fallback, "kv_plan": kv_plan,
        "kv_requested": kv_requested, "kv_type": kv_eff, "kv_gib": round(kv_gib, 4),
        "kv_reason": kv_reason, "memory": mem, "fits": bool(mem["fits"]),
        "moe_cache_plan": moe_cache_plan,
        "speculative_plan": speculative_plan,
        "recommended_flags": recommended_flags,
        "advisories": advisories,
        "predicted": {
            "receipts": [asdict(tp) for tp in receipts],
            "receipted_pp512_tps": receipts[0].pp512_tps if receipts else None,
            "receipted_tg64_tps": receipts[0].tg64_tps if receipts else None,
            "receipt_depth": receipts[0].depth if receipts else None,
            "roof_tps": roof_tps, "roof_source": roof_source,
        },
        "levers": _lever_rows(recipe, fallback, kv_requested, kv_eff, kv_gib, ctx_final, parallel, ubatch, batch, coopmat, moe_cache_mib, draft_gib, moe_cache_plan),
    }


def _lever_rows(
    recipe: ServeRecipe, fallback: bool, kv_requested: str, kv_eff: str, kv_gib: float, ctx: int, parallel: int,
    ubatch: int, batch: int | None, coopmat: bool, moe_cache_mib: int, draft_gib: float,
    moe_cache_plan: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    status = recipe.receipt_status
    kv_status = status["kv"]
    if not fallback and kv_requested != recipe.kv_type:
        head, tail = kv_status.split(":", 1)
        kv_status = f"{head}: explicit --kv-type {kv_requested} overrides the recipe arm {recipe.kv_type}; {tail.strip()}"
    if moe_cache_mib > 0:
        moe_val = f"{moe_cache_mib} MiB (explicit)"
    elif moe_cache_plan is not None and moe_cache_plan.get("moe_cache_fit"):
        moe_val = " ".join(moe_cache_plan["flags"])
    else:
        moe_val = "off"
    rows = [
        ("quant", recipe.quant, status["quant"]),
        ("kv", f"{kv_requested} -> {kv_eff} ({kv_gib:.2f} GiB at ctx {ctx}, -np {parallel})", kv_status),
        ("coopmat", "on" if coopmat else "off", status["coopmat"]),
        ("draft", "off" if draft_gib <= 0.0 else f"drafter {draft_gib:.2f} GiB (explicit)", status["draft"]),
        ("moe_cache", moe_val, status["moe_cache"]),
        ("slots_batch_ubatch", f"-np {parallel} -b {batch if batch is not None else 'default'} -ub {ubatch}", status["slots_batch_ubatch"]),
        ("context", f"--ctx {ctx} --ctx-overflow {recipe.ctx_overflow}", status["context"]),
    ]
    return [{"name": name, "value": value, "status": stat} for name, value, stat in rows]


def recipe_to_dict(recipe: ServeRecipe) -> dict[str, Any]:
    out = asdict(recipe)
    out.update({
        "schema": RECIPE_SCHEMA_VERSION,
        "match": [list(g) for g in recipe.match],
        "models": list(recipe.models),
        "exclude": list(recipe.exclude),
        "throughput": [asdict(tp) for tp in recipe.throughput],
        "quality": asdict(recipe.quality) if recipe.quality is not None else None,
    })
    return out


def _device_labels() -> dict[str, str]:
    try:
        return {d: a.label for d, a in rc.load_device_anchors(required_ids=RECIPE_DEVICE_IDS).items() if d in RECIPE_DEVICE_IDS}
    except rc.RoofModelError:
        return {d: d for d in RECIPE_DEVICE_IDS}


def registry_to_dict(registry: dict[str, ServeRecipe] | None = None) -> dict[str, Any]:
    reg = registry if registry is not None else load_recipe_registry()
    return {
        "schema": RECIPE_SCHEMA_VERSION,
        "registry_version": RECIPE_REGISTRY_VERSION,
        "devices": {d: {"backend": RECIPE_DEVICE_BACKENDS[d], "label": label} for d, label in _device_labels().items()},
        "labels": list(RECIPE_LABELS),
        "receipt_statuses": list(RECEIPT_STATUSES),
        "recipes": [
            {**recipe_to_dict(r), "promotable": recipe_is_promotable(r), "quality_gate": evaluate_recipe_gate(r)}
            for r in reg.values()
        ],
    }


def format_recipe_plan(plan: dict[str, Any]) -> str:
    recipe, mem, pred = plan["recipe"], plan["memory"], plan["predicted"]
    lines = [
        f"Recipe plan: {recipe['id']} (v{recipe['version']}, label={plan['label']}, status={plan['status']}, promotable={plan['promotable']})",
        f"  model: {plan['model']} ({plan['model_gib']:.2f} GiB) | device: {plan['device']} ({plan['device_label']})",
        f"  reason: {plan['reason']}",
        *(f"  {row['name']}: {row['value']} [{row['status']}]" for row in plan["levers"]),
    ]
    if plan.get("kv_plan") is not None:
        lines.extend(f"  kv policy: {ln}" for ln in rc.format_serve_kv_policy_plan(plan["kv_plan"]).splitlines())
    else:
        lines.append(f"  kv policy: {plan['kv_requested']} -> {plan['kv_type']} ({plan['kv_reason']})")
    gate = plan.get("quality_gate")
    if plan["label"] == "kld_gated":
        if gate is not None:
            lines.append(f"  quality gate: {gate['verdict']} (track={gate.get('track')}, missing={','.join(gate.get('missing', [])) or '-'}, failures={','.join(gate.get('failures', [])) or '-'})")
        else:
            lines.append("  quality gate: n/a")
    else:
        lines.append("  quality gate: none (lossless recipe)")
    if recipe.get("note"):
        lines.append(f"  note: {recipe['note']}")
    parts = [
        f"receipted tg64 {pred['receipted_tg64_tps']:.2f} t/s (pp512 {pred['receipted_pp512_tps']:.2f} t/s, depth={pred['receipt_depth']})"
        if pred["receipted_tg64_tps"] is not None
        else "receipted tg64: none for this kv/coopmat arm",
        f"roofline estimate {pred['roof_tps']:.2f} t/s at ctx {plan['ctx']} ({pred['roof_source']})"
        if pred["roof_tps"] is not None
        else f"roofline estimate {pred['roof_source']}",
    ]
    lines.extend([
        "  predicted: " + " | ".join(parts),
        f"  RAM budget (worst-case ctx x slots = {mem['worst_ctx']} = {mem['ctx']} x {mem['parallel']}): "
        f"weights {mem['weights_gib']:.2f} + KV {mem['kv_worst_gib']:.2f} + overhead {mem['overhead_gib']:.2f} + "
        f"moe-cache {mem['moe_cache_gib']:.2f} = {mem['need_worst_gib']:.2f} GiB <= budget {mem['budget_gib']:.2f} GiB "
        f"(headroom {mem['headroom_gib']:.2f} GiB) [{'FITS' if mem['fits'] else 'OVER BUDGET'}]",
        f"  slot-shared KV estimate: {mem['kv_slot_shared_gib']:.2f} GiB",
    ])
    if plan.get("recommended_flags"):
        lines.append("  recommended flags: " + " ".join(plan["recommended_flags"]))
    for adv in plan.get("advisories") or ():
        lines.append(f"  advisory: {adv}")
    return "\n".join(lines)


def format_recipe_catalog(registry: dict[str, ServeRecipe] | None = None, *, device: str | None = None) -> str:
    reg = registry if registry is not None else load_recipe_registry()
    lines = [
        f"SandRunes serve recipes ({RECIPE_SCHEMA_VERSION}, registry v{RECIPE_REGISTRY_VERSION})",
        "recipe                                  ver device            label      quant    kv      coopmat ctx    parallel gate",
    ]
    for r in reg.values():
        if device is not None and r.device != device:
            continue
        gate = evaluate_recipe_gate(r)
        lines.append(
            f"{r.id:<39} {r.version:<3} {r.device:<17} {r.label:<10} {r.quant:<8} {r.kv_type:<7} "
            f"{'on' if r.coopmat else 'off':<7} {r.ctx:<6} {r.parallel:<8} {'-' if gate is None else gate['verdict']}"
        )
    lines.append("labels: lossless (no quality-affecting lever) | kld_gated (lossy KV; applied only behind a PASS quality gate)")
    return "\n".join(lines)


def _recipes_dir() -> Path:
    return Path(__file__).resolve().parent / "recipes"


def load_toml_recipe(name_or_path: str | Path) -> dict[str, Any]:
    import tomllib

    raw = str(name_or_path).strip()
    if not raw:
        raise RecipeError("empty recipe name or path")
    cand = Path(raw).expanduser()
    if not cand.is_file():
        cand = _recipes_dir() / f"{raw.removesuffix('.toml')}.toml"
    if not cand.is_file():
        raise RecipeError(f"TOML recipe not found: {name_or_path!r}")
    try:
        data = tomllib.loads(cand.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecipeError(f"failed to parse TOML recipe {cand.name}: {exc}") from exc
    if not isinstance(data, dict) or "recipe" not in data:
        raise RecipeError(f"invalid TOML recipe {cand.name}: missing [recipe] table")
    return {**data, "_path": str(cand)}


def list_toml_recipes(recipes_dir: Path | None = None) -> list[dict[str, Any]]:
    rdir = recipes_dir if recipes_dir is not None else _recipes_dir()
    return [load_toml_recipe(p) for p in sorted(rdir.glob("*.toml"))] if rdir.is_dir() else []


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="serve_recipes", description="List SandRunes serve recipes")
    ap.add_argument("--json", action="store_true", help="Emit the full registry as JSON")
    ap.add_argument("--device", default=None, help="Restrict the table to one device profile")
    return ap


def main(argv: list[str] | None = None) -> int:
    return _pb.run_planner_cli(
        _build_parser,
        lambda args: registry_to_dict() if args.json else format_recipe_catalog(device=args.device),
        error_cls=(RecipeError, ValueError),
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
