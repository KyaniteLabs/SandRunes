#!/usr/bin/env python3
"""SV-09 cheap-first model cascade router (Tier 1)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.cascade_router_sv09.v1"
REQUIRED_TIER_KEYS = frozenset({"name", "model", "cost_per_tok", "max_ctx"})
DEFAULT_THRESHOLDS: dict[str, float] = dict(_pb.load_planner_catalog("cascade_router_default_thresholds"))


@dataclass(frozen=True)
class CascadeTier:
    name: str
    model: str
    cost_per_tok: float
    max_ctx: int


@dataclass(frozen=True)
class CascadeDecision:
    selected_tier: str
    model: str
    escalated: bool
    reason: str
    confidence: float
    threshold: float
    task_class: str
    est_compute_saved_ratio: float


def _reject_bad_number(value: object, label: str) -> float:
    try:
        num = _pb.require_finite_float(value, label)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows float: {value!r}") from exc
    return 0.0 if num == 0.0 else num


def _check_tier_label(value: object, label: str) -> str:
    return _pb.require_str(value, label)


def _check_task_class(task_class: object) -> str:
    if not isinstance(task_class, str) or task_class.strip() == "":
        raise ValueError(f"task_class must be a non-empty string, got {task_class!r}")
    return task_class


def _check_tiers(tiers: list[CascadeTier]) -> None:
    if not tiers:
        raise ValueError("cascade requires at least one tier")
    seen: set[str] = set()
    for tier in tiers:
        _check_tier_label(tier.name, "tier name")
        if tier.name in seen:
            raise ValueError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
        _check_tier_label(tier.model, f"tier {tier.name!r} model")
        cost = _reject_bad_number(tier.cost_per_tok, f"tier {tier.name!r} cost_per_tok")
        if cost < 0.0:
            raise ValueError(f"tier {tier.name!r} cost_per_tok must be >= 0")
        _pb.require_int(tier.max_ctx, f"tier {tier.name!r} max_ctx", min_value=1)


def _threshold_for(task_class: str, thresholds: dict | None) -> float:
    _check_task_class(task_class)
    if thresholds is None:
        source = DEFAULT_THRESHOLDS
    else:
        if not isinstance(thresholds, dict):
            raise ValueError(f"thresholds must be a dict, got {thresholds!r}")
        source = {}
        for key, value in thresholds.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"threshold key must be a non-empty string, got {key!r}")
            num = _reject_bad_number(value, f"threshold {key!r}")
            if num < 0.0 or num > 1.0:
                raise ValueError(f"threshold {key!r} must be in [0.0, 1.0], got {num!r}")
            source[key] = num
    return source[task_class] if task_class in source else source.get("default", DEFAULT_THRESHOLDS["default"])


def _sorted_ascending(tiers: list[CascadeTier]) -> list[CascadeTier]:
    return sorted(tiers, key=lambda t: (t.cost_per_tok, t.max_ctx, t.name))


def _decision(
    tier: CascadeTier,
    escalated: bool,
    reason: str,
    confidence: float,
    threshold: float,
    task_class: str,
    saved: float = 0.0,
) -> CascadeDecision:
    return CascadeDecision(tier.name, tier.model, escalated, reason, confidence, threshold, task_class, saved)


def route_initial(
    tiers: list[CascadeTier],
    *,
    prompt_tokens: int,
    task_class: str = "default",
    force_heavy: bool = False,
) -> CascadeDecision:
    """Pick the initial tier for a prompt (fail closed on invalid input)."""
    _check_tiers(tiers)
    _check_task_class(task_class)
    _pb.require_bool(force_heavy, "force_heavy")
    _pb.require_int(prompt_tokens, "prompt_tokens", min_value=0)
    eligible = [t for t in tiers if t.max_ctx >= prompt_tokens]
    if not eligible:
        raise ValueError(
            f"no tier can serve prompt_tokens={prompt_tokens} (max max_ctx={max(t.max_ctx for t in tiers)})"
        )
    ordered = _sorted_ascending(eligible)
    threshold = _threshold_for(task_class, None)
    if force_heavy:
        return _decision(ordered[-1], False, "forced_heavy", 1.0, threshold, task_class)
    cheapest, heaviest = ordered[0], ordered[-1]
    c_cost = _reject_bad_number(cheapest.cost_per_tok, f"tier {cheapest.name!r} cost_per_tok")
    h_cost = _reject_bad_number(heaviest.cost_per_tok, f"tier {heaviest.name!r} cost_per_tok")
    saved = (1.0 - c_cost / h_cost) if h_cost > 0.0 else 0.0
    return _decision(cheapest, False, "cheap_first", 1.0, threshold, task_class, 0.0 if saved == 0.0 else saved)


def evaluate_escalation(
    tiers: list[CascadeTier],
    *,
    current_tier: str,
    confidence: float,
    task_class: str = "default",
    prompt_tokens: int = 0,
    thresholds: dict | None = None,
    finish_reason: str = "stop",
    schema_valid: bool = True,
) -> CascadeDecision:
    """Decide whether to escalate to the next heavier tier."""
    _check_tiers(tiers)
    _check_task_class(task_class)
    confidence = _reject_bad_number(confidence, "confidence")
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence!r}")
    if not isinstance(finish_reason, str):
        raise ValueError(f"finish_reason must be a str, got {finish_reason!r}")
    _pb.require_bool(schema_valid, "schema_valid")
    by_name = {t.name: t for t in tiers}
    if not isinstance(current_tier, str) or current_tier not in by_name:
        raise ValueError(f"unknown current_tier {current_tier!r} (known: {sorted(by_name)})")
    _pb.require_int(prompt_tokens, "prompt_tokens", min_value=0)
    current = by_name[current_tier]
    threshold = _threshold_for(task_class, thresholds)
    if not (not schema_valid or finish_reason == "length" or confidence < threshold or current.max_ctx < prompt_tokens):
        return _decision(current, False, "confidence_ok", confidence, threshold, task_class)
    ordered = _sorted_ascending(tiers)
    higher = [t for t in ordered[ordered.index(current) + 1 :] if t.max_ctx >= prompt_tokens]
    if not higher:
        return _decision(current, False, "at_top_tier", confidence, threshold, task_class)
    return _decision(higher[0], True, "escalated", confidence, threshold, task_class)


def load_tiers(path: str | Path) -> list[CascadeTier]:
    raw = _pb.loads_strict_json(Path(path).read_text(encoding="utf-8"), reject_duplicates=False)
    if not isinstance(raw, list):
        raise ValueError("tiers-json must be a JSON list of tier objects")
    tiers: list[CascadeTier] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"tier entry {idx} must be an object, got {entry!r}")
        missing = sorted(REQUIRED_TIER_KEYS - entry.keys())
        if missing:
            raise ValueError(f"tier entry {idx} missing required keys: {', '.join(missing)}")
        tiers.append(CascadeTier(entry["name"], entry["model"], entry["cost_per_tok"], entry["max_ctx"]))
    _check_tiers(tiers)
    return [
        CascadeTier(t.name, t.model, _reject_bad_number(t.cost_per_tok, f"tier {t.name!r} cost_per_tok"), t.max_ctx)
        for t in tiers
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers-json", required=True, help="path to tiers JSON")
    parser.add_argument("--prompt-tokens", required=True, type=int)
    parser.add_argument("--task-class", default="default")
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        tiers = load_tiers(args.tiers_json)
        initial = route_initial(tiers, prompt_tokens=args.prompt_tokens, task_class=args.task_class)
        payload: dict[str, object] = {"schema": SCHEMA, "initial": asdict(initial)}
        if args.confidence is not None:
            esc = evaluate_escalation(
                tiers,
                current_tier=initial.selected_tier,
                confidence=args.confidence,
                task_class=args.task_class,
                prompt_tokens=args.prompt_tokens,
            )
            payload["escalation"] = asdict(esc)
        if args.as_json:
            print(_pb.dumps_strict_json(payload))
        else:
            print(f"initial: {initial.selected_tier} ({initial.reason})")
            if "escalation" in payload:
                esc_d = payload["escalation"]
                assert isinstance(esc_d, dict)
                action = "escalate -> " + str(esc_d["selected_tier"]) if esc_d["escalated"] else "stay"
                print(f"escalation: {action} (confidence {float(esc_d['confidence']):.3f})")
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
