#!/usr/bin/env python3
"""SV-09 cheap-first model cascade router (Tier 1).

Routes a prompt through a cascade of model tiers (cheap -> heavy). The initial
route picks the cheapest tier whose context window fits the prompt (or the
heaviest tier when forced). After generation, an escalation check may promote
the request to the next heavier tier when the low-cost tier produced an invalid
schema, hit the length cap, or fell below its confidence threshold.

Fail-closed: every invalid input (empty cascade, negative token counts,
non-finite / negative / boolean costs, out-of-range confidence, unknown tier)
raises ValueError. Pure stdlib, ASCII-only.

Usage:
  python3 -m tools.sandrune.cascade_router \
    --tiers-json /path/to/tiers.json --prompt-tokens 512 \
    --task-class code [--confidence 0.9] [--json]

tiers.json format (list of objects):
  [{"name": "small", "model": "qwen3-4b-q4_0", "cost_per_tok": 1.0,
    "max_ctx": 4096}, ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "sandrune.cascade_router_sv09.v1"
REQUIRED_TIER_KEYS = frozenset({"name", "model", "cost_per_tok", "max_ctx"})

DEFAULT_THRESHOLDS = {
    "code": 0.78,
    "math": 0.82,
    "chat": 0.65,
    "extract": 0.72,
    "default": 0.75,
}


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
    """Fail closed on bool, overflow, or non-finite numeric inputs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflows float: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _check_tier_label(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {value!r}")
    if not value.strip():
        raise ValueError(f"{label} must be non-empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must not contain control characters")
    return value


def _check_task_class(task_class: object) -> str:
    if not isinstance(task_class, str) or task_class.strip() == "":
        raise ValueError(
            f"task_class must be a non-empty string, got {task_class!r}"
        )
    return task_class


def _check_tiers(tiers: list[CascadeTier]) -> None:
    if not tiers:
        raise ValueError("cascade requires at least one tier")
    seen_names: set[str] = set()
    for tier in tiers:
        _check_tier_label(tier.name, "tier name")
        if tier.name in seen_names:
            raise ValueError(f"duplicate tier name {tier.name!r}")
        seen_names.add(tier.name)
        _check_tier_label(tier.model, f"tier {tier.name!r} model")
        cost = _reject_bad_number(
            tier.cost_per_tok, f"tier {tier.name!r} cost_per_tok"
        )
        if cost < 0.0:
            raise ValueError(f"tier {tier.name!r} cost_per_tok must be >= 0")
        if isinstance(tier.max_ctx, bool) or not isinstance(tier.max_ctx, int):
            raise ValueError(f"tier {tier.name!r} max_ctx must be an int")
        if tier.max_ctx <= 0:
            raise ValueError(f"tier {tier.name!r} max_ctx must be > 0")


def _threshold_for(task_class: str, thresholds: dict | None) -> float:
    _check_task_class(task_class)
    if thresholds is None:
        source = DEFAULT_THRESHOLDS
    else:
        if not isinstance(thresholds, dict):
            raise ValueError(
                f"thresholds must be a dict, got {thresholds!r}"
            )
        source = {}
        for key, value in thresholds.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"threshold key must be a non-empty string, got {key!r}"
                )
            num = _reject_bad_number(value, f"threshold {key!r}")
            if num < 0.0 or num > 1.0:
                raise ValueError(
                    f"threshold {key!r} must be in [0.0, 1.0], got {num!r}"
                )
            source[key] = num
    if task_class in source:
        return source[task_class]
    return source.get("default", DEFAULT_THRESHOLDS["default"])


def _sorted_ascending(tiers: list[CascadeTier]) -> list[CascadeTier]:
    return sorted(tiers, key=lambda t: (t.cost_per_tok, t.max_ctx, t.name))


def route_initial(
    tiers: list[CascadeTier],
    *,
    prompt_tokens: int,
    task_class: str = "default",
    force_heavy: bool = False,
) -> CascadeDecision:
    """Pick the initial tier for a prompt.

    Fail closed on empty cascades, negative token counts, invalid costs, or
    when no tier context window fits the prompt.
    """
    _check_tiers(tiers)
    _check_task_class(task_class)
    if not isinstance(force_heavy, bool):
        raise ValueError(f"force_heavy must be a bool, got {force_heavy!r}")
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
        raise ValueError(f"prompt_tokens must be an int, got {prompt_tokens!r}")
    if prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be >= 0, got {prompt_tokens}")

    eligible = [t for t in tiers if t.max_ctx >= prompt_tokens]
    if not eligible:
        raise ValueError(
            f"no tier can serve prompt_tokens={prompt_tokens} "
            f"(max max_ctx={max(t.max_ctx for t in tiers)})"
        )

    ordered = _sorted_ascending(eligible)
    threshold = _threshold_for(task_class, None)

    if force_heavy:
        chosen = ordered[-1]
        return CascadeDecision(
            selected_tier=chosen.name,
            model=chosen.model,
            escalated=False,
            reason="forced_heavy",
            confidence=1.0,
            threshold=threshold,
            task_class=task_class,
            est_compute_saved_ratio=0.0,
        )

    cheapest = ordered[0]
    heaviest = ordered[-1]
    cheapest_cost = _reject_bad_number(
        cheapest.cost_per_tok, f"tier {cheapest.name!r} cost_per_tok"
    )
    heaviest_cost = _reject_bad_number(
        heaviest.cost_per_tok, f"tier {heaviest.name!r} cost_per_tok"
    )
    if heaviest_cost > 0.0:
        saved = 1.0 - cheapest_cost / heaviest_cost
        saved = 0.0 if saved == 0.0 else saved
    else:
        saved = 0.0
    return CascadeDecision(
        selected_tier=cheapest.name,
        model=cheapest.model,
        escalated=False,
        reason="cheap_first",
        confidence=1.0,
        threshold=threshold,
        task_class=task_class,
        est_compute_saved_ratio=saved,
    )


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
    """Decide whether to escalate to the next heavier tier.

    Fail closed on NaN/Inf/bool confidence, confidence outside [0.0, 1.0], or
    an unknown current tier.
    """
    _check_tiers(tiers)
    _check_task_class(task_class)
    confidence = _reject_bad_number(confidence, "confidence")
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence!r}")
    if not isinstance(finish_reason, str):
        raise ValueError(f"finish_reason must be a str, got {finish_reason!r}")
    if not isinstance(schema_valid, bool):
        raise ValueError(f"schema_valid must be a bool, got {schema_valid!r}")
    by_name = {t.name: t for t in tiers}
    if not isinstance(current_tier, str) or current_tier not in by_name:
        raise ValueError(
            f"unknown current_tier {current_tier!r} "
            f"(known: {sorted(by_name)})"
        )
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
        raise ValueError(f"prompt_tokens must be an int, got {prompt_tokens!r}")
    if prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be >= 0, got {prompt_tokens}")

    current = by_name[current_tier]
    threshold = _threshold_for(task_class, thresholds)

    escalate_needed = (
        not schema_valid
        or finish_reason == "length"
        or confidence < threshold
        or current.max_ctx < prompt_tokens
    )
    if not escalate_needed:
        return CascadeDecision(
            selected_tier=current.name,
            model=current.model,
            escalated=False,
            reason="confidence_ok",
            confidence=confidence,
            threshold=threshold,
            task_class=task_class,
            est_compute_saved_ratio=0.0,
        )

    ordered = _sorted_ascending(tiers)
    higher = ordered[ordered.index(current) + 1 :]
    eligible_higher = [
        t for t in higher if t.max_ctx >= prompt_tokens
    ]
    if not eligible_higher:
        return CascadeDecision(
            selected_tier=current.name,
            model=current.model,
            escalated=False,
            reason="at_top_tier",
            confidence=confidence,
            threshold=threshold,
            task_class=task_class,
            est_compute_saved_ratio=0.0,
        )

    target = eligible_higher[0]
    return CascadeDecision(
        selected_tier=target.name,
        model=target.model,
        escalated=True,
        reason="escalated",
        confidence=confidence,
        threshold=threshold,
        task_class=task_class,
        est_compute_saved_ratio=0.0,
    )


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"invalid JSON constant: {token!r}")


def load_tiers(path: str | Path) -> list[CascadeTier]:
    raw = json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    if not isinstance(raw, list):
        raise ValueError("tiers-json must be a JSON list of tier objects")
    tiers = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"tier entry {idx} must be an object, got {entry!r}")
        missing = sorted(REQUIRED_TIER_KEYS - entry.keys())
        if missing:
            raise ValueError(
                f"tier entry {idx} missing required keys: {', '.join(missing)}"
            )
        tiers.append(
            CascadeTier(
                name=entry["name"],
                model=entry["model"],
                cost_per_tok=entry["cost_per_tok"],
                max_ctx=entry["max_ctx"],
            )
        )
    _check_tiers(tiers)
    return [
        CascadeTier(
            name=tier.name,
            model=tier.model,
            cost_per_tok=_reject_bad_number(
                tier.cost_per_tok, f"tier {tier.name!r} cost_per_tok"
            ),
            max_ctx=tier.max_ctx,
        )
        for tier in tiers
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
        initial = route_initial(
            tiers,
            prompt_tokens=args.prompt_tokens,
            task_class=args.task_class,
        )
        payload = {"schema": SCHEMA, "initial": asdict(initial)}
        if args.confidence is not None:
            escalation = evaluate_escalation(
                tiers,
                current_tier=initial.selected_tier,
                confidence=args.confidence,
                task_class=args.task_class,
                prompt_tokens=args.prompt_tokens,
            )
            payload["escalation"] = asdict(escalation)

        if args.as_json:
            print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        else:
            print(f"initial: {initial.selected_tier} ({initial.reason})")
            if "escalation" in payload:
                esc = payload["escalation"]
                action = "escalate -> " + esc["selected_tier"] if esc["escalated"] else "stay"
                print(f"escalation: {action} (confidence {esc['confidence']:.3f})")
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
