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
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "sandrune.cascade_router_sv09.v1"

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
    """Fail closed on bool, non-finite, or negative numeric inputs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return value


def _check_tiers(tiers: list[CascadeTier]) -> None:
    if not tiers:
        raise ValueError("cascade requires at least one tier")
    for tier in tiers:
        if not tier.name:
            raise ValueError("tier name must be non-empty")
        _reject_bad_number(tier.cost_per_tok, f"tier {tier.name!r} cost_per_tok")
        if tier.cost_per_tok < 0:
            raise ValueError(f"tier {tier.name!r} cost_per_tok must be >= 0")
        if isinstance(tier.max_ctx, bool) or not isinstance(tier.max_ctx, int):
            raise ValueError(f"tier {tier.name!r} max_ctx must be an int")
        if tier.max_ctx < 0:
            raise ValueError(f"tier {tier.name!r} max_ctx must be >= 0")


def _threshold_for(task_class: str, thresholds: dict | None) -> float:
    source = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    if task_class in source:
        return float(source[task_class])
    return float(source.get("default", DEFAULT_THRESHOLDS["default"]))


def _sorted_ascending(tiers: list[CascadeTier]) -> list[CascadeTier]:
    return sorted(tiers, key=lambda t: (t.cost_per_tok, t.name))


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
    if heaviest.cost_per_tok > 0:
        saved = 1.0 - cheapest.cost_per_tok / heaviest.cost_per_tok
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
    confidence = _reject_bad_number(confidence, "confidence")
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence!r}")
    if not isinstance(schema_valid, bool):
        raise ValueError(f"schema_valid must be a bool, got {schema_valid!r}")
    by_name = {t.name: t for t in tiers}
    if current_tier not in by_name:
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
        not schema_valid or finish_reason == "length" or confidence < threshold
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
    higher = [t for t in ordered if t.cost_per_tok > current.cost_per_tok]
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


def load_tiers(path: str | Path) -> list[CascadeTier]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("tiers-json must be a JSON list of tier objects")
    tiers = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"tier entry must be an object, got {entry!r}")
        tiers.append(
            CascadeTier(
                name=str(entry["name"]),
                model=str(entry["model"]),
                cost_per_tok=float(entry["cost_per_tok"]),
                max_ctx=int(entry["max_ctx"]),
            )
        )
    _check_tiers(tiers)
    return tiers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers-json", required=True, help="path to tiers JSON")
    parser.add_argument("--prompt-tokens", required=True, type=int)
    parser.add_argument("--task-class", default="default")
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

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
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"initial: {initial.selected_tier} ({initial.reason})")
        if "escalation" in payload:
            esc = payload["escalation"]
            action = "escalate -> " + esc["selected_tier"] if esc["escalated"] else "stay"
            print(f"escalation: {action} (confidence {esc['confidence']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())