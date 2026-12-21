#!/usr/bin/env python3
"""
MO-08: Adaptive looped-depth controller and per-request plan selector for .kloop v3.

Two deterministic, stdlib-only pieces:

  1. select_kloop_plan(...): maps task/complexity features (task_class,
     prompt_tokens, entropy_hint, has_code_or_math) to a .kloop v3 plan tier
     (0/easy, 1/medium, 2/hard) and the env vars that pin it:
     MINICPM5_LOOP_PASS_SPEC, MINICPM5_LOOP_PLAN_IDX, MINICPM5_LOOP_PASSES.

  2. AdaptiveLoopController: per-token confidence early-exit controller. At each
     pass t in [1..max_passes] it takes the top-2 probabilities (or logits), or a
     normalized entropy, plus the top-1 token ID, and exits early at
     t >= min_passes ONLY when (top1_margin >= margin_threshold and
     entropy <= entropy_threshold) holds for stability_k consecutive passes
     with an identical top-1 token ID. Otherwise it runs up to max_passes.

Every input is validated fail-closed: bool, NaN, Inf, oversized 10**400,
negative/zero pass bounds, min_passes > max_passes, NaN/Infinity or duplicate
keys in JSON input. All errors are ValueError subclasses; the CLI maps them to
exit code 2 without a traceback.

CLI:
  python3 -m tools.sandrune.kloop_adaptive plan --task-class code --prompt-tokens 4096 --json
  python3 -m tools.sandrune.kloop_adaptive simulate --traces traces.json --json
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import sys
from typing import Any

SCHEMA = "sandrune.kloop_adaptive_mo08.v1"
PLAN_NAMES: tuple[str, ...] = ("easy", "medium", "hard")
DEFAULT_MIN_PASSES = 1
DEFAULT_MAX_PASSES = 8
MAX_LOOP_PASSES = 64
MAX_PROMPT_TOKENS = 10_000_000
MAX_TOKEN_ID = (1 << 63) - 1
MAX_JSON_BYTES = 64 * 1024 * 1024

ENV_PASS_SPEC = "MINICPM5_LOOP_PASS_SPEC"
ENV_PLAN_IDX = "MINICPM5_LOOP_PLAN_IDX"
ENV_LOOP_PASSES = "MINICPM5_LOOP_PASSES"

# Base loop depth per plan tier before clamping to [min_passes, max_passes].
_TIER_BASE_PASSES: tuple[int, ...] = (2, 4, 8)
_TIER_ALIASES: dict[str, int] = {
    "0": 0, "1": 1, "2": 2,
    "easy": 0, "medium": 1, "hard": 2,
    "tier=0": 0, "tier=1": 1, "tier=2": 2,
}
_TASK_CLASS_WEIGHTS: dict[str, int] = {
    "chat": 0, "general": 0, "qa": 0, "question_answering": 0,
    "extraction": 0, "rewrite": 0, "editing": 0,
    "summarization": 1, "translation": 1, "creative": 1, "writing": 1,
    "code": 2, "coding": 2, "math": 2, "reasoning": 2,
    "analysis": 2, "planning": 2, "agent": 2, "tool_use": 2,
}
_CODE_OR_MATH_CLASSES = frozenset({"code", "coding", "math"})
_FEATURE_KEYS = frozenset({"task_class", "prompt_tokens", "entropy_hint", "has_code_or_math"})
_PROB_TOL = 1e-6
_HISTORY_LIMIT = 4096
_JSON_INT_LIMIT = 1 << 63


class KloopAdaptiveError(ValueError):
    """Fail-closed validation error for every MO-08 input."""


class OversizedNumberError(KloopAdaptiveError, OverflowError):
    """A number (e.g. 10**400) cannot be represented as a finite float."""


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise KloopAdaptiveError(f"{name} must be an int (got {type(value).__name__}: {value!r})")
    if value > MAX_TOKEN_ID or value < -MAX_TOKEN_ID:
        raise OversizedNumberError(f"{name} is a {value.bit_length()}-bit int; only 64-bit ints are accepted")
    if min_value is not None and value < min_value:
        raise KloopAdaptiveError(f"{name} must be >= {min_value} (got {value})")
    if max_value is not None and value > max_value:
        raise KloopAdaptiveError(f"{name} must be <= {max_value} (got {value})")
    return value


def _finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KloopAdaptiveError(f"{name} must be a real number (got {type(value).__name__}: {value!r})")
    try:
        result = float(value)
    except OverflowError as exc:
        raise OversizedNumberError(f"{name} is too large for a finite float ({value.bit_length()}-bit int)") from exc
    if not math.isfinite(result):
        raise KloopAdaptiveError(f"{name} must be finite (got {value!r})")
    if min_value is not None and result < min_value:
        raise KloopAdaptiveError(f"{name} must be >= {min_value} (got {result!r})")
    if max_value is not None and result > max_value:
        raise KloopAdaptiveError(f"{name} must be <= {max_value} (got {result!r})")
    return result


def _require_no_control_chars(value: str, name: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise KloopAdaptiveError(f"{name} must not contain ASCII control characters (got {value!r})")
    return value


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Mapping):
        raise KloopAdaptiveError(f"{name} must be a mapping (got {type(value).__name__})")
    return value


def _require_sequence(value: object, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise KloopAdaptiveError(f"{name} must be a sequence (got {type(value).__name__})")
    return value


# --------------------------------------------------------------------------------------
# Strict JSON (RFC 8259) helpers
# --------------------------------------------------------------------------------------


def dumps_strict(payload: object) -> str:
    """Serialize to strict RFC-8259 JSON (allow_nan=False, ASCII, sorted keys)."""
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _json_constant(text: str) -> float:
    raise KloopAdaptiveError(f"non-finite JSON constant {text} is not allowed")


def _json_float(text: str) -> float:
    try:
        value = float(text)
    except (ValueError, OverflowError) as exc:
        raise KloopAdaptiveError(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise OversizedNumberError(f"JSON number {text!r} overflows to a non-finite float")
    return value


def _json_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise KloopAdaptiveError(f"invalid JSON integer {text!r}") from exc
    if value >= _JSON_INT_LIMIT or value <= -_JSON_INT_LIMIT:
        raise OversizedNumberError(f"JSON integer {text[:24]}... is too large")
    return value


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise KloopAdaptiveError(f"duplicate key {key!r} in JSON input")
        obj[key] = value
    return obj


def decode_strict_utf8(data: bytes) -> str:
    """Decode bytes as strict UTF-8 text (BOM and invalid sequences rejected)."""
    if isinstance(data, str):
        text = data
    elif isinstance(data, (bytes, bytearray)):
        try:
            text = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise KloopAdaptiveError(f"input is not valid UTF-8: {exc}") from exc
    else:
        raise KloopAdaptiveError(f"text input must be str or bytes (got {type(data).__name__})")
    if text.startswith("\ufeff"):
        raise KloopAdaptiveError("UTF-8 BOM is not allowed in JSON input")
    return text


def loads_strict(text: str | bytes) -> Any:
    """Parse JSON strictly: reject NaN/Infinity, 1e400, oversized ints, duplicate keys."""
    text = decode_strict_utf8(text)
    if not isinstance(text, str):
        raise KloopAdaptiveError(f"JSON input must be str or bytes (got {type(text).__name__})")
    try:
        return json.loads(
            text,
            parse_constant=_json_constant,
            parse_float=_json_float,
            parse_int=_json_int,
            object_pairs_hook=_json_object,
        )
    except json.JSONDecodeError as exc:
        raise KloopAdaptiveError(f"invalid JSON: {exc.msg} (line {exc.lineno} column {exc.colno})") from exc
    except RecursionError as exc:
        raise KloopAdaptiveError("JSON input is nested too deeply") from exc


# --------------------------------------------------------------------------------------
# Confidence features
# --------------------------------------------------------------------------------------


def softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax over finite logits."""
    _require_sequence(logits, "logits")
    values = [_finite_float(x, "logits[i]") for x in logits]
    if len(values) < 2:
        raise KloopAdaptiveError(f"logits needs at least 2 entries (got {len(values)})")
    peak = max(values)
    exps = [math.exp(x - peak) for x in values]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        raise KloopAdaptiveError("softmax of logits is not finite")
    return [e / total for e in exps]


def normalized_entropy(probs: Sequence[float]) -> float:
    """Entropy of a top-k probability slice normalized to [0, 1].

    If the slice sums to less than 1 (partial top-k), the residual mass 1 - sum
    is treated as one implicit class so a partial slice cannot fake confidence.
    """
    _require_sequence(probs, "probs")
    values = [_finite_float(p, "probs[i]", min_value=0.0, max_value=1.0) for p in probs]
    if len(values) < 2:
        raise KloopAdaptiveError(f"probs needs at least 2 entries (got {len(values)})")
    total = sum(values)
    if total > 1.0 + _PROB_TOL:
        raise KloopAdaptiveError(f"probs sum to {total!r} > 1")
    if total <= 0.0:
        raise KloopAdaptiveError("probs sum to 0; margin and entropy are undefined")
    residual = 1.0 - total
    partial = residual > _PROB_TOL
    classes = [p for p in values if p > 0.0]
    if partial:
        classes.append(residual)
    if len(classes) <= 1:
        return 0.0
    k = len(values) + (1 if partial else 0)
    scale = 1.0 if partial else total
    ent = -sum((p / scale) * math.log(p / scale) for p in classes)
    return min(1.0, max(0.0, ent / math.log(k)))


def _parse_observation(observation: Mapping[str, Any]) -> tuple[int, float, float]:
    """Return (top1_token_id, top1_margin, normalized_entropy) for one pass."""
    obs = _require_mapping(observation, "observation")
    if "top1_token_id" not in obs:
        raise KloopAdaptiveError("observation is missing 'top1_token_id'")
    token_id = _require_int(obs["top1_token_id"], "top1_token_id", min_value=0, max_value=MAX_TOKEN_ID)

    forms = [k for k in ("probs", "logits", "margin") if k in obs]
    has_pair = "top1" in obs or "top2" in obs
    if has_pair:
        forms.append("top1/top2")
    if len(forms) != 1:
        raise KloopAdaptiveError(
            "observation needs exactly one of probs, logits, top1+top2, or margin+entropy "
            f"(got {sorted(forms) or 'none'})"
        )
    if has_pair and ("top1" not in obs or "top2" not in obs):
        raise KloopAdaptiveError("observation needs both 'top1' and 'top2'")

    if forms[0] == "margin":
        margin = _finite_float(obs["margin"], "margin", min_value=-1.0, max_value=1.0)
        if "entropy" not in obs:
            raise KloopAdaptiveError("margin form requires an explicit 'entropy' in [0, 1]")
        entropy = _finite_float(obs["entropy"], "entropy", min_value=0.0, max_value=1.0)
        return token_id, margin, entropy

    if "entropy" in obs:
        raise KloopAdaptiveError(f"'entropy' is only allowed with 'margin' form (got {forms[0]})")

    if has_pair:
        probs: list[float] = [
            _finite_float(obs["top1"], "top1", min_value=0.0, max_value=1.0),
            _finite_float(obs["top2"], "top2", min_value=0.0, max_value=1.0),
        ]
    elif forms[0] == "logits":
        probs = softmax(obs["logits"])
    else:
        probs = list(_require_sequence(obs["probs"], "probs"))
    entropy = normalized_entropy(probs)
    if has_pair:
        margin = probs[0] - probs[1]
    else:
        top2 = sorted(probs, reverse=True)
        margin = top2[0] - top2[1]
    return token_id, margin, entropy


# --------------------------------------------------------------------------------------
# Plan selector
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KloopPlan:
    """Selected .kloop v3 plan tier plus the env vars that pin it."""

    plan_index: int
    pass_spec: str
    loop_passes: int
    score: int
    reasons: tuple[str, ...]
    env: dict[str, str]

    @property
    def plan_name(self) -> str:
        return PLAN_NAMES[self.plan_index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "kind": "kloop_adaptive_plan",
            "plan_index": self.plan_index,
            "plan_name": self.plan_name,
            "pass_spec": self.pass_spec,
            "loop_passes": self.loop_passes,
            "score": self.score,
            "reasons": list(self.reasons),
            "env": dict(self.env),
        }


def _normalize_task_class(raw: object) -> str:
    if not isinstance(raw, str):
        raise KloopAdaptiveError(f"task_class must be a non-empty string (got {raw!r})")
    _require_no_control_chars(raw, "task_class")
    if not raw.strip():
        raise KloopAdaptiveError(f"task_class must be a non-empty string (got {raw!r})")
    name = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if name not in _TASK_CLASS_WEIGHTS:
        allowed = ", ".join(sorted(_TASK_CLASS_WEIGHTS))
        raise KloopAdaptiveError(f"unknown task_class {name!r} (expected one of: {allowed})")
    return name


def _parse_plan_tier(item: object) -> int:
    if isinstance(item, bool):
        raise KloopAdaptiveError(f"plan tier must be 0..2 or easy/medium/hard (got {item!r})")
    if isinstance(item, int):
        return _require_int(item, "plan tier", min_value=0, max_value=2)
    if isinstance(item, str):
        _require_no_control_chars(item, "plan tier")
        key = item.strip().lower()
        if key in _TIER_ALIASES:
            return _TIER_ALIASES[key]
    raise KloopAdaptiveError(f"plan tier must be 0..2 or easy/medium/hard (got {item!r})")


def _parse_plans(plans: object) -> tuple[int, ...]:
    """Accept a Q plan count (1 or 3), a tier sequence, or "0,1,2" / "easy,medium,hard"; return sorted unique tiers."""
    if isinstance(plans, bool):
        raise KloopAdaptiveError("plans must be an int count (1 or 3) or a sequence of tiers")
    if isinstance(plans, str):
        _require_no_control_chars(plans, "plans")
        text = plans.strip()
        if text.isdigit():
            plans = int(text, 10)
        elif text:
            plans = [part for part in text.replace(";", ",").split(",")]
        else:
            raise KloopAdaptiveError("plans must not be empty")
    if isinstance(plans, int):
        if plans not in (1, 3):
            raise KloopAdaptiveError(f"plans count must be 1 (Q=1 fixed) or 3 (Q=3 auto) (got {plans})")
        return tuple(range(plans))
    items = _require_sequence(plans, "plans")
    if len(items) == 0:
        raise KloopAdaptiveError("plans must not be empty")
    tiers = sorted({_parse_plan_tier(item) for item in items})
    return tuple(tiers)


def score_prompt_complexity(prompt_complexity: Mapping[str, Any]) -> tuple[int, list[str]]:
    """Deterministic integer complexity score (>= 0) plus human-readable reasons."""
    feats = _require_mapping(prompt_complexity, "prompt_complexity")
    unknown = sorted(set(feats) - _FEATURE_KEYS)
    if unknown:
        raise KloopAdaptiveError(f"unknown prompt_complexity keys: {', '.join(unknown)}")
    if "task_class" not in feats or "prompt_tokens" not in feats:
        raise KloopAdaptiveError("prompt_complexity requires 'task_class' and 'prompt_tokens'")

    task_class = _normalize_task_class(feats["task_class"])
    prompt_tokens = _require_int(feats["prompt_tokens"], "prompt_tokens", min_value=0, max_value=MAX_PROMPT_TOKENS)

    entropy_hint: float | None = None
    if feats.get("entropy_hint") is not None:
        entropy_hint = _finite_float(feats["entropy_hint"], "entropy_hint", min_value=0.0, max_value=1.0)
    has_code_or_math = feats.get("has_code_or_math")
    if has_code_or_math is not None and not isinstance(has_code_or_math, bool):
        raise KloopAdaptiveError(f"has_code_or_math must be a bool or None (got {type(has_code_or_math).__name__})")

    score = _TASK_CLASS_WEIGHTS[task_class]
    reasons = [f"task_class={task_class} (+{score})"]

    if prompt_tokens <= 256:
        token_weight = 0
    elif prompt_tokens <= 2048:
        token_weight = 1
    else:
        token_weight = 2
    score += token_weight
    reasons.append(f"prompt_tokens={prompt_tokens} (+{token_weight})")

    if entropy_hint is not None:
        if entropy_hint < 0.25:
            entropy_weight = -1
        elif entropy_hint < 0.5:
            entropy_weight = 0
        else:
            entropy_weight = 1
        score += entropy_weight
        reasons.append(f"entropy_hint={entropy_hint} ({entropy_weight:+d})")

    code_flag = task_class in _CODE_OR_MATH_CLASSES if has_code_or_math is None else has_code_or_math
    if code_flag:
        score += 2
        reasons.append("has_code_or_math=True (+2)")
    else:
        reasons.append("has_code_or_math=False (+0)")

    score = max(0, score)
    return score, reasons


def _score_to_tier(score: int) -> int:
    if score <= 1:
        return 0
    if score <= 3:
        return 1
    return 2


def select_kloop_plan(
    prompt_complexity: Mapping[str, Any],
    *,
    plans: int | Sequence[int | str],
    min_passes: int = DEFAULT_MIN_PASSES,
    max_passes: int = DEFAULT_MAX_PASSES,
) -> KloopPlan:
    """Map prompt features to a .kloop v3 plan tier and pinning env vars."""
    lo = _require_int(min_passes, "min_passes", min_value=1, max_value=MAX_LOOP_PASSES)
    hi = _require_int(max_passes, "max_passes", min_value=1, max_value=MAX_LOOP_PASSES)
    if lo > hi:
        raise KloopAdaptiveError(f"min_passes ({lo}) must be <= max_passes ({hi})")
    available = _parse_plans(plans)

    score, reasons = score_prompt_complexity(prompt_complexity)
    desired = _score_to_tier(score)
    reasons.append(f"score={score} -> desired tier={desired} ({PLAN_NAMES[desired]})")

    lower = [t for t in available if t <= desired]
    chosen = max(lower) if lower else min(available)
    if chosen != desired:
        reasons.append(f"tier={desired} unavailable in plans {list(available)}; fell back to tier={chosen}")

    loop_passes = min(max(_TIER_BASE_PASSES[chosen], lo), hi)
    reasons.append(f"loop_passes={loop_passes} (base {_TIER_BASE_PASSES[chosen]} clamped to [{lo}, {hi}])")

    pass_spec = "fixed" if available == (0,) else f"tier={chosen}"
    env = {
        ENV_PASS_SPEC: pass_spec,
        ENV_PLAN_IDX: str(chosen),
        ENV_LOOP_PASSES: str(loop_passes),
    }
    return KloopPlan(
        plan_index=chosen,
        pass_spec=pass_spec,
        loop_passes=loop_passes,
        score=score,
        reasons=tuple(reasons),
        env=env,
    )


# --------------------------------------------------------------------------------------
# Adaptive loop controller
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PassDecision:
    """Result of one pass observation."""

    pass_index: int
    top1_token_id: int
    margin: float
    entropy: float
    confident: bool
    stability_run: int
    exited: bool


class AdaptiveLoopController:
    """Per-token confidence early-exit controller for .kloop v3 looped depth."""

    def __init__(
        self,
        min_passes: int,
        max_passes: int,
        margin_threshold: float = 0.25,
        entropy_threshold: float = 0.5,
        stability_k: int = 2,
    ) -> None:
        self.min_passes = _require_int(min_passes, "min_passes", min_value=1, max_value=MAX_LOOP_PASSES)
        self.max_passes = _require_int(max_passes, "max_passes", min_value=1, max_value=MAX_LOOP_PASSES)
        if self.min_passes > self.max_passes:
            raise KloopAdaptiveError(f"min_passes ({self.min_passes}) must be <= max_passes ({self.max_passes})")
        self.margin_threshold = _finite_float(margin_threshold, "margin_threshold", min_value=0.0, max_value=1.0)
        self.entropy_threshold = _finite_float(entropy_threshold, "entropy_threshold", min_value=0.0, max_value=1.0)
        self.stability_k = _require_int(stability_k, "stability_k", min_value=1, max_value=MAX_LOOP_PASSES)

        self._pass_index = 0
        self._stability_run = 0
        self._last_top1: int | None = None
        self._decided = False
        self._history: deque[int] = deque(maxlen=_HISTORY_LIMIT)
        self._passes_run_total = 0
        self._tokens_completed = 0

    # -- per-token state ----------------------------------------------------------------

    @property
    def pass_index(self) -> int:
        return self._pass_index

    def reset(self) -> None:
        """Start a new token."""
        self._pass_index = 0
        self._stability_run = 0
        self._last_top1 = None
        self._decided = False

    def observe(self, observation: Mapping[str, Any]) -> PassDecision:
        """Record one pass; returns whether the token exits early at this pass."""
        if self._decided:
            raise KloopAdaptiveError(
                f"token already exited at pass {self._pass_index}; call reset() before the next token"
            )
        if self._pass_index >= self.max_passes:
            raise KloopAdaptiveError(f"cannot observe pass {self._pass_index + 1} > max_passes {self.max_passes}")
        token_id, margin, entropy = _parse_observation(observation)
        self._pass_index += 1

        confident = margin >= self.margin_threshold and entropy <= self.entropy_threshold
        if confident and token_id == self._last_top1:
            run = self._stability_run + 1
        elif confident:
            run = 1
        else:
            run = 0
        self._stability_run = run
        self._last_top1 = token_id

        exited = self._pass_index >= self.min_passes and run >= self.stability_k
        if exited:
            self._decided = True
        return PassDecision(
            pass_index=self._pass_index,
            top1_token_id=token_id,
            margin=margin,
            entropy=entropy,
            confident=confident,
            stability_run=run,
            exited=exited,
        )

    def finish_token(self) -> int:
        """Close the current token and record its loop depth."""
        if self._pass_index == 0:
            raise KloopAdaptiveError("finish_token() called before any observe()")
        depth = self._pass_index
        self._history.append(depth)
        self._passes_run_total += depth
        self._tokens_completed += 1
        self.reset()
        return depth

    # -- aggregate tracking -------------------------------------------------------------

    @property
    def history(self) -> tuple[int, ...]:
        """Per-token loop depths (most recent _HISTORY_LIMIT tokens)."""
        return tuple(self._history)

    @property
    def tokens_completed(self) -> int:
        return self._tokens_completed

    @property
    def passes_run_total(self) -> int:
        return self._passes_run_total

    @property
    def passes_saved(self) -> int:
        return self._tokens_completed * self.max_passes - self._passes_run_total

    @property
    def mean_passes_run(self) -> float | None:
        if self._tokens_completed == 0:
            return None
        return self._passes_run_total / self._tokens_completed

    @property
    def compute_multiplier(self) -> float | None:
        """max_passes / mean_passes_run; > 1.0 whenever any token exited early."""
        mean = self.mean_passes_run
        if mean is None:
            return None
        return self.max_passes / mean

    # -- simulation ---------------------------------------------------------------------

    def _expand_trace(self, item: object) -> list[Mapping[str, Any]]:
        """A mapping is a constant observation for every pass; a sequence is per-pass."""
        if isinstance(item, Mapping):
            if "top1_token_id" not in item:
                raise KloopAdaptiveError("token trace mapping is missing 'top1_token_id'")
            return [item] * self.max_passes
        seq = _require_sequence(item, "token trace")
        if len(seq) == 0:
            raise KloopAdaptiveError("token trace must not be empty")
        if len(seq) > self.max_passes:
            raise KloopAdaptiveError(f"token trace has {len(seq)} passes > max_passes {self.max_passes}")
        for pos, obs in enumerate(seq, start=1):
            if not isinstance(obs, Mapping):
                raise KloopAdaptiveError(f"token trace pass {pos} must be a mapping (got {type(obs).__name__})")
        return list(seq)

    def simulate_token(self, trace: object) -> tuple[int, int | None]:
        """Replay one token trace; returns (passes_run, exit_pass or None)."""
        observations = self._expand_trace(trace)
        exit_pass: int | None = None
        for t, obs in enumerate(observations, start=1):
            decision = self.observe(obs)
            if decision.exited:
                exit_pass = t
                break
        else:
            if len(observations) < self.max_passes:
                raise KloopAdaptiveError(
                    f"token trace ended at pass {len(observations)} without a confident early exit; "
                    f"supply max_passes={self.max_passes} observations or a stable observation"
                )
        return self.finish_token(), exit_pass

    def simulate_sequence(self, token_traces: Sequence[object], *, include_details: bool = True) -> dict[str, Any]:
        """Replay a sequence of token traces and return a strict RFC-8259 JSON receipt."""
        traces = _require_sequence(token_traces, "token_traces")
        if len(traces) == 0:
            raise KloopAdaptiveError("token_traces must not be empty")
        if not isinstance(include_details, bool):
            raise KloopAdaptiveError("include_details must be a bool")

        details: list[dict[str, Any]] = []
        for index, trace in enumerate(traces):
            self.reset()
            try:
                depth, exit_pass = self.simulate_token(trace)
            except KloopAdaptiveError as exc:
                self.reset()
                raise KloopAdaptiveError(f"token_traces[{index}]: {exc}") from exc
            details.append(
                {
                    "index": index,
                    "passes_run": depth,
                    "early_exit": exit_pass is not None,
                    "exit_pass": exit_pass,
                }
            )

        depths = [d["passes_run"] for d in details]
        tokens = len(depths)
        passes_run = sum(depths)
        budget = tokens * self.max_passes
        mean = passes_run / tokens
        early = sum(1 for d in details if d["early_exit"])
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "kind": "kloop_adaptive_simulation",
            "controller": {
                "min_passes": self.min_passes,
                "max_passes": self.max_passes,
                "margin_threshold": self.margin_threshold,
                "entropy_threshold": self.entropy_threshold,
                "stability_k": self.stability_k,
            },
            "tokens": tokens,
            "passes_budget": budget,
            "passes_run": passes_run,
            "passes_saved": budget - passes_run,
            "mean_passes_run": mean,
            "compute_multiplier": self.max_passes / mean,
            "early_exit_tokens": early,
            "full_depth_tokens": tokens - early,
            "early_exit_rate": early / tokens,
            "min_passes_run": min(depths),
            "max_passes_run": max(depths),
        }
        if include_details:
            receipt["per_token"] = details
        # Round-trip through strict JSON so NaN/Inf can never escape the receipt.
        return json.loads(dumps_strict(receipt))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _cli_int(text: str, name: str) -> int:
    try:
        return int(text, 10)
    except ValueError:
        raise KloopAdaptiveError(f"{name} must be an integer (got {text!r})") from None


def _cli_float(text: str, name: str) -> float:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return _finite_float(text, name)
    if not isinstance(text, str):
        raise KloopAdaptiveError(f"{name} must be a real number (got {type(text).__name__})")
    try:
        value = float(text)
    except ValueError:
        raise KloopAdaptiveError(f"{name} must be a real number (got {text!r})") from None
    if not math.isfinite(value):
        raise KloopAdaptiveError(f"{name} must be finite (got {text!r})")
    return value


def _cli_int_or_none(text: object, name: str) -> int | None:
    return None if text is None else _cli_int(text, name)


def _cli_float_or_none(text: object, name: str) -> float | None:
    return None if text is None else _cli_float(text, name)


def _read_text_file(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise KloopAdaptiveError(f"cannot read {path}: {exc.strerror or exc}") from exc
    if len(data) > MAX_JSON_BYTES:
        raise KloopAdaptiveError(f"{path} exceeds {MAX_JSON_BYTES} bytes")
    return decode_strict_utf8(data)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="emit strict RFC-8259 JSON (accepted before or after the subcommand)")
    ap = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.kloop_adaptive",
        parents=[common],
        description="MO-08 adaptive .kloop v3 depth controller and plan selector (fail-closed, exit 2 on bad input).",
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="{plan,simulate}")

    plan = sub.add_parser("plan", parents=[common], help="select a .kloop v3 plan tier for one request")
    feat = plan.add_argument_group("features")
    feat.add_argument("--task-class", help="task class (chat, summarization, code, math, reasoning, ...)")
    feat.add_argument("--prompt-tokens", help="prompt length in tokens (>= 0)")
    feat.add_argument("--entropy-hint", help="normalized entropy hint in [0, 1]")
    tri = feat.add_mutually_exclusive_group()
    tri.add_argument("--has-code-or-math", dest="has_code_or_math", action="store_true", default=None,
                     help="prompt contains code or math")
    tri.add_argument("--no-code-or-math", dest="has_code_or_math", action="store_false",
                     help="prompt contains no code or math")
    feat.add_argument("--features-json", help="feature mapping as strict JSON (overrides the flags above)")
    plan.add_argument("--plans", default="0,1,2",
                      help="available plan tiers: '3' (Q=3 auto), '1' (Q=1 fixed), or '0,1,2' / 'easy,medium,hard'")
    plan.add_argument("--min-passes", default=str(DEFAULT_MIN_PASSES))
    plan.add_argument("--max-passes", default=str(DEFAULT_MAX_PASSES))

    sim = sub.add_parser("simulate", parents=[common], help="replay token traces through the early-exit controller")
    src = sim.add_mutually_exclusive_group(required=True)
    src.add_argument("--traces", help="path to a strict JSON traces document")
    src.add_argument("--traces-json", help="strict JSON traces document as a string")
    sim.add_argument("--min-passes")
    sim.add_argument("--max-passes")
    sim.add_argument("--margin-threshold")
    sim.add_argument("--entropy-threshold")
    sim.add_argument("--stability-k")
    sim.add_argument("--no-details", action="store_true", help="omit per_token rows from the receipt")
    return ap


def _cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    if args.features_json is not None:
        feats = loads_strict(args.features_json)
        if not isinstance(feats, dict):
            raise KloopAdaptiveError("--features-json must be a JSON object")
    else:
        if not args.task_class:
            raise KloopAdaptiveError("plan requires --task-class (or --features-json)")
        if args.prompt_tokens is None:
            raise KloopAdaptiveError("plan requires --prompt-tokens (or --features-json)")
        feats = {"task_class": args.task_class, "prompt_tokens": _cli_int(args.prompt_tokens, "--prompt-tokens")}
        if args.entropy_hint is not None:
            feats["entropy_hint"] = _cli_float(args.entropy_hint, "--entropy-hint")
        if args.has_code_or_math is not None:
            feats["has_code_or_math"] = args.has_code_or_math
    plan = select_kloop_plan(
        feats,
        plans=_parse_plans(args.plans),
        min_passes=_cli_int(args.min_passes, "--min-passes"),
        max_passes=_cli_int(args.max_passes, "--max-passes"),
    )
    return plan.to_dict()


_CONTROLLER_KEYS = ("min_passes", "max_passes", "margin_threshold", "entropy_threshold", "stability_k")
_SIM_KEYS = frozenset({"schema", "token_traces", *_CONTROLLER_KEYS})


def _cmd_simulate(args: argparse.Namespace) -> dict[str, Any]:
    if args.traces is not None:
        text = _read_text_file(args.traces)
        payload = loads_strict(text)
    else:
        payload = loads_strict(args.traces_json)
    params: dict[str, Any] = {}
    traces: Sequence[object]
    if isinstance(payload, dict):
        unknown = sorted(set(payload) - _SIM_KEYS)
        if unknown:
            raise KloopAdaptiveError(f"unknown traces document keys: {', '.join(unknown)}")
        if "schema" in payload and payload["schema"] != SCHEMA:
            raise KloopAdaptiveError(f"unsupported schema {payload['schema']!r} (expected {SCHEMA})")
        if "token_traces" not in payload:
            raise KloopAdaptiveError("traces document requires 'token_traces'")
        traces = _require_sequence(payload["token_traces"], "token_traces")
        params = {k: payload[k] for k in _CONTROLLER_KEYS if k in payload}
    else:
        traces = _require_sequence(payload, "token_traces")
    # CLI flags override the document's controller parameters when given.
    cli_overrides: dict[str, Any] = {
        "min_passes": _cli_int_or_none(args.min_passes, "--min-passes"),
        "max_passes": _cli_int_or_none(args.max_passes, "--max-passes"),
        "margin_threshold": _cli_float_or_none(args.margin_threshold, "--margin-threshold"),
        "entropy_threshold": _cli_float_or_none(args.entropy_threshold, "--entropy-threshold"),
        "stability_k": _cli_int_or_none(args.stability_k, "--stability-k"),
    }
    for key, value in cli_overrides.items():
        if value is not None:
            params[key] = value
    controller = AdaptiveLoopController(
        params.get("min_passes", DEFAULT_MIN_PASSES),
        params.get("max_passes", DEFAULT_MAX_PASSES),
        params.get("margin_threshold", 0.25),
        params.get("entropy_threshold", 0.5),
        params.get("stability_k", 2),
    )
    return controller.simulate_sequence(traces, include_details=not args.no_details)


def _format_plan(payload: Mapping[str, Any]) -> str:
    lines = [
        f"schema: {payload['schema']}",
        f"plan: {payload['plan_index']} ({payload['plan_name']}) pass_spec={payload['pass_spec']} loop_passes={payload['loop_passes']}",
        f"score: {payload['score']}",
        "reasons:",
    ]
    lines.extend(f"  - {reason}" for reason in payload["reasons"])
    lines.append("env:")
    lines.extend(f"  {key}={value}" for key, value in sorted(payload["env"].items()))
    return "\n".join(lines)


def _format_simulation(payload: Mapping[str, Any]) -> str:
    ctrl = payload["controller"]
    lines = [
        f"schema: {payload['schema']}",
        "controller: min_passes={min_passes} max_passes={max_passes} margin_threshold={margin_threshold} "
        "entropy_threshold={entropy_threshold} stability_k={stability_k}".format(**ctrl),
        f"tokens: {payload['tokens']}",
        f"passes_run: {payload['passes_run']} / budget {payload['passes_budget']} (saved {payload['passes_saved']})",
        f"mean_passes_run: {payload['mean_passes_run']:.4f}",
        f"compute_multiplier: {payload['compute_multiplier']:.4f}x",
        f"early_exit_tokens: {payload['early_exit_tokens']} (rate {payload['early_exit_rate']:.4f})",
        f"full_depth_tokens: {payload['full_depth_tokens']}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = _cmd_plan(args) if args.command == "plan" else _cmd_simulate(args)
    except (ValueError, OverflowError, RecursionError) as exc:
        message = str(exc)
        if args.json:
            print(dumps_strict({"schema": SCHEMA, "ok": False, "error": message}))
        print(f"kloop_adaptive: error: {message}", file=sys.stderr)
        return 2
    print(dumps_strict(payload) if args.json else (
        _format_plan(payload) if args.command == "plan" else _format_simulation(payload)
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
