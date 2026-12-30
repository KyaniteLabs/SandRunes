#!/usr/bin/env python3
"""MO-08: Adaptive looped-depth controller and per-request plan selector for .kloop v3."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import sys
from typing import Any

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.kloop_adaptive_mo08.v1"
PLAN_NAMES: tuple[str, ...] = ("easy", "medium", "hard")
DEFAULT_MIN_PASSES, DEFAULT_MAX_PASSES, MAX_LOOP_PASSES = 1, 8, 64
MAX_PROMPT_TOKENS, MAX_TOKEN_ID, MAX_JSON_BYTES = 10_000_000, (1 << 63) - 1, 64 * 1024 * 1024
ENV_PASS_SPEC, ENV_PLAN_IDX, ENV_LOOP_PASSES = "MINICPM5_LOOP_PASS_SPEC", "MINICPM5_LOOP_PLAN_IDX", "MINICPM5_LOOP_PASSES"
_TIER_BASE_PASSES: tuple[int, ...] = (2, 4, 8)
_TIER_ALIASES: dict[str, int] = dict(_pb.load_planner_catalog("kloop_adaptive_tier_aliases"))
_TASK_CLASS_WEIGHTS: dict[str, int] = dict(_pb.load_planner_catalog("kloop_adaptive_task_weights"))
_CODE_OR_MATH_CLASSES = frozenset({"code", "coding", "math"})
_FEATURE_KEYS = frozenset({"task_class", "prompt_tokens", "entropy_hint", "has_code_or_math"})
_CONTROLLER_KEYS = ("min_passes", "max_passes", "margin_threshold", "entropy_threshold", "stability_k")
_SIM_KEYS = frozenset({"schema", "token_traces", *_CONTROLLER_KEYS})
_PROB_TOL, _HISTORY_LIMIT, _JSON_INT_LIMIT = 1e-6, 4096, 1 << 63


class KloopAdaptiveError(ValueError):
    """Fail-closed validation error for every MO-08 input."""


class OversizedNumberError(KloopAdaptiveError, OverflowError):
    """A number cannot be represented as a finite float."""


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise KloopAdaptiveError(f"{name} must be an int (got {type(value).__name__}: {value!r})")
    if value > MAX_TOKEN_ID or value < -MAX_TOKEN_ID:
        raise OversizedNumberError(f"{name} is a {value.bit_length()}-bit int; only 64-bit ints are accepted")
    return _pb.require_int(value, name, min_value=min_value, max_value=max_value, error_cls=KloopAdaptiveError)


def _finite_float(value: object, name: str, *, min_value: float | None = None, max_value: float | None = None) -> float:
    try:
        return _pb.require_finite_float(value, name, min_value=min_value, max_value=max_value, error_cls=KloopAdaptiveError)
    except OverflowError as exc:
        raise OversizedNumberError(f"{name} is too large for a finite float") from exc


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if isinstance(value, (str, bytes, bytearray)):
        raise KloopAdaptiveError(f"{name} must be a mapping (got {type(value).__name__})")
    return _pb.require_mapping(value, name, error_cls=KloopAdaptiveError)


def _require_sequence(value: object, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise KloopAdaptiveError(f"{name} must be a sequence (got {type(value).__name__})")
    return value


def dumps_strict(payload: object) -> str:
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _json_float(text: str) -> float:
    try:
        value = float(text)
    except (ValueError, OverflowError) as exc:
        raise KloopAdaptiveError(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise OversizedNumberError(f"JSON number {text!r} overflows to a non-finite float")
    return value


def _json_int(text: str) -> int:
    value = int(text)
    if value >= _JSON_INT_LIMIT or value <= -_JSON_INT_LIMIT:
        raise OversizedNumberError(f"JSON integer {text[:24]}... is too large")
    return value


def decode_strict_utf8(data: bytes | str) -> str:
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


MAX_JSON_DEPTH = 64


def _check_json_nesting_depth(raw: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Enforce bounded nesting even on Python 3.15+ where C json.loads is iterative."""
    depth = 0
    in_str = False
    esc = False
    for ch in raw:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > max_depth:
                raise KloopAdaptiveError(f"JSON nesting depth exceeds limit ({max_depth})")
        elif ch in "]}":
            depth = max(0, depth - 1)


def loads_strict(text: str | bytes) -> Any:
    raw = decode_strict_utf8(text)
    _check_json_nesting_depth(raw)
    try:
        return json.loads(
            raw, parse_constant=lambda t: (_ for _ in ()).throw(KloopAdaptiveError(f"non-finite JSON constant {t} is not allowed")),
            parse_float=_json_float, parse_int=_json_int,
            object_pairs_hook=lambda pairs: _pb.reject_duplicate_json_keys(pairs),
        )
    except KloopAdaptiveError:
        raise
    except (ValueError, RecursionError) as exc:
        raise KloopAdaptiveError(f"invalid JSON: {exc}") from exc


def softmax(logits: Sequence[float]) -> list[float]:
    values = [_finite_float(x, "logits[i]") for x in _require_sequence(logits, "logits")]
    if len(values) < 2:
        raise KloopAdaptiveError(f"logits needs at least 2 entries (got {len(values)})")
    peak = max(values)
    exps = [math.exp(x - peak) for x in values]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        raise KloopAdaptiveError("softmax of logits is not finite")
    return [e / total for e in exps]


def normalized_entropy(probs: Sequence[float]) -> float:
    values = [_finite_float(p, "probs[i]", min_value=0.0, max_value=1.0) for p in _require_sequence(probs, "probs")]
    if len(values) < 2:
        raise KloopAdaptiveError(f"probs needs at least 2 entries (got {len(values)})")
    total = sum(values)
    if total > 1.0 + _PROB_TOL:
        raise KloopAdaptiveError(f"probs sum to {total!r} > 1")
    if total <= 0.0:
        raise KloopAdaptiveError("probs sum to 0; margin and entropy are undefined")
    residual = 1.0 - total
    partial = residual > _PROB_TOL
    classes = [p for p in values if p > 0.0] + ([residual] if partial else [])
    if len(classes) <= 1:
        return 0.0
    scale = 1.0 if partial else total
    ent = -sum((p / scale) * math.log(p / scale) for p in classes)
    return min(1.0, max(0.0, ent / math.log(len(values) + (1 if partial else 0))))


def _parse_observation(observation: Mapping[str, Any]) -> tuple[int, float, float]:
    obs = _require_mapping(observation, "observation")
    if "top1_token_id" not in obs:
        raise KloopAdaptiveError("observation is missing 'top1_token_id'")
    token_id = _require_int(obs["top1_token_id"], "top1_token_id", min_value=0, max_value=MAX_TOKEN_ID)
    forms = [k for k in ("probs", "logits", "margin") if k in obs]
    has_pair = "top1" in obs or "top2" in obs
    if has_pair:
        forms.append("top1/top2")
    if len(forms) != 1:
        raise KloopAdaptiveError(f"observation needs exactly one of probs, logits, top1+top2, or margin+entropy (got {sorted(forms) or 'none'})")
    if has_pair and ("top1" not in obs or "top2" not in obs):
        raise KloopAdaptiveError("observation needs both 'top1' and 'top2'")
    if forms[0] == "margin":
        if "entropy" not in obs:
            raise KloopAdaptiveError("margin form requires an explicit 'entropy' in [0, 1]")
        return token_id, _finite_float(obs["margin"], "margin", min_value=-1.0, max_value=1.0), _finite_float(obs["entropy"], "entropy", min_value=0.0, max_value=1.0)
    if "entropy" in obs:
        raise KloopAdaptiveError(f"'entropy' is only allowed with 'margin' form (got {forms[0]})")
    if has_pair:
        probs = [_finite_float(obs["top1"], "top1", min_value=0.0, max_value=1.0), _finite_float(obs["top2"], "top2", min_value=0.0, max_value=1.0)]
    else:
        probs = softmax(obs["logits"]) if forms[0] == "logits" else list(_require_sequence(obs["probs"], "probs"))
    entropy = normalized_entropy(probs)
    margin = (probs[0] - probs[1]) if has_pair else (lambda t: t[0] - t[1])(sorted(probs, reverse=True))
    return token_id, margin, entropy


@dataclass(frozen=True)
class KloopPlan:
    plan_index: int
    pass_spec: str
    loop_passes: int
    score: int
    reasons: tuple[str, ...]
    env: dict[str, str]

    @property
    def plan_name(self) -> str:
        return PLAN_NAMES[self.plan_index]

    @property
    def kloop_v3_env(self) -> dict[str, str]:
        """Return v3-safe env vars for Q=1 ('fixed') or Q=3 ('tier=0..2') .kloop v3 bundles.

        The .kloop v3 runtime rejects MINICPM5_LOOP_PASSES next to a v3 adapter (the bundle owns the
        pass schedule), and MINICPM5_LOOP_PLAN_IDX pins the tier without per-prompt auto routing.
        """
        if self.pass_spec != "fixed" and self.pass_spec not in ("tier=0", "tier=1", "tier=2"):
            raise KloopAdaptiveError(f".kloop v3 runtime requires pass_spec 'fixed' or 'tier=0..2' (got {self.pass_spec!r})")
        return {ENV_PASS_SPEC: self.pass_spec, ENV_PLAN_IDX: self.env[ENV_PLAN_IDX]}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA, "kind": "kloop_adaptive_plan", "plan_index": self.plan_index,
            "plan_name": self.plan_name, "pass_spec": self.pass_spec, "loop_passes": self.loop_passes,
            "score": self.score, "reasons": list(self.reasons), "env": dict(self.env),
        }


def _normalize_task_class(raw: object) -> str:
    text = _pb.require_str(raw, "task_class", error_cls=KloopAdaptiveError)
    name = text.strip().lower().replace("-", "_").replace(" ", "_")
    if name not in _TASK_CLASS_WEIGHTS:
        raise KloopAdaptiveError(f"unknown task_class {name!r} (expected one of: {', '.join(sorted(_TASK_CLASS_WEIGHTS))})")
    return name


def _parse_plan_tier(item: object) -> int:
    if isinstance(item, int) and not isinstance(item, bool):
        return _require_int(item, "plan tier", min_value=0, max_value=2)
    if isinstance(item, str):
        _pb.reject_control_chars(item, "plan tier", error_cls=KloopAdaptiveError)
        if (key := item.strip().lower()) in _TIER_ALIASES:
            return _TIER_ALIASES[key]
    raise KloopAdaptiveError(f"plan tier must be 0..2 or easy/medium/hard (got {item!r})")


def _parse_plans(plans: object) -> tuple[int, ...]:
    if isinstance(plans, bool):
        raise KloopAdaptiveError("plans must be an int count (1 or 3) or a sequence of tiers")
    if isinstance(plans, str):
        _pb.reject_control_chars(plans, "plans", error_cls=KloopAdaptiveError)
        text = plans.strip()
        if not text:
            raise KloopAdaptiveError("plans must not be empty")
        plans = int(text, 10) if text.isdigit() else text.replace(";", ",").split(",")
    if isinstance(plans, int):
        if plans not in (1, 3):
            raise KloopAdaptiveError(f"plans count must be 1 (Q=1 fixed) or 3 (Q=3 auto) (got {plans})")
        return tuple(range(plans))
    items = _require_sequence(plans, "plans")
    if not items:
        raise KloopAdaptiveError("plans must not be empty")
    return tuple(sorted({_parse_plan_tier(it) for it in items}))


def score_prompt_complexity(prompt_complexity: Mapping[str, Any]) -> tuple[int, list[str]]:
    feats = _require_mapping(prompt_complexity, "prompt_complexity")
    if (unknown := sorted(set(feats) - _FEATURE_KEYS)):
        raise KloopAdaptiveError(f"unknown prompt_complexity keys: {', '.join(unknown)}")
    if "task_class" not in feats or "prompt_tokens" not in feats:
        raise KloopAdaptiveError("prompt_complexity requires 'task_class' and 'prompt_tokens'")
    task_class = _normalize_task_class(feats["task_class"])
    prompt_tokens = _require_int(feats["prompt_tokens"], "prompt_tokens", min_value=0, max_value=MAX_PROMPT_TOKENS)
    ent = _finite_float(feats["entropy_hint"], "entropy_hint", min_value=0.0, max_value=1.0) if feats.get("entropy_hint") is not None else None
    hcm = feats.get("has_code_or_math")
    if hcm is not None and not isinstance(hcm, bool):
        raise KloopAdaptiveError(f"has_code_or_math must be a bool or None (got {type(hcm).__name__})")
    score = _TASK_CLASS_WEIGHTS[task_class]
    tw = 0 if prompt_tokens <= 256 else (1 if prompt_tokens <= 2048 else 2)
    reasons = [f"task_class={task_class} (+{score})", f"prompt_tokens={prompt_tokens} (+{tw})"]
    score += tw
    if ent is not None:
        ew = -1 if ent < 0.25 else (0 if ent < 0.5 else 1)
        score += ew
        reasons.append(f"entropy_hint={ent} ({ew:+d})")
    code_flag = (task_class in _CODE_OR_MATH_CLASSES) if hcm is None else hcm
    score += 2 if code_flag else 0
    reasons.append(f"has_code_or_math={code_flag} (+{2 if code_flag else 0})")
    return max(0, score), reasons


def select_kloop_plan(prompt_complexity: Mapping[str, Any], *, plans: int | Sequence[int | str], min_passes: int = DEFAULT_MIN_PASSES, max_passes: int = DEFAULT_MAX_PASSES) -> KloopPlan:
    lo = _require_int(min_passes, "min_passes", min_value=1, max_value=MAX_LOOP_PASSES)
    hi = _require_int(max_passes, "max_passes", min_value=1, max_value=MAX_LOOP_PASSES)
    if lo > hi:
        raise KloopAdaptiveError(f"min_passes ({lo}) must be <= max_passes ({hi})")
    available = _parse_plans(plans)
    score, reasons = score_prompt_complexity(prompt_complexity)
    desired = 0 if score <= 1 else (1 if score <= 3 else 2)
    reasons.append(f"score={score} -> desired tier={desired} ({PLAN_NAMES[desired]})")
    lower = [t for t in available if t <= desired]
    chosen = max(lower) if lower else min(available)
    if chosen != desired:
        reasons.append(f"tier={desired} unavailable in plans {list(available)}; fell back to tier={chosen}")
    loop_passes = min(max(_TIER_BASE_PASSES[chosen], lo), hi)
    reasons.append(f"loop_passes={loop_passes} (base {_TIER_BASE_PASSES[chosen]} clamped to [{lo}, {hi}])")
    pass_spec = "fixed" if available == (0,) else f"tier={chosen}"
    return KloopPlan(chosen, pass_spec, loop_passes, score, tuple(reasons), {ENV_PASS_SPEC: pass_spec, ENV_PLAN_IDX: str(chosen), ENV_LOOP_PASSES: str(loop_passes)})


@dataclass(frozen=True)
class PassDecision:
    pass_index: int
    top1_token_id: int
    margin: float
    entropy: float
    confident: bool
    stability_run: int
    exited: bool


class AdaptiveLoopController:
    """Per-token confidence early-exit controller for .kloop v3 looped depth."""

    def __init__(self, min_passes: int, max_passes: int, margin_threshold: float = 0.25, entropy_threshold: float = 0.5, stability_k: int = 2) -> None:
        self.min_passes = _require_int(min_passes, "min_passes", min_value=1, max_value=MAX_LOOP_PASSES)
        self.max_passes = _require_int(max_passes, "max_passes", min_value=1, max_value=MAX_LOOP_PASSES)
        if self.min_passes > self.max_passes:
            raise KloopAdaptiveError(f"min_passes ({self.min_passes}) must be <= max_passes ({self.max_passes})")
        self.margin_threshold = _finite_float(margin_threshold, "margin_threshold", min_value=0.0, max_value=1.0)
        self.entropy_threshold = _finite_float(entropy_threshold, "entropy_threshold", min_value=0.0, max_value=1.0)
        self.stability_k = _require_int(stability_k, "stability_k", min_value=1, max_value=MAX_LOOP_PASSES)
        self._history: deque[int] = deque(maxlen=_HISTORY_LIMIT)
        self._passes_run_total = self._tokens_completed = 0
        self.reset()

    @property
    def pass_index(self) -> int:
        return self._pass_index

    def reset(self) -> None:
        self._pass_index = self._stability_run = 0
        self._last_top1: int | None = None
        self._decided = False

    def observe(self, observation: Mapping[str, Any]) -> PassDecision:
        if self._decided:
            raise KloopAdaptiveError(f"token already exited at pass {self._pass_index}; call reset() before the next token")
        if self._pass_index >= self.max_passes:
            raise KloopAdaptiveError(f"cannot observe pass {self._pass_index + 1} > max_passes {self.max_passes}")
        token_id, margin, entropy = _parse_observation(observation)
        self._pass_index += 1
        confident = margin >= self.margin_threshold and entropy <= self.entropy_threshold
        self._stability_run = (self._stability_run + 1 if token_id == self._last_top1 else 1) if confident else 0
        self._last_top1 = token_id
        exited = self._pass_index >= self.min_passes and self._stability_run >= self.stability_k
        if exited:
            self._decided = True
        return PassDecision(self._pass_index, token_id, margin, entropy, confident, self._stability_run, exited)

    def finish_token(self) -> int:
        if self._pass_index == 0:
            raise KloopAdaptiveError("finish_token() called before any observe()")
        depth = self._pass_index
        self._history.append(depth)
        self._passes_run_total += depth
        self._tokens_completed += 1
        self.reset()
        return depth

    @property
    def history(self) -> tuple[int, ...]:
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
        return (self._passes_run_total / self._tokens_completed) if self._tokens_completed else None

    @property
    def compute_multiplier(self) -> float | None:
        return (self.max_passes / self.mean_passes_run) if self._tokens_completed else None

    def _expand_trace(self, item: object) -> list[Mapping[str, Any]]:
        if isinstance(item, Mapping):
            if "top1_token_id" not in item:
                raise KloopAdaptiveError("token trace mapping is missing 'top1_token_id'")
            return [item] * self.max_passes
        seq = _require_sequence(item, "token trace")
        if not seq or len(seq) > self.max_passes:
            raise KloopAdaptiveError(f"token trace length must be in 1..{self.max_passes}")
        for pos, obs in enumerate(seq, start=1):
            if not isinstance(obs, Mapping):
                raise KloopAdaptiveError(f"token trace pass {pos} must be a mapping")
        return list(seq)

    def simulate_token(self, trace: object) -> tuple[int, int | None]:
        obs_list = self._expand_trace(trace)
        exit_pass: int | None = None
        for t, obs in enumerate(obs_list, start=1):
            if self.observe(obs).exited:
                exit_pass = t
                break
        else:
            if len(obs_list) < self.max_passes:
                raise KloopAdaptiveError(f"token trace ended at pass {len(obs_list)} without a confident early exit")
        return self.finish_token(), exit_pass

    def simulate_sequence(self, token_traces: Sequence[object], *, include_details: bool = True) -> dict[str, Any]:
        traces = _require_sequence(token_traces, "token_traces")
        if not traces:
            raise KloopAdaptiveError("token_traces must not be empty")
        if not isinstance(include_details, bool):
            raise KloopAdaptiveError("include_details must be a bool")
        details = []
        for idx, tr in enumerate(traces):
            self.reset()
            try:
                depth, exit_pass = self.simulate_token(tr)
            except KloopAdaptiveError as exc:
                self.reset()
                raise KloopAdaptiveError(f"token_traces[{idx}]: {exc}") from exc
            details.append({"index": idx, "passes_run": depth, "early_exit": exit_pass is not None, "exit_pass": exit_pass})
        depths = [d["passes_run"] for d in details]
        tokens, passes_run = len(depths), sum(depths)
        budget, early = tokens * self.max_passes, sum(1 for d in details if d["early_exit"])
        mean = passes_run / tokens
        receipt: dict[str, Any] = {
            "schema": SCHEMA, "kind": "kloop_adaptive_simulation",
            "controller": {k: getattr(self, k) for k in _CONTROLLER_KEYS},
            "tokens": tokens, "passes_budget": budget, "passes_run": passes_run, "passes_saved": budget - passes_run,
            "mean_passes_run": mean, "compute_multiplier": self.max_passes / mean,
            "early_exit_tokens": early, "full_depth_tokens": tokens - early, "early_exit_rate": early / tokens,
            "min_passes_run": min(depths), "max_passes_run": max(depths),
        }
        if include_details:
            receipt["per_token"] = details
        return json.loads(dumps_strict(receipt))


def _cli_int(text: str, name: str) -> int:
    try:
        return int(text, 10)
    except ValueError:
        raise KloopAdaptiveError(f"{name} must be an integer (got {text!r})") from None


def _cli_float(text: Any, name: str) -> float:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return _finite_float(text, name)
    if not isinstance(text, str):
        raise KloopAdaptiveError(f"{name} must be a real number")
    try:
        val = float(text)
    except ValueError:
        raise KloopAdaptiveError(f"{name} must be a real number (got {text!r})") from None
    if not math.isfinite(val):
        raise KloopAdaptiveError(f"{name} must be finite (got {text!r})")
    return val


def parse_task_hint(text: object) -> dict[str, Any]:
    """Parse the `sandrunes serve --kloop-adaptive` hint `TASK_CLASS[:PROMPT_TOKENS]` into prompt_complexity features.

    PROMPT_TOKENS defaults to 0 (no prompt-length weight) when omitted. Control characters, unknown task
    classes, and token counts outside 0..MAX_PROMPT_TOKENS fail closed with KloopAdaptiveError.
    """
    raw = _pb.require_str(text, "--kloop-adaptive", error_cls=KloopAdaptiveError)
    _pb.reject_control_chars(raw, "--kloop-adaptive", error_cls=KloopAdaptiveError)
    task_class, sep, tokens = raw.strip().partition(":")
    feats: dict[str, Any] = {"task_class": _normalize_task_class(task_class)}
    if sep:
        feats["prompt_tokens"] = _require_int(_cli_int(tokens.strip(), "--kloop-adaptive PROMPT_TOKENS"), "prompt_tokens", min_value=0, max_value=MAX_PROMPT_TOKENS)
    else:
        feats["prompt_tokens"] = 0
    return feats


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="emit strict RFC-8259 JSON")
    ap = argparse.ArgumentParser(prog="python3 -m tools.sandrune.kloop_adaptive", parents=[common], description="MO-08 adaptive .kloop v3 depth controller and plan selector")
    sub = ap.add_subparsers(dest="command", required=True, metavar="{plan,simulate}")
    plan = sub.add_parser("plan", parents=[common], help="select a .kloop v3 plan tier for one request")
    feat = plan.add_argument_group("features")
    for flag in ("--task-class", "--prompt-tokens", "--entropy-hint", "--features-json"):
        feat.add_argument(flag)
    tri = feat.add_mutually_exclusive_group()
    tri.add_argument("--has-code-or-math", dest="has_code_or_math", action="store_true", default=None)
    tri.add_argument("--no-code-or-math", dest="has_code_or_math", action="store_false")
    plan.add_argument("--plans", default="0,1,2")
    plan.add_argument("--min-passes", default=str(DEFAULT_MIN_PASSES))
    plan.add_argument("--max-passes", default=str(DEFAULT_MAX_PASSES))
    sim = sub.add_parser("simulate", parents=[common], help="replay token traces through the early-exit controller")
    src = sim.add_mutually_exclusive_group(required=True)
    src.add_argument("--traces")
    src.add_argument("--traces-json")
    for flag in ("--min-passes", "--max-passes", "--margin-threshold", "--entropy-threshold", "--stability-k"):
        sim.add_argument(flag)
    sim.add_argument("--no-details", action="store_true")
    return ap


def _cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    if args.features_json is not None:
        feats = loads_strict(args.features_json)
        if not isinstance(feats, dict):
            raise KloopAdaptiveError("--features-json must be a JSON object")
    else:
        if not args.task_class or args.prompt_tokens is None:
            raise KloopAdaptiveError("plan requires --task-class and --prompt-tokens (or --features-json)")
        feats = {"task_class": args.task_class, "prompt_tokens": _cli_int(args.prompt_tokens, "--prompt-tokens")}
        if args.entropy_hint is not None:
            feats["entropy_hint"] = _cli_float(args.entropy_hint, "--entropy-hint")
        if args.has_code_or_math is not None:
            feats["has_code_or_math"] = args.has_code_or_math
    return select_kloop_plan(feats, plans=_parse_plans(args.plans), min_passes=_cli_int(args.min_passes, "--min-passes"), max_passes=_cli_int(args.max_passes, "--max-passes")).to_dict()


def _cmd_simulate(args: argparse.Namespace) -> dict[str, Any]:
    if args.traces is not None:
        with open(args.traces, "rb") as fh:
            data = fh.read(MAX_JSON_BYTES + 1)
        if len(data) > MAX_JSON_BYTES:
            raise KloopAdaptiveError(f"{args.traces} exceeds {MAX_JSON_BYTES} bytes")
        payload = loads_strict(data)
    else:
        payload = loads_strict(args.traces_json)
    params: dict[str, Any] = {}
    if isinstance(payload, dict):
        if (unknown := sorted(set(payload) - _SIM_KEYS)):
            raise KloopAdaptiveError(f"unknown traces document keys: {', '.join(unknown)}")
        if "schema" in payload and payload["schema"] != SCHEMA:
            raise KloopAdaptiveError(f"unsupported schema {payload['schema']!r} (expected {SCHEMA})")
        if "token_traces" not in payload:
            raise KloopAdaptiveError("traces document requires 'token_traces'")
        traces = _require_sequence(payload["token_traces"], "token_traces")
        params = {k: payload[k] for k in _CONTROLLER_KEYS if k in payload}
    else:
        traces = _require_sequence(payload, "token_traces")
    for k, fn in (("min_passes", _cli_int), ("max_passes", _cli_int), ("margin_threshold", _cli_float), ("entropy_threshold", _cli_float), ("stability_k", _cli_int)):
        val = getattr(args, k)
        if val is not None:
            params[k] = fn(val, f"--{k.replace('_', '-')}")
    ctrl = AdaptiveLoopController(params.get("min_passes", DEFAULT_MIN_PASSES), params.get("max_passes", DEFAULT_MAX_PASSES), params.get("margin_threshold", 0.25), params.get("entropy_threshold", 0.5), params.get("stability_k", 2))
    return ctrl.simulate_sequence(traces, include_details=not args.no_details)


def _format_plan(p: Mapping[str, Any]) -> str:
    return "\n".join([
        f"schema: {p['schema']}",
        f"plan: {p['plan_index']} ({p['plan_name']}) pass_spec={p['pass_spec']} loop_passes={p['loop_passes']}",
        f"score: {p['score']}", "reasons:", *(f"  - {r}" for r in p["reasons"]),
        "env:", *(f"  {k}={v}" for k, v in sorted(p["env"].items())),
    ])


def _format_simulation(p: Mapping[str, Any]) -> str:
    c = p["controller"]
    return "\n".join([
        f"schema: {p['schema']}",
        f"controller: min_passes={c['min_passes']} max_passes={c['max_passes']} margin_threshold={c['margin_threshold']} entropy_threshold={c['entropy_threshold']} stability_k={c['stability_k']}",
        f"tokens: {p['tokens']}",
        f"passes_run: {p['passes_run']} / budget {p['passes_budget']} (saved {p['passes_saved']})",
        f"mean_passes_run: {p['mean_passes_run']:.4f}",
        f"compute_multiplier: {p['compute_multiplier']:.4f}x",
        f"early_exit_tokens: {p['early_exit_tokens']} (rate {p['early_exit_rate']:.4f})",
        f"full_depth_tokens: {p['full_depth_tokens']}",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = _cmd_plan(args) if args.command == "plan" else _cmd_simulate(args)
    except (ValueError, OverflowError, RecursionError, OSError) as exc:
        if args.json:
            print(dumps_strict({"schema": SCHEMA, "ok": False, "error": str(exc)}))
        print(f"kloop_adaptive: error: {exc}", file=sys.stderr)
        return 2
    print(dumps_strict(payload) if args.json else (_format_plan(payload) if args.command == "plan" else _format_simulation(payload)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
