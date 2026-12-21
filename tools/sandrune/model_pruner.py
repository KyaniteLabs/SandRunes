#!/usr/bin/env python3
"""QT-10 offline model pruning planner: depth layer-drop and width/head
pruning with a healing/distillation KLD gate.

Pure Python stdlib, strictly ASCII, fail-closed input validation. Input is a
single JSON document describing either a depth-pruning request
(`layer_importances`) or a width-pruning request (`head_importances` +
`n_kv_heads`), plus optional plan knobs. Emits strict `allow_nan=False` JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
from typing import Any, Sequence

SCHEMA = "sandrune.model_pruner_qt10.v1"

MAX_MAGNITUDE = 1e12

_DEPTH_KEYS = frozenset(
    {
        "layer_importances",
        "target_keep_ratio",
        "protect_first",
        "protect_last",
        "layer_bytes",
        "shared_bytes",
        "kld_measured",
        "kld_max",
    }
)
_WIDTH_KEYS = frozenset(
    {
        "head_importances",
        "n_kv_heads",
        "target_head_keep_ratio",
    }
)


class PruneError(ValueError):
    """Fail-closed validation error (strict subclass of ValueError)."""


def _check_finite_float(value: Any, name: str) -> float:
    """Return `value` as a finite float within +-MAX_MAGNITUDE, else raise."""
    if isinstance(value, bool):
        raise PruneError("%s must be a number, not a bool" % name)
    if isinstance(value, int):
        try:
            f = float(value)  # e.g. 10**400 raises OverflowError
        except OverflowError:
            raise PruneError("%s overflows the float range" % name) from None
    elif isinstance(value, float):
        f = value
    else:
        raise PruneError("%s must be a finite number" % name)
    if math.isnan(f) or math.isinf(f):
        raise PruneError("%s must be finite (got NaN/Inf)" % name)
    if f > MAX_MAGNITUDE or f < -MAX_MAGNITUDE:
        raise PruneError("%s must satisfy |x| <= %g" % (name, MAX_MAGNITUDE))
    return f


def _check_pos_int(value: Any, name: str) -> int:
    """Return `value` as a strictly positive int, rejecting bools."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise PruneError("%s must be a positive integer" % name)
    if value <= 0:
        raise PruneError("%s must be positive (got %d)" % (name, value))
    return value


def _check_ratio(value: Any, name: str) -> float:
    """Return `value` as a float in (0, 1]."""
    f = _check_finite_float(value, name)
    if f <= 0.0 or f > 1.0:
        raise PruneError("%s must lie in (0, 1] (got %r)" % (name, f))
    return f


def _check_importances(values: Any, name: str) -> list[float]:
    """Validate a non-empty sequence of finite non-negative importances."""
    if isinstance(values, bool) or not isinstance(values, (list, tuple)):
        raise PruneError("%s must be a list of importances" % name)
    seq = list(values)
    if not seq:
        raise PruneError("%s must not be empty" % name)
    out: list[float] = []
    for i, v in enumerate(seq):
        f = _check_finite_float(v, "%s[%d]" % (name, i))
        if f < 0.0:
            raise PruneError("%s[%d] must be non-negative" % (name, i))
        out.append(f)
    return out


def plan_depth_pruning(
    layer_importances: Sequence[float],
    *,
    target_keep_ratio: float = 0.75,
    protect_first: int = 2,
    protect_last: int = 2,
    layer_bytes: int = 100_000_000,
    shared_bytes: int = 200_000_000,
    kld_measured: float | None = None,
    kld_max: float = 0.05,
) -> dict:
    """Plan deterministic depth layer-dropping with first/last protection."""
    imps = _check_importances(layer_importances, "layer_importances")
    ratio = _check_ratio(target_keep_ratio, "target_keep_ratio")
    for name, v in (("protect_first", protect_first), ("protect_last", protect_last)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise PruneError("%s must be a non-negative integer" % name)
    if protect_first + protect_last >= len(imps):
        raise PruneError(
            "protect_first + protect_last must leave at least one droppable layer"
        )
    lb = _check_pos_int(layer_bytes, "layer_bytes")
    _check_pos_int(shared_bytes, "shared_bytes")
    kld_limit = _check_finite_float(kld_max, "kld_max")
    if kld_limit < 0.0:
        raise PruneError("kld_max must be non-negative")
    kld: float | None = None
    if kld_measured is not None:
        kld = _check_finite_float(kld_measured, "kld_measured")
        if kld < 0.0:
            raise PruneError("kld_measured must be non-negative")

    n = len(imps)
    protected = set(range(protect_first)) | set(range(n - protect_last, n))
    middle = [i for i in range(n) if i not in protected]
    min_keep = protect_first + protect_last
    target_keep = max(max(1, min_keep), int(math.floor(n * ratio)))
    target_keep = min(target_keep, n)
    n_drop = len(middle) - (target_keep - min_keep)
    # Drop lowest-importance middle layers; deterministic ascending-index
    # tie-break for equal importances.
    order = sorted(middle, key=lambda i: (imps[i], i))
    dropped = sorted(order[:n_drop])
    kept = sorted(i for i in range(n) if i not in dropped)

    total_bytes = shared_bytes + n * lb
    kept_bytes = shared_bytes + len(kept) * lb
    compression_ratio = total_bytes / kept_bytes
    est_speedup = max(1.0, n / len(kept))
    total_imp = sum(imps)
    kept_imp = sum(imps[i] for i in kept)
    retained_ratio = 1.0 if total_imp <= 0.0 else kept_imp / total_imp

    if kld is None:
        gate = "HOLD_UNVERIFIED"
    elif kld <= kld_limit:
        gate = "PASS"
    else:
        gate = "FAIL_KLD_EXCEEDED"

    if not dropped:
        healing = 0
    elif gate == "FAIL_KLD_EXCEEDED":
        healing = 100 * len(dropped) + 1000
    elif gate == "HOLD_UNVERIFIED":
        healing = 100 * len(dropped) + 200
    else:
        healing = 100 * len(dropped)

    return {
        "schema": SCHEMA,
        "kept_layers": kept,
        "dropped_layers": dropped,
        "compression_ratio": round(compression_ratio, 6),
        "est_speedup": round(est_speedup, 6),
        "retained_importance_ratio": round(retained_ratio, 6),
        "kld_gate": gate,
        "healing_steps_recommended": healing,
    }


def plan_width_pruning(
    head_importances: Sequence[float],
    *,
    n_kv_heads: int,
    target_head_keep_ratio: float = 0.75,
) -> dict:
    """Plan GQA-divisible width pruning, dropping Q heads evenly per KV group.

    Assumes contiguous grouped Q-head layout where KV group ``g`` owns Q-head
    indices ``[g * groups_total, (g + 1) * groups_total)`` with
    ``groups_total = len(head_importances) // n_kv_heads``.
    """
    imps = _check_importances(head_importances, "head_importances")
    n_kv = _check_pos_int(n_kv_heads, "n_kv_heads")
    ratio = _check_ratio(target_head_keep_ratio, "target_head_keep_ratio")
    n_q = len(imps)
    if n_q % n_kv != 0:
        raise PruneError("head_importances length must be divisible by n_kv_heads")
    groups_total = n_q // n_kv
    groups_keep = max(1, int(math.floor(groups_total * ratio)))
    groups_keep = min(groups_keep, groups_total)
    drop_per_group = groups_total - groups_keep

    kept: list[int] = []
    dropped: list[int] = []
    for g in range(n_kv):
        group = list(range(g * groups_total, (g + 1) * groups_total))
        # Drop lowest-importance heads within each KV group; ascending-index
        # tie-break keeps the result deterministic.
        order = sorted(group, key=lambda h: (imps[h], h))
        g_drop = set(order[:drop_per_group])
        for h in group:
            if h in g_drop:
                dropped.append(h)
            else:
                kept.append(h)

    kept.sort()
    dropped.sort()
    reduction = (n_q - len(kept)) / n_q
    return {
        "schema": SCHEMA,
        "kept_heads": kept,
        "dropped_heads": dropped,
        "head_reduction_ratio": round(reduction, 6),
        "gqa_valid": len(kept) % n_kv == 0 and len(kept) >= n_kv,
    }


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    """object_pairs_hook that rejects duplicate JSON keys (fail-closed)."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise PruneError("duplicate JSON key %r" % key)
        out[key] = value
    return out


def _strict_parse_float(text: str) -> float:
    """parse_float that turns 1e400-style overflow into ValueError, not inf."""
    f = float(text)
    if math.isinf(f) or math.isnan(f):
        raise ValueError("non-finite float literal %r" % text)
    return f


def _reject_constant(name: str) -> float:
    """parse_constant that rejects NaN/Infinity/-Infinity literals."""
    raise ValueError("non-finite JSON constant %r" % name)


def load_plan(payload: str) -> dict:
    """Parse a JSON payload and dispatch to depth or width pruning."""
    try:
        doc = json.loads(
            payload,
            object_pairs_hook=_reject_duplicate_keys,
            parse_float=_strict_parse_float,
            parse_constant=_reject_constant,
        )
    except RecursionError:
        raise PruneError("input JSON nesting is too deep") from None
    if not isinstance(doc, dict):
        raise PruneError("input JSON must be an object")
    has_depth = "layer_importances" in doc
    has_width = "head_importances" in doc
    if has_depth and has_width:
        raise PruneError(
            "input must specify either layer_importances or head_importances, not both"
        )
    if has_depth:
        unknown = sorted(set(doc) - _DEPTH_KEYS)
        if unknown:
            raise PruneError(
                "unknown key(s) for depth pruning: %s" % ", ".join(unknown)
            )
        kwargs = {
            k: doc[k]
            for k in (
                "target_keep_ratio",
                "protect_first",
                "protect_last",
                "layer_bytes",
                "shared_bytes",
                "kld_measured",
                "kld_max",
            )
            if k in doc
        }
        return plan_depth_pruning(doc["layer_importances"], **kwargs)
    if has_width:
        unknown = sorted(set(doc) - _WIDTH_KEYS)
        if unknown:
            raise PruneError(
                "unknown key(s) for width pruning: %s" % ", ".join(unknown)
            )
        if "n_kv_heads" not in doc:
            raise PruneError("width pruning requires n_kv_heads")
        kwargs = {"n_kv_heads": doc["n_kv_heads"]}
        if "target_head_keep_ratio" in doc:
            kwargs["target_head_keep_ratio"] = doc["target_head_keep_ratio"]
        return plan_width_pruning(doc["head_importances"], **kwargs)
    raise PruneError(
        "input must contain layer_importances or head_importances + n_kv_heads"
    )


def dumps_strict(plan: dict) -> str:
    """Serialize a plan to strict JSON (no NaN/Infinity allowed)."""
    return json.dumps(plan, allow_nan=False, sort_keys=True)


def _read_regular_file(path: str) -> str:
    """Open `path` without following symlinks and require a regular file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PruneError("input path must be a regular file")
        fh = os.fdopen(fd, "r", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        return fh.read()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QT-10 offline pruning planner")
    parser.add_argument("--in", dest="inp", required=True, help="input JSON file")
    parser.add_argument("--json", action="store_true", help="emit strict JSON")
    args = parser.parse_args(argv)
    try:
        payload = _read_regular_file(args.inp)
        plan = load_plan(payload)
    except (
        ValueError,
        OSError,
        UnicodeDecodeError,
        OverflowError,
        RecursionError,
        ZeroDivisionError,
    ) as e:
        sys.stderr.write("ERROR: %s\n" % e)
        return 2
    if args.json:
        print(dumps_strict(plan))
    else:
        if "kept_layers" in plan:
            print(
                "depth pruning: kept %d layers, dropped %d, compression %.3fx, "
                "speedup %.3fx, kld gate %s"
                % (
                    len(plan["kept_layers"]),
                    len(plan["dropped_layers"]),
                    plan["compression_ratio"],
                    plan["est_speedup"],
                    plan["kld_gate"],
                )
            )
        else:
            print(
                "width pruning: kept %d heads, dropped %d, reduction %.3f"
                % (
                    len(plan["kept_heads"]),
                    len(plan["dropped_heads"]),
                    plan["head_reduction_ratio"],
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
