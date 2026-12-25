#!/usr/bin/env python3
"""QT-10 offline model pruning planner: depth layer-drop and width/head pruning."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
from typing import Any, Sequence

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.model_pruner_qt10.v1"
MAX_MAGNITUDE = 1e12
_DEPTH_KEYS = frozenset(_pb.load_planner_catalog("model_pruner_depth_keys"))
_WIDTH_KEYS = frozenset(_pb.load_planner_catalog("model_pruner_width_keys"))


class PruneError(ValueError):
    """Fail-closed validation error (strict subclass of ValueError)."""


def _check_finite_float(value: Any, name: str) -> float:
    try:
        f = _pb.require_finite_float(value, name, error_cls=PruneError)
    except OverflowError:
        raise PruneError(f"{name} overflows the float range") from None
    if f > MAX_MAGNITUDE or f < -MAX_MAGNITUDE:
        raise PruneError(f"{name} must satisfy |x| <= {MAX_MAGNITUDE:g}")
    return f


def _check_pos_int(value: Any, name: str) -> int:
    return _pb.require_int(value, name, min_value=1, error_cls=PruneError)


def _check_ratio(value: Any, name: str) -> float:
    f = _check_finite_float(value, name)
    if f <= 0.0 or f > 1.0:
        raise PruneError(f"{name} must lie in (0, 1] (got {f!r})")
    return f


def _check_importances(values: Any, name: str) -> list[float]:
    if isinstance(values, bool) or not isinstance(values, (list, tuple)):
        raise PruneError(f"{name} must be a list of importances")
    seq = list(values)
    if not seq:
        raise PruneError(f"{name} must not be empty")
    out: list[float] = []
    for i, v in enumerate(seq):
        f = _check_finite_float(v, f"{name}[{i}]")
        if f < 0.0:
            raise PruneError(f"{name}[{i}] must be non-negative")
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
    _pb.require_int(protect_first, "protect_first", min_value=0, error_cls=PruneError)
    _pb.require_int(protect_last, "protect_last", min_value=0, error_cls=PruneError)
    if protect_first + protect_last >= len(imps):
        raise PruneError("protect_first + protect_last must leave at least one droppable layer")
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
    target_keep = min(n, max(max(1, min_keep), int(math.floor(n * ratio))))
    n_drop = len(middle) - (target_keep - min_keep)
    order = sorted(middle, key=lambda i: (imps[i], i))
    dropped = sorted(order[:n_drop])
    kept = sorted(i for i in range(n) if i not in dropped)

    compression_ratio = (shared_bytes + n * lb) / (shared_bytes + len(kept) * lb)
    est_speedup = max(1.0, n / len(kept))
    total_imp = sum(imps)
    retained_ratio = 1.0 if total_imp <= 0.0 else sum(imps[i] for i in kept) / total_imp

    gate = "HOLD_UNVERIFIED" if kld is None else ("PASS" if kld <= kld_limit else "FAIL_KLD_EXCEEDED")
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
    """Plan GQA-divisible width pruning, dropping Q heads evenly per KV group."""
    imps = _check_importances(head_importances, "head_importances")
    n_kv = _check_pos_int(n_kv_heads, "n_kv_heads")
    ratio = _check_ratio(target_head_keep_ratio, "target_head_keep_ratio")
    n_q = len(imps)
    if n_q % n_kv != 0:
        raise PruneError("head_importances length must be divisible by n_kv_heads")
    groups_total = n_q // n_kv
    drop_per_group = groups_total - min(groups_total, max(1, int(math.floor(groups_total * ratio))))
    kept: list[int] = []
    dropped: list[int] = []
    for g in range(n_kv):
        group = list(range(g * groups_total, (g + 1) * groups_total))
        g_drop = set(sorted(group, key=lambda h: (imps[h], h))[:drop_per_group])
        for h in group:
            (dropped if h in g_drop else kept).append(h)
    kept.sort()
    dropped.sort()
    return {
        "schema": SCHEMA,
        "kept_heads": kept,
        "dropped_heads": dropped,
        "head_reduction_ratio": round((n_q - len(kept)) / n_q, 6),
        "gqa_valid": len(kept) % n_kv == 0 and len(kept) >= n_kv,
    }


def _strict_parse_float(text: str) -> float:
    f = float(text)
    if math.isinf(f) or math.isnan(f):
        raise ValueError(f"non-finite float literal {text!r}")
    return f


def load_plan(payload: str) -> dict:
    """Parse a JSON payload and dispatch to depth or width pruning."""
    try:
        doc = json.loads(
            payload,
            object_pairs_hook=_pb.reject_duplicate_json_keys,
            parse_float=_strict_parse_float,
            parse_constant=_pb.reject_json_constant,
        )
    except RecursionError:
        raise PruneError("input JSON nesting is too deep") from None
    except ValueError as exc:
        raise PruneError(str(exc)) from None
    if not isinstance(doc, dict):
        raise PruneError("input JSON must be an object")
    has_depth, has_width = "layer_importances" in doc, "head_importances" in doc
    if has_depth and has_width:
        raise PruneError("input must specify either layer_importances or head_importances, not both")
    if has_depth:
        unknown = sorted(set(doc) - _DEPTH_KEYS)
        if unknown:
            raise PruneError(f"unknown key(s) for depth pruning: {', '.join(unknown)}")
        kwargs = {k: doc[k] for k in _DEPTH_KEYS - {"layer_importances"} if k in doc}
        return plan_depth_pruning(doc["layer_importances"], **kwargs)
    if has_width:
        unknown = sorted(set(doc) - _WIDTH_KEYS)
        if unknown:
            raise PruneError(f"unknown key(s) for width pruning: {', '.join(unknown)}")
        if "n_kv_heads" not in doc:
            raise PruneError("width pruning requires n_kv_heads")
        kwargs = {"n_kv_heads": doc["n_kv_heads"]}
        if "target_head_keep_ratio" in doc:
            kwargs["target_head_keep_ratio"] = doc["target_head_keep_ratio"]
        return plan_width_pruning(doc["head_importances"], **kwargs)
    raise PruneError("input must contain layer_importances or head_importances + n_kv_heads")


def dumps_strict(plan: dict) -> str:
    """Serialize a plan to strict JSON (no NaN/Infinity allowed)."""
    return _pb.dumps_strict_json(plan, indent=None)


def _read_regular_file(path: str) -> str:
    """Open `path` without following symlinks and require a regular file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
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
        plan = load_plan(_read_regular_file(args.inp))
    except (ValueError, OSError, UnicodeDecodeError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    if args.json:
        print(dumps_strict(plan))
    elif "kept_layers" in plan:
        print(
            f"depth pruning: kept {len(plan['kept_layers'])} layers, dropped {len(plan['dropped_layers'])}, "
            f"compression {plan['compression_ratio']:.3f}x, speedup {plan['est_speedup']:.3f}x, "
            f"kld gate {plan['kld_gate']}"
        )
    else:
        print(
            f"width pruning: kept {len(plan['kept_heads'])} heads, dropped {len(plan['dropped_heads'])}, "
            f"reduction {plan['head_reduction_ratio']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
