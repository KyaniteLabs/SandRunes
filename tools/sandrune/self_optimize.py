#!/usr/bin/env python3
"""Astra 6.3 Viral Bet #3: Universal Self-Optimizing Silicon Loop."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from . import planner_base as _pb
except ImportError:
    import planner_base as _pb  # type: ignore[no-redef]
import autoconfig_serve  # noqa: E402

SCHEMA = "sandrune.self_opt_profiles.v1"
_BASE_CANDIDATES: list[dict[str, Any]] = _pb.load_planner_catalog("self_optimize_base_candidates")
_BACKEND_CANDIDATES: dict[str, dict[str, Any]] = _pb.load_planner_catalog("self_optimize_backend_candidates")
_UMA_CANDIDATE: dict[str, Any] = _pb.load_planner_catalog("self_optimize_uma_candidate")


@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    backend: str
    description: str
    cli_flags: tuple[str, ...]
    env_overrides: dict[str, str]


def _make_candidate(backend: str, raw: dict[str, Any]) -> CandidateConfig:
    return CandidateConfig(
        candidate_id=raw["candidate_id"],
        backend=backend,
        description=raw["description"],
        cli_flags=tuple(raw["cli_flags"]),
        env_overrides=dict(raw["env_overrides"]),
    )


def default_profiles_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return (base / "sandrune" / "self_opt_profiles.json").resolve()


def build_candidate_matrix(backend: str, *, is_uma: bool = True) -> list[CandidateConfig]:
    """Generate prequalified, safe optimization candidates for any backend."""
    b = backend.strip().lower()
    candidates = [_make_candidate(b, item) for item in _BASE_CANDIDATES]
    if b in _BACKEND_CANDIDATES:
        candidates.append(_make_candidate(b, _BACKEND_CANDIDATES[b]))
    if is_uma:
        candidates.append(_make_candidate(b, _UMA_CANDIDATE))
    return candidates


def evaluate_abba_trial(
    a1: float,
    b1: float,
    b2: float,
    a2: float,
    *,
    numerical_ok: bool = True,
    max_drift_pct: float = 8.0,
    min_gain_pct: float = 3.0,
) -> dict[str, Any]:
    """Deterministic alternating ABBA gate with thermal-drift abort and non-overlapping dominance."""
    vals = (a1, b1, b2, a2)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0.0 for v in vals):
        return {
            "state": "retained_default",
            "accepted": False,
            "reason": "non_positive_or_non_finite_measurement",
            "gain_pct": None,
            "drift_pct": None,
        }
    drift_pct = round((abs(a2 - a1) / a1) * 100.0, 2)
    med_a = statistics.median((a1, a2))
    gain_pct = round(((statistics.median((b1, b2)) - med_a) / med_a) * 100.0, 2)
    if not numerical_ok:
        return {
            "state": "rejected_numerical",
            "accepted": False,
            "reason": "numerical_parity_failed",
            "gain_pct": gain_pct,
            "drift_pct": drift_pct,
        }
    if drift_pct > max_drift_pct:
        return {
            "state": "aborted_thermal_drift",
            "accepted": False,
            "reason": f"baseline drift {drift_pct:.2f}% exceeded {max_drift_pct:.2f}% thermal threshold",
            "gain_pct": gain_pct,
            "drift_pct": drift_pct,
        }
    strict_dom = min(b1, b2) > max(a1, a2)
    if gain_pct >= min_gain_pct and strict_dom:
        return {
            "state": "verified_improvement",
            "accepted": True,
            "reason": f"ABBA verified +{gain_pct:.2f}% (drift {drift_pct:.2f}%)",
            "gain_pct": gain_pct,
            "drift_pct": drift_pct,
        }
    return {
        "state": "retained_default",
        "accepted": False,
        "reason": f"candidate did not meet ABBA bar (gain {gain_pct:+.2f}%, strict_dominance={strict_dom})",
        "gain_pct": gain_pct,
        "drift_pct": drift_pct,
    }


def _load_store(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        return {"schema": SCHEMA, "profiles": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("profiles"), dict):
            return data
    except (OSError, ValueError):
        pass
    # Preserve corrupt profile store before resetting so rollback history is never silently wiped.
    backup = path.with_name(f"{path.name}.corrupt.{int(time.time())}")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    return {"schema": SCHEMA, "profiles": {}, "corrupt_store_backed_up": True}


def _save_store_atomic(path: Path, data: dict[str, Any]) -> None:
    _pb.atomic_write_json(path, data)


def _profile_ctx(
    model_key: str,
    backend: str,
    profiles_path: str | Path | None,
    host: autoconfig_serve.HostProfile | None,
) -> tuple[autoconfig_serve.HostProfile, str, str, Path]:
    hw = host or autoconfig_serve.probe_host_profile()
    eff_backend = hw.vendor if backend == "auto" else backend.strip().lower()
    return hw, eff_backend, f"{hw.device_id}|{eff_backend}|{Path(model_key).name}", default_profiles_path(profiles_path)


def run_self_optimize(
    model_key: str,
    *,
    backend: str = "auto",
    evaluator: Callable[[CandidateConfig | None], tuple[float, bool]] | None = None,
    profiles_path: str | Path | None = None,
    host: autoconfig_serve.HostProfile | None = None,
    max_drift_pct: float = 8.0,
    min_gain_pct: float = 3.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run bounded ABBA sweep, persist best verified WIN, and retain rollback history."""
    hw, eff_backend, profile_key, store_path = _profile_ctx(model_key, backend, profiles_path, host)
    candidates = build_candidate_matrix(eff_backend, is_uma=hw.is_uma)
    if dry_run or evaluator is None:
        return {
            "schema": SCHEMA,
            "state": "testing" if not dry_run else "retained_default",
            "dry_run": True,
            "profile_key": profile_key,
            "backend": eff_backend,
            "candidates": [asdict(c) for c in candidates],
            "winner": None,
            "trials": [],
            "store_path": store_path.name,
        }

    trials: list[dict[str, Any]] = []
    best_win: tuple[float, CandidateConfig, dict[str, Any]] | None = None
    final_state = "retained_default"
    for cand in candidates:
        a1, ok_a1 = evaluator(None)
        b1, ok_b1 = evaluator(cand)
        b2, ok_b2 = evaluator(cand)
        a2, ok_a2 = evaluator(None)
        verdict = evaluate_abba_trial(
            a1, b1, b2, a2,
            numerical_ok=(ok_a1 and ok_b1 and ok_b2 and ok_a2),
            max_drift_pct=max_drift_pct,
            min_gain_pct=min_gain_pct,
        )
        trials.append({"candidate_id": cand.candidate_id, "description": cand.description, "a1": a1, "b1": b1, "b2": b2, "a2": a2, **verdict})
        if verdict["state"] == "aborted_thermal_drift":
            final_state = "aborted_thermal_drift"
            best_win = None
            break
        if verdict["accepted"]:
            gain = float(verdict["gain_pct"] or 0.0)
            if best_win is None or gain > best_win[0]:
                best_win = (gain, cand, verdict)

    winner_payload = None
    if best_win is not None:
        gain, win_cand, win_verdict = best_win
        final_state = "verified_improvement"
        winner_payload = {
            "candidate_id": win_cand.candidate_id,
            "description": win_cand.description,
            "cli_flags": list(win_cand.cli_flags),
            "env_overrides": dict(win_cand.env_overrides),
            "gain_pct": gain,
            "drift_pct": win_verdict["drift_pct"],
            "verified_at": int(time.time()),
        }
        store = _load_store(store_path)
        prev = store["profiles"].get(profile_key)
        store["profiles"][profile_key] = {
            "active": winner_payload,
            "previous": prev.get("active") if isinstance(prev, dict) else None,
        }
        _save_store_atomic(store_path, store)

    return {
        "schema": SCHEMA,
        "state": final_state,
        "dry_run": False,
        "profile_key": profile_key,
        "backend": eff_backend,
        "winner": winner_payload,
        "trials": trials,
        "rollback_available": winner_payload is not None,
    }


def rollback_profile(
    model_key: str,
    *,
    backend: str = "auto",
    profiles_path: str | Path | None = None,
    host: autoconfig_serve.HostProfile | None = None,
) -> dict[str, Any]:
    """Instant rollback to the prior profile or clean default."""
    _, _, profile_key, store_path = _profile_ctx(model_key, backend, profiles_path, host)
    store = _load_store(store_path)
    cur = store["profiles"].get(profile_key)
    if not isinstance(cur, dict):
        return {"rolled_back": False, "profile_key": profile_key, "active": None, "reason": "no_saved_profile"}
    prev = cur.get("previous")
    if prev is not None:
        store["profiles"][profile_key] = {"active": prev, "previous": None}
    else:
        store["profiles"].pop(profile_key, None)
    _save_store_atomic(store_path, store)
    return {"rolled_back": True, "profile_key": profile_key, "active": prev}


def get_optimize_status(profiles_path: str | Path | None = None) -> dict[str, Any]:
    store = _load_store(default_profiles_path(profiles_path))
    return {"schema": SCHEMA, "count": len(store.get("profiles", {})), "profiles": store.get("profiles", {})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default="default-model.gguf")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--profiles-path", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.status:
        out = get_optimize_status(args.profiles_path)
    elif args.rollback:
        out = rollback_profile(args.model, backend=args.backend, profiles_path=args.profiles_path)
    else:
        out = run_self_optimize(args.model, backend=args.backend, profiles_path=args.profiles_path, dry_run=bool(args.dry_run))
    print(_pb.dumps_strict_json(out, indent=None if args.json else 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
