#!/usr/bin/env python3
"""
Astra 6.3 Viral Bet #3 (Non-Myopic Upgrade): Universal Self-Optimizing Silicon Loop.

Runs a bounded, alternating ABBA trial sweep across prequalified backend-agnostic
dispatch/runtime candidates (Vulkan, Metal, CUDA, ROCm, OpenCL, CPU, Mobile):
  - Evaluates A1 -> B1 -> B2 -> A2 to cancel thermal ramp bias
  - Aborts on thermal drift (|A2 - A1| / A1 > max_drift_pct)
  - Rejects any candidate that fails numerical/token parity
  - Requires strict ABBA dominance (median gain >= min_gain_pct AND min(B) > max(A))
  - Persists verified WINs keyed by (device_id, backend, model_key) with instant rollback

Pure Python 3 standard library -- zero third-party dependencies.
"""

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

import autoconfig_serve  # noqa: E402

SCHEMA = "sandrune.self_opt_profiles.v1"


@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    backend: str
    description: str
    cli_flags: tuple[str, ...]
    env_overrides: dict[str, str]


def default_profiles_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return (base / "sandrune" / "self_opt_profiles.json").resolve()


def build_candidate_matrix(backend: str, *, is_uma: bool = True) -> list[CandidateConfig]:
    """Generate prequalified, safe optimization candidates for any backend."""
    b = backend.strip().lower()
    candidates: list[CandidateConfig] = [
        CandidateConfig(
            candidate_id="fa_q8_kv",
            backend=b,
            description="FlashAttention + Q8_0 KV cache (halves KV bandwidth vs F16)",
            cli_flags=("--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0"),
            env_overrides={},
        ),
        CandidateConfig(
            candidate_id="fa_q4_kv_ub512",
            backend=b,
            description="FlashAttention + Q4_0 KV cache + ubatch=512 (tight UMA headroom)",
            cli_flags=("--flash-attn", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512"),
            env_overrides={},
        ),
    ]
    if b in ("vulkan", "honeykrisp"):
        candidates.append(
            CandidateConfig(
                candidate_id="vk_no_mmap_fa_q8",
                backend=b,
                description="Vulkan UMA no-mmap + FlashAttention + Q8_0 KV",
                cli_flags=("--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmap"),
                env_overrides={},
            )
        )
    elif b == "metal":
        candidates.append(
            CandidateConfig(
                candidate_id="metal_ub1024_q8",
                backend=b,
                description="Metal wide prefill ubatch=1024 + FlashAttention + Q8_0 KV",
                cli_flags=("--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"),
                env_overrides={},
            )
        )
    elif b in ("cuda", "rocm", "hip"):
        candidates.append(
            CandidateConfig(
                candidate_id="dgpu_batch2048_fa_q8",
                backend=b,
                description="Discrete GPU batch=2048 + FlashAttention + Q8_0 KV",
                cli_flags=("--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "2048", "-ub", "512"),
                env_overrides={},
            )
        )
    elif b == "cpu":
        candidates.append(
            CandidateConfig(
                candidate_id="cpu_ub256_q8",
                backend=b,
                description="CPU cache-friendly ubatch=256 + Q8_0 KV",
                cli_flags=("-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256"),
                env_overrides={},
            )
        )
    if is_uma:
        candidates.append(
            CandidateConfig(
                candidate_id="uma_moe_prefetch",
                backend=b,
                description="UMA FlashAttention + Q8_0 KV + Markov cross-layer MoE prefetch",
                cli_flags=("--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0"),
                env_overrides={"SANDRUNE_MOE_PREFETCH": "1"},
            )
        )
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
    if not numerical_ok:
        return {
            "state": "rejected_numerical",
            "accepted": False,
            "reason": "numerical_parity_failed",
            "gain_pct": round(((statistics.median((b1, b2)) - statistics.median((a1, a2))) / statistics.median((a1, a2))) * 100.0, 2),
            "drift_pct": round((abs(a2 - a1) / a1) * 100.0, 2),
        }

    drift_pct = round((abs(a2 - a1) / a1) * 100.0, 2)
    med_a = statistics.median((a1, a2))
    med_b = statistics.median((b1, b2))
    gain_pct = round(((med_b - med_a) / med_a) * 100.0, 2)

    if drift_pct > max_drift_pct:
        return {
            "state": "aborted_thermal_drift",
            "accepted": False,
            "reason": f"baseline drift {drift_pct:.2f}% exceeded {max_drift_pct:.2f}% thermal threshold",
            "gain_pct": gain_pct,
            "drift_pct": drift_pct,
        }

    strict_dominance = min(b1, b2) > max(a1, a2)
    if gain_pct >= min_gain_pct and strict_dominance:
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
        "reason": f"candidate did not meet ABBA bar (gain {gain_pct:+.2f}%, strict_dominance={strict_dominance})",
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
    return {"schema": SCHEMA, "profiles": {}}


def _save_store_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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
    hw = host or autoconfig_serve.probe_host_profile()
    eff_backend = hw.vendor if backend == "auto" else backend.strip().lower()
    candidates = build_candidate_matrix(eff_backend, is_uma=hw.is_uma)
    profile_key = f"{hw.device_id}|{eff_backend}|{Path(model_key).name}"
    store_path = default_profiles_path(profiles_path)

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
        trials.append({
            "candidate_id": cand.candidate_id,
            "description": cand.description,
            "a1": a1, "b1": b1, "b2": b2, "a2": a2,
            **verdict,
        })
        if verdict["state"] == "aborted_thermal_drift":
            final_state = "aborted_thermal_drift"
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
        entry = {
            "active": winner_payload,
            "previous": prev.get("active") if isinstance(prev, dict) else None,
        }
        store["profiles"][profile_key] = entry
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
    hw = host or autoconfig_serve.probe_host_profile()
    eff_backend = hw.vendor if backend == "auto" else backend.strip().lower()
    profile_key = f"{hw.device_id}|{eff_backend}|{Path(model_key).name}"
    store_path = default_profiles_path(profiles_path)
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
    store_path = default_profiles_path(profiles_path)
    store = _load_store(store_path)
    return {
        "schema": SCHEMA,
        "count": len(store.get("profiles", {})),
        "profiles": store.get("profiles", {}),
    }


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
        out = run_self_optimize(args.model, backend=args.backend, profiles_path=args.profiles_path, dry_run=True if args.dry_run else False)
    print(json.dumps(out, sort_keys=True) if args.json else json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
