#!/usr/bin/env python3
"""Untrusted Community Receipt Observation DB & Zero-Downtime Fleet Canary FSM.

Closes Astra B4, M3, and M10:
  - Community `sandrunes prove` receipts enter an explicitly UNTRUSTED
    observation database under an atomic locked read-modify-write transaction
    with required identity and measurement fields; they NEVER promote hardware
    anchors until reproduced by a trusted fleet runner.
  - Zero-downtime fleet canary rollout FSM enforces strict literal booleans,
    finite bounded thresholds, distinct non-empty node IDs, and live capacity.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

if __package__:
    from .. import prove
else:
    _REPO = Path(__file__).resolve().parents[3]
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from tools.sandrune import prove  # type: ignore[no-redef]

OBS_DB_SCHEMA = "sandrune.community.observations.v1"
CANARY_SCHEMA = "sandrune.fleet.canary.v1"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _require_nonempty_str(val: Any, label: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be a non-empty string, got {val!r}")
    return val.strip()


def _require_pos_finite(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a positive finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {val!r}")
    return fv


def ingest_community_prove_receipt(
    db_path: Path,
    receipt: dict[str, Any],
    *,
    submitter_handle: str,
    issue_number: int,
) -> dict[str, Any]:
    """Validate and atomically record an untrusted community receipt without touching trusted anchors."""
    validated = prove.validate_prove_receipt(receipt)
    handle = _require_nonempty_str(submitter_handle, "submitter_handle")
    if type(issue_number) is not int or issue_number <= 0:
        raise ValueError("issue_number must be a positive integer")

    hw = validated.get("hardware") if isinstance(validated.get("hardware"), dict) else {}
    mdl = validated.get("model") if isinstance(validated.get("model"), dict) else {}
    sr_res = (validated.get("results") or {}).get("sandrunes") if isinstance(validated.get("results"), dict) else {}
    if not isinstance(sr_res, dict):
        sr_res = {}

    device_label = _require_nonempty_str(hw.get("label"), "hardware.label")
    raw_backend = hw.get("gpu_backend")
    if isinstance(raw_backend, str) and raw_backend.strip():
        gpu_backend: str | list[str] = raw_backend.strip()
    elif isinstance(raw_backend, list) and raw_backend and all(isinstance(x, str) and x.strip() for x in raw_backend):
        gpu_backend = [x.strip() for x in raw_backend]
    else:
        raise ValueError(f"hardware.gpu_backend must be non-empty string or list of non-empty strings, got {raw_backend!r}")
    model_name = _require_nonempty_str(mdl.get("name"), "model.name")
    pp_tps = _require_pos_finite(sr_res.get("pp_tps"), "results.sandrunes.pp_tps")
    tg_tps = _require_pos_finite(sr_res.get("tg_tps"), "results.sandrunes.tg_tps")
    correctness = _require_nonempty_str(validated.get("correctness_verdict"), "correctness_verdict")
    digest = _require_nonempty_str(validated.get("receipt_sha256"), "receipt_sha256")

    entry = {
        "receipt_sha256": digest,
        "trust_level": "UNTRUSTED_COMMUNITY",
        "anchor_promotion_eligible": False,
        "reproduced_by_trusted_fleet": False,
        "submitter": handle,
        "issue_number": issue_number,
        "ingested_at": int(time.time()),
        "device_label": device_label,
        "gpu_backend": gpu_backend,
        "model_name": model_name,
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "correctness_verdict": correctness,
    }

    db_path = Path(db_path)
    lock_path = db_path.with_suffix(db_path.suffix + ".lock")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            if db_path.is_file():
                db = json.loads(db_path.read_text(encoding="utf-8"))
                if not isinstance(db, dict) or db.get("schema") != OBS_DB_SCHEMA or not isinstance(db.get("observations"), dict):
                    raise ValueError("corrupt community observations database schema")
            else:
                db = {"schema": OBS_DB_SCHEMA, "observations": {}}
            db["observations"][digest] = entry
            _atomic_write_json(db_path, db)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    return {"ok": True, "entry": entry}


def evaluate_canary_step(
    *,
    node_id: str,
    healthy: bool,
    baseline_p99_ms: float,
    canary_p99_ms: float,
    error_rate: float,
    token_parity_ok: bool,
    max_p99_regression_ratio: float = 1.10,
    max_error_rate: float = 0.005,
) -> dict[str, Any]:
    """Evaluate one canary node against strict health/p99/error/parity gates."""
    reasons: list[str] = []
    if not isinstance(node_id, str) or not node_id.strip():
        reasons.append("invalid_node_id")
    if type(healthy) is not bool:
        reasons.append("non_bool_healthy")
    elif not healthy:
        reasons.append("health_check_failed")
    if type(token_parity_ok) is not bool:
        reasons.append("non_bool_token_parity_ok")
    elif not token_parity_ok:
        reasons.append("token_parity_failed")

    numeric_fields = (
        ("baseline_p99_ms", baseline_p99_ms),
        ("canary_p99_ms", canary_p99_ms),
        ("error_rate", error_rate),
        ("max_p99_regression_ratio", max_p99_regression_ratio),
        ("max_error_rate", max_error_rate),
    )
    parsed: dict[str, float] = {}
    for name, v in numeric_fields:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            reasons.append(f"non_finite_{name}")
        else:
            parsed[name] = float(v)

    if len(parsed) == len(numeric_fields):
        if parsed["max_p99_regression_ratio"] < 1.0 or parsed["max_p99_regression_ratio"] > 5.0:
            reasons.append("invalid_max_p99_regression_ratio")
        if parsed["max_error_rate"] < 0.0 or parsed["max_error_rate"] > 1.0:
            reasons.append("invalid_max_error_rate")
        if parsed["baseline_p99_ms"] <= 0.0 or parsed["canary_p99_ms"] <= 0.0:
            reasons.append("non_positive_p99_ms")
        elif parsed["canary_p99_ms"] > parsed["baseline_p99_ms"] * parsed["max_p99_regression_ratio"]:
            reasons.append(
                f"p99_regression:{parsed['canary_p99_ms']:.1f}ms>"
                f"{parsed['baseline_p99_ms'] * parsed['max_p99_regression_ratio']:.1f}ms"
            )
        if parsed["error_rate"] < 0.0 or parsed["error_rate"] > 1.0:
            reasons.append(f"out_of_range_error_rate:{parsed['error_rate']:.4f}")
        elif parsed["error_rate"] > parsed["max_error_rate"]:
            reasons.append(f"error_rate_exceeded:{parsed['error_rate']:.4f}>{parsed['max_error_rate']:.4f}")

    return {
        "schema": CANARY_SCHEMA,
        "node_id": str(node_id).strip() if isinstance(node_id, str) else "",
        "ok": len(reasons) == 0,
        "action": "PROMOTE_NEXT" if not reasons else "AUTO_ROLLBACK",
        "reasons": reasons,
    }


def plan_sequential_canary_rollout(nodes: list[str], *, min_redundant_live: int = 1) -> dict[str, Any]:
    """Plan zero-downtime sequential node rollout preserving minimum distinct live capacity."""
    if type(min_redundant_live) is not int or min_redundant_live < 1:
        return {
            "schema": CANARY_SCHEMA,
            "ok": False,
            "reason": f"min_redundant_live must be positive exact int, got {min_redundant_live!r}",
            "stages": [],
        }
    if not isinstance(nodes, list) or not nodes:
        return {
            "schema": CANARY_SCHEMA,
            "ok": False,
            "reason": "nodes must be a non-empty list of distinct node IDs",
            "stages": [],
        }
    clean: list[str] = []
    seen: set[str] = set()
    for n in nodes:
        if not isinstance(n, str) or not n.strip():
            return {
                "schema": CANARY_SCHEMA,
                "ok": False,
                "reason": f"blank or non-string node_id in rollout list: {n!r}",
                "stages": [],
            }
        s = n.strip()
        if s in seen:
            return {
                "schema": CANARY_SCHEMA,
                "ok": False,
                "reason": f"duplicate node_id in rollout list: {s!r}",
                "stages": [],
            }
        seen.add(s)
        clean.append(s)

    if len(clean) <= min_redundant_live:
        return {
            "schema": CANARY_SCHEMA,
            "ok": False,
            "reason": f"need > {min_redundant_live} distinct node(s) for zero-downtime canary rollout, got {len(clean)}",
            "stages": [],
        }
    stages: list[dict[str, Any]] = []
    for idx, node in enumerate(clean):
        peers = [p for p in clean if p != node]
        if len(set(peers)) < min_redundant_live:
            return {
                "schema": CANARY_SCHEMA,
                "ok": False,
                "reason": f"stage {idx + 1} drops below min_redundant_live={min_redundant_live}",
                "stages": [],
            }
        stages.append({"stage": idx + 1, "target_node": node, "live_peers": peers})
    return {"schema": CANARY_SCHEMA, "ok": True, "stages": stages}
