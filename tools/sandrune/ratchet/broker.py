#!/usr/bin/env python3
"""Private Hardware Broker, Durable Fencing Leases, Measurement Epochs & PR Scorecards.

Closes Astra B3, B4, B5, B9, M1, M2, and M3:
  - Durable fencing-lease store with monotonic fencing_gen, strict finite/int
    validation, clock read inside lock, persistent RECOVERY_PENDING state and
    recovery queue (never discards service-recovery events on expiry), and
    persisted redundant-group invariants enforced across all writers.
  - Private hardware broker enforcing trust-tier cache partitioning and
    verified commit-to-tree binding before authorizing trusted cache writes.
  - Content-addressed MeasurementEpoch keys preventing cross-driver/library
    binary contamination.
  - Strict, leak-scrubbed Per-PR Roofline Scorecard Markdown renderer.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

LEASE_SCHEMA = "sandrune.ratchet.leases.v1"
EPOCH_SCHEMA = "sandrune.ratchet.epoch.v1"
VALID_TRUST_TIERS = frozenset({"TRUSTED_MAIN", "TRUSTED_REVIEWED", "UNTRUSTED_SANDBOX"})
VALID_PASS_DECISIONS = frozenset({"PROMOTE", "NON_INFERIOR"})
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/(?:Users|home|Volumes|srv|private|var)/[^\s|`'\"<>]+"), "[REDACTED_PATH]"),
    (re.compile(r"[A-Za-z]:\\[^\s|`'\"<>]+"), "[REDACTED_PATH]"),
    (re.compile(r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b"), "[REDACTED_IP]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat|sk|hf|xai)_[A-Za-z0-9_-]{8,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_TOKEN]"),
)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _require_pos_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be positive finite non-bool float, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be positive finite non-bool float, got {val!r}")
    return fv


def _require_finite_now(now: Any) -> float | None:
    if now is None:
        return None
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise ValueError(f"now must be finite non-bool float, got {now!r}")
    fv = float(now)
    if not math.isfinite(fv):
        raise ValueError(f"now must be finite non-bool float, got {now!r}")
    return fv


def _require_pos_int(name: str, val: Any) -> int:
    if type(val) is not int or val <= 0:
        raise ValueError(f"{name} must be positive exact int, got {val!r}")
    return val


def _validate_redundant_groups(
    redundant_groups: dict[str, list[str]] | None,
    min_live_by_group: dict[str, int] | None = None,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    groups: dict[str, list[str]] = {}
    min_live: dict[str, int] = {}
    raw_min = dict(min_live_by_group or {})
    for grp_name, members in (redundant_groups or {}).items():
        if not isinstance(grp_name, str) or not grp_name.strip():
            raise ValueError(f"redundant group name must be non-empty string, got {grp_name!r}")
        if not isinstance(members, (list, tuple)) or len(members) < 2:
            raise ValueError(f"redundant group {grp_name!r} must have at least 2 distinct members")
        clean = [m.strip() if isinstance(m, str) else "" for m in members]
        if any(not m for m in clean) or len(set(clean)) != len(clean):
            raise ValueError(f"redundant group {grp_name!r} has blank or duplicate members: {members!r}")
        key = grp_name.strip()
        groups[key] = clean
        req_live = raw_min.get(key, len(clean) - 1)
        if type(req_live) is not int or req_live < 1 or req_live >= len(clean):
            raise ValueError(
                f"min_live for group {key!r} must be exact int in [1, {len(clean) - 1}], got {req_live!r}"
            )
        min_live[key] = req_live
    return groups, min_live


@dataclass(frozen=True)
class MeasurementEpoch:
    source_tree_sha: str
    toolchain_fp: str
    build_flags_sha: str
    deps_sha: str
    target_arch: str
    gpu_id: str
    driver_fp: str
    firmware_fp: str
    os_fp: str
    power_state: str
    model_sha256: str
    runtime_cfg_sha: str

    def binary_key(self) -> str:
        payload = "|".join((
            self.source_tree_sha, self.toolchain_fp, self.build_flags_sha,
            self.deps_sha, self.target_arch,
        ))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def epoch_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def cache_namespace(self, arm_name: str, trust_tier: str) -> str:
        if trust_tier not in VALID_TRUST_TIERS:
            raise ValueError(f"invalid trust_tier: {trust_tier!r}")
        if not arm_name.strip():
            raise ValueError("arm_name must be non-empty")
        return f"{trust_tier.lower()}_{self.epoch_id()}_{arm_name.strip().lower()}"


class FencingLeaseStore:
    """Crash-safe durable GPU lease table with monotonic fencing and persisted recovery queue."""

    def __init__(
        self,
        path: Path,
        *,
        redundant_groups: dict[str, list[str]] | None = None,
        min_live_by_group: dict[str, int] | None = None,
    ) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._explicit_groups = redundant_groups is not None
        self._mono_deadlines: dict[tuple[str, int], float] = {}
        self.redundant_groups, self.min_live_by_group = _validate_redundant_groups(
            redundant_groups, min_live_by_group
        )

    def _with_lock(self, fn):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                state = self._load_unlocked()
                result = fn(state)
                _atomic_write_json(self.path, state)
                return result
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": LEASE_SCHEMA,
                "next_fencing_gen": 1,
                "redundant_groups": dict(self.redundant_groups),
                "min_live_by_group": dict(self.min_live_by_group),
                "leases": {},
                "build_locks": {},
                "recovery_queue": [],
            }
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != LEASE_SCHEMA:
            raise ValueError("corrupt lease store schema")
        persisted_groups = data.get("redundant_groups")
        persisted_min = data.get("min_live_by_group")
        if isinstance(persisted_groups, dict) and persisted_groups:
            val_groups, val_min = _validate_redundant_groups(persisted_groups, persisted_min)
            if self._explicit_groups and (val_groups != self.redundant_groups or val_min != self.min_live_by_group):
                raise ValueError("writer redundant_groups conflicts with persisted lease store configuration")
            data["redundant_groups"] = val_groups
            data["min_live_by_group"] = val_min
        else:
            data["redundant_groups"] = dict(self.redundant_groups)
            data["min_live_by_group"] = dict(self.min_live_by_group)
        data.setdefault("recovery_queue", [])
        data.setdefault("build_locks", {})
        return data

    def _reconcile_unlocked(self, state: dict[str, Any], now: float, *, use_monotonic: bool = False) -> list[dict[str, Any]]:
        queue: list[dict[str, Any]] = list(state.get("recovery_queue") or [])
        existing_keys = {(item["gpu_slot"], int(item["fencing_gen"])) for item in queue}
        mono_now = time.monotonic() if use_monotonic else None
        for slot, rec in state["leases"].items():
            if rec.get("state") == "ACTIVE":
                exp = rec.get("expires_at")
                gen = int(rec["fencing_gen"])
                mono_exp = self._mono_deadlines.get((slot, gen)) if mono_now is not None else None
                wall_expired = isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(float(exp)) or float(exp) <= now
                mono_expired = mono_now is not None and mono_exp is not None and mono_now >= mono_exp
                if wall_expired or mono_expired:
                    rec["state"] = "RECOVERY_PENDING"
                    rec["expired_at"] = now
                    self._mono_deadlines.pop((slot, gen), None)
                    key = (slot, gen)
                    if key not in existing_keys:
                        queue.append({
                            "gpu_slot": slot,
                            "job_id": rec["job_id"],
                            "fencing_gen": gen,
                            "expired_at": now,
                        })
                        existing_keys.add(key)
        state["recovery_queue"] = queue
        return list(queue)

    def acquire(
        self,
        *,
        gpu_slot: str,
        worker_id: str,
        job_id: str,
        ttl_seconds: float = 600.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(gpu_slot, str) or not gpu_slot.strip():
            raise ValueError("gpu_slot must be non-empty string")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be non-empty string")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be non-empty string")
        ttl = _require_pos_finite("ttl_seconds", ttl_seconds)
        fixed_now = _require_finite_now(now)

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            self._reconcile_unlocked(state, ts, use_monotonic=(fixed_now is None))
            existing = state["leases"].get(gpu_slot)
            if existing and existing.get("state") in ("ACTIVE", "RECOVERY_PENDING"):
                return {
                    "ok": False,
                    "reason": f"gpu_slot {gpu_slot} unavailable (state={existing.get('state')}, job={existing.get('job_id')})",
                }

            # Redundant-group safety invariant: ACTIVE and RECOVERY_PENDING both count as down.
            groups = state.get("redundant_groups") or {}
            min_live_map = state.get("min_live_by_group") or {}
            for grp_name, members in groups.items():
                if gpu_slot in members:
                    req_live = int(min_live_map.get(grp_name, len(members) - 1))
                    unavailable = [
                        m for m in members
                        if m != gpu_slot
                        and (state["leases"].get(m) or {}).get("state") in ("ACTIVE", "RECOVERY_PENDING")
                    ]
                    remaining_live = len(members) - (len(unavailable) + 1)
                    if remaining_live < req_live:
                        return {
                            "ok": False,
                            "reason": (
                                f"redundant group {grp_name!r} would drop to {remaining_live} live "
                                f"(< min_live={req_live}; unavailable={unavailable})"
                            ),
                        }

            gen = int(state["next_fencing_gen"])
            state["next_fencing_gen"] = gen + 1
            lease = {
                "gpu_slot": gpu_slot,
                "worker_id": worker_id,
                "job_id": job_id,
                "fencing_gen": gen,
                "acquired_at": ts,
                "heartbeat_at": ts,
                "expires_at": ts + ttl,
                "state": "ACTIVE",
            }
            state["leases"][gpu_slot] = lease
            if fixed_now is None:
                self._mono_deadlines[(gpu_slot, gen)] = time.monotonic() + ttl
            return {"ok": True, "lease": lease}

        return self._with_lock(_op)

    def heartbeat(
        self,
        *,
        gpu_slot: str,
        fencing_gen: int,
        ttl_seconds: float = 600.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        gen = _require_pos_int("fencing_gen", fencing_gen)
        ttl = _require_pos_finite("ttl_seconds", ttl_seconds)
        fixed_now = _require_finite_now(now)

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            self._reconcile_unlocked(state, ts, use_monotonic=(fixed_now is None))
            rec = state["leases"].get(gpu_slot)
            if not rec or rec.get("state") != "ACTIVE" or int(rec.get("fencing_gen", -1)) != gen:
                return {"ok": False, "reason": "stale or inactive fencing generation"}
            rec["heartbeat_at"] = ts
            rec["expires_at"] = ts + ttl
            if fixed_now is None:
                self._mono_deadlines[(gpu_slot, gen)] = time.monotonic() + ttl
            return {"ok": True, "lease": dict(rec)}

        return self._with_lock(_op)

    def release(self, *, gpu_slot: str, fencing_gen: int, now: float | None = None) -> dict[str, Any]:
        gen = _require_pos_int("fencing_gen", fencing_gen)
        fixed_now = _require_finite_now(now)

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            self._reconcile_unlocked(state, ts, use_monotonic=(fixed_now is None))
            rec = state["leases"].get(gpu_slot)
            if not rec or rec.get("state") != "ACTIVE" or int(rec.get("fencing_gen", -1)) != gen:
                return {"ok": False, "reason": "stale, expired, or mismatched fencing_gen on release"}
            rec["state"] = "RELEASED"
            rec["released_at"] = ts
            self._mono_deadlines.pop((gpu_slot, gen), None)
            return {"ok": True, "lease": dict(rec)}

        return self._with_lock(_op)

    def confirm_recovery(self, *, gpu_slot: str, fencing_gen: int, now: float | None = None) -> dict[str, Any]:
        """Confirm that the supervisor restored the serving unit on an expired slot."""
        gen = _require_pos_int("fencing_gen", fencing_gen)
        fixed_now = _require_finite_now(now)

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            rec = state["leases"].get(gpu_slot)
            if not rec or rec.get("state") != "RECOVERY_PENDING" or int(rec.get("fencing_gen", -1)) != gen:
                return {"ok": False, "reason": "no matching RECOVERY_PENDING lease to confirm"}
            rec["state"] = "RECOVERED"
            rec["recovered_at"] = ts
            state["recovery_queue"] = [
                item for item in (state.get("recovery_queue") or [])
                if not (item["gpu_slot"] == gpu_slot and int(item["fencing_gen"]) == gen)
            ]
            return {"ok": True, "lease": dict(rec)}

        return self._with_lock(_op)

    def reconcile_expired(self, *, now: float | None = None) -> list[dict[str, Any]]:
        """Expire abandoned leases and return ALL pending recovery instructions until confirmed."""
        fixed_now = _require_finite_now(now)

        def _op(state: dict[str, Any]) -> list[dict[str, Any]]:
            ts = time.time() if fixed_now is None else fixed_now
            return self._reconcile_unlocked(state, ts, use_monotonic=(fixed_now is None))

        return self._with_lock(_op)

    def acquire_build_lock(
        self,
        *,
        build_key: str,
        worker_id: str,
        ttl_seconds: float = 1800.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Acquire a durable BUILDING lock keyed by MeasurementEpoch.binary_key()."""
        if not isinstance(build_key, str) or not build_key.strip():
            raise ValueError("build_key must be non-empty string")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be non-empty string")
        ttl = _require_pos_finite("ttl_seconds", ttl_seconds)
        fixed_now = _require_finite_now(now)
        key = build_key.strip()

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            locks = state.setdefault("build_locks", {})
            cur = locks.get(key)
            if isinstance(cur, dict) and cur.get("state") == "BUILDING":
                exp = cur.get("expires_at")
                gen_cur = int(cur.get("fencing_gen", -1))
                mono_exp = self._mono_deadlines.get((f"build:{key}", gen_cur)) if fixed_now is None else None
                wall_live = isinstance(exp, (int, float)) and not isinstance(exp, bool) and math.isfinite(float(exp)) and float(exp) > ts
                mono_live = mono_exp is None or time.monotonic() < mono_exp
                if wall_live and mono_live:
                    return {
                        "ok": False,
                        "reason": f"build_key {key} is already BUILDING (owner={cur.get('worker_id')}, gen={gen_cur})",
                    }
            gen = int(state["next_fencing_gen"])
            state["next_fencing_gen"] = gen + 1
            rec = {
                "build_key": key,
                "worker_id": worker_id.strip(),
                "fencing_gen": gen,
                "acquired_at": ts,
                "expires_at": ts + ttl,
                "state": "BUILDING",
            }
            locks[key] = rec
            if fixed_now is None:
                self._mono_deadlines[(f"build:{key}", gen)] = time.monotonic() + ttl
            return {"ok": True, "lock": dict(rec)}

        return self._with_lock(_op)

    def release_build_lock(
        self,
        *,
        build_key: str,
        fencing_gen: int,
        now: float | None = None,
    ) -> dict[str, Any]:
        gen = _require_pos_int("fencing_gen", fencing_gen)
        fixed_now = _require_finite_now(now)
        key = build_key.strip()

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            ts = time.time() if fixed_now is None else fixed_now
            locks = state.setdefault("build_locks", {})
            cur = locks.get(key)
            if not isinstance(cur, dict) or cur.get("state") != "BUILDING" or int(cur.get("fencing_gen", -1)) != gen:
                return {"ok": False, "reason": "stale or inactive BUILDING lock"}
            cur["state"] = "RELEASED"
            cur["released_at"] = ts
            self._mono_deadlines.pop((f"build:{key}", gen), None)
            return {"ok": True, "lock": dict(cur)}

        return self._with_lock(_op)


def _resolve_git_tree_sha(repo_root: Path, commit_sha: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{commit_sha}^{{tree}}"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0:
        raise ValueError(f"unable to resolve tree SHA for commit {commit_sha}: {res.stderr.strip()}")
    tree = res.stdout.strip().lower()
    if not _HEX40_RE.fullmatch(tree):
        raise ValueError(f"resolved invalid tree SHA: {tree!r}")
    return tree


def plan_private_broker_job(
    *,
    source_sha: str,
    policy_digest: str,
    trust_tier: str,
    epoch: MeasurementEpoch,
    gpu_slot: str,
    verified_tree_sha: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Construct an isolated, trust-partitioned worker job spec for the private hardware broker."""
    if trust_tier not in VALID_TRUST_TIERS:
        raise ValueError(f"unsupported trust_tier: {trust_tier!r}")
    if not isinstance(source_sha, str) or not _HEX40_RE.fullmatch(source_sha):
        raise ValueError("source_sha must be 40-hex lowercase")
    if not isinstance(policy_digest, str) or not _HEX64_RE.fullmatch(policy_digest):
        raise ValueError("policy_digest must be 64-hex lowercase")
    if not isinstance(epoch.source_tree_sha, str) or not _HEX40_RE.fullmatch(epoch.source_tree_sha):
        raise ValueError("epoch.source_tree_sha must be 40-hex lowercase")

    resolved_tree = verified_tree_sha
    if resolved_tree is None and repo_root is not None:
        resolved_tree = _resolve_git_tree_sha(repo_root, source_sha)

    can_write_trusted_cache = trust_tier == "TRUSTED_MAIN"
    if can_write_trusted_cache:
        if not isinstance(resolved_tree, str) or not _HEX40_RE.fullmatch(resolved_tree):
            raise ValueError("TRUSTED_MAIN cache write requires verified_tree_sha or repo_root resolution")
        if resolved_tree != epoch.source_tree_sha:
            raise ValueError(
                f"commit-to-tree mismatch: resolved_tree={resolved_tree} != epoch.source_tree_sha={epoch.source_tree_sha}"
            )
    elif resolved_tree is not None and resolved_tree != epoch.source_tree_sha:
        raise ValueError(
            f"commit-to-tree mismatch: resolved_tree={resolved_tree} != epoch.source_tree_sha={epoch.source_tree_sha}"
        )

    commit_bind = source_sha[:12]
    return {
        "source_sha": source_sha,
        "verified_tree_sha": resolved_tree,
        "policy_digest": policy_digest,
        "trust_tier": trust_tier,
        "gpu_slot": gpu_slot,
        "binary_key": epoch.binary_key(),
        "epoch_id": epoch.epoch_id(),
        "arm_caches": {
            "parent": f"{epoch.cache_namespace('parent', trust_tier)}_{commit_bind}",
            "hwm": f"{epoch.cache_namespace('hwm', trust_tier)}_{commit_bind}",
            "candidate": f"{epoch.cache_namespace('candidate', trust_tier)}_{commit_bind}",
        },
        "allow_trusted_cache_write": can_write_trusted_cache,
        "allow_lan_access": False,
        "mount_models_readonly": True,
    }


def _sanitize_public_text(val: Any) -> str:
    text = str(val).replace("\r", " ").replace("\n", " ").replace("|", "/").replace("`", "'")
    for pat, repl in _LEAK_PATTERNS:
        text = pat.sub(repl, text)
    return text.strip()[:160]


def render_pr_scorecard_markdown(compiled_evidence: dict[str, Any], *, candidate_sha: str) -> str:
    """Render a strict, leak-free public Per-PR Roofline Scorecard table."""
    raw_ok = compiled_evidence.get("ok")
    decision = str(compiled_evidence.get("decision", "UNKNOWN"))
    valid_pass = (raw_ok is True) and (decision in VALID_PASS_DECISIONS)
    verdict_badge = "PASS" if valid_pass else "BLOCK"
    safe_decision = _sanitize_public_text(decision if (type(raw_ok) is bool) else f"INVALID_OK_TYPE({decision})")
    safe_sha = _sanitize_public_text(candidate_sha)[:10]
    cells = compiled_evidence.get("cells") or {}
    if not isinstance(cells, dict):
        cells = {}

    lines = [
        f"### SandRunes Ratchet Scorecard (`{safe_sha}`)",
        "",
        f"**Verdict:** `{verdict_badge}` — `{safe_decision}` ({len(cells)} required cell(s))",
        "",
        "| Cell | Geomean vs Parent | Median vs Parent | Non-Inferior | Final Cell Verdict |",
        "| :--- | ---: | ---: | :---: | :--- |",
    ]
    for cid, entry in sorted(cells.items()):
        if not isinstance(entry, dict):
            continue
        vp = entry.get("vs_parent") or {}
        geo_raw = vp.get("geomean_speedup", 1.0)
        med_raw = vp.get("median_speedup", 1.0)
        geo = float(geo_raw) if not isinstance(geo_raw, bool) and isinstance(geo_raw, (int, float)) and math.isfinite(float(geo_raw)) else float("nan")
        med = float(med_raw) if not isinstance(med_raw, bool) and isinstance(med_raw, (int, float)) and math.isfinite(float(med_raw)) else float("nan")
        ni = "YES" if entry.get("non_inferior_both") is True else "NO"
        fv = _sanitize_public_text(entry.get("final_cell_verdict", "UNKNOWN"))
        geo_s = f"{(geo - 1.0) * 100.0:+.2f}%" if math.isfinite(geo) else "INVALID"
        med_s = f"{(med - 1.0) * 100.0:+.2f}%" if math.isfinite(med) else "INVALID"
        lines.append(f"| `{_sanitize_public_text(cid)}` | `{geo_s}` | `{med_s}` | {ni} | `{fv}` |")
    errs = compiled_evidence.get("errors") or []
    if not valid_pass or errs:
        lines.append("")
        lines.append("**Blockers:**")
        if type(raw_ok) is not bool:
            lines.append("- Invalid non-boolean evidence `ok` field")
        for e in list(errs)[:10]:
            lines.append(f"- {_sanitize_public_text(e)}")
    return "\n".join(lines) + "\n"
