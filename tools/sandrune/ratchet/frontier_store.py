#!/usr/bin/env python3
"""Atomic Compare-And-Swap Transactional Frontier Store (Closes Astra B1, B2, M4, M5, m1).

Replaces impossible in-merge_group lockfile pushes with an external
compare-and-swap (CAS) transactional store:
  1. Merge-queue verification binds an authenticated immutable promotion
     proposal to (base_sha, candidate_sha, tested_tree_sha, policy_digest,
     frontier_generation, compiled_evidence). Only literal ok is True and
     decision == "PROMOTE" with verified trusted cell evidence can advance
     the frontier.
  2. When main actually advances, reconcile_main_advance() verifies proposal
     digest integrity, monotonic commit progression (no rollback to earlier
     commits), main_tree_sha == tested_tree_sha, exact replay equality on
     duplicate delivery, and atomically replaces the complete deployable cell
     snapshot at generation + 1.
  3. Separates the single attainable Deployable Frontier from the per-cell
     Pareto Archive, and tracks measured stacking interaction I_AB without
     reciprocal overflow on tiny throughputs.

Pure Python 3.10+ stdlib.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

SCHEMA = "sandrune.ratchet.frontier_store.v1"
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_UNTRUSTED_KEYS = ("trust_level", "anchor_promotion_eligible", "reproduced_by_trusted_fleet")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _is_hex40(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX40_RE.fullmatch(val))


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.fullmatch(val))


def _require_pos_finite(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be positive finite non-bool float, got {v!r}")
    fv = float(v)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be positive finite non-bool float, got {v!r}")
    return fv


def compute_stacking_interaction(
    *,
    t0: float,
    t_a: float,
    t_b: float,
    t_ab: float,
    higher_is_better: bool = False,
) -> dict[str, Any]:
    """Compute log-scale stacking interaction I_AB without reciprocal overflow.

    For latency (higher_is_better=False):
      I_AB = log(T_AB) - log(T_A) - log(T_B) + log(T_0).
    For throughput (higher_is_better=True):
      I_AB = -(log(R_AB) - log(R_A) - log(R_B) + log(R_0)).
    In both cases, I_AB > 0 means cannibalization (worse than independent product).
    """
    if type(higher_is_better) is not bool:
        raise ValueError(f"higher_is_better must be bool, got {higher_is_better!r}")
    v0 = _require_pos_finite("t0", t0)
    va = _require_pos_finite("t_a", t_a)
    vb = _require_pos_finite("t_b", t_b)
    vab = _require_pos_finite("t_ab", t_ab)

    raw_log = (math.log(vab) - math.log(va)) - (math.log(vb) - math.log(v0))
    i_ab = -raw_log if higher_is_better else raw_log
    if not math.isfinite(i_ab):
        raise ValueError(f"non-finite stacking interaction computed from ({v0}, {va}, {vb}, {vab})")
    if i_ab > 0.03:
        classification = "cannibalizing"
    elif i_ab < -0.03:
        classification = "synergistic"
    else:
        classification = "independent"
    beats_both = (vab > max(va, vb)) if higher_is_better else (vab < min(va, vb))
    return {
        "i_ab": round(i_ab, 6),
        "classification": classification,
        "beats_both_singles": beats_both,
    }


def _extract_verified_cell_snapshot(
    compiled_evidence: Any,
    *,
    required_cell_ids: list[str] | None = None,
    extra_cell_metrics: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Validate compiled evidence strictly and derive deployable cell metrics from it."""
    if not isinstance(compiled_evidence, dict):
        return None, "compiled_evidence must be a dict"
    if compiled_evidence.get("ok") is not True:
        return None, f"compiled_evidence.ok must be literal True, got {compiled_evidence.get('ok')!r}"
    if compiled_evidence.get("decision") != "PROMOTE":
        return None, f"frontier advancement requires decision=='PROMOTE', got {compiled_evidence.get('decision')!r}"

    ev_cells = compiled_evidence.get("cells")
    if not isinstance(ev_cells, dict) or not ev_cells:
        return None, "compiled_evidence.cells must be a non-empty dict"

    if required_cell_ids is not None:
        req_set = {str(c).strip() for c in required_cell_ids if str(c).strip()}
        if not req_set or set(ev_cells.keys()) != req_set:
            return None, f"compiled_evidence cells {sorted(ev_cells.keys())} != required_cell_ids {sorted(req_set)}"

    if extra_cell_metrics is not None:
        if not isinstance(extra_cell_metrics, dict):
            return None, "cell_metrics must be a dict when supplied"
        for cid, meta in extra_cell_metrics.items():
            if not isinstance(meta, dict):
                return None, f"cell_metrics[{cid!r}] must be a dict"
            if meta.get("trust_level") == "UNTRUSTED_COMMUNITY":
                return None, f"cell_metrics[{cid!r}] carries UNTRUSTED_COMMUNITY observation"
            if meta.get("anchor_promotion_eligible") is False or meta.get("reproduced_by_trusted_fleet") is False:
                return None, f"cell_metrics[{cid!r}] is not eligible for trusted frontier promotion"
            for fk in _FORBIDDEN_UNTRUSTED_KEYS:
                if fk in meta and meta[fk] not in ("TRUSTED_FLEET", True):
                    return None, f"cell_metrics[{cid!r}] has untrusted marker {fk}={meta[fk]!r}"

    derived: dict[str, dict[str, Any]] = {}
    any_promote = False
    for cid, cinfo in sorted(ev_cells.items()):
        if not isinstance(cid, str) or not cid.strip() or not isinstance(cinfo, dict):
            return None, f"invalid cell entry for {cid!r}"
        fv = cinfo.get("final_cell_verdict")
        if fv not in ("PROMOTE", "NON_INFERIOR"):
            return None, f"cell {cid!r} has non-passing final_cell_verdict={fv!r}"
        if cinfo.get("non_inferior_both") is not True:
            return None, f"cell {cid!r} lacks non_inferior_both=True"
        if fv == "PROMOTE":
            any_promote = True
        vp = cinfo.get("vs_parent")
        vh = cinfo.get("vs_hwm")
        if not isinstance(vp, dict) or not isinstance(vh, dict):
            return None, f"cell {cid!r} missing vs_parent/vs_hwm statistics"
        geo_p = vp.get("geomean_speedup")
        med_p = vp.get("median_speedup")
        geo_h = vh.get("geomean_speedup")
        for nm, val in (("vs_parent.geomean_speedup", geo_p), ("vs_parent.median_speedup", med_p), ("vs_hwm.geomean_speedup", geo_h)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
                return None, f"cell {cid!r} invalid {nm}={val!r}"
        derived[cid] = {
            "final_cell_verdict": fv,
            "geomean_speedup_vs_parent": round(float(geo_p), 6),
            "median_speedup_vs_parent": round(float(med_p), 6),
            "geomean_speedup_vs_hwm": round(float(geo_h), 6),
            "score": round(float(geo_p), 6),
            "trust_level": "TRUSTED_FLEET",
        }
    if not any_promote:
        return None, "compiled_evidence has decision=='PROMOTE' but zero cells with final_cell_verdict=='PROMOTE'"
    return derived, None


def _proposal_canonical_body(prop: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_sha": prop["base_sha"],
        "candidate_sha": prop["candidate_sha"],
        "tested_tree_sha": prop["tested_tree_sha"],
        "policy_digest": prop["policy_digest"],
        "expected_generation": prop["expected_generation"],
        "decision": prop["decision"],
        "evidence_sha256": prop["evidence_sha256"],
        "cell_metrics": prop["cell_metrics"],
    }


class TransactionalFrontierStore:
    """Generation-numbered CAS frontier store with authenticated proposals and audit chain."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def _with_lock(self, fn):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                state = self._load_unlocked()
                res = fn(state)
                _atomic_write_json(self.path, state)
                return res
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": SCHEMA,
                "generation": 0,
                "deployable_commit": None,
                "deployable_tree_sha": None,
                "committed_commits": [],
                "deployable_cells": {},
                "pareto_archive": {},
                "proposals": {},
                "event_log": [],
            }
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError("corrupt frontier store schema")
        data.setdefault("deployable_tree_sha", None)
        data.setdefault("committed_commits", [])
        return data

    def _with_read_lock(self, fn):
        if not self.path.is_file():
            return fn(self._load_unlocked())
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
            try:
                return fn(self._load_unlocked())
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def snapshot(self) -> dict[str, Any]:
        return self._with_read_lock(lambda state: json.loads(json.dumps(state)))

    def propose_promotion(
        self,
        *,
        base_sha: str,
        candidate_sha: str,
        tested_tree_sha: str,
        policy_digest: str,
        expected_generation: int,
        compiled_evidence: dict[str, Any],
        cell_metrics: dict[str, dict[str, Any]] | None = None,
        required_cell_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record an authenticated immutable promotion proposal from a verified merge-queue candidate."""
        for nm, sha in (("base_sha", base_sha), ("candidate_sha", candidate_sha), ("tested_tree_sha", tested_tree_sha)):
            if not _is_hex40(sha):
                return {"ok": False, "reason": f"{nm} must be 40-hex lowercase SHA, got {sha!r}"}
        if not _is_hex64(policy_digest):
            return {"ok": False, "reason": f"policy_digest must be 64-hex lowercase SHA, got {policy_digest!r}"}
        if type(expected_generation) is not int or expected_generation < 0:
            return {"ok": False, "reason": f"expected_generation must be non-negative int, got {expected_generation!r}"}
        if candidate_sha == base_sha:
            return {"ok": False, "reason": "candidate_sha must differ from base_sha"}

        # Mandatory authenticated evidence & commit bindings (prevent cross-commit replay).
        if not isinstance(compiled_evidence, dict):
            return {"ok": False, "reason": "compiled_evidence must be a dict"}
        if compiled_evidence.get("schema") != "sandrune.ratchet.evidence.v1":
            return {"ok": False, "reason": f"compiled_evidence.schema invalid: {compiled_evidence.get('schema')!r}"}
        if compiled_evidence.get("candidate_commit") != candidate_sha:
            return {
                "ok": False,
                "reason": (
                    f"compiled_evidence.candidate_commit={compiled_evidence.get('candidate_commit')!r} "
                    f"!= candidate_sha={candidate_sha!r}"
                ),
            }
        if compiled_evidence.get("parent_commit") != base_sha:
            return {
                "ok": False,
                "reason": (
                    f"compiled_evidence.parent_commit={compiled_evidence.get('parent_commit')!r} "
                    f"!= base_sha={base_sha!r}"
                ),
            }
        if not _is_hex40(compiled_evidence.get("hwm_commit")):
            return {"ok": False, "reason": "compiled_evidence.hwm_commit must be 40-hex lowercase SHA"}
        ep_id = compiled_evidence.get("epoch_id")
        if not isinstance(ep_id, str) or not ep_id.strip():
            return {"ok": False, "reason": "compiled_evidence.epoch_id must be a non-empty string"}
        for fp_key in ("driver_fingerprint", "toolchain_fingerprint"):
            fp_val = compiled_evidence.get(fp_key)
            if not isinstance(fp_val, str) or not fp_val.strip():
                return {"ok": False, "reason": f"compiled_evidence.{fp_key} must be a non-empty string"}
        ev_errors = compiled_evidence.get("errors")
        if not isinstance(ev_errors, list) or len(ev_errors) != 0:
            return {"ok": False, "reason": f"compiled_evidence.errors must be empty list, got {ev_errors!r}"}
        ev_digest = compiled_evidence.get("evidence_digest")
        if not _is_hex64(ev_digest):
            return {"ok": False, "reason": "compiled_evidence.evidence_digest must be 64-hex SHA-256"}
        ev_body = {k: v for k, v in compiled_evidence.items() if k != "evidence_digest"}
        if _canonical_hash(ev_body) != ev_digest:
            return {"ok": False, "reason": "compiled_evidence.evidence_digest integrity mismatch"}

        derived_cells, err = _extract_verified_cell_snapshot(
            compiled_evidence,
            required_cell_ids=required_cell_ids,
            extra_cell_metrics=cell_metrics,
        )
        if err is not None or derived_cells is None:
            return {"ok": False, "reason": err or "invalid compiled evidence"}

        evidence_sha256 = _canonical_hash(compiled_evidence)

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            cur_gen = int(state["generation"])
            if expected_generation != cur_gen:
                return {"ok": False, "reason": f"stale frontier generation: expected={expected_generation}, current={cur_gen}"}
            if cur_gen > 0 and state.get("deployable_commit") != base_sha:
                return {
                    "ok": False,
                    "reason": f"base_sha={base_sha} does not match current deployable_commit={state.get('deployable_commit')}",
                }
            if candidate_sha in set(state.get("committed_commits") or []):
                return {"ok": False, "reason": f"rollback rejected: candidate_sha={candidate_sha} was already committed"}
            if cur_gen > 0:
                prev_cells = set((state.get("deployable_cells") or {}).keys())
                missing = sorted(prev_cells - set(derived_cells.keys()))
                if missing:
                    return {
                        "ok": False,
                        "reason": f"proposal omits existing deployable cell(s): {', '.join(missing)}",
                    }

            body = {
                "base_sha": base_sha,
                "candidate_sha": candidate_sha,
                "tested_tree_sha": tested_tree_sha,
                "policy_digest": policy_digest,
                "expected_generation": cur_gen,
                "decision": "PROMOTE",
                "evidence_sha256": evidence_sha256,
                "cell_metrics": derived_cells,
            }
            full_digest = _canonical_hash(body)
            pid = full_digest[:24]
            if pid not in state["proposals"]:
                state["proposals"][pid] = {
                    **body,
                    "proposal_id": pid,
                    "proposal_digest": full_digest,
                    "status": "PENDING",
                    "created_at": time.time(),
                }
            return {"ok": True, "proposal_id": pid, "proposal_digest": full_digest, "generation": cur_gen}

        return self._with_lock(_op)

    def reconcile_main_advance(
        self,
        *,
        proposal_id: str,
        main_commit_sha: str,
        main_tree_sha: str,
        expected_prev_commit: str | None = None,
    ) -> dict[str, Any]:
        """Atomically advance the frontier via CAS once main reflects the exact tested tree."""
        if not _is_hex40(main_commit_sha) or not _is_hex40(main_tree_sha):
            return {"ok": False, "reason": "main_commit_sha and main_tree_sha must be 40-hex lowercase SHAs"}
        if expected_prev_commit is not None and not _is_hex40(expected_prev_commit):
            return {"ok": False, "reason": "expected_prev_commit must be 40-hex lowercase SHA"}

        def _op(state: dict[str, Any]) -> dict[str, Any]:
            prop = state["proposals"].get(proposal_id)
            if not prop:
                return {"ok": False, "reason": f"unknown proposal_id: {proposal_id}"}

            # Authenticate proposal digest before trusting stored metrics or metadata.
            expected_digest = prop.get("proposal_digest")
            recomputed_digest = _canonical_hash(_proposal_canonical_body(prop))
            if expected_digest != recomputed_digest or recomputed_digest[:24] != proposal_id:
                return {"ok": False, "reason": "proposal integrity failure: stored proposal digest mismatch"}

            if prop.get("status") == "COMMITTED":
                # Idempotent replay requires exact payload equality.
                if (
                    prop.get("committed_main_sha") != main_commit_sha
                    or prop.get("tested_tree_sha") != main_tree_sha
                    or (expected_prev_commit is not None and prop.get("base_sha") != expected_prev_commit)
                ):
                    return {
                        "ok": False,
                        "reason": (
                            f"mutated replay rejected for {proposal_id}: "
                            f"committed=({prop.get('committed_main_sha')}, {prop.get('tested_tree_sha')}) "
                            f"!= got=({main_commit_sha}, {main_tree_sha})"
                        ),
                    }
                return {
                    "ok": True,
                    "idempotent_replay": True,
                    "generation": int(prop["committed_generation"]),
                    "main_commit_sha": prop["committed_main_sha"],
                }

            if prop["tested_tree_sha"] != main_tree_sha:
                return {
                    "ok": False,
                    "reason": f"tree mismatch: tested={prop['tested_tree_sha']} != main={main_tree_sha}",
                }
            cur_gen = int(state["generation"])
            if int(prop["expected_generation"]) != cur_gen:
                return {
                    "ok": False,
                    "reason": f"CAS conflict: proposal expected gen={prop['expected_generation']} but store is at gen={cur_gen}",
                }
            if cur_gen > 0 and state.get("deployable_commit") != prop["base_sha"]:
                return {
                    "ok": False,
                    "reason": f"predecessor mismatch: store deployable_commit={state.get('deployable_commit')} != proposal.base_sha={prop['base_sha']}",
                }
            if expected_prev_commit is not None and expected_prev_commit != prop["base_sha"]:
                return {
                    "ok": False,
                    "reason": f"authoritative transition mismatch: expected_prev_commit={expected_prev_commit} != proposal.base_sha={prop['base_sha']}",
                }
            committed_set = set(state.get("committed_commits") or [])
            if main_commit_sha in committed_set:
                return {"ok": False, "reason": f"rollback rejected: main_commit_sha={main_commit_sha} already committed"}

            new_gen = cur_gen + 1
            state["generation"] = new_gen
            state["deployable_commit"] = main_commit_sha
            state["deployable_tree_sha"] = main_tree_sha
            committed_list = list(state.get("committed_commits") or [])
            if cur_gen == 0 and prop["base_sha"] not in committed_list:
                committed_list.append(prop["base_sha"])
            committed_list.append(main_commit_sha)
            state["committed_commits"] = committed_list

            # Atomically replace the complete deployable cell snapshot (no mixed-generation cells).
            new_deployable_cells: dict[str, dict[str, Any]] = {}
            for cid, metrics in sorted((prop.get("cell_metrics") or {}).items()):
                new_deployable_cells[cid] = {
                    **metrics,
                    "commit_sha": main_commit_sha,
                    "tree_sha": main_tree_sha,
                    "generation": new_gen,
                }
                prev_best = state["pareto_archive"].get(cid)
                score = float(metrics.get("score", 0.0))
                if prev_best is None or score > float(prev_best.get("score", -math.inf)):
                    state["pareto_archive"][cid] = {
                        **metrics,
                        "commit_sha": main_commit_sha,
                        "tree_sha": main_tree_sha,
                        "generation": new_gen,
                    }
            state["deployable_cells"] = new_deployable_cells

            prop["status"] = "COMMITTED"
            prop["committed_generation"] = new_gen
            prop["committed_main_sha"] = main_commit_sha
            prev_hash = state["event_log"][-1]["entry_sha256"] if state["event_log"] else ("0" * 64)
            event = {
                "generation": new_gen,
                "proposal_id": proposal_id,
                "proposal_digest": recomputed_digest,
                "base_sha": prop["base_sha"],
                "main_commit_sha": main_commit_sha,
                "main_tree_sha": main_tree_sha,
                "decision": prop["decision"],
                "prev_sha256": prev_hash,
                "ts": time.time(),
            }
            event["entry_sha256"] = _canonical_hash(event)
            state["event_log"].append(event)
            return {
                "ok": True,
                "idempotent_replay": False,
                "generation": new_gen,
                "entry_sha256": event["entry_sha256"],
            }

        return self._with_lock(_op)
