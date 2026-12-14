"""
Compositional Proof-Certificate DAG Cache for `verify_spirv`.

Implements content-addressed Merkle DAG caching across heterogeneous proof
nodes (`proof_cert`, `event_trace`, `cross_stage`):
  - Node cache keys bind `(node_id, kind, canonical_spec_sha256,
    candidate_spv_sha256, payload_sha256, bindings_sha256,
    verifier_code_sha256, allow_host_guarded, expected_profile, dep_digests)`.
  - Every cached entry is integrity-sealed with both canonical SHA-256 and
    HMAC-SHA256 (`entry_mac_sha256`), and strictly rejects non-finite floats,
    bool-as-int tampering, forbidden forgery keys, stale verifier hashes, and
    non-proved cached verdicts.
  - Any mutation to a node's spec, SPIR-V artifact, verifier code, or upstream
    dependency invalidates affected sub-trees fail-closed while reusing
    unchanged verified sub-proof witnesses.

Zero external dependencies (pure Python stdlib, safe under `python3 -O`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time
from typing import Any

from .cert_checker import (
    ArtifactBindings,
    FORBIDDEN_FORGERY_KEYS,
    verify_certificate as verify_proof_certificate,
)
from .cross_stage import (
    CrossStageContract,
    build_cross_stage_certificate,
    build_q1_0_planes_contract,
    build_soa_repack_gemm_contract,
    verify_cross_stage,
)
from .event_verifier import (
    KernelTrace,
    build_certificate as build_event_certificate,
    verify_trace as verify_event_trace,
)

DAG_CACHE_SCHEMA_V1 = "sandrune.dag_cache_entry.v1"
DAG_CERT_SCHEMA_V1 = "sandrune.dag_proof_cert.v1"

VALID_DAG_VERDICTS = frozenset({"proved", "failed", "unsupported"})
VALID_NODE_KINDS = frozenset({"proof_cert", "event_trace", "cross_stage"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_ALLOWED_CACHE_ENTRY_KEYS = frozenset({
    "schema",
    "node_id",
    "kind",
    "verdict",
    "cache_key",
    "canonical_spec_sha256",
    "candidate_spv_sha256",
    "payload_sha256",
    "bindings_sha256",
    "verifier_code_sha256",
    "allow_host_guarded",
    "expected_profile",
    "dep_digests",
    "witness_sha256",
    "rejection_codes",
    "entry_sha256",
    "entry_mac_sha256",
})

_DEFAULT_VERIFIER_MODULES = (
    "cert_checker.py",
    "event_verifier.py",
    "cross_stage.py",
    "dag_cache.py",
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _scan_forbidden_and_nonfinite(obj: Any, path: str = "") -> list[tuple[str, str]]:
    """Detect forbidden forgery keys, non-finite floats, or unsupported containers."""
    findings: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.lower() in FORBIDDEN_FORGERY_KEYS:
                findings.append(("ERR_AXIOM_FORGERY", f"Forbidden key {k!r} at {cur}"))
            findings.extend(_scan_forbidden_and_nonfinite(v, cur))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            findings.extend(_scan_forbidden_and_nonfinite(item, f"{path}[{idx}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        findings.append(("ERR_NON_FINITE", f"Non-finite float {obj!r} at {path or 'root'}"))
    return findings


def compute_verifier_code_sha256(module_paths: tuple[Path, ...] | None = None) -> str:
    """
    Compute deterministic hash over the verification code modules so any code
    edit invalidates prior cached certificates fail-closed.
    """
    if module_paths is None:
        base = Path(__file__).resolve().parent
        paths = tuple(base / name for name in _DEFAULT_VERIFIER_MODULES)
    else:
        paths = tuple(sorted(module_paths, key=lambda p: p.name))

    records: list[dict[str, str]] = []
    for p in paths:
        data = p.read_bytes()
        records.append({
            "name": p.name,
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    return _sha256_canonical(records)


def _bindings_digest(bindings: ArtifactBindings | None) -> str:
    if bindings is None:
        return _sha256_canonical({"present": False})
    obj = {
        "present": True,
        "spec_id": bindings.spec_id,
        "target_profile": bindings.target_profile,
        "candidate_spv_sha256": (
            hashlib.sha256(bindings.candidate_spv_bytes).hexdigest()
            if bindings.candidate_spv_bytes is not None
            else bindings.candidate_spv_sha256
        ),
        "baseline_spv_sha256": (
            hashlib.sha256(bindings.baseline_spv_bytes).hexdigest()
            if bindings.baseline_spv_bytes is not None
            else bindings.baseline_spv_sha256
        ),
        "canonical_spec_sha256": (
            hashlib.sha256(bindings.canonical_spec_bytes).hexdigest()
            if bindings.canonical_spec_bytes is not None
            else bindings.canonical_spec_sha256
        ),
    }
    return _sha256_canonical(obj)


@dataclass(frozen=True)
class ProofDagNode:
    node_id: str
    kind: str
    canonical_spec_sha256: str
    candidate_spv_sha256: str
    payload: dict[str, Any]
    deps: tuple[str, ...] = ()
    bindings: ArtifactBindings | None = None
    allow_host_guarded: bool = False
    expected_profile: str | None = None


@dataclass(frozen=True)
class CacheInvalidationEvent:
    node_id: str
    cache_key: str
    reason_code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "cache_key": self.cache_key,
            "reason_code": self.reason_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class DagNodeResult:
    node_id: str
    kind: str
    verdict: str
    cache_status: str
    cache_key: str
    witness_sha256: str
    rejection_codes: tuple[str, ...]
    elapsed_ms: float
    dep_verdicts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "verdict": self.verdict,
            "cache_status": self.cache_status,
            "cache_key": self.cache_key,
            "witness_sha256": self.witness_sha256,
            "rejection_codes": list(self.rejection_codes),
            "elapsed_ms": float(self.elapsed_ms),
            "dep_verdicts": dict(self.dep_verdicts),
        }


@dataclass(frozen=True)
class DagVerificationResult:
    verdict: str
    topo_order: tuple[str, ...]
    node_results: dict[str, DagNodeResult]
    cache_hits: int
    cache_misses: int
    invalidations: tuple[CacheInvalidationEvent, ...]
    verifier_code_sha256: str
    elapsed_ms: float
    rejection_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "topo_order": list(self.topo_order),
            "node_results": {k: self.node_results[k].to_dict() for k in self.topo_order if k in self.node_results},
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "invalidations": [inv.to_dict() for inv in self.invalidations],
            "verifier_code_sha256": self.verifier_code_sha256,
            "elapsed_ms": float(self.elapsed_ms),
            "rejection_codes": list(self.rejection_codes),
        }


class ProofDagCache:
    """
    Content-addressed compositional Merkle cache over heterogeneous proof DAGs.
    """

    def __init__(
        self,
        cache_path: Path | None = None,
        *,
        hmac_key: bytes | None = None,
        verifier_code_sha256: str | None = None,
    ) -> None:
        self.cache_path = cache_path
        self._hmac_key = bytes(hmac_key) if hmac_key is not None else secrets.token_bytes(32)
        self._override_verifier_sha = verifier_code_sha256
        self._entries: dict[str, dict[str, Any]] = {}
        self._node_last_key: dict[str, str] = {}
        self.load_errors: list[str] = []
        if cache_path is not None and cache_path.exists():
            self.load()

    @property
    def entries(self) -> dict[str, dict[str, Any]]:
        return self._entries

    def active_verifier_sha(self) -> str:
        if self._override_verifier_sha is not None:
            return self._override_verifier_sha
        return compute_verifier_code_sha256()

    def _sign_mac(self, entry_sha256: str) -> str:
        return hmac.new(self._hmac_key, entry_sha256.encode("utf-8"), hashlib.sha256).hexdigest()

    def compute_node_key(
        self,
        node: ProofDagNode,
        dep_digests: list[dict[str, str]],
        verifier_sha: str,
    ) -> tuple[str, str, str]:
        payload_sha = _sha256_canonical(node.payload)
        bindings_sha = _bindings_digest(node.bindings)
        key_body = {
            "node_id": node.node_id,
            "kind": node.kind,
            "canonical_spec_sha256": node.canonical_spec_sha256,
            "candidate_spv_sha256": node.candidate_spv_sha256,
            "payload_sha256": payload_sha,
            "bindings_sha256": bindings_sha,
            "verifier_code_sha256": verifier_sha,
            "allow_host_guarded": bool(node.allow_host_guarded),
            "expected_profile": node.expected_profile,
            "dep_digests": dep_digests,
        }
        return _sha256_canonical(key_body), payload_sha, bindings_sha

    def _build_cache_entry(
        self,
        node: ProofDagNode,
        cache_key: str,
        payload_sha: str,
        bindings_sha: str,
        verifier_sha: str,
        dep_digests: list[dict[str, str]],
        witness_sha256: str,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema": DAG_CACHE_SCHEMA_V1,
            "node_id": node.node_id,
            "kind": node.kind,
            "verdict": "proved",
            "cache_key": cache_key,
            "canonical_spec_sha256": node.canonical_spec_sha256,
            "candidate_spv_sha256": node.candidate_spv_sha256,
            "payload_sha256": payload_sha,
            "bindings_sha256": bindings_sha,
            "verifier_code_sha256": verifier_sha,
            "allow_host_guarded": bool(node.allow_host_guarded),
            "expected_profile": node.expected_profile,
            "dep_digests": [dict(d) for d in dep_digests],
            "witness_sha256": witness_sha256,
            "rejection_codes": [],
        }
        entry_sha = _sha256_canonical(body)
        body["entry_sha256"] = entry_sha
        body["entry_mac_sha256"] = self._sign_mac(entry_sha)
        return body

    def validate_entry(
        self,
        entry: Any,
        *,
        expected_node_id: str,
        expected_kind: str,
        expected_key: str,
        expected_spec_sha: str,
        expected_spv_sha: str,
        expected_payload_sha: str,
        expected_bindings_sha: str,
        expected_dep_digests: list[dict[str, str]],
        expected_allow_host_guarded: bool,
        expected_profile: str | None,
        active_verifier_sha: str,
    ) -> tuple[bool, str, str]:
        if not isinstance(entry, dict):
            return False, "ERR_CACHE_SCHEMA", "Cached entry is not a dict"
        scan = _scan_forbidden_and_nonfinite(entry, "cache_entry")
        if scan:
            return False, scan[0][0], scan[0][1]
        keys = set(entry.keys())
        if keys != _ALLOWED_CACHE_ENTRY_KEYS:
            missing = sorted(_ALLOWED_CACHE_ENTRY_KEYS - keys)
            extra = sorted(keys - _ALLOWED_CACHE_ENTRY_KEYS)
            return False, "ERR_CACHE_SCHEMA", f"Cache entry key mismatch missing={missing} extra={extra}"
        if entry.get("schema") != DAG_CACHE_SCHEMA_V1:
            return False, "ERR_CACHE_SCHEMA", f"Unexpected cache schema {entry.get('schema')!r}"
        if entry.get("node_id") != expected_node_id or entry.get("kind") != expected_kind:
            return False, "ERR_CACHE_SCHEMA", "Cached node_id/kind mismatch"
        if not _is_strict_bool(entry.get("allow_host_guarded")) or entry["allow_host_guarded"] != bool(expected_allow_host_guarded):
            return False, "ERR_CACHE_SCHEMA", "allow_host_guarded mismatch or invalid bool"
        if entry.get("expected_profile") != expected_profile:
            return False, "ERR_CACHE_SCHEMA", "expected_profile mismatch"

        if entry.get("verdict") != "proved":
            return False, "ERR_CACHE_VERDICT_NOT_PROVED", f"Cached verdict {entry.get('verdict')!r} != 'proved'"
        rej = entry.get("rejection_codes")
        if not isinstance(rej, list) or len(rej) != 0:
            return False, "ERR_CACHE_VERDICT_NOT_PROVED", "Cached entry carries non-empty rejection_codes"

        # Verify cryptographic entry seal first (hash + keyed HMAC)
        entry_sha = entry.get("entry_sha256")
        entry_mac = entry.get("entry_mac_sha256")
        if not _is_valid_sha256(entry_sha) or not _is_valid_sha256(entry_mac):
            return False, "ERR_CACHE_HASH_FORMAT", "Invalid entry_sha256 or entry_mac_sha256 format"
        if not _is_valid_sha256(entry.get("witness_sha256")):
            return False, "ERR_CACHE_HASH_FORMAT", "Invalid witness_sha256 format"

        body = {k: v for k, v in entry.items() if k not in ("entry_sha256", "entry_mac_sha256")}
        try:
            computed_sha = _sha256_canonical(body)
        except (TypeError, ValueError) as exc:
            return False, "ERR_CACHE_SERIALIZATION", str(exc)
        if not hmac.compare_digest(computed_sha, entry_sha):
            return False, "ERR_CACHE_HASH_MISMATCH", "entry_sha256 mismatch (tampered entry)"
        expected_mac = self._sign_mac(computed_sha)
        if not hmac.compare_digest(expected_mac, entry_mac):
            return False, "ERR_CACHE_HMAC_MISMATCH", "entry_mac_sha256 mismatch (forged entry)"

        # Explicit dependency & provenance field comparisons
        if entry.get("verifier_code_sha256") != active_verifier_sha:
            return False, "ERR_CACHE_VERIFIER_STALE", "Cached verifier_code_sha256 is stale"
        if entry.get("canonical_spec_sha256") != expected_spec_sha:
            return False, "ERR_CACHE_SPEC_MISMATCH", "Cached canonical_spec_sha256 mismatch"
        if entry.get("candidate_spv_sha256") != expected_spv_sha:
            return False, "ERR_CACHE_SPV_MISMATCH", "Cached candidate_spv_sha256 mismatch"
        if entry.get("payload_sha256") != expected_payload_sha:
            return False, "ERR_CACHE_PAYLOAD_MISMATCH", "Cached payload_sha256 mismatch"
        if entry.get("bindings_sha256") != expected_bindings_sha:
            return False, "ERR_CACHE_BINDINGS_MISMATCH", "Cached bindings_sha256 mismatch"
        if entry.get("dep_digests") != expected_dep_digests:
            return False, "ERR_CACHE_DEP_MISMATCH", "Cached upstream dependency digest mismatch"
        if entry.get("cache_key") != expected_key:
            return False, "ERR_CACHE_KEY_MISMATCH", "Cached cache_key mismatch"

        return True, "", ""

    def load(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.load_errors.append(f"Corrupt cache file {self.cache_path}: {exc}")
            self._entries.clear()
            self._node_last_key.clear()
            return
        if not isinstance(raw, dict):
            self.load_errors.append("Cache root must be JSON object")
            self._entries.clear()
            self._node_last_key.clear()
            return
        scan = _scan_forbidden_and_nonfinite(raw, "cache_file")
        if scan:
            self.load_errors.append(f"{scan[0][0]}: {scan[0][1]}")
            self._entries.clear()
            self._node_last_key.clear()
            return
        entries_raw = raw.get("entries", {})
        if not isinstance(entries_raw, dict):
            self.load_errors.append("Cache entries must be a dict")
            self._entries.clear()
            self._node_last_key.clear()
            return
        loaded: dict[str, dict[str, Any]] = {}
        node_idx: dict[str, str] = {}
        for k, v in entries_raw.items():
            if isinstance(k, str) and isinstance(v, dict):
                loaded[k] = v
                nid = v.get("node_id")
                if isinstance(nid, str):
                    node_idx[nid] = k
        self._entries = loaded
        self._node_last_key = node_idx

    def save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": DAG_CACHE_SCHEMA_V1,
            "verifier_code_sha256": self.active_verifier_sha(),
            "entries": self._entries,
        }
        tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(_canonical_json(payload), encoding="utf-8")
            os.replace(tmp_path, self.cache_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _verify_node_uncached(self, node: ProofDagNode) -> tuple[str, str, tuple[str, ...]]:
        """Execute authoritative fail-closed sub-verifier for a single node."""
        if node.kind not in VALID_NODE_KINDS:
            return "unsupported", "", ("ERR_DAG_UNSUPPORTED_KIND",)

        if node.kind == "proof_cert":
            if node.bindings is not None:
                if (
                    node.bindings.candidate_spv_sha256 is not None
                    and node.bindings.candidate_spv_sha256 != node.candidate_spv_sha256
                ):
                    return "failed", "", ("ERR_NODE_SPV_MISMATCH",)
                if (
                    node.bindings.canonical_spec_sha256 is not None
                    and node.bindings.canonical_spec_sha256 != node.canonical_spec_sha256
                ):
                    return "failed", "", ("ERR_NODE_SPEC_MISMATCH",)
                eff_bindings = ArtifactBindings(
                    spec_id=node.bindings.spec_id,
                    target_profile=node.bindings.target_profile,
                    candidate_spv_sha256=node.candidate_spv_sha256,
                    baseline_spv_sha256=node.bindings.baseline_spv_sha256,
                    canonical_spec_sha256=node.canonical_spec_sha256,
                    candidate_spv_bytes=node.bindings.candidate_spv_bytes,
                    baseline_spv_bytes=node.bindings.baseline_spv_bytes,
                    canonical_spec_bytes=node.bindings.canonical_spec_bytes,
                )
            else:
                eff_bindings = ArtifactBindings(
                    target_profile=node.expected_profile,
                    candidate_spv_sha256=node.candidate_spv_sha256,
                    canonical_spec_sha256=node.canonical_spec_sha256,
                )
            cv = verify_proof_certificate(
                node.payload,
                bindings=eff_bindings,
                expected_profile=node.expected_profile,
            )
            if cv.ok and (cv.status == "proved" or (cv.status == "host_guarded" and node.allow_host_guarded)):
                w_sha = _sha256_canonical({
                    "kind": "proof_cert",
                    "cert_id": cv.cert_id,
                    "status": cv.status,
                    "cert_sha": _sha256_canonical(node.payload),
                })
                return "proved", w_sha, ()
            if not cv.failures and cv.status in ("unresolved", "host_guarded"):
                return "unsupported", "", (f"ERR_CERT_STATUS_{cv.status.upper()}",)
            if cv.status == "unresolved" and all(c in ("ERR_UNRESOLVED_PARTITIONS",) for c in cv.rejection_codes):
                return "unsupported", "", cv.rejection_codes
            codes = cv.rejection_codes or ("ERR_CERT_FAILED",)
            return "failed", "", codes

        if node.kind == "event_trace":
            try:
                trace = KernelTrace.from_dict(node.payload)
            except Exception:
                return "failed", "", ("ERR_EVENT_TRACE_SCHEMA",)
            if trace.spv_sha256 is not None and trace.spv_sha256 != node.candidate_spv_sha256:
                return "failed", "", ("ERR_NODE_SPV_MISMATCH",)
            ev_res = verify_event_trace(trace)
            cert = build_event_certificate(trace, ev_res)
            if ev_res.verdict == "proved":
                return "proved", cert["cert_sha256"], ()
            codes = tuple(dict.fromkeys(i.code for i in ev_res.issues)) or ("ERR_EVENT_TRACE_FAILED",)
            return ev_res.verdict, "", codes

        # kind == "cross_stage"
        try:
            contract = CrossStageContract.from_dict(node.payload)
        except Exception:
            return "failed", "", ("ERR_CROSS_STAGE_SCHEMA",)
        if contract.consumer_spv_sha256 is not None and contract.consumer_spv_sha256 != node.candidate_spv_sha256:
            return "failed", "", ("ERR_NODE_SPV_MISMATCH",)
        cs_res = verify_cross_stage(contract)
        cert = build_cross_stage_certificate(contract, cs_res)
        if cs_res.verdict == "proved":
            return "proved", cert["cert_sha256"], ()
        codes = tuple(dict.fromkeys(i.code for i in cs_res.issues)) or ("ERR_CROSS_STAGE_FAILED",)
        return cs_res.verdict, "", codes

    def _classify_miss_vs_prior(
        self,
        node: ProofDagNode,
        expected_key: str,
        expected_spec_sha: str,
        expected_spv_sha: str,
        expected_payload_sha: str,
        expected_bindings_sha: str,
        expected_dep_digests: list[dict[str, str]],
        active_verifier_sha: str,
    ) -> CacheInvalidationEvent | None:
        prior_key = self._node_last_key.get(node.node_id)
        if prior_key is None or prior_key == expected_key or prior_key not in self._entries:
            return None
        prior = self._entries[prior_key]
        if prior.get("verifier_code_sha256") != active_verifier_sha:
            return CacheInvalidationEvent(
                node.node_id,
                prior_key,
                "ERR_CACHE_VERIFIER_STALE",
                "Prior cached entry invalidated due to changed verifier_code_sha256",
            )
        if prior.get("canonical_spec_sha256") != expected_spec_sha:
            return CacheInvalidationEvent(
                node.node_id,
                prior_key,
                "ERR_CACHE_SPEC_MISMATCH",
                "Prior cached entry invalidated due to changed canonical_spec_sha256",
            )
        if prior.get("candidate_spv_sha256") != expected_spv_sha:
            return CacheInvalidationEvent(
                node.node_id,
                prior_key,
                "ERR_CACHE_SPV_MISMATCH",
                "Prior cached entry invalidated due to changed candidate_spv_sha256",
            )
        if prior.get("dep_digests") != expected_dep_digests:
            return CacheInvalidationEvent(
                node.node_id,
                prior_key,
                "ERR_CACHE_DEP_MISMATCH",
                "Prior cached entry invalidated due to changed upstream dependency digest",
            )
        if prior.get("payload_sha256") != expected_payload_sha or prior.get("bindings_sha256") != expected_bindings_sha:
            return CacheInvalidationEvent(
                node.node_id,
                prior_key,
                "ERR_CACHE_PAYLOAD_MISMATCH",
                "Prior cached entry invalidated due to changed node payload/bindings",
            )
        return CacheInvalidationEvent(
            node.node_id,
            prior_key,
            "ERR_CACHE_KEY_MISMATCH",
            "Prior cached entry invalidated due to cache key change",
        )

    def verify_dag(
        self,
        nodes: list[ProofDagNode],
        *,
        fail_on_poison: bool = False,
    ) -> DagVerificationResult:
        t0 = time.monotonic()
        active_verifier_sha = self.active_verifier_sha()
        invalidations: list[CacheInvalidationEvent] = []
        node_results: dict[str, DagNodeResult] = {}

        if not nodes:
            return DagVerificationResult(
                verdict="failed",
                topo_order=(),
                node_results={},
                cache_hits=0,
                cache_misses=0,
                invalidations=(),
                verifier_code_sha256=active_verifier_sha,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
                rejection_codes=("ERR_DAG_EMPTY",),
            )

        node_map: dict[str, ProofDagNode] = {}
        for nd in nodes:
            if not isinstance(nd.node_id, str) or not nd.node_id.strip():
                return DagVerificationResult(
                    verdict="failed",
                    topo_order=(),
                    node_results={},
                    cache_hits=0,
                    cache_misses=0,
                    invalidations=(),
                    verifier_code_sha256=active_verifier_sha,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
                    rejection_codes=("ERR_DAG_SCHEMA",),
                )
            if nd.node_id in node_map:
                return DagVerificationResult(
                    verdict="failed",
                    topo_order=(),
                    node_results={},
                    cache_hits=0,
                    cache_misses=0,
                    invalidations=(),
                    verifier_code_sha256=active_verifier_sha,
                    elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
                    rejection_codes=("ERR_DAG_DUPLICATE_NODE",),
                )
            node_map[nd.node_id] = nd

        for nd in nodes:
            for dep in nd.deps:
                if dep not in node_map:
                    return DagVerificationResult(
                        verdict="failed",
                        topo_order=(),
                        node_results={},
                        cache_hits=0,
                        cache_misses=0,
                        invalidations=(),
                        verifier_code_sha256=active_verifier_sha,
                        elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
                        rejection_codes=("ERR_DAG_MISSING_DEP",),
                    )

        # Deterministic Kahn topological sort
        in_deg: dict[str, int] = {nid: len(set(node_map[nid].deps)) for nid in node_map}
        children: dict[str, list[str]] = {nid: [] for nid in node_map}
        for nid, nd in node_map.items():
            for dep in set(nd.deps):
                children[dep].append(nid)
        ready = sorted(nid for nid, deg in in_deg.items() if deg == 0)
        topo: list[str] = []
        while ready:
            cur = ready.pop(0)
            topo.append(cur)
            for ch in children[cur]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)
            ready.sort()

        if len(topo) != len(node_map):
            return DagVerificationResult(
                verdict="failed",
                topo_order=(),
                node_results={},
                cache_hits=0,
                cache_misses=0,
                invalidations=(),
                verifier_code_sha256=active_verifier_sha,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
                rejection_codes=("ERR_DAG_CYCLE",),
            )

        hits = 0
        misses = 0
        for nid in topo:
            nt0 = time.monotonic()
            nd = node_map[nid]
            dep_verdicts = {dep: node_results[dep].verdict for dep in sorted(set(nd.deps))}

            # Strict dependency propagation
            if any(v == "failed" for v in dep_verdicts.values()):
                misses += 1
                node_results[nid] = DagNodeResult(
                    node_id=nid,
                    kind=nd.kind,
                    verdict="failed",
                    cache_status="dep_propagated",
                    cache_key="",
                    witness_sha256="",
                    rejection_codes=("ERR_DEP_FAILED",),
                    elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                    dep_verdicts=dep_verdicts,
                )
                continue
            if any(v == "unsupported" for v in dep_verdicts.values()):
                misses += 1
                node_results[nid] = DagNodeResult(
                    node_id=nid,
                    kind=nd.kind,
                    verdict="unsupported",
                    cache_status="dep_propagated",
                    cache_key="",
                    witness_sha256="",
                    rejection_codes=("ERR_DEP_UNSUPPORTED",),
                    elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                    dep_verdicts=dep_verdicts,
                )
                continue

            # Node metadata + payload structural checks before hashing
            if (
                not _is_valid_sha256(nd.canonical_spec_sha256)
                or not _is_valid_sha256(nd.candidate_spv_sha256)
                or not _is_strict_bool(nd.allow_host_guarded)
                or not isinstance(nd.payload, dict)
            ):
                misses += 1
                node_results[nid] = DagNodeResult(
                    node_id=nid,
                    kind=nd.kind,
                    verdict="failed",
                    cache_status="miss",
                    cache_key="",
                    witness_sha256="",
                    rejection_codes=("ERR_DAG_SCHEMA",),
                    elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                    dep_verdicts=dep_verdicts,
                )
                continue

            scan = _scan_forbidden_and_nonfinite(nd.payload, f"nodes[{nid}].payload")
            if scan:
                misses += 1
                node_results[nid] = DagNodeResult(
                    node_id=nid,
                    kind=nd.kind,
                    verdict="failed",
                    cache_status="miss",
                    cache_key="",
                    witness_sha256="",
                    rejection_codes=tuple(dict.fromkeys(c for c, _ in scan)),
                    elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                    dep_verdicts=dep_verdicts,
                )
                continue

            dep_digests = [
                {
                    "dep_id": dep,
                    "cache_key": node_results[dep].cache_key,
                    "witness_sha256": node_results[dep].witness_sha256,
                    "verdict": node_results[dep].verdict,
                }
                for dep in sorted(set(nd.deps))
            ]

            try:
                cache_key, payload_sha, bindings_sha = self.compute_node_key(
                    nd, dep_digests, active_verifier_sha
                )
            except (TypeError, ValueError):
                misses += 1
                node_results[nid] = DagNodeResult(
                    node_id=nid,
                    kind=nd.kind,
                    verdict="failed",
                    cache_status="miss",
                    cache_key="",
                    witness_sha256="",
                    rejection_codes=("ERR_DAG_SCHEMA",),
                    elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                    dep_verdicts=dep_verdicts,
                )
                continue

            cache_status = "miss"
            cached_entry = self._entries.get(cache_key)
            if cached_entry is not None:
                valid_hit, reason_code, reason_msg = self.validate_entry(
                    cached_entry,
                    expected_node_id=nd.node_id,
                    expected_kind=nd.kind,
                    expected_key=cache_key,
                    expected_spec_sha=nd.canonical_spec_sha256,
                    expected_spv_sha=nd.candidate_spv_sha256,
                    expected_payload_sha=payload_sha,
                    expected_bindings_sha=bindings_sha,
                    expected_dep_digests=dep_digests,
                    expected_allow_host_guarded=nd.allow_host_guarded,
                    expected_profile=nd.expected_profile,
                    active_verifier_sha=active_verifier_sha,
                )
                if valid_hit:
                    hits += 1
                    self._node_last_key[nd.node_id] = cache_key
                    node_results[nid] = DagNodeResult(
                        node_id=nid,
                        kind=nd.kind,
                        verdict="proved",
                        cache_status="hit",
                        cache_key=cache_key,
                        witness_sha256=cached_entry["witness_sha256"],
                        rejection_codes=(),
                        elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                        dep_verdicts=dep_verdicts,
                    )
                    continue
                invalidations.append(CacheInvalidationEvent(nd.node_id, cache_key, reason_code, reason_msg))
                self._entries.pop(cache_key, None)
                if fail_on_poison:
                    misses += 1
                    node_results[nid] = DagNodeResult(
                        node_id=nid,
                        kind=nd.kind,
                        verdict="failed",
                        cache_status="poison_rejected",
                        cache_key=cache_key,
                        witness_sha256="",
                        rejection_codes=("ERR_CACHE_POISONED", reason_code),
                        elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                        dep_verdicts=dep_verdicts,
                    )
                    continue
                cache_status = "invalidated_recomputed"
            else:
                prior_inv = self._classify_miss_vs_prior(
                    nd,
                    cache_key,
                    nd.canonical_spec_sha256,
                    nd.candidate_spv_sha256,
                    payload_sha,
                    bindings_sha,
                    dep_digests,
                    active_verifier_sha,
                )
                if prior_inv is not None:
                    invalidations.append(prior_inv)
                    cache_status = "invalidated_recomputed"

            misses += 1
            verdict, witness_sha, rej_codes = self._verify_node_uncached(nd)
            if verdict == "proved" and not rej_codes:
                self._entries[cache_key] = self._build_cache_entry(
                    nd,
                    cache_key,
                    payload_sha,
                    bindings_sha,
                    active_verifier_sha,
                    dep_digests,
                    witness_sha,
                )
                self._node_last_key[nd.node_id] = cache_key

            node_results[nid] = DagNodeResult(
                node_id=nid,
                kind=nd.kind,
                verdict=verdict,
                cache_status=cache_status,
                cache_key=cache_key,
                witness_sha256=witness_sha,
                rejection_codes=rej_codes,
                elapsed_ms=round((time.monotonic() - nt0) * 1000.0, 4),
                dep_verdicts=dep_verdicts,
            )

        all_verdicts = [node_results[nid].verdict for nid in topo]
        if any(v == "failed" for v in all_verdicts):
            dag_verdict = "failed"
        elif any(v == "unsupported" for v in all_verdicts):
            dag_verdict = "unsupported"
        else:
            dag_verdict = "proved"

        all_rej = tuple(
            dict.fromkeys(code for nid in topo for code in node_results[nid].rejection_codes)
        )
        return DagVerificationResult(
            verdict=dag_verdict,
            topo_order=tuple(topo),
            node_results=node_results,
            cache_hits=hits,
            cache_misses=misses,
            invalidations=tuple(invalidations),
            verifier_code_sha256=active_verifier_sha,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 4),
            rejection_codes=all_rej,
        )


def build_dag_certificate(result: DagVerificationResult) -> dict[str, Any]:
    if result.verdict not in VALID_DAG_VERDICTS:
        raise ValueError(f"Invalid DAG verdict {result.verdict!r}")
    body: dict[str, Any] = {
        "schema": DAG_CERT_SCHEMA_V1,
        "verdict": result.verdict,
        "topo_order": list(result.topo_order),
        "verifier_code_sha256": result.verifier_code_sha256,
        "rejection_codes": list(result.rejection_codes),
        "nodes": {
            nid: {
                "kind": result.node_results[nid].kind,
                "verdict": result.node_results[nid].verdict,
                "cache_key": result.node_results[nid].cache_key,
                "witness_sha256": result.node_results[nid].witness_sha256,
                "rejection_codes": list(result.node_results[nid].rejection_codes),
            }
            for nid in result.topo_order
            if nid in result.node_results
        },
    }
    body["dag_cert_sha256"] = _sha256_canonical(body)
    body["cache_telemetry"] = {
        "cache_hits": int(result.cache_hits),
        "cache_misses": int(result.cache_misses),
    }
    return body


def verify_dag_certificate(cert: Any) -> bool:
    if not isinstance(cert, dict):
        return False
    if _scan_forbidden_and_nonfinite(cert):
        return False
    if cert.get("schema") != DAG_CERT_SCHEMA_V1:
        return False
    if cert.get("verdict") not in VALID_DAG_VERDICTS:
        return False
    if not _is_valid_sha256(cert.get("verifier_code_sha256")):
        return False
    if "cache_telemetry" in cert:
        ct = cert["cache_telemetry"]
        if (
            not isinstance(ct, dict)
            or not _is_strict_int(ct.get("cache_hits"))
            or ct["cache_hits"] < 0
            or not _is_strict_int(ct.get("cache_misses"))
            or ct["cache_misses"] < 0
        ):
            return False
    expected_sha = cert.get("dag_cert_sha256")
    if not _is_valid_sha256(expected_sha):
        return False
    body = {k: v for k, v in cert.items() if k not in ("dag_cert_sha256", "cache_telemetry")}
    try:
        actual_sha = _sha256_canonical(body)
    except (TypeError, ValueError):
        return False
    if actual_sha != expected_sha:
        return False
    nodes = cert.get("nodes")
    topo = cert.get("topo_order")
    if not isinstance(nodes, dict) or not isinstance(topo, list):
        return False
    if len(topo) != len(nodes) or set(topo) != set(nodes.keys()):
        return False
    verdicts = [nodes[nid].get("verdict") for nid in topo if isinstance(nodes.get(nid), dict)]
    if len(verdicts) != len(topo) or any(v not in VALID_DAG_VERDICTS for v in verdicts):
        return False
    if not topo:
        expected_v = "failed"
    elif any(v == "failed" for v in verdicts):
        expected_v = "failed"
    elif any(v == "unsupported" for v in verdicts):
        expected_v = "unsupported"
    else:
        expected_v = "proved"
    return cert.get("verdict") == expected_v


def _run_builtin_self_test() -> dict[str, Any]:
    c1 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2)
    c2 = build_soa_repack_gemm_contract("q4_0_sb8", n_rows=2, n_sb_per_row=1)
    n1 = ProofDagNode(
        node_id="q1_planes",
        kind="cross_stage",
        canonical_spec_sha256=_sha256_canonical(c1.producer_layout.to_dict()),
        candidate_spv_sha256=c1.consumer_spv_sha256 or ("0" * 64),
        payload=c1.to_dict(),
    )
    n2 = ProofDagNode(
        node_id="sb8_gemm",
        kind="cross_stage",
        canonical_spec_sha256=_sha256_canonical(c2.producer_layout.to_dict()),
        candidate_spv_sha256=c2.consumer_spv_sha256 or ("0" * 64),
        payload=c2.to_dict(),
        deps=("q1_planes",),
    )

    cache = ProofDagCache(hmac_key=b"stack1-builtin-selftest-key")
    cold = cache.verify_dag([n1, n2])
    warm = cache.verify_dag([n1, n2])
    cert_cold = build_dag_certificate(cold)
    cert_warm = build_dag_certificate(warm)

    # Poison warm cache entry directly and confirm 0 false passes
    target_key = warm.node_results["sb8_gemm"].cache_key
    poisoned = dict(cache.entries[target_key])
    poisoned["verifier_code_sha256"] = "dead" * 16
    poisoned_body = {k: v for k, v in poisoned.items() if k not in ("entry_sha256", "entry_mac_sha256")}
    poisoned["entry_sha256"] = _sha256_canonical(poisoned_body)
    cache.entries[target_key] = poisoned
    after_poison = cache.verify_dag([n1, n2], fail_on_poison=True)

    ok = (
        cold.verdict == "proved"
        and cold.cache_hits == 0
        and cold.cache_misses == 2
        and warm.verdict == "proved"
        and warm.cache_hits == 2
        and warm.cache_misses == 0
        and cert_cold["dag_cert_sha256"] == cert_warm["dag_cert_sha256"]
        and verify_dag_certificate(cert_warm)
        and after_poison.verdict == "failed"
        and "ERR_CACHE_POISONED" in after_poison.rejection_codes
    )
    return {
        "ok": ok,
        "cold": {"verdict": cold.verdict, "hits": cold.cache_hits, "misses": cold.cache_misses},
        "warm": {"verdict": warm.verdict, "hits": warm.cache_hits, "misses": warm.cache_misses},
        "poison": {"verdict": after_poison.verdict, "codes": list(after_poison.rejection_codes)},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.verify_spirv.dag_cache",
        description="Sandrune Compositional Proof-Certificate DAG Cache",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in DAG cache self-test")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    if args.self_test:
        res = _run_builtin_self_test()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"dag_cache self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1

    ap.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
