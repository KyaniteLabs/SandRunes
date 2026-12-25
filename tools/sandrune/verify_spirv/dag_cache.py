"""Compositional Proof-Certificate DAG Cache for `verify_spirv`."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from typing import Any

from .cert_checker import ArtifactBindings, verify_certificate as verify_proof_certificate
from .cross_stage import (
    CrossStageContract, _canonical_json, _is_strict_bool, _is_strict_int,
    _scan_forbidden_and_nonfinite, _sha256_canonical, build_cross_stage_certificate,
    build_q1_0_planes_contract, build_soa_repack_gemm_contract, verify_cross_stage,
)
from .event_verifier import KernelTrace, build_certificate as build_event_certificate, verify_trace as verify_event_trace

DAG_CACHE_SCHEMA_V1 = "sandrune.dag_cache_entry.v1"
DAG_CERT_SCHEMA_V1 = "sandrune.dag_proof_cert.v1"
VALID_DAG_VERDICTS = frozenset({"proved", "failed", "unsupported"})
VALID_NODE_KINDS = frozenset({"proof_cert", "event_trace", "cross_stage"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_CACHE_ENTRY_KEYS = frozenset({
    "schema", "node_id", "kind", "verdict", "cache_key", "canonical_spec_sha256",
    "candidate_spv_sha256", "payload_sha256", "bindings_sha256", "verifier_code_sha256",
    "allow_host_guarded", "expected_profile", "dep_digests", "witness_sha256",
    "rejection_codes", "entry_sha256", "entry_mac_sha256",
})
_DEFAULT_VERIFIER_MODULES = ("cert_checker.py", "event_verifier.py", "cross_stage.py", "dag_cache.py")

def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val))

def compute_verifier_code_sha256(module_paths: tuple[Path, ...] | None = None) -> str:
    paths = tuple(Path(__file__).resolve().parent / name for name in _DEFAULT_VERIFIER_MODULES) if module_paths is None else tuple(sorted(module_paths, key=lambda p: p.name))
    return _sha256_canonical([{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths])

def _bindings_digest(bindings: ArtifactBindings | None) -> str:
    if bindings is None:
        return _sha256_canonical({"present": False})
    sha_or = lambda b, s: hashlib.sha256(b).hexdigest() if b is not None else s
    return _sha256_canonical({
        "present": True, "spec_id": bindings.spec_id, "target_profile": bindings.target_profile,
        "candidate_spv_sha256": sha_or(bindings.candidate_spv_bytes, bindings.candidate_spv_sha256),
        "baseline_spv_sha256": sha_or(bindings.baseline_spv_bytes, bindings.baseline_spv_sha256),
        "canonical_spec_sha256": sha_or(bindings.canonical_spec_bytes, bindings.canonical_spec_sha256),
    })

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
        return asdict(self)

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
        return {**asdict(self), "rejection_codes": list(self.rejection_codes), "elapsed_ms": float(self.elapsed_ms), "dep_verdicts": dict(self.dep_verdicts)}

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
            "verdict": self.verdict, "topo_order": list(self.topo_order),
            "node_results": {k: self.node_results[k].to_dict() for k in self.topo_order if k in self.node_results},
            "cache_hits": int(self.cache_hits), "cache_misses": int(self.cache_misses),
            "invalidations": [inv.to_dict() for inv in self.invalidations],
            "verifier_code_sha256": self.verifier_code_sha256, "elapsed_ms": float(self.elapsed_ms),
            "rejection_codes": list(self.rejection_codes),
        }

def _aggregate_verdict(verdicts: list[str]) -> str:
    return "failed" if (not verdicts or any(v == "failed" for v in verdicts)) else ("unsupported" if any(v == "unsupported" for v in verdicts) else "proved")

class ProofDagCache:
    """Content-addressed compositional Merkle cache over heterogeneous proof DAGs."""

    def __init__(self, cache_path: Path | None = None, *, hmac_key: bytes | None = None, verifier_code_sha256: str | None = None) -> None:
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
        return self._override_verifier_sha if self._override_verifier_sha is not None else compute_verifier_code_sha256()

    def _sign_mac(self, entry_sha256: str) -> str:
        return hmac.new(self._hmac_key, entry_sha256.encode("utf-8"), hashlib.sha256).hexdigest()

    def compute_node_key(self, node: ProofDagNode, dep_digests: list[dict[str, str]], verifier_sha: str) -> tuple[str, str, str]:
        payload_sha, bindings_sha = _sha256_canonical(node.payload), _bindings_digest(node.bindings)
        key_body = {
            "node_id": node.node_id, "kind": node.kind, "canonical_spec_sha256": node.canonical_spec_sha256,
            "candidate_spv_sha256": node.candidate_spv_sha256, "payload_sha256": payload_sha,
            "bindings_sha256": bindings_sha, "verifier_code_sha256": verifier_sha,
            "allow_host_guarded": bool(node.allow_host_guarded), "expected_profile": node.expected_profile, "dep_digests": dep_digests,
        }
        return _sha256_canonical(key_body), payload_sha, bindings_sha

    def _build_cache_entry(self, node: ProofDagNode, cache_key: str, payload_sha: str, bindings_sha: str, verifier_sha: str, dep_digests: list[dict[str, str]], witness_sha256: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema": DAG_CACHE_SCHEMA_V1, "node_id": node.node_id, "kind": node.kind, "verdict": "proved",
            "cache_key": cache_key, "canonical_spec_sha256": node.canonical_spec_sha256,
            "candidate_spv_sha256": node.candidate_spv_sha256, "payload_sha256": payload_sha,
            "bindings_sha256": bindings_sha, "verifier_code_sha256": verifier_sha,
            "allow_host_guarded": bool(node.allow_host_guarded), "expected_profile": node.expected_profile,
            "dep_digests": [dict(d) for d in dep_digests], "witness_sha256": witness_sha256, "rejection_codes": [],
        }
        entry_sha = _sha256_canonical(body)
        body["entry_sha256"], body["entry_mac_sha256"] = entry_sha, self._sign_mac(entry_sha)
        return body

    def validate_entry(
        self, entry: Any, *, expected_node_id: str, expected_kind: str, expected_key: str,
        expected_spec_sha: str, expected_spv_sha: str, expected_payload_sha: str,
        expected_bindings_sha: str, expected_dep_digests: list[dict[str, str]],
        expected_allow_host_guarded: bool, expected_profile: str | None, active_verifier_sha: str,
    ) -> tuple[bool, str, str]:
        if not isinstance(entry, dict):
            return False, "ERR_CACHE_SCHEMA", "Cached entry is not a dict"
        if (scan := _scan_forbidden_and_nonfinite(entry, "cache_entry")):
            return False, scan[0][0], scan[0][1]
        if set(entry.keys()) != _ALLOWED_CACHE_ENTRY_KEYS:
            return False, "ERR_CACHE_SCHEMA", f"Cache entry key mismatch missing={sorted(_ALLOWED_CACHE_ENTRY_KEYS - set(entry))} extra={sorted(set(entry) - _ALLOWED_CACHE_ENTRY_KEYS)}"
        if entry.get("schema") != DAG_CACHE_SCHEMA_V1 or entry.get("node_id") != expected_node_id or entry.get("kind") != expected_kind or not _is_strict_bool(entry.get("allow_host_guarded")) or entry["allow_host_guarded"] != bool(expected_allow_host_guarded) or entry.get("expected_profile") != expected_profile:
            return False, "ERR_CACHE_SCHEMA", "Cache entry schema/metadata mismatch"
        rej = entry.get("rejection_codes")
        if entry.get("verdict") != "proved" or not isinstance(rej, list) or len(rej) != 0:
            return False, "ERR_CACHE_VERDICT_NOT_PROVED", "Cached entry verdict != 'proved' or non-empty rejection_codes"
        entry_sha, entry_mac = entry.get("entry_sha256"), entry.get("entry_mac_sha256")
        if not (_is_valid_sha256(entry_sha) and _is_valid_sha256(entry_mac) and _is_valid_sha256(entry.get("witness_sha256"))):
            return False, "ERR_CACHE_HASH_FORMAT", "Invalid entry/mac/witness sha256 format"
        try:
            computed_sha = _sha256_canonical({k: v for k, v in entry.items() if k not in ("entry_sha256", "entry_mac_sha256")})
        except (TypeError, ValueError) as exc:
            return False, "ERR_CACHE_SERIALIZATION", str(exc)
        if not hmac.compare_digest(computed_sha, entry_sha):
            return False, "ERR_CACHE_HASH_MISMATCH", "entry_sha256 mismatch (tampered entry)"
        if not hmac.compare_digest(self._sign_mac(computed_sha), entry_mac):
            return False, "ERR_CACHE_HMAC_MISMATCH", "entry_mac_sha256 mismatch (forged entry)"
        for fname, exp, code, msg in (
            ("verifier_code_sha256", active_verifier_sha, "ERR_CACHE_VERIFIER_STALE", "Cached verifier_code_sha256 is stale"),
            ("canonical_spec_sha256", expected_spec_sha, "ERR_CACHE_SPEC_MISMATCH", "Cached canonical_spec_sha256 mismatch"),
            ("candidate_spv_sha256", expected_spv_sha, "ERR_CACHE_SPV_MISMATCH", "Cached candidate_spv_sha256 mismatch"),
            ("payload_sha256", expected_payload_sha, "ERR_CACHE_PAYLOAD_MISMATCH", "Cached payload_sha256 mismatch"),
            ("bindings_sha256", expected_bindings_sha, "ERR_CACHE_BINDINGS_MISMATCH", "Cached bindings_sha256 mismatch"),
            ("dep_digests", expected_dep_digests, "ERR_CACHE_DEP_MISMATCH", "Cached upstream dependency digest mismatch"),
            ("cache_key", expected_key, "ERR_CACHE_KEY_MISMATCH", "Cached cache_key mismatch"),
        ):
            if entry.get(fname) != exp:
                return False, code, msg
        return True, "", ""

    def _reset_with_error(self, msg: str) -> None:
        self.load_errors.append(msg)
        self._entries.clear()
        self._node_last_key.clear()

    def load(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return self._reset_with_error(f"Corrupt cache file {self.cache_path}: {exc}")
        if not isinstance(raw, dict):
            return self._reset_with_error("Cache root must be JSON object")
        if (scan := _scan_forbidden_and_nonfinite(raw, "cache_file")):
            return self._reset_with_error(f"{scan[0][0]}: {scan[0][1]}")
        entries_raw = raw.get("entries", {})
        if not isinstance(entries_raw, dict):
            return self._reset_with_error("Cache entries must be a dict")
        self._entries = {k: v for k, v in entries_raw.items() if isinstance(k, str) and isinstance(v, dict)}
        self._node_last_key = {v["node_id"]: k for k, v in self._entries.items() if isinstance(v.get("node_id"), str)}

    def save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.tmp.{os.getpid()}")
        try:
            tmp_path.write_text(_canonical_json({"schema": DAG_CACHE_SCHEMA_V1, "verifier_code_sha256": self.active_verifier_sha(), "entries": self._entries}), encoding="utf-8")
            os.replace(tmp_path, self.cache_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _verify_node_uncached(self, node: ProofDagNode) -> tuple[str, str, tuple[str, ...]]:
        if node.kind not in VALID_NODE_KINDS:
            return "unsupported", "", ("ERR_DAG_UNSUPPORTED_KIND",)
        if node.kind == "proof_cert":
            b = node.bindings
            if b is not None:
                if b.candidate_spv_sha256 is not None and b.candidate_spv_sha256 != node.candidate_spv_sha256:
                    return "failed", "", ("ERR_NODE_SPV_MISMATCH",)
                if b.canonical_spec_sha256 is not None and b.canonical_spec_sha256 != node.canonical_spec_sha256:
                    return "failed", "", ("ERR_NODE_SPEC_MISMATCH",)
                eff = ArtifactBindings(b.spec_id, b.target_profile, node.candidate_spv_sha256, b.baseline_spv_sha256, node.canonical_spec_sha256, b.candidate_spv_bytes, b.baseline_spv_bytes, b.canonical_spec_bytes)
            else:
                eff = ArtifactBindings(target_profile=node.expected_profile, candidate_spv_sha256=node.candidate_spv_sha256, canonical_spec_sha256=node.canonical_spec_sha256)
            cv = verify_proof_certificate(node.payload, bindings=eff, expected_profile=node.expected_profile)
            if cv.ok and (cv.status == "proved" or (cv.status == "host_guarded" and node.allow_host_guarded)):
                return "proved", _sha256_canonical({"kind": "proof_cert", "cert_id": cv.cert_id, "status": cv.status, "cert_sha": _sha256_canonical(node.payload)}), ()
            if not cv.failures and cv.status in ("unresolved", "host_guarded"):
                return "unsupported", "", (f"ERR_CERT_STATUS_{cv.status.upper()}",)
            if cv.status == "unresolved" and all(c == "ERR_UNRESOLVED_PARTITIONS" for c in cv.rejection_codes):
                return "unsupported", "", cv.rejection_codes
            return "failed", "", cv.rejection_codes or ("ERR_CERT_FAILED",)

        is_ev = node.kind == "event_trace"
        cls_t, ver_fn, cert_fn, spv_attr, err_schema, err_fail = (
            (KernelTrace, verify_event_trace, build_event_certificate, "spv_sha256", "ERR_EVENT_TRACE_SCHEMA", "ERR_EVENT_TRACE_FAILED")
            if is_ev else
            (CrossStageContract, verify_cross_stage, build_cross_stage_certificate, "consumer_spv_sha256", "ERR_CROSS_STAGE_SCHEMA", "ERR_CROSS_STAGE_FAILED")
        )
        try:
            obj = cls_t.from_dict(node.payload)
        except (KeyError, TypeError, ValueError, AttributeError):
            return "failed", "", (err_schema,)
        spv_val = getattr(obj, spv_attr)
        if spv_val is not None and spv_val != node.candidate_spv_sha256:
            return "failed", "", ("ERR_NODE_SPV_MISMATCH",)
        res = ver_fn(obj)
        cert = cert_fn(obj, res)
        if res.verdict == "proved":
            return "proved", cert["cert_sha256"], ()
        return res.verdict, "", tuple(dict.fromkeys(i.code for i in res.issues)) or (err_fail,)

    def _classify_miss_vs_prior(self, node: ProofDagNode, expected_key: str, expected_spec_sha: str, expected_spv_sha: str, expected_payload_sha: str, expected_bindings_sha: str, expected_dep_digests: list[dict[str, str]], active_vsha: str) -> CacheInvalidationEvent | None:
        pk = self._node_last_key.get(node.node_id)
        if pk is None or pk == expected_key or pk not in self._entries:
            return None
        prior = self._entries[pk]
        for fname, exp, code, label in (("verifier_code_sha256", active_vsha, "ERR_CACHE_VERIFIER_STALE", "changed verifier_code_sha256"), ("canonical_spec_sha256", expected_spec_sha, "ERR_CACHE_SPEC_MISMATCH", "changed canonical_spec_sha256"), ("candidate_spv_sha256", expected_spv_sha, "ERR_CACHE_SPV_MISMATCH", "changed candidate_spv_sha256"), ("dep_digests", expected_dep_digests, "ERR_CACHE_DEP_MISMATCH", "changed upstream dependency digest")):
            if prior.get(fname) != exp:
                return CacheInvalidationEvent(node.node_id, pk, code, f"Prior cached entry invalidated due to {label}")
        if prior.get("payload_sha256") != expected_payload_sha or prior.get("bindings_sha256") != expected_bindings_sha:
            return CacheInvalidationEvent(node.node_id, pk, "ERR_CACHE_PAYLOAD_MISMATCH", "Prior cached entry invalidated due to changed node payload/bindings")
        return CacheInvalidationEvent(node.node_id, pk, "ERR_CACHE_KEY_MISMATCH", "Prior cached entry invalidated due to cache key change")

    def verify_dag(self, nodes: list[ProofDagNode], *, fail_on_poison: bool = False) -> DagVerificationResult:
        t0, active_vsha = time.monotonic(), self.active_verifier_sha()
        invalidations: list[CacheInvalidationEvent] = []
        node_results: dict[str, DagNodeResult] = {}
        early_fail = lambda code: DagVerificationResult("failed", (), {}, 0, 0, (), active_vsha, round((time.monotonic() - t0) * 1000.0, 4), (code,))
        if not nodes:
            return early_fail("ERR_DAG_EMPTY")
        node_map: dict[str, ProofDagNode] = {}
        for nd in nodes:
            if not isinstance(nd.node_id, str) or not nd.node_id.strip():
                return early_fail("ERR_DAG_SCHEMA")
            if nd.node_id in node_map:
                return early_fail("ERR_DAG_DUPLICATE_NODE")
            node_map[nd.node_id] = nd
        if any(dep not in node_map for nd in nodes for dep in nd.deps):
            return early_fail("ERR_DAG_MISSING_DEP")

        in_deg = {nid: len(set(node_map[nid].deps)) for nid in node_map}
        children: dict[str, list[str]] = {nid: [] for nid in node_map}
        for nid, nd in node_map.items():
            for dep in set(nd.deps):
                children[dep].append(nid)
        ready, topo = sorted(nid for nid, deg in in_deg.items() if deg == 0), []
        while ready:
            cur = ready.pop(0)
            topo.append(cur)
            for ch in children[cur]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)
            ready.sort()
        if len(topo) != len(node_map):
            return early_fail("ERR_DAG_CYCLE")

        hits = misses = 0
        for nid in topo:
            nt0, nd = time.monotonic(), node_map[nid]
            dep_v = {dep: node_results[dep].verdict for dep in sorted(set(nd.deps))}
            rec = lambda v, st, k, w, c: node_results.__setitem__(nid, DagNodeResult(nid, nd.kind, v, st, k, w, c, round((time.monotonic() - nt0) * 1000.0, 4), dep_v))
            if any(v == "failed" for v in dep_v.values()):
                misses += 1
                rec("failed", "dep_propagated", "", "", ("ERR_DEP_FAILED",))
                continue
            if any(v == "unsupported" for v in dep_v.values()):
                misses += 1
                rec("unsupported", "dep_propagated", "", "", ("ERR_DEP_UNSUPPORTED",))
                continue
            if not (_is_valid_sha256(nd.canonical_spec_sha256) and _is_valid_sha256(nd.candidate_spv_sha256) and _is_strict_bool(nd.allow_host_guarded) and isinstance(nd.payload, dict)):
                misses += 1
                rec("failed", "miss", "", "", ("ERR_DAG_SCHEMA",))
                continue
            if (scan := _scan_forbidden_and_nonfinite(nd.payload, f"nodes[{nid}].payload")):
                misses += 1
                rec("failed", "miss", "", "", tuple(dict.fromkeys(c for c, _ in scan)))
                continue
            dep_digests = [{"dep_id": d, "cache_key": node_results[d].cache_key, "witness_sha256": node_results[d].witness_sha256, "verdict": node_results[d].verdict} for d in sorted(set(nd.deps))]
            try:
                cache_key, payload_sha, bindings_sha = self.compute_node_key(nd, dep_digests, active_vsha)
            except (TypeError, ValueError):
                misses += 1
                rec("failed", "miss", "", "", ("ERR_DAG_SCHEMA",))
                continue

            cache_status, cached = "miss", self._entries.get(cache_key)
            if cached is not None:
                valid_hit, rcode, rmsg = self.validate_entry(cached, expected_node_id=nd.node_id, expected_kind=nd.kind, expected_key=cache_key, expected_spec_sha=nd.canonical_spec_sha256, expected_spv_sha=nd.candidate_spv_sha256, expected_payload_sha=payload_sha, expected_bindings_sha=bindings_sha, expected_dep_digests=dep_digests, expected_allow_host_guarded=nd.allow_host_guarded, expected_profile=nd.expected_profile, active_verifier_sha=active_vsha)
                if valid_hit:
                    hits += 1
                    self._node_last_key[nd.node_id] = cache_key
                    rec("proved", "hit", cache_key, cached["witness_sha256"], ())
                    continue
                invalidations.append(CacheInvalidationEvent(nd.node_id, cache_key, rcode, rmsg))
                self._entries.pop(cache_key, None)
                if fail_on_poison:
                    misses += 1
                    rec("failed", "poison_rejected", cache_key, "", ("ERR_CACHE_POISONED", rcode))
                    continue
                cache_status = "invalidated_recomputed"
            elif (prior_inv := self._classify_miss_vs_prior(nd, cache_key, nd.canonical_spec_sha256, nd.candidate_spv_sha256, payload_sha, bindings_sha, dep_digests, active_vsha)) is not None:
                invalidations.append(prior_inv)
                cache_status = "invalidated_recomputed"

            misses += 1
            verdict, wsha, rej = self._verify_node_uncached(nd)
            if verdict == "proved" and not rej:
                self._entries[cache_key] = self._build_cache_entry(nd, cache_key, payload_sha, bindings_sha, active_vsha, dep_digests, wsha)
                self._node_last_key[nd.node_id] = cache_key
            rec(verdict, cache_status, cache_key, wsha, rej)

        return DagVerificationResult(
            _aggregate_verdict([node_results[nid].verdict for nid in topo]), tuple(topo), node_results,
            hits, misses, tuple(invalidations), active_vsha, round((time.monotonic() - t0) * 1000.0, 4),
            tuple(dict.fromkeys(code for nid in topo for code in node_results[nid].rejection_codes)),
        )

def build_dag_certificate(result: DagVerificationResult) -> dict[str, Any]:
    if result.verdict not in VALID_DAG_VERDICTS:
        raise ValueError(f"Invalid DAG verdict {result.verdict!r}")
    body: dict[str, Any] = {
        "schema": DAG_CERT_SCHEMA_V1, "verdict": result.verdict, "topo_order": list(result.topo_order),
        "verifier_code_sha256": result.verifier_code_sha256, "rejection_codes": list(result.rejection_codes),
        "nodes": {nid: {"kind": result.node_results[nid].kind, "verdict": result.node_results[nid].verdict, "cache_key": result.node_results[nid].cache_key, "witness_sha256": result.node_results[nid].witness_sha256, "rejection_codes": list(result.node_results[nid].rejection_codes)} for nid in result.topo_order if nid in result.node_results},
    }
    body["dag_cert_sha256"] = _sha256_canonical(body)
    body["cache_telemetry"] = {"cache_hits": int(result.cache_hits), "cache_misses": int(result.cache_misses)}
    return body

def verify_dag_certificate(cert: Any) -> bool:
    if not isinstance(cert, dict) or _scan_forbidden_and_nonfinite(cert):
        return False
    if cert.get("schema") != DAG_CERT_SCHEMA_V1 or cert.get("verdict") not in VALID_DAG_VERDICTS or not _is_valid_sha256(cert.get("verifier_code_sha256")):
        return False
    if "cache_telemetry" in cert:
        ct = cert["cache_telemetry"]
        if not isinstance(ct, dict) or not _is_strict_int(ct.get("cache_hits")) or ct["cache_hits"] < 0 or not _is_strict_int(ct.get("cache_misses")) or ct["cache_misses"] < 0:
            return False
    expected_sha = cert.get("dag_cert_sha256")
    if not _is_valid_sha256(expected_sha):
        return False
    try:
        actual_sha = _sha256_canonical({k: v for k, v in cert.items() if k not in ("dag_cert_sha256", "cache_telemetry")})
    except (TypeError, ValueError):
        return False
    nodes, topo = cert.get("nodes"), cert.get("topo_order")
    if actual_sha != expected_sha or not isinstance(nodes, dict) or not isinstance(topo, list) or len(topo) != len(nodes) or set(topo) != set(nodes):
        return False
    verdicts = [nodes[nid].get("verdict") for nid in topo if isinstance(nodes.get(nid), dict)]
    return len(verdicts) == len(topo) and all(v in VALID_DAG_VERDICTS for v in verdicts) and cert.get("verdict") == _aggregate_verdict(verdicts)

def _run_builtin_self_test() -> dict[str, Any]:
    c1, c2 = build_q1_0_planes_contract(num_planes=8, n_cols=1, n_blocks=2), build_soa_repack_gemm_contract("q4_0_sb8", n_rows=2, n_sb_per_row=1)
    n1 = ProofDagNode("q1_planes", "cross_stage", _sha256_canonical(c1.producer_layout.to_dict()), c1.consumer_spv_sha256 or ("0" * 64), c1.to_dict())
    n2 = ProofDagNode("sb8_gemm", "cross_stage", _sha256_canonical(c2.producer_layout.to_dict()), c2.consumer_spv_sha256 or ("0" * 64), c2.to_dict(), deps=("q1_planes",))
    cache = ProofDagCache(hmac_key=b"stack1-builtin-selftest-key")
    cold, warm = cache.verify_dag([n1, n2]), cache.verify_dag([n1, n2])
    cert_cold, cert_warm = build_dag_certificate(cold), build_dag_certificate(warm)
    tk = warm.node_results["sb8_gemm"].cache_key
    poisoned = {**cache.entries[tk], "verifier_code_sha256": "dead" * 16}
    poisoned["entry_sha256"] = _sha256_canonical({k: v for k, v in poisoned.items() if k not in ("entry_sha256", "entry_mac_sha256")})
    cache.entries[tk] = poisoned
    after_poison = cache.verify_dag([n1, n2], fail_on_poison=True)
    ok = cold.verdict == "proved" and cold.cache_hits == 0 and cold.cache_misses == 2 and warm.verdict == "proved" and warm.cache_hits == 2 and warm.cache_misses == 0 and cert_cold["dag_cert_sha256"] == cert_warm["dag_cert_sha256"] and verify_dag_certificate(cert_warm) and after_poison.verdict == "failed" and "ERR_CACHE_POISONED" in after_poison.rejection_codes
    return {"ok": ok, "cold": {"verdict": cold.verdict, "hits": cold.cache_hits, "misses": cold.cache_misses}, "warm": {"verdict": warm.verdict, "hits": warm.cache_hits, "misses": warm.cache_misses}, "poison": {"verdict": after_poison.verdict, "codes": list(after_poison.rejection_codes)}}

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m tools.sandrune.verify_spirv.dag_cache", description="Sandrune Compositional Proof-Certificate DAG Cache")
    ap.add_argument("--self-test", action="store_true", help="Run built-in DAG cache self-test")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)
    if args.self_test:
        res = _run_builtin_self_test()
        print(json.dumps(res, indent=2) if args.json else f"dag_cache self-test: {'PASS' if res['ok'] else 'FAIL'} ({res})")
        return 0 if res["ok"] else 1
    ap.print_help(sys.stderr)
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
