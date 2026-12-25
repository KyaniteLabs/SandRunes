#!/usr/bin/env python3
"""SV-10 deterministic result dedup and cache planner (server-side mirror).

Python mirror of ``tools/server/server-result-cache.h``: canonical request
bytes, cache-key derivation (byte-compatible SHA-256 frame), the greedy-only
cacheability policy, a reference bounded LRU with dual entry/byte budgets,
and the embedding dedup planner used to fan out identical inputs.

Fail-closed: invalid inputs (non-dict request, non-string model identity,
non-finite numbers) raise ValueError. Pure stdlib, ASCII-only.

Usage:
  python3 -m tools.sandrune.result_cache --check --request-json '{"prompt": "hi", "temperature": 0}'
  python3 -m tools.sandrune.result_cache --key --model-id m --request-json '...'
  python3 -m tools.sandrune.result_cache --dedup --inputs-json '["a", "a", "b"]'
  python3 -m tools.sandrune.result_cache --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "sandrune.result_cache_sv10.v1"

# Fields that cannot affect generation output. Denylist direction on
# purpose: a field missing from the key causes extra misses, never a wrong
# hit.
DENYLIST_FIELDS = frozenset({
    "stream",
    "id_slot",
    "cache_prompt",
    "return_progress",
    "timings_per_token",
})

# Last-sampler hints mirroring sv10_sampler_hint.
SAMPLER_HINT_TEMPERATURE = "temperature"
SAMPLER_HINT_TOP_K = "top_k"
SAMPLER_HINT_OTHER = "other"
SAMPLER_HINT_NONE = "none"

DEFAULT_MAX_ENTRIES = 256
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_VALUE_BYTES = 2 * 1024 * 1024


def _reject_bad_number(value: object, label: str) -> float:
    """Fail closed on bool, overflow, or non-finite numeric inputs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    try:
        num = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} overflows float: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return num


def _reject_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return int(value)


def _reject_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean, got {value!r}")
    return value


def canonical_request_bytes(request: dict[str, Any]) -> str:
    """Canonical JSON bytes of a request with denylisted fields removed.

    The C++ server dumps the pruned nlohmann object (sorted keys, compact
    separators); this function produces the same canonical form.
    """
    if not isinstance(request, dict):
        raise ValueError(f"request must be a dict, got {type(request).__name__}")
    pruned = {k: v for k, v in request.items() if k not in DENYLIST_FIELDS}
    return json.dumps(
        pruned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def compute_result_cache_key(model_identity: str, request: dict[str, Any]) -> str:
    """SHA-256 over the domain-separated length-prefixed key frame.

    Byte-compatible with ``sv10_compute_result_key``: the frame is the
    domain tag followed by two fields, each prefixed with a big-endian u64
    length so field boundaries cannot alias.
    """
    if not isinstance(model_identity, str) or not model_identity:
        raise ValueError("model_identity must be a non-empty string")
    canonical = canonical_request_bytes(request)
    if not canonical:
        raise ValueError("canonical request bytes must not be empty")
    frame = bytearray(b"SV10-result-key-v1")
    for field_bytes in (model_identity.encode("utf-8"), canonical.encode("utf-8")):
        frame += struct.pack(">Q", len(field_bytes))
        frame += field_bytes
    return hashlib.sha256(bytes(frame)).hexdigest()


@dataclass(frozen=True)
class GenerationPolicy:
    """Effective generation policy; mirrors sv10_generation_policy."""

    temperature: float
    dynatemp_range: float
    mirostat: int
    n_probs: int
    n_cmpl: int
    top_k: int
    samplers_last: str
    backend_sampling: bool
    stream: bool
    reasoning_control: bool = False

    def is_deterministic(self) -> bool:
        """Greedy-only cacheability, mirroring common/sampling.cpp.

        The engine chain ends greedy only when n_probs == 0, the sampler
        list is non-empty, and its last entry is TEMPERATURE with
        temp == 0.0 and dynatemp_range == 0.0, or TOP_K with top_k == 1.
        Everything else ends in dist(seed): never cacheable.
        """
        if self.stream or self.backend_sampling or self.reasoning_control:
            return False
        if self.mirostat != 0 or self.n_probs != 0 or self.n_cmpl != 1:
            return False
        if self.samplers_last == SAMPLER_HINT_TEMPERATURE:
            return self.temperature == 0.0 and self.dynatemp_range == 0.0
        if self.samplers_last == SAMPLER_HINT_TOP_K:
            return self.top_k == 1
        return False


def resolve_effective_policy(request: dict[str, Any], defaults: dict[str, Any]) -> GenerationPolicy:
    """Resolve request overrides over server defaults (schema order)."""
    if not isinstance(request, dict):
        raise ValueError("request must be a dict")
    if not isinstance(defaults, dict):
        raise ValueError("defaults must be a dict")

    stream = bool(_reject_bool(request.get("stream", False), "stream"))
    temperature = _reject_bad_number(
        request.get("temperature", defaults.get("temperature", 0.8)), "temperature")
    dynatemp_range = _reject_bad_number(
        request.get("dynatemp_range", defaults.get("dynatemp_range", 0.0)), "dynatemp_range")
    mirostat = _reject_int(
        request.get("mirostat", defaults.get("mirostat", 0)), "mirostat")
    top_k = _reject_int(
        request.get("top_k", defaults.get("top_k", 40)), "top_k")
    backend_sampling = _reject_bool(
        request.get("backend_sampling", defaults.get("backend_sampling", False)), "backend_sampling")
    reasoning_control = _reject_bool(
        request.get("reasoning_control", defaults.get("reasoning_control", False)), "reasoning_control")

    if "n_probs" in request:
        n_probs = _reject_int(request["n_probs"], "n_probs")
    elif "logprobs" in request:
        n_probs = _reject_int(request["logprobs"], "logprobs")
    else:
        n_probs = _reject_int(defaults.get("n_probs", 0), "n_probs")

    if "n_cmpl" in request:
        n_cmpl = _reject_int(request["n_cmpl"], "n_cmpl")
    elif "n" in request:
        n_cmpl = _reject_int(request["n"], "n")
    else:
        n_cmpl = _reject_int(defaults.get("n_cmpl", 1), "n_cmpl")

    samplers = request.get("samplers")
    if samplers is None:
        samplers = defaults.get("samplers")
    if samplers is None or (isinstance(samplers, list) and not samplers):
        samplers_last = SAMPLER_HINT_NONE
    elif isinstance(samplers, str):
        # string of sampler chars; the last char decides the chain tail
        if not samplers:
            samplers_last = SAMPLER_HINT_NONE
        else:
            char = samplers.strip()[-1]
            samplers_last = _sampler_hint_from_char(char)
    elif isinstance(samplers, list):
        samplers_last = _sampler_hint_from_name(samplers[-1])
    else:
        raise ValueError(f"samplers must be an array or string, got {samplers!r}")

    return GenerationPolicy(
        temperature=temperature,
        dynatemp_range=dynatemp_range,
        mirostat=mirostat,
        n_probs=n_probs,
        n_cmpl=n_cmpl,
        top_k=top_k,
        samplers_last=samplers_last,
        backend_sampling=backend_sampling,
        stream=stream,
        reasoning_control=reasoning_control,
    )


def _sampler_hint_from_name(name: object) -> str:
    if name == "temperature":
        return SAMPLER_HINT_TEMPERATURE
    if name == "top_k":
        return SAMPLER_HINT_TOP_K
    return SAMPLER_HINT_OTHER


def _sampler_hint_from_char(char: str) -> str:
    if char == "t":  # llama.cpp sampler char for temperature
        return SAMPLER_HINT_TEMPERATURE
    if char == "k":  # llama.cpp sampler char for top_k
        return SAMPLER_HINT_TOP_K
    return SAMPLER_HINT_OTHER


def is_cacheable(request: dict[str, Any], defaults: dict[str, Any] | None = None) -> bool:
    """True when the request may be stored and served from cache."""
    return resolve_effective_policy(request, defaults or {}).is_deterministic()


@dataclass
class DedupPlan:
    """Embedding dedup plan: compute unique slots, fan out to all inputs."""

    compute_slots: list[int] = field(default_factory=list)
    slot_of: list[int] = field(default_factory=list)

    @property
    def saved_computes(self) -> int:
        return len(self.slot_of) - len(self.compute_slots)

    def verify(self) -> bool:
        prev = -1
        for slot_idx in self.compute_slots:
            if slot_idx <= prev:
                return False  # compute slots are strictly increasing
            prev = slot_idx
        for i, slot in enumerate(self.slot_of):
            if slot < 0 or slot >= len(self.compute_slots):
                return False
            # the mapped slot must be the first occurrence of this identity
            if self.compute_slots[slot] > i:
                return False
        return True


def plan_embedding_dedup(identity_keys: list[str]) -> DedupPlan:
    """Pure dedup planner over exact binary identity keys."""
    plan = DedupPlan()
    first_seen: dict[str, int] = {}
    for i, key in enumerate(identity_keys):
        if key in first_seen:
            plan.slot_of.append(first_seen[key])
            continue
        first_seen[key] = len(plan.compute_slots)
        plan.slot_of.append(len(plan.compute_slots))
        plan.compute_slots.append(i)
    return plan


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    stores: int = 0
    store_rejects_oversize: int = 0
    evictions_entries: int = 0
    evictions_bytes: int = 0
    bytes_stored: int = 0
    bytes_served: int = 0


class BoundedResultCache:
    """Reference bounded LRU mirroring sv10_result_cache semantics.

    Dual budgets (entry count and total payload bytes) plus a per-entry cap.
    Eviction only ever shrinks the store; oversize stores are rejected
    before any state mutation.
    """

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_value_bytes: int = DEFAULT_MAX_VALUE_BYTES,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        if max_value_bytes < 1:
            raise ValueError("max_value_bytes must be >= 1")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._max_value_bytes = max_value_bytes
        self._entries: OrderedDict[str, str] = OrderedDict()
        self._total_bytes = 0
        self._enabled = False
        self.stats = CacheStats()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def is_enabled(self) -> bool:
        return self._enabled

    def lookup(self, key: str) -> str | None:
        self.stats.lookups += 1
        payload = self._entries.get(key)
        if payload is None:
            self.stats.misses += 1
            return None
        self._entries.move_to_end(key)
        self.stats.hits += 1
        self.stats.bytes_served += len(payload)
        return payload

    def store(self, key: str, payload: str) -> bool:
        if not self._enabled or not key:
            return False
        size = len(payload.encode("utf-8"))
        if size == 0 or size > self._max_value_bytes or size > self._max_bytes:
            self.stats.store_rejects_oversize += 1
            return False
        if key in self._entries:
            self._total_bytes -= len(self._entries[key].encode("utf-8"))
            del self._entries[key]
        self._entries[key] = payload
        self._total_bytes += size
        self.stats.stores += 1
        self.stats.bytes_stored += size
        self._evict()
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def entry_count(self) -> int:
        return len(self._entries)

    def total_bytes(self) -> int:
        return self._total_bytes

    def _evict(self) -> None:
        while len(self._entries) > self._max_entries:
            _, dropped = self._entries.popitem(last=False)
            self._total_bytes -= len(dropped.encode("utf-8"))
            self.stats.evictions_entries += 1
        while self._total_bytes > self._max_bytes and self._entries:
            _, dropped = self._entries.popitem(last=False)
            self._total_bytes -= len(dropped.encode("utf-8"))
            self.stats.evictions_bytes += 1

    def verify_invariants(self) -> bool:
        if len(self._entries) > self._max_entries:
            return False
        if self._total_bytes > self._max_bytes:
            return False
        total = sum(len(p.encode("utf-8")) for p in self._entries.values())
        if total != self._total_bytes:
            return False
        if self.stats.hits + self.stats.misses != self.stats.lookups:
            return False
        return True


DEFAULT_SERVER_SAMPLERS = [
    "penalties", "dry", "top_n_sigma", "top_k", "typical_p",
    "top_p", "min_p", "xtc", "temperature",
]
SERVER_DEFAULTS = {
    "temperature": 0.8,
    "dynatemp_range": 0.0,
    "mirostat": 0,
    "n_probs": 0,
    "n_cmpl": 1,
    "top_k": 40,
    "backend_sampling": False,
    "reasoning_control": False,
    "samplers": DEFAULT_SERVER_SAMPLERS,
}


def _cli() -> int:
    ap = argparse.ArgumentParser(description="SV-10 result dedup cache planner")
    ap.add_argument("--key", action="store_true", help="compute the cache key")
    ap.add_argument("--check", action="store_true", help="report cacheability")
    ap.add_argument("--dedup", action="store_true", help="plan embedding dedup")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks")
    ap.add_argument("--model-id", default="", help="stable model identity string")
    ap.add_argument("--request-json", default="", help="request object as JSON")
    ap.add_argument("--inputs-json", default="", help="identity keys as JSON array")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    if args.dedup:
        if not args.inputs_json:
            print("--dedup requires --inputs-json", file=sys.stderr)
            return 2
        inputs = json.loads(args.inputs_json)
        if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
            print("--inputs-json must be an array of strings", file=sys.stderr)
            return 2
        plan = plan_embedding_dedup(inputs)
        print(json.dumps({
            "compute_slots": plan.compute_slots,
            "slot_of": plan.slot_of,
            "saved_computes": plan.saved_computes,
        }, sort_keys=True))
        return 0

    if not args.request_json:
        print("one of --check/--key requires --request-json", file=sys.stderr)
        return 2
    request = json.loads(args.request_json)
    if not isinstance(request, dict):
        print("--request-json must be a JSON object", file=sys.stderr)
        return 2

    if args.check:
        policy = resolve_effective_policy(request, SERVER_DEFAULTS)
        print(json.dumps({
            "cacheable": policy.is_deterministic(),
            "schema": SCHEMA,
        }, sort_keys=True))
        return 0

    if args.key:
        if not args.model_id:
            print("--key requires --model-id", file=sys.stderr)
            return 2
        print(compute_result_cache_key(args.model_id, request))
        return 0

    return 2


def _self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    base = {"prompt": "hello", "temperature": 0}
    key = compute_result_cache_key("model-a", base)
    check(key == compute_result_cache_key("model-a", base), "key stable")
    check(key != compute_result_cache_key("model-b", base), "key model-sensitive")
    check(
        key != compute_result_cache_key("model-a", {"prompt": "hello!", "temperature": 0}),
        "key prompt-sensitive",
    )
    check(
        key == compute_result_cache_key("model-a", dict(base, id_slot=3)),
        "denylisted id_slot does not change the key",
    )
    check(
        key != compute_result_cache_key("model-a", dict(base, cache_salt="n1")),
        "salt changes the key",
    )

    greedy = resolve_effective_policy({"temperature": 0}, SERVER_DEFAULTS)
    check(greedy.is_deterministic(), "greedy cacheable")
    check(not resolve_effective_policy({"temperature": 0.8}, SERVER_DEFAULTS).is_deterministic(),
          "sampled not cacheable")
    check(not resolve_effective_policy({"temperature": 0, "stream": True}, SERVER_DEFAULTS)
          .is_deterministic(), "streaming not cacheable")
    check(not resolve_effective_policy({"temperature": 0, "n": 2}, SERVER_DEFAULTS)
          .is_deterministic(), "n>1 not cacheable")
    check(not resolve_effective_policy({"temperature": 0, "n_probs": 4}, SERVER_DEFAULTS)
          .is_deterministic(), "logprobs request not cacheable")
    check(not resolve_effective_policy({"temperature": 0, "mirostat": 1}, SERVER_DEFAULTS)
          .is_deterministic(), "mirostat not cacheable")
    check(resolve_effective_policy({"samplers": ["top_k"]}, {"top_k": 1}).is_deterministic(),
          "top_k==1 chain cacheable")
    check(not resolve_effective_policy({"samplers": ["top_k"]}, {"top_k": 40}).is_deterministic(),
          "top_k==40 chain not cacheable")

    cache = BoundedResultCache(max_entries=2, max_bytes=64, max_value_bytes=32)
    cache.set_enabled(True)
    check(cache.store("k1", "a" * 10), "store k1")
    check(cache.store("k2", "b" * 10), "store k2")
    check(cache.lookup("k1") == "a" * 10, "hit k1")
    check(cache.store("k3", "c" * 10), "store k3 evicts k2")
    check(cache.lookup("k2") is None, "k2 evicted")
    check(cache.entry_count() == 2 and cache.total_bytes() == 20, "budgets hold")
    check(cache.verify_invariants(), "invariants hold")
    check(not cache.store("k4", "d" * 33), "oversize rejected")
    check(cache.entry_count() == 2, "oversize store mutated nothing")

    plan = plan_embedding_dedup(["a", "b", "a", "c", "b"])
    check(plan.compute_slots == [0, 1, 3], "dedup slots")
    check(plan.slot_of == [0, 1, 0, 2, 1], "dedup fanout")
    check(plan.saved_computes == 2, "saved computes")
    check(plan.verify(), "dedup plan invariants")

    if failures:
        for f in failures:
            print(f"SELF-TEST FAIL: {f}")
        return 1
    print("SELF-TEST OK (26 checks)")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
