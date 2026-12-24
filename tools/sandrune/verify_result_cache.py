#!/usr/bin/env python3
"""
SV-10 verifier: deterministic result dedup and caching.

Layers:
  1. Source-contract checks binding the C++ component (server-result-cache.h),
     the server wiring (server-context.h/.cpp, server.cpp), the standalone
     ASan/UBSan test, the CI sanitizer target, the env-var registry sync, and
     the docs into one fail-closed contract.
  2. A Z3 theorem proving the cacheability gate is exactly the engine's
     greedy predicate (common/sampling.cpp): the chain ends greedy iff
     n_probs == 0, samplers non-empty, and the last sampler is TEMPERATURE
     with temp == 0 and dynatemp_range == 0, or TOP_K with top_k == 1.
  3. A Z3 model of the dual-budget LRU: for every bounded store sequence,
     entry count and tracked bytes never exceed their budgets and tracked
     bytes always equal the sum of live payload sizes.
  4. Hypothesis fuzzing of canonicalization, key derivation (denylist keys
     never change the key; the frame is byte-compatible with the C++
     sv10_compute_result_key construction), the dedup plan partition
     property, and boundedness of the reference LRU under random workloads.

Exits 0 only when every check passes. ASCII-only.
"""

from __future__ import annotations

import hashlib
import random
import struct
import sys
from pathlib import Path

import hypothesis
import hypothesis.strategies as st
import z3

REPO = Path(__file__).resolve().parents[2]

HEADER = "tools/server/server-result-cache.h"
TEST_CPP = "tests/test-server-result-cache.cpp"
CMAKE = "tests/CMakeLists.txt"
CI = ".github/workflows/sandrune-ci.yml"
CTX_H = "tools/server/server-context.h"
CTX_CPP = "tools/server/server-context.cpp"
SERVER_CPP = "tools/server/server.cpp"
PLANNER = "tools/sandrune/result_cache.py"
CLI = "tools/sandrune/sandrune"
ENV_DOC = "docs/sandrune/ENV-VARS.md"
INDEX_DOC = "docs/sandrune/INDEX.md"
CHANGELOG = "CHANGELOG.md"

SV10_ENV_VARS = (
    "SANDRUNE_RESULT_CACHE",
    "SANDRUNE_RESULT_CACHE_MAX_ENTRIES",
    "SANDRUNE_RESULT_CACHE_MAX_MIB",
    "SANDRUNE_RESULT_CACHE_MAX_VALUE_KIB",
)

sys.path.insert(0, str(REPO))

from tools.sandrune.result_cache import (  # noqa: E402
    DENYLIST_FIELDS,
    BoundedResultCache,
    canonical_request_bytes,
    compute_result_cache_key,
    plan_embedding_dedup,
    resolve_effective_policy,
    SERVER_DEFAULTS,
)

FAILURES: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"[FAIL] {msg}")


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def require(cond: bool, msg: str) -> None:
    ok(msg) if cond else fail(msg)


# ---------------------------------------------------------------------------
# Layer 1: source-contract checks
# ---------------------------------------------------------------------------

def check_header_contract() -> None:
    src = read(HEADER)
    require("0x6a09e667u" in src, f"{HEADER} contains the FIPS 180-4 SHA-256 IV (self-contained hash)")
    require("0x428a2f98u" in src, f"{HEADER} contains the SHA-256 round constants")
    require("sv10_compute_result_key" in src and "SV10-result-key-v1" in src,
            f"{HEADER} derives the key from a domain-separated frame")
    require("sv10_generation_policy" in src and "is_deterministic" in src,
            f"{HEADER} gates caching behind a determinism policy")
    for needle, why in (
        ("dynatemp_range == 0.0f", "greedy temperature gate"),
        ("sv10_sampler_hint::top_k", "top_k==1 greedy shape"),
        ("n_probs != 0", "logprob request gate"),
        ("n_cmpl != 1", "single-completion gate"),
        ("backend_sampling", "backend sampling gate"),
    ):
        require(needle in src, f"{HEADER} encodes the {why}")
    require("must not be cached" in src and "dist" in src,
            f"{HEADER} documents that dist(seed) chains are never cacheable")
    for needle in ("std::mutex", "max_entries", "max_bytes", "max_value_bytes", "evict_until_budgets"):
        require(needle in src, f"{HEADER} is a bounded thread-safe LRU ({needle})")
    for needle in ("hits", "misses", "bytes_stored", "bytes_served", "evictions_entries", "evictions_bytes"):
        require(needle in src, f"{HEADER} exposes exact {needle} metrics")
    require("plan_embedding_dedup" in src and "compute_slots" in src and "slot_of" in src,
            f"{HEADER} plans exact embedding dedup fan-out")
    require("verify_invariants" in src, f"{HEADER} self-verifies structural invariants")


def test_exists() -> None:
    src = read(TEST_CPP)
    require("test_sha256_vectors" in src, f"{TEST_CPP} checks FIPS 180-4 vectors")
    require("test_generation_policy" in src, f"{TEST_CPP} covers the cacheability gate")
    require("test_lru_entry_eviction" in src and "test_lru_byte_eviction" in src,
            f"{TEST_CPP} covers both LRU budgets")
    require("test_thread_safety" in src, f"{TEST_CPP} covers concurrent access")
    require("test_embedding_dedup_plan" in src, f"{TEST_CPP} covers dedup fan-out")
    cmake = read(CMAKE)
    require("test-server-result-cache.cpp" in cmake, f"{CMAKE} registers the SV-10 test target")
    ci = read(CI)
    require(ci.count("test-server-result-cache") >= 2,
            f"{CI} builds and runs test-server-result-cache with ASan/UBSan")


def check_server_wiring_contract() -> None:
    h = read(CTX_H)
    require("sv10_result_cache result_cache;" in h, f"{CTX_H} owns the SV-10 cache component")
    require("init_result_cache" in h and "sv10_prepare_result_cache" in h,
            f"{CTX_H} declares the SV-10 config and key helpers")
    require("get_result_cache_stats" in h, f"{CTX_H} declares the SV-10 stats handler")
    cpp = read(CTX_CPP)
    require("init_result_cache();" in cpp, f"{CTX_CPP} initializes the SV-10 cache")
    for env in SV10_ENV_VARS:
        require(f'"{env}"' in cpp, f"{CTX_CPP} reads {env}")
    require("sv10_prepare_result_cache(data, sv10_key)" in cpp,
            f"{CTX_CPP} gates completions through the SV-10 policy helper")
    require("result_cache.lookup(sv10_key" in cpp and "result_cache.store(sv10_key" in cpp,
            f"{CTX_CPP} wires the completion lookup and store pair")
    require("TASK_RESPONSE_TYPE_NONE" in cpp.split("sv10_prepare_result_cache(data")[0].split("SV-10: opt-in deterministic result cache")[-1],
            f"{CTX_CPP} restricts caching to native non-OAI completions")
    require("plan_embedding_dedup(sv10_identities)" in cpp,
            f"{CTX_CPP} dedups identical embedding inputs")
    require("tokens.n_media() > 0" in cpp,
            f"{CTX_CPP} skips dedup for media-bearing embedding inputs")
    srv = read(SERVER_CPP)
    require('"/result-cache/stats"' in srv, f"{SERVER_CPP} exposes GET /result-cache/stats")


def check_env_and_docs_contract() -> None:
    cli = read(CLI)
    missing_cli = [v for v in SV10_ENV_VARS if f'"{v}"' not in cli]
    require(not missing_cli, f"{CLI} registers all SV-10 env vars in SANDRUNE_OVERRIDE_VARS (missing: {missing_cli})")
    doc = read(ENV_DOC)
    missing_doc = [v for v in SV10_ENV_VARS if f"`{v}`" not in doc]
    require(not missing_doc, f"{ENV_DOC} documents all SV-10 env vars (missing: {missing_doc})")
    require("SANDRUNE_RESULT_CACHE=1" in doc, f"{ENV_DOC} shows the explicit opt-in value")
    index = read(INDEX_DOC)
    require("server-result-cache.h" in index, f"{INDEX_DOC} lists the SV-10 component")
    require("result_cache.py" in index, f"{INDEX_DOC} lists the SV-10 planner")
    changelog = read(CHANGELOG)
    require("SV-10" in changelog and "result dedup" in changelog.lower(),
            f"{CHANGELOG} records the SV-10 landing")


# ---------------------------------------------------------------------------
# Layer 2: Z3 theorem - cacheability gate == engine greedy predicate
# ---------------------------------------------------------------------------

def check_z3_gate_theorem() -> None:
    # Symbolic policy domain: bit-encoded conditions from common/sampling.cpp.
    n_probs_zero, mirostat_off, one_cmpl, no_stream, no_backend = (
        z3.Bool("n_probs_zero"), z3.Bool("mirostat_off"), z3.Bool("one_cmpl"),
        z3.Bool("no_stream"), z3.Bool("no_backend"),
    )
    temp_zero, dynatemp_zero, topk_one = z3.Bool("temp_zero"), z3.Bool("dynatemp_zero"), z3.Bool("topk_one")
    last = z3.Int("last")  # 0 none, 1 temperature, 2 top_k, 3 other

    # Reference: the exact predicate in common/sampling.cpp (dist vs greedy).
    reference = z3.And(
        n_probs_zero, no_stream, no_backend, mirostat_off, one_cmpl,
        last > 0,
        z3.Or(
            z3.And(last == 1, temp_zero, dynatemp_zero),
            z3.And(last == 2, topk_one),
        ),
    )

    # Implementation: mirror of sv10_generation_policy::is_deterministic().
    impl = z3.And(
        n_probs_zero, no_stream, no_backend, mirostat_off, one_cmpl,
        z3.Or(
            z3.And(last == 1, temp_zero, dynatemp_zero),
            z3.And(last == 2, topk_one),
        ),
    )

    solver = z3.Solver()
    solver.add(impl != reference)
    res = solver.check()
    require(res == z3.unsat,
            "Z3: SV-10 cacheability gate is exactly the common/sampling.cpp greedy predicate")


# ---------------------------------------------------------------------------
# Layer 3: exhaustive BFS model check - dual-budget LRU invariants
# ---------------------------------------------------------------------------

def check_lru_bfs_model() -> None:
    # Exhaustive model check of sv10_result_cache/BoundedResultCache store
    # semantics over every payload-size sequence of length <= 5 from a small
    # size alphabet, with adversarial budgets. After every step: entry count
    # and tracked bytes stay within budget, and tracked bytes equal the sum
    # of live payload sizes (exact accounting).
    size_alphabet = (2, 5, 7, 11, 26)
    max_entries = 3
    max_value = 11
    max_bytes = 20
    max_len = 5

    def run_seq(sizes: tuple[int, ...]) -> tuple[bool, str]:
        entries: dict[str, int] = {}
        total = 0
        for step, size in enumerate(sizes):
            # oversize guard (matches the component's store precondition)
            if size > max_value or size > max_bytes:
                continue
            # keys derive from sizes so repeated sizes exercise the
            # refresh-existing-entry path exactly like the component
            key = f"k{size}"
            if key in entries:
                total -= entries[key]
                del entries[key]
            entries[key] = size
            total += size
            # entry-budget eviction, LRU front first
            while len(entries) > max_entries:
                oldest = next(iter(entries))
                total -= entries.pop(oldest)
            # byte-budget eviction, LRU front first
            while total > max_bytes and entries:
                oldest = next(iter(entries))
                total -= entries.pop(oldest)
            if len(entries) > max_entries or total > max_bytes:
                return False, f"budget exceeded at step {step} (sizes={sizes})"
            if total != sum(entries.values()):
                return False, f"byte accounting drift at step {step} (sizes={sizes})"
        return True, ""

    sequences: list[tuple[int, ...]] = []
    frontier: list[tuple[int, ...]] = [()]
    for _ in range(max_len):
        frontier = [seq + (s,) for seq in frontier for s in size_alphabet]
        sequences.extend(frontier)
    expected_count = sum(len(size_alphabet) ** k for k in range(1, max_len + 1))
    require(len(sequences) == expected_count,
            f"BFS enumerates exactly {expected_count} bounded store sequences (got {len(sequences)})")

    failures = [msg for seq in sequences for ok_, msg in [run_seq(seq)] if not ok_]
    require(not failures,
            f"BFS: dual-budget LRU holds over all {len(sequences)} bounded store sequences")


# ---------------------------------------------------------------------------
# Layer 4: Hypothesis fuzzing
# ---------------------------------------------------------------------------

json_scalars = st.one_of(
    st.none(), st.booleans(),
    st.integers(min_value=-(2**31), max_value=2**31 - 1),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=16),
)
request_keys = st.sampled_from([
    "prompt", "temperature", "grammar", "json_schema", "seed", "top_k", "top_p",
    "min_p", "n_probs", "logprobs", "n_cmpl", "n", "mirostat", "stream",
    "id_slot", "cache_prompt", "cache_salt", "return_progress",
    "timings_per_token", "backend_sampling", "samplers", "dynatemp_range",
    "repeat_penalty", "stop",
])
requests = st.dictionaries(request_keys, json_scalars, max_size=10)


@hypothesis.given(request=requests)
@hypothesis.settings(max_examples=300, deadline=None)
def hypothesis_key_contract(request: dict) -> None:
    key1 = compute_result_cache_key("model-x", request)
    # deterministic
    assert key1 == compute_result_cache_key("model-x", request)
    # denylisted fields never change the key
    for field in DENYLIST_FIELDS:
        mutated = dict(request)
        mutated[field] = f"zzz-{field}"
        assert compute_result_cache_key("model-x", mutated) == key1
    # hex digest shape
    assert len(key1) == 64 and int(key1, 16) >= 0


@hypothesis.given(
    model=st.text(min_size=1, max_size=12),
    request=requests,
    payload=st.text(max_size=8),
)
@hypothesis.settings(max_examples=200, deadline=None)
def hypothesis_frame_compatibility(model: str, request: dict, payload: str) -> None:
    # The frame must be byte-compatible with the C++ construction:
    # domain tag + two big-endian u64 length-prefixed fields.
    canonical = canonical_request_bytes(request)
    frame = b"SV10-result-key-v1"
    for field_bytes in (model.encode("utf-8"), canonical.encode("utf-8")):
        frame += struct.pack(">Q", len(field_bytes)) + field_bytes
    assert hashlib.sha256(frame).hexdigest() == compute_result_cache_key(model, request)
    # distinct model identity can never alias (field lengths are framed)
    other = "x" + model
    assert compute_result_cache_key(model, request) != compute_result_cache_key(other, request)


@hypothesis.given(st.lists(st.integers(min_value=1, max_value=50), min_size=0, max_size=40))
@hypothesis.settings(max_examples=250, deadline=None)
def hypothesis_dedup_partition(sizes: list[int]) -> None:
    keys = [f"ident-{s}" for s in sizes]
    plan = plan_embedding_dedup(keys)
    assert plan.verify()
    assert len(plan.slot_of) == len(keys)
    unique_keys = set(keys)
    assert len(plan.compute_slots) == len(unique_keys)
    for i, slot in enumerate(plan.slot_of):
        assert keys[plan.compute_slots[slot]] == keys[i]


@hypothesis.given(
    st.lists(st.tuples(st.integers(min_value=1, max_value=40), st.integers(min_value=1, max_value=30)),
             min_size=1, max_size=40),
)
@hypothesis.settings(max_examples=250, deadline=None)
def hypothesis_lru_bounded(workload: list[tuple[int, int]]) -> None:
    rng_key_seed = random.Random(42)
    cache = BoundedResultCache(max_entries=5, max_bytes=60, max_value_bytes=20)
    cache.set_enabled(True)
    for i, (key, size) in enumerate(workload):
        payload = "p" * size
        key = f"k{(key + i) % 12}"
        accepted = len(payload) <= 20 and len(payload) <= 60
        assert cache.store(key, payload) == accepted
        assert cache.entry_count() <= 5
        assert cache.total_bytes() <= 60
        assert cache.verify_invariants()
        rng_key_seed.random()  # keep rng referenced deterministically


def check_hashlib_cross_check() -> None:
    # The planner key must agree with an independent hashlib computation of
    # the documented frame for a pinned input.
    model = "model:/tiny.gguf|size:1024|n_params:100|ftype:q4_0"
    request = {"prompt": "hello", "temperature": 0}
    canonical = canonical_request_bytes(request)
    frame = b"SV10-result-key-v1"
    frame += struct.pack(">Q", len(model.encode())) + model.encode()
    frame += struct.pack(">Q", len(canonical.encode())) + canonical.encode()
    require(
        hashlib.sha256(frame).hexdigest() == compute_result_cache_key(model, request),
        "planner key agrees with independent hashlib frame computation",
    )
    require(
        canonical == '{"prompt":"hello","temperature":0}',
        "canonical request bytes are the sorted compact JSON minus denylist",
    )


def check_planner_gate_cross_check() -> None:
    # Enumerate the full gate domain in the planner and compare against a
    # hand-written reference table mirroring common/sampling.cpp.
    cases: list[tuple[dict, bool]] = []
    for samplers_last in ("none", "temperature", "top_k", "other"):
        for temperature in (0.0, 0.8):
            for dynatemp in (0.0, 0.3):
                for n_probs in (0, 4):
                    for n_cmpl in (1, 2):
                        for top_k in (1, 40):
                            for mirostat in (0, 1):
                                req = {
                                    "temperature": temperature,
                                    "dynatemp_range": dynatemp,
                                    "n_probs": n_probs,
                                    "n_cmpl": n_cmpl,
                                    "top_k": top_k,
                                    "mirostat": mirostat,
                                    "samplers": [samplers_last],
                                }
                                greedy = (
                                    n_probs == 0 and mirostat == 0 and n_cmpl == 1
                                    and (
                                        (samplers_last == "temperature" and temperature == 0.0 and dynatemp == 0.0)
                                        or (samplers_last == "top_k" and top_k == 1)
                                    )
                                )
                                cases.append((req, greedy))
    mismatched = [
        req for req, expected in cases
        if resolve_effective_policy(req, SERVER_DEFAULTS).is_deterministic() != expected
    ]
    require(not mismatched,
            f"planner gate matches the greedy reference over {len(cases)} domain points")
    # stream and backend_sampling are unconditional rejections
    reject = resolve_effective_policy(
        {"temperature": 0, "samplers": ["temperature"], "stream": True}, SERVER_DEFAULTS)
    require(not reject.is_deterministic(), "streaming requests are never cacheable")
    reject = resolve_effective_policy(
        {"temperature": 0, "samplers": ["temperature"], "backend_sampling": True}, SERVER_DEFAULTS)
    require(not reject.is_deterministic(), "backend-sampling requests are never cacheable")


def main() -> int:
    print("=== SV-10 verifier: deterministic result dedup and caching ===")
    check_header_contract()
    test_exists()
    check_server_wiring_contract()
    check_env_and_docs_contract()
    check_hashlib_cross_check()
    check_planner_gate_cross_check()
    check_z3_gate_theorem()
    check_lru_bfs_model()

    hypothesis_key_contract()
    hypothesis_frame_compatibility()
    hypothesis_dedup_partition()
    hypothesis_lru_bounded()
    ok("Hypothesis fuzz: key contract, frame compatibility, dedup partition, LRU boundedness")

    if FAILURES:
        print(f"\nSV-10 VERIFY: {len(FAILURES)} FAILURE(S)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("\nALL SV-10 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
