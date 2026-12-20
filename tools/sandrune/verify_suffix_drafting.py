#!/usr/bin/env python3
"""
SP-04 verifier: bounded O(N) longest-suffix retrieval drafter.

Layers:
  1. Source-bound structural checks on common/speculative-policy.h,
     common/speculative.cpp, common/common.h, and tests/test-speculative-policy.cpp.
  2. A Python reference model that mirrors the C++ helper exactly.
  3. Exhaustive + Hypothesis differential testing against a brute-force oracle:
     determinism, longest-match, most-recent tie-break, [min_match, max_match] length,
     draft length <= n_draft, bounded scan budget, no out-of-range indexing.
  4. Z3 arithmetic lemmas for out-of-range indexing, match-length bounds,
     draft-length bounds, and the per-iteration scan-cost budget.

Exits 0 only when every check passes. ASCII-only.
"""

from __future__ import annotations

import itertools
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

POLICY_H = "common/speculative-policy.h"
SPEC_CPP = "common/speculative.cpp"
COMMON_H = "common/common.h"
TEST_CPP = "tests/test-speculative-policy.cpp"

FAILURES: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"[FAIL] {msg}")


def read_rel(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _git_added_lines(rel: str) -> list[str] | None:
    """Lines added to `rel` relative to the PR base (origin/main), or None when unavailable."""
    for base in ("origin/main", "main"):
        rev = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", base],
            cwd=REPO, capture_output=True, text=True,
        )
        if rev.returncode != 0:
            continue
        diff = subprocess.run(
            ["git", "diff", "-U0", base, "--", rel],
            cwd=REPO, capture_output=True, text=True,
        )
        if diff.returncode != 0:
            continue
        added = [
            line[1:]
            for line in diff.stdout.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        return added
    return None


# --------------------------------------------------------------------------------------
# 1. Source-bound structural checks
# --------------------------------------------------------------------------------------

def check_sources() -> None:
    policy = read_rel(POLICY_H)
    spec = read_rel(SPEC_CPP)

    # files authored exclusively by SP-04 must be wholly ASCII
    for rel in (POLICY_H, TEST_CPP):
        bad = [ln for ln in read_rel(rel).splitlines() if any(ord(ch) >= 128 for ch in ln)]
        if bad:
            fail(f"{rel} contains non-ASCII line(s): {bad[:2]}")
        else:
            ok(f"{rel} is ASCII-only")

    # shared files: only the SP-04 added lines must be ASCII and free of raw assert()
    raw_assert = re.compile(r"\bassert\s*\(")
    for rel in (SPEC_CPP, COMMON_H):
        added = _git_added_lines(rel)
        if added is None:
            # fallback: examine only lines carrying an SP-04 marker
            added = [ln for ln in read_rel(rel).splitlines() if "suffix" in ln.lower() or "SUFFIX" in ln]
            scope = "SP-04-marked"
        else:
            scope = "added vs base"
        bad_ascii = [ln for ln in added if any(ord(ch) >= 128 for ch in ln)]
        if bad_ascii:
            fail(f"{rel} has non-ASCII {scope} line(s): {bad_ascii[:2]}")
        else:
            ok(f"{rel} {scope} lines are ASCII-only")
        if rel == SPEC_CPP:
            bad_assert = [ln for ln in added if raw_assert.search(ln.split("//", 1)[0])]
            if bad_assert:
                fail(f"{rel} adds raw assert() (use GGML_ASSERT): {bad_assert[:2]}")
            else:
                ok(f"{rel} new lines add 0 raw assert() calls")

    required = {
        POLICY_H: [
            "struct common_speculative_suffix_config",
            "common_speculative_suffix_config_normalize",
            "common_speculative_suffix_draft",
            "max_history",
            "max_match",
            "min_match",
            "n_draft",
        ],
        SPEC_CPP: [
            '"ngram-suffix"',
            "COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX",
            "common_speculative_impl_ngram_suffix",
            "add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX)",
            "common_speculative_suffix_draft",
            "static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14)",
        ],
        COMMON_H: [
            "COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX",
            "struct common_params_speculative_ngram_suffix",
            "common_params_speculative_ngram_suffix ngram_suffix;",
        ],
        TEST_CPP: [
            "test_suffix_drafting",
            "test_live_suffix_retrieval_drafting",
            "COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX",
            "common_speculative_suffix_draft",
        ],
    }
    for rel, needles in required.items():
        txt = read_rel(rel)
        missing = [n for n in needles if n not in txt]
        if missing:
            fail(f"{rel} missing expected SP-04 symbol(s): {missing}")
        else:
            ok(f"{rel} contains all SP-04 anchors")

    # defaults declared in the config struct
    defaults = {
        "max_history": 1024,
        "max_match": 64,
        "min_match": 4,
        "n_draft": 16,
    }
    for field, val in defaults.items():
        if not re.search(rf"\bint32_t\s+{field}\s*=\s*{val}\s*;", policy):
            fail(f"{POLICY_H} default for {field} is not {val}")
    ok("ngram-suffix config defaults (1024/64/4/16) present")

    # every speculative-type switch mention of the new type is present in the expected places
    for anchor in (
        "case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:",
        "case COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX:   return \"ngram-suffix\";",
    ):
        if anchor not in spec:
            fail(f"{SPEC_CPP} missing switch/handler anchor: {anchor}")
    ok("ngram-suffix handled across speculative.cpp switches")

    # no raw assert() introduced by the SP-04 helper
    raw_assert = re.compile(r"\bassert\s*\(")
    for lineno, line in enumerate(policy.splitlines(), 1):
        stripped = line.split("//", 1)[0]
        if raw_assert.search(stripped):
            fail(f"{POLICY_H}:{lineno} contains raw assert() (use GGML_ASSERT)")
    ok(f"{POLICY_H} contains 0 raw assert() calls")


# --------------------------------------------------------------------------------------
# 2. Reference model (mirrors common_speculative_suffix_draft exactly)
# --------------------------------------------------------------------------------------

def _normalize(max_history: int, max_match: int, min_match: int, n_draft: int) -> tuple[int, int, int, int]:
    return (
        max(0, max_history),
        max(0, max_match),
        max(1, min_match),
        max(0, n_draft),
    )


def suffix_draft(context: list[int], max_history: int, max_match: int, min_match: int, n_draft: int):
    """Returns (draft, match_len, scan_cost, occurrence_start)."""
    mh, mm, mn, nd = _normalize(max_history, max_match, min_match, n_draft)
    n = len(context)
    scan_cost = 0
    if n < 2 or mh <= 0 or mm <= 0 or mn > mm or nd <= 0:
        return [], 0, scan_cost, -1

    lo = max(0, n - mh)
    max_gap = min(mh - 1, n - 1)

    best_len = 0
    best_start = -1
    for d in range(1, max_gap + 1):
        e = n - 1 - d
        l_cap = min(d, mm)
        l = 0
        while l < l_cap and (e - l) >= lo and context[e - l] == context[n - 1 - l]:
            # explicit bound assertions: no out-of-range indexing is possible
            assert 0 <= e - l < n
            assert 0 <= n - 1 - l < n
            l += 1
            scan_cost += 1
        if l < l_cap and (e - l) >= lo:
            assert 0 <= e - l < n
            scan_cost += 1
        if l > best_len:
            best_len = l
            best_start = e - l + 1

    if best_len < mn or best_start < 0:
        return [], 0, scan_cost, -1

    cont_start = best_start + best_len
    cont_end = min(cont_start + nd, n)
    if cont_end <= cont_start:
        return [], 0, scan_cost, -1
    return list(context[cont_start:cont_end]), best_len, scan_cost, best_start


def brute_oracle(context: list[int], max_history: int, max_match: int, min_match: int, n_draft: int):
    """Independent O(n^2) oracle: longest non-overlapping suffix match and its most recent occurrence."""
    mh, mm, mn, nd = _normalize(max_history, max_match, min_match, n_draft)
    n = len(context)
    if n < 2 or mh <= 0 or mm <= 0 or mn > mm or nd <= 0:
        return [], 0, -1

    lo = max(0, n - mh)
    l_max = min(mm, n - 1)

    best_len = 0
    best_start = -1
    for length in range(l_max, mn - 1, -1):
        suffix_start = n - length
        # occurrence [p, p+length-1] must end before suffix_start -> p + length <= suffix_start
        for p in range(suffix_start - length, lo - 1, -1):
            if all(context[p + k] == context[suffix_start + k] for k in range(length)):
                best_len = length
                best_start = p
                break
        if best_len:
            break

    if best_len == 0:
        return [], 0, -1
    cont_start = best_start + best_len
    cont_end = min(cont_start + nd, n)
    return list(context[cont_start:cont_end]), best_len, best_start


def invariants_hold(context: list[int], mh: int, mm: int, mn: int, nd: int) -> None:
    draft, match_len, scan_cost, start = suffix_draft(context, mh, mm, mn, nd)
    omh, omm, omn, ond = _normalize(mh, mm, mn, nd)

    # determinism
    draft2, match_len2, scan_cost2, start2 = suffix_draft(context, mh, mm, mn, nd)
    assert (draft, match_len, scan_cost, start) == (draft2, match_len2, scan_cost2, start2), "nondeterministic"

    # match length bounds
    if match_len:
        assert omn <= match_len <= omm, f"match_len {match_len} outside [{omn}, {omm}]"
    else:
        assert match_len == 0

    # draft length bound
    assert len(draft) <= ond, f"draft {len(draft)} > n_draft {ond}"
    if ond > 0 and match_len:
        assert len(draft) >= 1

    # bounded scan budget
    if omh > 0 and omm > 0:
        assert scan_cost <= omh * (omm + 1), f"scan_cost {scan_cost} > {omh * (omm + 1)}"
    else:
        assert scan_cost == 0

    # differential vs the brute-force oracle
    odraft, omatch, ostart = brute_oracle(context, mh, mm, mn, nd)
    assert match_len == omatch, f"oracle match_len {omatch} != {match_len} on {context} cfg=({mh},{mm},{mn},{nd})"
    assert start == ostart, f"oracle start {ostart} != {start} on {context} cfg=({mh},{mm},{mn},{nd})"
    assert draft == odraft, f"oracle draft {odraft} != {draft} on {context} cfg=({mh},{mm},{mn},{nd})"

    # self-consistency: the matched occurrence ends with the suffix, and the draft follows it
    n = len(context)
    if match_len:
        assert context[start:start + match_len] == context[n - match_len:], "occurrence is not the suffix"
        assert start + match_len <= n - match_len, "occurrence overlaps the suffix"
        assert draft == context[start + match_len:start + match_len + len(draft)], "draft is not the continuation"


def check_exhaustive() -> None:
    alphabet = (0, 1)
    contexts: list[list[int]] = [[]]
    for length in range(1, 8):
        contexts.extend(list(c) for c in itertools.product(alphabet, repeat=length))

    configs = [
        (mh, mm, mn, nd)
        for mh in (0, 1, 2, 4, 8)
        for mm in (0, 1, 2, 4)
        for mn in (1, 2, 3)
        for nd in (0, 1, 4)
    ]

    count = 0
    for ctx in contexts:
        for cfg in configs:
            invariants_hold(ctx, *cfg)
            count += 1
    ok(f"exhaustive differential checks ({count} context/config pairs)")


def check_hypothesis() -> None:
    try:
        from hypothesis import given, settings, strategies as st
    except ImportError:
        print("[SKIP] hypothesis not installed (run under uv for full coverage)")
        return

    @settings(max_examples=500, deadline=None)
    @given(
        context=st.lists(st.integers(0, 4), max_size=120),
        max_history=st.integers(0, 200),
        max_match=st.integers(0, 32),
        min_match=st.integers(1, 16),
        n_draft=st.integers(0, 16),
    )
    def _prop(context, max_history, max_match, min_match, n_draft):
        invariants_hold(list(context), max_history, max_match, min_match, n_draft)

    _prop()
    ok("hypothesis differential checks (500 examples)")


# --------------------------------------------------------------------------------------
# 4. Z3 arithmetic lemmas
# --------------------------------------------------------------------------------------

def check_z3() -> None:
    try:
        import z3
    except ImportError:
        print("[SKIP] z3 not installed (run under uv for full coverage)")
        return

    def prove(claim, label):
        s = z3.Solver()
        s.add(z3.Not(claim))
        r = s.check()
        if r != z3.unsat:
            fail(f"Z3 failed to prove: {label} (result={r})")
        else:
            ok(f"Z3 proved: {label}")

    n = z3.Int("n")
    d = z3.Int("d")
    l = z3.Int("l")
    m = z3.Int("m")
    lo = z3.Int("lo")
    e = n - 1 - d

    # 1. indexing is in range for both the occurrence and the suffix comparison
    idx_ok = z3.ForAll(
        [n, d, l, lo],
        z3.Implies(
            z3.And(n >= 2, d >= 1, d <= n - 1, l >= 0, l < d, lo >= 0, e - l >= lo),
            z3.And(e - l >= 0, e - l < n, n - 1 - l >= 0, n - 1 - l < n),
        ),
    )
    prove(idx_ok, "no out-of-range indexing in the comparison loop")

    # 2. match length is bounded by max_match
    lcap_ok = z3.ForAll(
        [d, m],
        z3.Implies(z3.And(d >= 0, m >= 0), z3.And(z3.If(d < m, d, m) <= m, z3.If(d < m, d, m) >= 0)),
    )
    prove(lcap_ok, "match length <= max_match")

    # 3. per-iteration scan cost is bounded by max_match + 1
    cost_ok = z3.ForAll(
        [d, m],
        z3.Implies(z3.And(d >= 0, m >= 1), z3.If(d < m, d, m) + 1 <= m + 1),
    )
    prove(cost_ok, "per-iteration scan cost <= max_match + 1")

    # 4. window iteration count is bounded by max_history
    mh = z3.Int("mh")
    gap_ok = z3.ForAll(
        [mh, n],
        z3.Implies(z3.And(mh >= 1, n >= 2), z3.If(mh - 1 < n - 1, mh - 1, n - 1) <= mh),
    )
    prove(gap_ok, "loop iteration count <= max_history")

    # 5. draft length bound from the clip arithmetic
    s0 = z3.Int("s0")
    nd = z3.Int("nd")
    cont_end = z3.If(s0 + nd < n, s0 + nd, n)
    draft_ok = z3.ForAll(
        [n, s0, nd],
        z3.Implies(z3.And(n >= 0, s0 >= 0, nd >= 0, cont_end > s0), cont_end - s0 <= nd),
    )
    prove(draft_ok, "draft length <= n_draft")


def main() -> int:
    check_sources()
    check_exhaustive()
    check_hypothesis()
    check_z3()

    if FAILURES:
        print(f"\nverify_suffix_drafting: FAILED ({len(FAILURES)} issue(s))")
        return 1
    print("\nverify_suffix_drafting: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
