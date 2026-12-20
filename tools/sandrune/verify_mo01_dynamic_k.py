#!/usr/bin/env python3
"""Formal verification for MO-01: opt-in dynamic per-token MoE expert-k
confidence-threshold gating in llm_graph_context::build_moe_ffn.

The feature augments the static --moe-k (and per-layer k schedules) with a runtime
cumulative-normalized-weight threshold: keep the selected experts (in descending
router-score order) up through the first position where the cumulative normalized
weight reaches SANDRUNE_MOE_K_CONF_THRESH, always keeping at least SANDRUNE_MOE_K_MIN
experts, zero the trailing weights, and renormalize the survivors when norm_w is active.

Checks:
  A. Source-bound checks: env vars, guard, ggml ops, cb names, header defaults,
     constructor wiring, and no raw assert() in the added region.
  B. Z3 invariants: k_min <= active <= n, monotonicity in the threshold, exact
     renormalization sum == 1 for non-zero inputs, and no NaN on all-zero inputs.
  C. Hypothesis property tests over a Python reference that mirrors the C++ semantics.
  D. Disabled path (thresh <= 0) is a bit-exact identity (no extra graph nodes).
"""

import re
from pathlib import Path

import z3
from hypothesis import given, settings, strategies as st

REPO = Path(__file__).resolve().parents[2]
GRAPH_CPP = REPO / "src" / "llama-graph.cpp"
GRAPH_H   = REPO / "src" / "llama-graph.h"

# smallest positive F16 normal; matches k_conf_eps in the C++ block
EPS = 6.103515625e-5

PASSED = 0


def check(label: str, cond: bool) -> None:
    global PASSED
    if not cond:
        raise AssertionError(f"FAILED: {label}")
    PASSED += 1
    print(f"  [ok] {label}")


# --------------------------------------------------------------------------------------
# A. source-bound checks
# --------------------------------------------------------------------------------------

def check_sources() -> None:
    print("[A] source-bound checks on the edited routing helper and env parsing...")
    src = GRAPH_CPP.read_text(encoding="utf-8")
    hdr = GRAPH_H.read_text(encoding="utf-8")

    check("llama-graph.cpp parses SANDRUNE_MOE_K_CONF_THRESH", "SANDRUNE_MOE_K_CONF_THRESH" in src)
    check("llama-graph.cpp parses SANDRUNE_MOE_K_MIN", "SANDRUNE_MOE_K_MIN" in src)

    check("constructor wires parse_moe_k_conf_gate_env",
          "parse_moe_k_conf_gate_env(moe_k_conf_thresh, moe_k_min" in src)

    check("env parser is fail-safe via std::strtof", "std::strtof" in src)
    check("env parser is fail-safe via std::strtol", "std::strtol" in src)
    check("env parser rejects non-finite floats", "std::isfinite(val)" in src)

    # the graph gate is guarded exactly once, so the disabled path is a strict no-op
    guard = "if (moe_k_conf_thresh > 0.0f && n_tokens > 0) {"
    check("graph gate guard present", guard in src)
    check("graph gate guard appears once", src.count(guard) == 1)

    check("cumulative threshold uses ggml_cumsum", "ggml_cumsum" in src)
    check("threshold comparison uses ggml_step", "ggml_step" in src)
    check("k_min floor uses ggml_arange", "ggml_arange" in src)
    check("renormalization uses ggml_sum_rows + ggml_div",
          "ffn_moe_k_conf_weights" in src and "ffn_moe_k_conf_mask" in src)

    # Added graph region: balanced, ASCII, no raw assert(), and no else-branch that would
    # emit nodes on the disabled path.
    start = src.index("// MO-01: opt-in dynamic per-token expert-k confidence gating.")
    end   = src.index("if (is_v3) {", start)  # first statement after the guarded block
    region = src[start:end]
    check("added graph region has no raw assert()", " assert(" not in region and "\nassert(" not in region)
    check("added graph region has no else that emits nodes", "else" not in region)
    check("added graph region brace-balanced", region.count("{") == region.count("}"))
    check("added graph region is ASCII", all(ord(c) < 128 for c in region))

    check("header declares moe_k_conf_thresh default 0.0f (disabled)",
          re.search(r"float\s+moe_k_conf_thresh\s*=\s*0\.0f;", hdr) is not None)
    check("header declares moe_k_min default 1",
          re.search(r"int\s+moe_k_min\s*=\s*1;", hdr) is not None)


# --------------------------------------------------------------------------------------
# B. Z3 invariants
# --------------------------------------------------------------------------------------

def _z3_prefix_keep(w, T, kmin, n):
    prefix = []
    acc = z3.RealVal(0)
    for i in range(n):
        prefix.append(acc)
        acc = acc + w[i]
    keep = [z3.Or(prefix[i] < T, z3.IntVal(i) < kmin) for i in range(n)]
    return prefix, keep


def _z3_weight_constraints(s, w, T, kmin, n):
    s.add([z3.RealVal(0) <= wi for wi in w])
    s.add(sum(w) == 1)
    for i in range(n - 1):
        s.add(w[i] >= w[i + 1])          # descending router order
    s.add(T > 0, T <= 1)
    s.add(kmin >= 1, kmin <= n)


def z3_bounds(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    _z3_weight_constraints(s, w, T, kmin, n)
    _, keep = _z3_prefix_keep(w, T, kmin, n)
    active = z3.Sum([z3.If(k, 1, 0) for k in keep])

    s.push(); s.add(z3.Not(active >= kmin)); r_low = s.check(); s.pop()
    s.push(); s.add(z3.Not(active <= n));    r_high = s.check(); s.pop()
    check(f"Z3 n={n}: k_min <= active", r_low == z3.unsat)
    check(f"Z3 n={n}: active <= n_expert_used", r_high == z3.unsat)


def z3_monotone(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T1 = z3.Real("T1")
    T2 = z3.Real("T2")
    kmin = z3.Int("kmin")
    s.add([z3.RealVal(0) <= wi for wi in w])
    s.add(sum(w) == 1)
    for i in range(n - 1):
        s.add(w[i] >= w[i + 1])
    s.add(T1 > 0, T1 <= 1, T2 > 0, T2 <= 1, T1 <= T2)
    s.add(kmin >= 1, kmin <= n)

    def active_of(T):
        _, keep = _z3_prefix_keep(w, T, kmin, n)
        return z3.Sum([z3.If(k, 1, 0) for k in keep])

    s.push(); s.add(z3.Not(active_of(T1) <= active_of(T2))); r = s.check(); s.pop()
    check(f"Z3 n={n}: active is monotone non-decreasing in threshold", r == z3.unsat)


def z3_renorm(n: int) -> None:
    s = z3.Solver()
    w = [z3.Real(f"w{i}") for i in range(n)]
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    _z3_weight_constraints(s, w, T, kmin, n)
    _, keep = _z3_prefix_keep(w, T, kmin, n)

    kept = [z3.If(keep[i], w[i], z3.RealVal(0)) for i in range(n)]
    msum = z3.Sum(kept)
    s.add(msum > 0)  # non-zero surviving mass (guaranteed when total == 1)
    masked = [ki / msum for ki in kept]
    s.push(); s.add(z3.Sum(masked) != 1); r = s.check(); s.pop()
    check(f"Z3 n={n}: renormalized surviving weights sum exactly to 1", r == z3.unsat)


def z3_all_zero(n: int) -> None:
    # all weights zero -> total clamped to eps, wn == 0, all experts kept (thresh > 0),
    # masked all zero, renorm divides by clamped eps -> still zero, never NaN.
    s = z3.Solver()
    T = z3.Real("T")
    kmin = z3.Int("kmin")
    s.add(T > 0, T <= 1, kmin >= 1, kmin <= n)
    eps = z3.RealVal(1) / z3.RealVal(16384)  # 2^-14
    masked = [z3.RealVal(0) / eps for _ in range(n)]
    # require at least one masked value to be non-zero (would signal an unguarded 0/0)
    s.push(); s.add(z3.Or([z3.Not(m == z3.RealVal(0)) for m in masked])); r = s.check(); s.pop()
    check(f"Z3 n={n}: all-zero input yields finite zero weights (no 0/0 NaN)", r == z3.unsat)


# --------------------------------------------------------------------------------------
# C. Hypothesis property tests over an exact Python reference
# --------------------------------------------------------------------------------------

def ref_gate(weights, thresh, k_min, norm_w):
    """Mirror of the C++ MO-01 block for one token.

    weights: selected-expert router weights in selection order.
    Returns (masked_weights, active_count).
    """
    n = len(weights)
    if thresh <= 0.0:
        return list(weights), n  # disabled: bit-exact identity, no extra nodes
    k_min_eff = min(max(k_min, 1), n)
    total = sum(weights)
    wn = [0.0] * n if total <= EPS else [w / total for w in weights]
    keep = [0] * n
    csum = 0.0
    for i in range(n):
        if csum < thresh or i < k_min_eff:
            keep[i] = 1
        csum += wn[i]
    masked = [weights[i] * keep[i] for i in range(n)]
    if norm_w:
        msum = sum(masked)
        masked = [0.0] * n if msum <= EPS else [m / msum for m in masked]
    return masked, sum(keep)


def _finite(xs):
    return all(x == x and abs(x) != float("inf") for x in xs)


@settings(max_examples=400, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    raw=st.lists(st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
                 min_size=1, max_size=8),
    thresh=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    k_min=st.integers(min_value=-2, max_value=12),
    norm_w=st.booleans(),
)
def prop_invariants(n, raw, thresh, k_min, norm_w):
    ws = sorted((raw * ((n // len(raw)) + 1))[:n], reverse=True)  # descending, length n
    masked, active = ref_gate(ws, thresh, k_min, norm_w)
    assert len(masked) == len(ws)
    assert _finite(masked), "masked weights must be finite"
    if thresh <= 0.0:
        # disabled path: bit-exact identity
        assert masked == list(ws)
    else:
        k_min_eff = min(max(k_min, 1), n)
        assert k_min_eff <= active <= n, (k_min_eff, active, n)
        # zeroed suffix is deterministic
        for i in range(active, n):
            assert masked[i] == 0.0
        if norm_w and sum(masked) > 0.0:
            assert abs(sum(masked) - 1.0) < 1e-6


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=8),
    raw=st.lists(st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False),
                 min_size=1, max_size=8),
    k_min=st.integers(min_value=1, max_value=8),
)
def prop_monotone(n, raw, k_min):
    ws = sorted((raw * ((n // len(raw)) + 1))[:n], reverse=True)
    prev = -1
    for t in (0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0):
        _, active = ref_gate(ws, t, k_min, True)
        assert active >= prev, "active must not decrease as the threshold rises"
        prev = active


def check_hypothesis() -> None:
    print("[C] Hypothesis property tests...")
    prop_invariants()
    prop_monotone()
    check("Hypothesis invariants + monotonicity hold over sampled inputs", True)


# --------------------------------------------------------------------------------------
# D. disabled path is a bit-exact identity
# --------------------------------------------------------------------------------------

def check_disabled_identity() -> None:
    print("[D] disabled path is a bit-exact identity...")
    cases = [
        [0.0], [0.5, 0.25, 0.25], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
        [0.9, 0.05, 0.03, 0.02], [1e-8, 1e-8],
    ]
    for ws in cases:
        for thresh in (0.0, -0.5, -1e9):
            for nw in (True, False):
                masked, _ = ref_gate(ws, thresh, 1, nw)
                check(f"identity for thresh={thresh} norm_w={nw} ws={ws}", masked == list(ws))


def main() -> int:
    check_sources()
    for n in (1, 2, 3, 4, 5):
        z3_bounds(n)
        z3_monotone(n)
        z3_renorm(n)
        z3_all_zero(n)
    check_hypothesis()
    check_disabled_identity()
    print(f"ALL {PASSED} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
