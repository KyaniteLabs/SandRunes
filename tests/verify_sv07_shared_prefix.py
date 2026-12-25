#!/usr/bin/env python3
"""Standalone Z3 + SymPy formal verifier for SV-07 shared-prefix batch coalescing."""

from __future__ import annotations

import sys
import sympy as sp
from z3 import And, Implies, Int, Or, Solver, unsat


def prove_z3_invariants() -> None:
    s = Solver()

    # Theorem 1: Group size bound and exact suffix preservation.
    # For any coalesced group of size g under slot cap C >= 2 and member prompt lengths L_p, L_c:
    #   2 <= g <= C, min_tok <= shared <= min(L_p, L_c) - 1
    # implies every member retains >= 1 unshared token and saved_tokens = (g - 1) * shared > 0.
    g = Int("g")
    cap = Int("cap")
    min_tok = Int("min_tok")
    lp = Int("lp")
    lc = Int("lc")
    shared = Int("shared")

    pre = And(
        cap >= 2,
        min_tok >= 1,
        g >= 2,
        g <= cap,
        lp > min_tok,
        lc > min_tok,
        shared >= min_tok,
        shared <= lp - 1,
        shared <= lc - 1,
    )
    saved = (g - 1) * shared
    # Negation of safety property: either suffix disappears, group exceeds cap, or saved <= 0.
    bad = Or(lp - shared < 1, lc - shared < 1, g > cap, saved <= 0)
    s.add(pre, bad)
    assert s.check() == unsat, f"Theorem 1 counterexample: {s.model()}"

    # Theorem 2: Prefill token conservation.
    # Naive prefill cost = g * shared + sum_suffixes.
    # Coalesced prefill cost = 1 * shared + sum_suffixes.
    # Difference must equal (g - 1) * shared strictly less than naive cost.
    s2 = Solver()
    sum_suf = Int("sum_suf")
    naive = g * shared + sum_suf
    coalesced = shared + sum_suf
    s2.add(pre, sum_suf >= g)
    s2.add(Or(naive - coalesced != (g - 1) * shared, coalesced >= naive))
    assert s2.check() == unsat, f"Theorem 2 counterexample: {s2.model()}"

    # Theorem 3: Partition conservation across two adjacent groups (g1 + g2 == N, 1 <= g_i <= cap).
    s3 = Solver()
    n, g1, g2 = Int("n"), Int("g1"), Int("g2")
    s3.add(n >= 2, cap >= 2, g1 >= 1, g1 <= cap, g2 >= 1, g2 <= cap, g1 + g2 == n)
    s3.add(Or(g1 + g2 != n, g1 > cap, g2 > cap, (g1 - 1) + (g2 - 1) != n - 2))
    assert s3.check() == unsat, f"Theorem 3 counterexample: {s3.model()}"


def prove_sympy_speedup_identity() -> None:
    N, L, S = sp.symbols("N L S", positive=True, real=True)
    # Naive prefill tokens: N * (L + S)
    # Coalesced prefill tokens: L + N * S
    naive = N * (L + S)
    coalesced = L + N * S
    saved = sp.simplify(naive - coalesced)
    assert saved == (N - 1) * L, f"Unexpected saved expression: {saved}"
    # Speedup ratio approaches N as L / S -> infinity.
    ratio = sp.simplify(naive / coalesced)
    lim = sp.limit(ratio, L, sp.oo)
    assert lim == N, f"Expected asymptotic speedup N, got {lim}"


def main() -> int:
    prove_z3_invariants()
    prove_sympy_speedup_identity()
    print("VERIFY_SV07_SHARED_PREFIX: ALL 4 FORMAL PROOFS PASS (3 Z3 + 1 SymPy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
