#!/usr/bin/env python3
"""Formal verification for FEED router-boundary calibration (arXiv:2612.29854) and loop weight-lock amplification (arXiv:2612.35476)."""

from __future__ import annotations

import sympy as sp
import z3


def verify_feed_boundary_margin_z3() -> None:
    """Prove w_i != w_j and ||w_i||^2 == ||w_j||^2 => (w_i - w_j) . (c*(w_i - w_j)) > 0 for c > 0."""
    wi = [z3.Real(f"wi_{k}") for k in range(4)]
    wj = [z3.Real(f"wj_{k}") for k in range(4)]
    c = z3.Real("c")

    norm_i = sum(a * a for a in wi)
    norm_j = sum(b * b for b in wj)
    diff = [a - b for a, b in zip(wi, wj)]
    x = [c * d for d in diff]
    margin = sum(a * xv for a, xv in zip(wi, x)) - sum(b * xv for b, xv in zip(wj, x))

    s = z3.Solver()
    s.add(c > 0)
    s.add(norm_i == norm_j)
    s.add(z3.Or([d != 0 for d in diff]))
    s.add(margin <= 0)
    res = s.check()
    if res != z3.unsat:
        raise AssertionError(f"FEED boundary margin theorem failed: expected unsat, got {res}")


def verify_rmsnorm_scale_invariance_sympy() -> None:
    """Prove (1/D) * sum((x_k / gamma_k)^2) -> 1 as eps -> 0+ for RMSNorm-matched vectors."""
    d_vals = sp.symbols("d0 d1 d2 d3", real=True)
    gammas = sp.symbols("g0 g1 g2 g3", positive=True)
    eps = sp.symbols("eps", positive=True)
    d_count = sp.Integer(4)
    mean_sq = sum(v ** 2 for v in d_vals) / d_count
    inv_rms = 1 / sp.sqrt(mean_sq + eps)
    x_vals = [g * v * inv_rms for g, v in zip(gammas, d_vals)]
    unscaled_ms = sp.simplify(sum((xv / gv) ** 2 for xv, gv in zip(x_vals, gammas)) / d_count)
    lim_val = sp.simplify(unscaled_ms.subs(eps, 0))
    if lim_val != 1:
        raise AssertionError(f"RMSNorm scale invariance failed: got {lim_val}")


def verify_loop_amplification_monotonicity_sympy() -> None:
    """Prove A(T+1, rho) - A(T, rho) = rho^T > 0 and geometric closed form for rho != 1."""
    t_sym = sp.Symbol("t", integer=True, nonnegative=True)
    T = sp.Symbol("T", integer=True, positive=True)
    rho = sp.Symbol("rho", positive=True)

    a_T = sp.summation(rho ** t_sym, (t_sym, 0, T - 1))
    a_T1 = sp.summation(rho ** t_sym, (t_sym, 0, T))
    step_delta = sp.simplify(a_T1 - a_T)
    if sp.simplify(step_delta - rho ** T) != 0:
        raise AssertionError(f"Loop amplification step delta mismatch: got {step_delta}")

    for rho_val in (0.5, 1.0, 1.15, 1.5):
        for pass_val in (2, 3, 4, 8):
            s_exact = sum(rho_val ** k for k in range(pass_val))
            s_next = sum(rho_val ** k for k in range(pass_val + 1))
            if not (s_next > s_exact):
                raise AssertionError(f"Non-monotonic amplification at rho={rho_val}, T={pass_val}")
            if rho_val != 1.0:
                closed = (rho_val ** pass_val - 1.0) / (rho_val - 1.0)
                if abs(s_exact - closed) > 1e-9:
                    raise AssertionError(f"Geometric series mismatch at rho={rho_val}, T={pass_val}")


def main() -> int:
    verify_feed_boundary_margin_z3()
    verify_rmsnorm_scale_invariance_sympy()
    verify_loop_amplification_monotonicity_sympy()
    print("ALL 3 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
