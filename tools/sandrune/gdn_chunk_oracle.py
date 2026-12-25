#!/usr/bin/env python3
"""Moonshot FlashKDA-inspired Chunk-16 Gated Delta Net (GDN / KDA)
Mixed-Precision & Replay Numerical Oracle (CPU-only).

Matches SandRunes' tensor convention and edge semantics from
``ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp`` across chunk sizes
C in {8, 16}, KDA in {0, 1}, nonzero s0, replay + keep, and K >= 1 snapshots.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

DEFAULT_RECEIPT_PATH = Path(__file__).resolve().parent / "receipts" / "gdn_chunk_oracle_receipt.json"
VALID_REGIMES = ("fp64_chunk", "fp32_chunk", "agx_0x6f_hybrid", "naive_fp16", "naive_reciprocal")
DECAY_RANGES: dict[str, tuple[float, float]] = {
    "normal": (-0.5, -0.01), "weak": (-1e-4, 0.0), "extreme": (-20.0, -2.0),
}


@dataclass
class GDNOutputs:
    attn_out: np.ndarray
    final_state: np.ndarray
    post_replay_state: np.ndarray
    state_out: np.ndarray
    snapshots: np.ndarray
    written_slots: np.ndarray


@dataclass
class GDNInputs:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    s0: np.ndarray
    scale: float
    kda: int
    K: int = 1
    pk: np.ndarray | None = None
    pv: np.ndarray | None = None
    pg: np.ndarray | None = None
    p_beta: np.ndarray | None = None
    n_rep: int = 0
    n_pend: int = 0
    keep: bool = False
    initial_snapshots: np.ndarray | None = None


def _regime_dtypes(regime: str) -> tuple[np.dtype[Any], np.dtype[Any]]:
    table = {
        "fp64_chunk": (np.float64, np.float64),
        "fp32_chunk": (np.float32, np.float32),
        "naive_reciprocal": (np.float32, np.float32),
        "agx_0x6f_hybrid": (np.float16, np.float32),
        "naive_fp16": (np.float16, np.float16),
    }
    if regime not in table:
        raise ValueError(f"Unknown regime: {regime}")
    return np.dtype(table[regime][0]), np.dtype(table[regime][1])


def _expand_g(g: np.ndarray, kda: int, sv: int) -> np.ndarray:
    if kda == 0:
        return g[:, None] if g.ndim == 1 else g
    if g.ndim != 2 or g.shape[1] != sv:
        raise ValueError(f"Expected KDA=1 g shape (T, {sv}), got {g.shape}")
    return g


def _init_snapshots(
    K: int, sv: int, dtype: np.dtype[Any], initial_snapshots: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if initial_snapshots is not None:
        snaps = np.array(initial_snapshots, dtype=dtype, copy=True)
        if snaps.shape != (K, sv, sv):
            raise ValueError(f"initial_snapshots shape {snaps.shape} != ({K}, {sv}, {sv})")
    else:
        snaps = np.zeros((K, sv, sv), dtype=dtype)
    return snaps, np.zeros((K,), dtype=bool)


def _replay_count(inp: GDNInputs) -> tuple[bool, int]:
    has_replay = any(b is not None for b in (inp.pk, inp.pv, inp.pg, inp.p_beta)) or int(inp.n_pend) > 0
    return has_replay, (min(max(int(inp.n_rep), 0), int(inp.n_pend)) if has_replay else 0)


def _finalize_outputs(
    inp: GDNInputs, attn_out: np.ndarray, final_state: np.ndarray,
    post_replay_state: np.ndarray, snaps: np.ndarray, written: np.ndarray, has_replay: bool,
) -> GDNOutputs:
    if inp.K == 1:
        state_out = (post_replay_state if (has_replay and inp.keep) else final_state).copy()
        snaps[0], written[0] = state_out, True
    else:
        state_out = (snaps[0] if written[0] else final_state).copy()
    return GDNOutputs(attn_out, final_state, post_replay_state, state_out, snaps, written)


def gdn_sequential_ref(inp: GDNInputs, dtype: Any = np.float64) -> GDNOutputs:
    """Exact token-by-token sequential GDN/KDA baseline matching gated_delta_net.comp."""
    dt = np.dtype(dtype)
    n_tokens, sv = inp.q.shape
    scale = dt.type(inp.scale)
    q, k, v, g, beta = (np.asarray(x, dtype=dt) for x in (inp.q, inp.k, inp.v, inp.g, inp.beta))
    S = np.array(inp.s0, dtype=dt, copy=True)
    snaps, written = _init_snapshots(inp.K, sv, dt, inp.initial_snapshots)
    has_replay, n_r = _replay_count(inp)

    def _step(S_cur: np.ndarray, kt: np.ndarray, vt: np.ndarray, gt: Any, bt: Any) -> np.ndarray:
        ge = np.exp(gt)
        S_dec = S_cur * ge if inp.kda == 0 else S_cur * ge[:, None]
        return S_dec + np.outer(kt, (vt - (kt @ S_dec)) * bt)

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if has_replay and n_r > 0:
            if any(x is None for x in (inp.pk, inp.pv, inp.pg, inp.p_beta)):
                raise RuntimeError("Pending replay tensors (pk, pv, pg, p_beta) must not be None when n_r > 0")
            pk, pv, pg, pb = (np.asarray(x, dtype=dt) for x in (inp.pk, inp.pv, inp.pg, inp.p_beta))
            for t in range(n_r):
                S = _step(S, pk[t], pv[t], pg[t], pb[t])
        post_replay_state = S.copy()
        if has_replay and inp.keep:
            snaps[0], written[0] = post_replay_state, True
        attn_out = np.empty((n_tokens, sv), dtype=dt)
        for t in range(n_tokens):
            S = _step(S, k[t], v[t], g[t], beta[t])
            attn_out[t] = (q[t] @ S) * scale
            if inp.K > 1 and 0 <= (slot := n_tokens - 1 - t) < inp.K:
                snaps[slot], written[slot] = S.copy(), True
    return _finalize_outputs(inp, attn_out, S.copy(), post_replay_state, snaps, written, has_replay)


def _gemm(A: np.ndarray, B: np.ndarray, regime: str) -> np.ndarray:
    op_dt, state_dt = _regime_dtypes(regime)
    a = A.astype(op_dt, copy=False).astype(state_dt, copy=False)
    b = B.astype(op_dt, copy=False).astype(state_dt, copy=False)
    return np.matmul(a, b).astype(state_dt, copy=False)


def _forward_sub_unit_lower(A: np.ndarray, rhs: np.ndarray, solve_dtype: np.dtype[Any]) -> np.ndarray:
    U = np.empty_like(rhs, dtype=solve_dtype)
    Ac, rc = A.astype(solve_dtype, copy=False), rhs.astype(solve_dtype, copy=False)
    for i in range(A.shape[0]):
        U[i] = rc[i] - (np.matmul(Ac[i, :i], U[:i]) if i > 0 else 0)
    return U


def _solve_triangular_chunk(A: np.ndarray, rhs: np.ndarray, chunk_size: int, regime: str) -> np.ndarray:
    _, solve_dt = _regime_dtypes(regime)
    L = A.shape[0]
    if chunk_size == 8 or L <= 8:
        return _forward_sub_unit_lower(A, rhs, solve_dt)
    if chunk_size != 16 or L > 16:
        raise ValueError(f"Unsupported chunk_size={chunk_size}, L={L}")
    U0 = _forward_sub_unit_lower(A[:8, :8], rhs[:8], solve_dt)
    U1 = _forward_sub_unit_lower(A[8:, 8:], rhs[8:].astype(solve_dt, copy=False) - _gemm(A[8:, :8], U0, regime), solve_dt)
    return np.concatenate([U0, U1], axis=0)


def _decay_pair(G_arr: np.ndarray, L: int, regime: str, state_dt: np.dtype[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tril_0 = np.tril(np.ones((L, L), dtype=bool), k=0)
    tril_m1 = np.tril(np.ones((L, L), dtype=bool), k=-1)
    is_3d = G_arr.ndim == 2
    t0, tm1 = (tril_0[:, :, None], tril_m1[:, :, None]) if is_3d else (tril_0, tril_m1)
    if regime == "naive_reciprocal":
        eg, inv_eg = np.exp(G_arr), np.exp(-G_arr)
        raw = (eg[:, None, :] * inv_eg[None, :, :]) if is_3d else (eg[:, None] * inv_eg[None, :])
        z = state_dt.type(0.0)
        d0, dm1 = np.where(t0, raw, z).astype(state_dt), np.where(tm1, raw, z).astype(state_dt)
        return d0, dm1, (eg if is_3d else eg[:, None]).astype(state_dt), ((eg[L - 1][None, :] * inv_eg) if is_3d else (eg[L - 1] * inv_eg)[:, None]).astype(state_dt)
    diff = (G_arr[:, None, :] - G_arr[None, :, :]) if is_3d else (G_arr[:, None] - G_arr[None, :])
    ninf = state_dt.type(-np.inf)
    return (
        np.exp(np.where(t0, diff, ninf)).astype(state_dt),
        np.exp(np.where(tm1, diff, ninf)).astype(state_dt),
        np.exp(G_arr if is_3d else G_arr[:, None]).astype(state_dt),
        np.exp((G_arr[L - 1][None, :] - G_arr) if is_3d else (G_arr[L - 1] - G_arr)[:, None]).astype(state_dt),
    )


def _compute_gram_kda1(
    q_c: np.ndarray | None, k_c: np.ndarray, G: np.ndarray, L: int,
    regime: str, op_dt: np.dtype[Any], state_dt: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    d0, dm1, d_start, d_end = _decay_pair(G, L, regime, state_dt)
    if regime == "agx_0x6f_hybrid":
        k_op = k_c.astype(op_dt).astype(state_dt)
        M_raw = np.sum((k_op[:, None, :] * dm1).astype(op_dt).astype(state_dt) * k_op[None, :, :], axis=-1, dtype=state_dt)
        C_QK = None if q_c is None else np.sum((q_c.astype(op_dt).astype(state_dt)[:, None, :] * d0).astype(op_dt).astype(state_dt) * k_op[None, :, :], axis=-1, dtype=state_dt)
    elif regime == "naive_fp16":
        k_op = k_c.astype(np.float16)
        M_raw = np.sum((k_op[:, None, :] * dm1.astype(np.float16)).astype(np.float16) * k_op[None, :, :], axis=-1, dtype=np.float16)
        C_QK = None if q_c is None else np.sum((q_c.astype(np.float16)[:, None, :] * d0.astype(np.float16)).astype(np.float16) * k_op[None, :, :], axis=-1, dtype=np.float16)
    else:
        k_op = k_c.astype(state_dt, copy=False)
        M_raw = np.sum((k_op[:, None, :] * dm1) * k_op[None, :, :], axis=-1, dtype=state_dt)
        C_QK = None if q_c is None else np.sum((q_c.astype(state_dt, copy=False)[:, None, :] * d0) * k_op[None, :, :], axis=-1, dtype=state_dt)
    return M_raw, C_QK, d_start, d_end


def _run_chunk_sequence(
    q: np.ndarray | None, k: np.ndarray, v: np.ndarray, g: np.ndarray, beta: np.ndarray,
    S: np.ndarray, scale: float, kda: int, chunk_size: int, regime: str, emit_output: bool,
    snaps: np.ndarray | None = None, written: np.ndarray | None = None, total_main_tokens: int = 0, K: int = 1,
) -> tuple[np.ndarray | None, np.ndarray]:
    n_tokens, sv = k.shape
    op_dt, state_dt = _regime_dtypes(regime)
    q_in = q.astype(op_dt, copy=False) if (q is not None and emit_output) else None
    k_in, v_in, beta_in = k.astype(op_dt, copy=False), v.astype(op_dt, copy=False), beta.astype(op_dt, copy=False)
    g_in = _expand_g(g, kda, sv).astype(state_dt, copy=False)
    S_cur = S.astype(state_dt, copy=True)
    attn_out = np.empty((n_tokens, sv), dtype=state_dt) if emit_output else None
    eye_full = np.eye(chunk_size, dtype=state_dt)

    for t0 in range(0, n_tokens, chunk_size):
        L = min(chunk_size, n_tokens - t0)
        k_c, v_c, beta_c, g_c = k_in[t0:t0 + L], v_in[t0:t0 + L], beta_in[t0:t0 + L], g_in[t0:t0 + L]
        q_c = q_in[t0:t0 + L] if q_in is not None else None
        G = np.cumsum(g_c, axis=0, dtype=state_dt)
        if kda == 0:
            d0, dm1, d_start, d_end = _decay_pair(G[:, 0], L, regime, state_dt)
            M_raw = dm1 * _gemm(k_c, k_c.T, regime)
            C_QK = (d0 * _gemm(q_c, k_c.T, regime)) if q_c is not None else None
        else:
            M_raw, C_QK, d_start, d_end = _compute_gram_kda1(q_c, k_c, G, L, regime, op_dt, state_dt)
        bs = beta_c.astype(state_dt, copy=False)
        A = eye_full[:L, :L] + bs[:, None] * M_raw
        P_state = _gemm(k_c.astype(state_dt, copy=False) * d_start, S_cur, regime)
        U = _solve_triangular_chunk(A, bs[:, None] * (v_c.astype(state_dt, copy=False) - P_state), chunk_size, regime)
        if emit_output and q_c is not None and C_QK is not None and attn_out is not None:
            attn_out[t0:t0 + L] = (_gemm(q_c.astype(state_dt, copy=False) * d_start, S_cur, regime) + _gemm(C_QK, U, regime)) * state_dt.type(scale)
        d_chunk = np.exp(G[L - 1]).astype(state_dt, copy=False)
        S_dec = (S_cur * d_chunk[0]) if kda == 0 else (S_cur * d_chunk[:, None])
        S_next = S_dec + _gemm((k_c.astype(state_dt, copy=False) * d_end).T, U, regime)
        if emit_output and K > 1 and snaps is not None and written is not None:
            for tau in range(L):
                slot = total_main_tokens - 1 - (t0 + tau)
                if not (0 <= slot < K):
                    continue
                if tau == L - 1:
                    snaps[slot] = S_next.copy()
                else:
                    G_tau = G[tau, 0] if kda == 0 else G[tau]
                    G_pre = G[:tau + 1, 0] if kda == 0 else G[:tau + 1]
                    if regime == "naive_reciprocal":
                        eg_tau = np.exp(G_tau)
                        d_to_tau = (eg_tau * np.exp(-G_pre))[:, None] if kda == 0 else (eg_tau[None, :] * np.exp(-G_pre))
                    else:
                        eg_tau = np.exp(G_tau)
                        d_to_tau = np.exp(G_tau - G_pre)[:, None] if kda == 0 else np.exp(G_tau[None, :] - G_pre)
                    S_tau_dec = S_cur * (eg_tau if kda == 0 else eg_tau[:, None])
                    snaps[slot] = S_tau_dec + _gemm((k_c[:tau + 1].astype(state_dt, copy=False) * d_to_tau.astype(state_dt)).T, U[:tau + 1], regime)
                written[slot] = True
        S_cur = S_next
    return attn_out, S_cur


def gdn_chunked(inp: GDNInputs, chunk_size: int = 16, regime: str = "fp64_chunk") -> GDNOutputs:
    """Chunked WY / triangular-solve GDN/KDA oracle supporting C in {8, 16}."""
    if chunk_size not in (8, 16):
        raise ValueError(f"chunk_size must be 8 or 16, got {chunk_size}")
    if regime not in VALID_REGIMES:
        raise ValueError(f"Invalid regime '{regime}', expected one of {VALID_REGIMES}")
    n_tokens, sv = inp.q.shape
    _, state_dt = _regime_dtypes(regime)
    snaps, written = _init_snapshots(inp.K, sv, state_dt, inp.initial_snapshots)
    S = np.array(inp.s0, dtype=state_dt, copy=True)
    has_replay, n_r = _replay_count(inp)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if has_replay and n_r > 0:
            if any(x is None for x in (inp.pk, inp.pv, inp.pg, inp.p_beta)):
                raise RuntimeError("Pending replay tensors (pk, pv, pg, p_beta) must not be None when n_r > 0")
            _, S = _run_chunk_sequence(None, inp.pk[:n_r], inp.pv[:n_r], inp.pg[:n_r], inp.p_beta[:n_r], S, inp.scale, inp.kda, chunk_size, regime, False)  # type: ignore[index]
        post_replay_state = S.copy()
        if has_replay and inp.keep:
            snaps[0], written[0] = post_replay_state, True
        if n_tokens > 0:
            attn_out, S = _run_chunk_sequence(inp.q, inp.k, inp.v, inp.g, inp.beta, S, inp.scale, inp.kda, chunk_size, regime, True, snaps, written, n_tokens, inp.K)
            if attn_out is None:
                raise RuntimeError("_run_chunk_sequence returned None attn_out with emit_output=True")
        else:
            attn_out = np.empty((0, sv), dtype=state_dt)
    return _finalize_outputs(inp, attn_out, S.copy(), post_replay_state, snaps, written, has_replay)


def make_synthetic_inputs(
    n_tokens: int, sv: int = 128, kda: int = 0, decay_regime: str = "normal", seed: int = 42,
    nonzero_s0: bool = False, K: int = 1, n_pend: int = 0, n_rep: int = 0, keep: bool = False,
    correlated: bool = False, v_range: tuple[float, float] = (-1.0, 1.0),
) -> GDNInputs:
    if decay_regime not in DECAY_RANGES:
        raise ValueError(f"Unknown decay_regime={decay_regime}")
    rng = np.random.default_rng(seed)
    g_lo, g_hi = DECAY_RANGES[decay_regime]
    g_shape_f = lambda n: (n, sv) if kda != 0 else (n,)

    def _norm(shape: tuple[int, ...]) -> np.ndarray:
        x = rng.standard_normal(shape, dtype=np.float64)
        return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-12)

    q = _norm((n_tokens, sv))
    if correlated:
        k = np.zeros((n_tokens, sv), dtype=np.float64)
        k[:, 0] = 1.0
        g, beta = rng.uniform(-1e-4, 0.0, size=g_shape_f(n_tokens)), np.full((n_tokens,), 0.9, dtype=np.float64)
    else:
        k, g, beta = _norm((n_tokens, sv)), rng.uniform(g_lo, g_hi, size=g_shape_f(n_tokens)), rng.uniform(0.05, 0.95, size=(n_tokens,))
    v = rng.uniform(v_range[0], v_range[1], size=(n_tokens, sv))
    s0 = rng.normal(0.0, 1.0 / math.sqrt(sv), size=(sv, sv)) if nonzero_s0 else np.zeros((sv, sv), dtype=np.float64)
    pk = pv = pg = p_beta = None
    if n_pend > 0:
        pk, pv = _norm((n_pend, sv)), rng.uniform(v_range[0], v_range[1], size=(n_pend, sv))
        pg, p_beta = rng.uniform(g_lo, g_hi, size=g_shape_f(n_pend)), rng.uniform(0.05, 0.95, size=(n_pend,))
    return GDNInputs(q, k, v, g, beta, s0, 1.0 / math.sqrt(sv), kda, K, pk, pv, pg, p_beta, n_rep, n_pend, keep)


def compute_error_metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    g64, r64 = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    nan_c, inf_c = int(np.isnan(g64).sum()), int(np.isinf(g64).sum())
    if g64.size == 0:
        return {"all_finite": True, "nan_count": 0, "inf_count": 0, "max_abs_err": 0.0, "mean_abs_err": 0.0, "max_rel_err": 0.0, "mean_rel_err": 0.0, "nmse": 0.0}
    if nan_c or inf_c:
        return {"all_finite": False, "nan_count": nan_c, "inf_count": inf_c, "max_abs_err": None, "mean_abs_err": None, "max_rel_err": None, "mean_rel_err": None, "nmse": None}
    diff = np.abs(g64 - r64)
    rel = diff / np.maximum(np.abs(r64), 1e-3)
    nmse = float(np.sum((g64 - r64) ** 2)) / max(float(np.sum(r64 * r64)), 1e-30)
    f = lambda x: float(x) if math.isfinite(x) else None
    return {
        "all_finite": True, "nan_count": 0, "inf_count": 0,
        "max_abs_err": f(float(np.max(diff))), "mean_abs_err": f(float(np.mean(diff))),
        "max_rel_err": f(float(np.max(rel))), "mean_rel_err": f(float(np.mean(rel))), "nmse": f(nmse),
    }


def _merge_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    fin = [r for r in records if r["all_finite"]]
    nan_t, inf_t = sum(r["nan_count"] for r in records), sum(r["inf_count"] for r in records)
    all_fin = len(fin) == total
    if not fin:
        return {
            "cases": total, "finite_cases": 0, "finite_rate": 0.0, "all_finite": False, "nan_count": nan_t, "inf_count": inf_t,
            "max_abs_err": None, "mean_abs_err": None, "max_rel_err": None, "mean_rel_err": None, "max_nmse": None, "pass_1e3": 0.0, "pass_5e3": 0.0,
        }
    return {
        "cases": total, "finite_cases": len(fin), "finite_rate": len(fin) / total, "all_finite": all_fin,
        "nan_count": nan_t, "inf_count": inf_t,
        "max_abs_err": max(r["max_abs_err"] for r in fin) if all_fin else None,
        "mean_abs_err": (sum(r["mean_abs_err"] for r in fin) / len(fin)) if all_fin else None,
        "max_rel_err": max(r["max_rel_err"] for r in fin) if all_fin else None,
        "mean_rel_err": (sum(r["mean_rel_err"] for r in fin) / len(fin)) if all_fin else None,
        "max_nmse": max(r["nmse"] for r in fin) if all_fin else None,
        "pass_1e3": sum(1 for r in fin if r["max_abs_err"] <= 1e-3) / total,
        "pass_5e3": sum(1 for r in fin if r["max_abs_err"] <= 5e-3) / total,
    }


def _evaluate_verdict(regime: str, attn_s: dict[str, Any], state_s: dict[str, Any] | None = None) -> tuple[str, str]:
    if not attn_s["all_finite"]:
        return "KILL", f"attn non-finite (nan={attn_s['nan_count']}, inf={attn_s['inf_count']})"
    if state_s is not None and not state_s["all_finite"]:
        return "KILL", f"state non-finite (nan={state_s['nan_count']}, inf={state_s['inf_count']})"
    am, sm = attn_s["max_abs_err"], (state_s["max_abs_err"] if state_s is not None else 0.0)
    worst = max(am, sm)
    if regime == "fp64_chunk":
        return ("PASS", f"attn={am:.2e}, state={sm:.2e} (<1e-12)") if worst < 1e-12 else ("KILL", f"worst_max={worst:.2e} >= 1e-12")
    if regime in ("fp32_chunk", "naive_reciprocal"):
        return ("PASS", f"attn={am:.2e}, state={sm:.2e} (<=1e-3)") if worst <= 1e-3 else ("KILL", f"worst_max={worst:.2e} > 1e-3")
    if regime in ("agx_0x6f_hybrid", "naive_fp16"):
        return (
            ("PASS", f"attn={am:.2e}, state={sm:.2e} <= 5e-3 (attn<=1e-3: {attn_s['pass_1e3'] * 100:.0f}%)")
            if worst <= 5e-3 else ("KILL", f"worst_max={worst:.2e} > 5e-3 (attn={am:.2e}, state={sm:.2e})")
        )
    raise ValueError(f"Unknown regime: {regime}")


def quantify_naive_reciprocal_threshold(sv: int = 128) -> dict[str, Any]:
    findings: dict[str, Any] = {
        "fp32_exp_neg_G_overflow_threshold": -math.log(float(np.finfo(np.float32).max)),
        "fp32_exp_G_subnormal_zero_threshold": math.log(float(np.finfo(np.float32).smallest_subnormal)),
        "fp16_exp_neg_G_overflow_threshold": -math.log(float(np.finfo(np.float16).max)),
        "chunk_results": {},
    }
    for C in (8, 16):
        inp = make_synthetic_inputs(n_tokens=C, sv=sv, kda=1, decay_regime="extreme", seed=9000 + C)
        G_f32 = np.cumsum(inp.g.astype(np.float32), axis=0)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            inf_toks = np.where(np.isinf(np.exp(-G_f32)).any(axis=1))[0]
        m_nr = compute_error_metrics(gdn_chunked(inp, C, "naive_reciprocal").attn_out, gdn_chunked(inp, C, "fp32_chunk").attn_out)
        findings["chunk_results"][f"C={C}"] = {
            "first_exp_neg_inf_token": int(inf_toks[0]) if len(inf_toks) > 0 else None,
            "min_G_at_chunk_end": float(np.min(G_f32[-1])),
            "attn_all_finite": m_nr["all_finite"], "attn_nan_count": m_nr["nan_count"], "attn_inf_count": m_nr["inf_count"],
        }
    return findings


def run_oracle_sweep(sv: int = 128) -> dict[str, Any]:
    t_start = time.perf_counter()
    lengths, kda_modes, decays, chunk_sizes = [1, 8, 15, 16, 17, 32, 64, 128, 512], [0, 1], ["normal", "weak", "extreme"], [8, 16]
    workloads: list[tuple[str, GDNInputs]] = []
    for kda in kda_modes:
        for di, decay in enumerate(decays):
            for idx, n_tok in enumerate(lengths):
                nz = idx % 2 == 1
                workloads.append((f"n={n_tok}_kda={kda}_{decay}_s0={int(nz)}", make_synthetic_inputs(n_tok, sv, kda, decay, 1000 + kda * 100 + di * 20 + idx, nz, 1)))
            workloads.append((f"replay_keep_n=17_kda={kda}_{decay}", make_synthetic_inputs(17, sv, kda, decay, 2000 + kda * 10 + di, True, 1, 6, 5, True)))
            workloads.append((f"replay_snaps_K5_n=21_kda={kda}_{decay}", make_synthetic_inputs(21, sv, kda, decay, 3000 + kda * 10 + di, True, 5, 8, 6, False)))
        workloads.append((f"correlated_n=64_kda={kda}_weak", make_synthetic_inputs(64, sv, kda, "weak", 4000 + kda, True, correlated=True)))
        workloads.append((f"v_pos_bias_n=512_kda={kda}_weak", make_synthetic_inputs(512, sv, kda, "weak", 4100 + kda, True, v_range=(-0.3, 5.0))))

    seq64 = [gdn_sequential_ref(inp, np.float64) for _, inp in workloads]
    seq32 = [gdn_sequential_ref(inp, np.float32) for _, inp in workloads]
    table_rows: list[dict[str, Any]] = []
    decay_rows: list[dict[str, Any]] = []
    fp32_rows: list[dict[str, Any]] = []
    for C in chunk_sizes:
        for kda in kda_modes:
            for regime in VALID_REGIMES:
                ar64: list[dict[str, Any]] = []
                sr64: list[dict[str, Any]] = []
                ar32: list[dict[str, Any]] = []
                by_da: dict[str, list[dict[str, Any]]] = {d: [] for d in decays}
                by_ds: dict[str, list[dict[str, Any]]] = {d: [] for d in decays}
                for (lbl, inp), r64, r32 in zip(workloads, seq64, seq32):
                    if inp.kda != kda:
                        continue
                    out = gdn_chunked(inp, C, regime)
                    ma = compute_error_metrics(out.attn_out, r64.attn_out)
                    ms = compute_error_metrics(out.snapshots[r64.written_slots], r64.snapshots[r64.written_slots])
                    ar64.append(ma)
                    sr64.append(ms)
                    for dn in decays:
                        if f"_{dn}" in lbl:
                            by_da[dn].append(ma)
                            by_ds[dn].append(ms)
                            break
                    if regime == "fp32_chunk":
                        ar32.append(compute_error_metrics(out.attn_out, r32.attn_out))
                agg_a, agg_s = _merge_metrics(ar64), _merge_metrics(sr64)
                verdict, rationale = _evaluate_verdict(regime, agg_a, agg_s)
                table_rows.append({"chunk_size": C, "kda": kda, "regime": regime, "verdict": verdict, "rationale": rationale, "attn_vs_fp64": agg_a, "state_vs_fp64": agg_s})
                if regime == "fp32_chunk":
                    fp32_rows.append({"chunk_size": C, "kda": kda, "attn_vs_fp32_seq": _merge_metrics(ar32)})
                for dn in decays:
                    da, ds = _merge_metrics(by_da[dn]), _merge_metrics(by_ds[dn])
                    decay_rows.append({"chunk_size": C, "kda": kda, "regime": regime, "decay": dn, "verdict": _evaluate_verdict(regime, da, ds)[0], "attn_vs_fp64": da, "state_vs_fp64": ds})

    return {
        "oracle": "Sandrune Moonshot FlashKDA Chunk-16 GDN/KDA Mixed-Precision & Replay Oracle",
        "sv": sv, "lengths": lengths, "workloads_per_kda": len(workloads) // 2,
        "total_workloads": len(workloads), "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "summary_table": table_rows, "fp32_chunk_vs_fp32_seq": fp32_rows,
        "decay_breakdown": decay_rows, "naive_reciprocal_threshold_analysis": quantify_naive_reciprocal_threshold(sv),
    }


def _fmt_num(val: float | None, fmt: str = ".2e") -> str:
    return "NON-FINITE" if val is None else format(val, fmt)


def print_receipt_summary(receipt: dict[str, Any]) -> None:
    print(f"=== FlashKDA GDN/KDA Chunk Oracle (S_V={receipt['sv']}, workloads={receipt['total_workloads']}, elapsed={receipt['elapsed_seconds']}s) ===")
    header = f"{'C':>2} | {'KDA':>3} | {'Regime':<16} | {'Verdict':<7} | {'MaxAbs':>10} | {'MeanAbs':>10} | {'MaxRel':>10} | {'Finite':>6} | {'<=1e-3':>6} | {'<=5e-3':>6} | {'StateMaxAbs':>11}"
    print(header + "\n" + "-" * len(header))
    for r in receipt["summary_table"]:
        a, s = r["attn_vs_fp64"], r["state_vs_fp64"]
        print(f"{r['chunk_size']:>2} | {r['kda']:>3} | {r['regime']:<16} | {r['verdict']:<7} | {_fmt_num(a['max_abs_err']):>10} | {_fmt_num(a['mean_abs_err']):>10} | {_fmt_num(a['max_rel_err']):>10} | {a['finite_rate'] * 100:>5.0f}% | {a['pass_1e3'] * 100:>5.0f}% | {a['pass_5e3'] * 100:>5.0f}% | {_fmt_num(s['max_abs_err']):>11}")
    print("\n--- fp32_chunk vs fp32_seq ---")
    for r in receipt["fp32_chunk_vs_fp32_seq"]:
        m = r["attn_vs_fp32_seq"]
        print(f"C={r['chunk_size']:>2} KDA={r['kda']}: max_abs={_fmt_num(m['max_abs_err'])}, mean_abs={_fmt_num(m['mean_abs_err'])}, max_rel={_fmt_num(m['max_rel_err'])}, max_nmse={_fmt_num(m['max_nmse'])}")
    nr = receipt["naive_reciprocal_threshold_analysis"]
    print(f"\n--- Naive Reciprocal (exp(-G_s) * exp(G_t)) Under Extreme Decay g in [-20, -2] ---\nFP32 exp(-G_s) overflow threshold: G_s < {nr['fp32_exp_neg_G_overflow_threshold']:.2f}; exp(G_t) underflow threshold: G_t < {nr['fp32_exp_G_subnormal_zero_threshold']:.2f}")
    for cname, info in nr["chunk_results"].items():
        print(f"{cname}: first exp(-G_s)=Inf at token {info['first_exp_neg_inf_token']}, min(G_end)={info['min_G_at_chunk_end']:.2f}, all_finite={info['attn_all_finite']}, nan={info['attn_nan_count']}, inf={info['attn_inf_count']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Moonshot FlashKDA GDN/KDA Chunk-16 Oracle")
    ap.add_argument("--sv", type=int, default=128, help="Head state dimension S_V (default: 128)")
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH, help=f"Output JSON receipt path (default: {DEFAULT_RECEIPT_PATH})")
    args = ap.parse_args()
    receipt = run_oracle_sweep(sv=args.sv)
    print_receipt_summary(receipt)
    args.receipt.write_text(_pb.dumps_strict_json(receipt, indent=2, sort_keys=False, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"\nReceipt written to {args.receipt}")
    fp64_failures = [r for r in receipt["summary_table"] if r["regime"] == "fp64_chunk" and r["verdict"] != "PASS"]
    if fp64_failures:
        print(f"ERROR: fp64_chunk failed gate: {fp64_failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
